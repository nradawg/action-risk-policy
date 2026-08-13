/**
 * Argument handling: canonical fingerprints, placeholder detection, and the
 * single pass of interpolation that turns a plan template into the arguments
 * that will actually be sent.
 *
 * Everything here exists because a policy decision is only worth as much as
 * the argument snapshot it was made about. Two snapshots are wrong in
 * opposite directions and both fail open:
 *
 *   TOO EARLY. The planner emits {"to": "{{user.email}}"} and the policy runs
 *   before interpolation. A rule that escalates mail to addresses outside the
 *   company inspects the literal text "{{user.email}}", finds no domain it
 *   recognises, matches nothing, and returns allow. The action then executes
 *   with a real external address that no rule ever saw.
 *
 *   TOO LATE, in the sense of stale. The check passes, the call fails, the
 *   agent re-plans, and the retry carries different arguments. The decision
 *   in hand describes a request that no longer exists, and a human approval
 *   attached to it now authorises something nobody read.
 *
 * The fix for the first is to refuse: a value that still contains template
 * syntax is not a resolved value, and this module will not judge it. The fix
 * for the second is a fingerprint that travels with the decision and is
 * rechecked against the arguments at the moment of execution.
 */

import { createHash } from 'node:crypto';

export type JsonValue =
  | null
  | boolean
  | number
  | string
  | JsonValue[]
  | { [key: string]: JsonValue };

export type PolicyErrorCode =
  | 'badConfig'
  | 'badArgs'
  | 'unknownAction'
  | 'unboundPlaceholder'
  | 'unresolvedPlaceholder'
  | 'argsChanged'
  | 'denied'
  | 'approvalRequired'
  | 'approvalMismatch';

export class PolicyError extends Error {
  readonly code: PolicyErrorCode;

  constructor(message: string, code: PolicyErrorCode) {
    super(message);
    this.name = 'PolicyError';
    this.code = code;
  }
}

/* -------------------------------------------------------------------------- */
/* Canonical encoding                                                          */
/* -------------------------------------------------------------------------- */

/**
 * Encode a JSON value as a string that is equal for exactly the values a
 * caller would consider equal.
 *
 * JSON.stringify is not usable here. It preserves insertion order, so
 * {a: 1, b: 2} and {b: 2, a: 1} produce different bytes and a harmless
 * reserialization between the check and the call would look like tampering.
 * It also drops undefined properties, which makes "key absent" and "key
 * present but undefined" collide, and that collision runs the wrong way: an
 * approval for a delete with no filter would carry over to a delete whose
 * filter key exists.
 *
 * Every scalar carries a type tag and every string carries its length, so no
 * concatenation of one shape can be read as another. Without the length
 * prefix {"ab": "c"} and {"a": "bc"} flatten to the same bytes.
 */
export function canonicalize(value: unknown, path = '$'): string {
  return encode(value, path, new Set<object>());
}

function encode(value: unknown, path: string, seen: Set<object>): string {
  if (value === null) return 'z;';

  const type = typeof value;

  if (type === 'boolean') return value === true ? 'b1;' : 'b0;';

  if (type === 'number') {
    const n = value as number;
    if (!Number.isFinite(n)) {
      throw new PolicyError(`The value at ${path} is ${String(n)}, which JSON cannot represent: it serializes to null and would then be indistinguishable from a real null. A decision made about one request could be reused for another. Replace it with a finite number, or with null if that is what you mean.`, 'badArgs');
    }
    // Negative zero is folded into zero. A transfer of -0 and a transfer of 0
    // are the same transfer, and keeping them distinct would invalidate an
    // approval over a difference no human could see.
    return `n${Object.is(n, -0) ? '0' : String(n)};`;
  }

  if (type === 'string') {
    const s = value as string;
    return `s${s.length}:${s};`;
  }

  if (type === 'undefined') {
    throw new PolicyError(`The value at ${path} is undefined. JSON serialization drops undefined properties without complaint, so the fingerprint would come out the same whether that key was sent or not, and an approval could carry over to a request with a different shape. Delete the key, or set it to null if the key really is being sent.`, 'badArgs');
  }

  if (type === 'bigint' || type === 'function' || type === 'symbol') {
    throw new PolicyError(`The value at ${path} is a ${type}, which has no JSON form and cannot be part of what a rule reads or a human approves. Convert it to a string or a number before deciding, so the value that is fingerprinted is the value that will be sent.`, 'badArgs');
  }

  const object = value as object;
  if (seen.has(object)) {
    throw new PolicyError(`The value at ${path} points back to an object that encloses it, so the argument tree is cyclic and has no finite canonical form. Replace the back reference with an identifier before deciding.`, 'badArgs');
  }
  seen.add(object);

  try {
    if (Array.isArray(object)) {
      let out = `a${object.length}:`;
      for (let i = 0; i < object.length; i++) out += encode(object[i], `${path}[${i}]`, seen);
      return `${out};`;
    }

    const proto = Object.getPrototypeOf(object) as unknown;
    if (proto !== Object.prototype && proto !== null) {
      throw new PolicyError(`The value at ${path} is a ${describeConstructor(object)} rather than a plain object. A Date, a Map, a Set or a class instance serializes differently depending on how it is sent, so the decision would describe a shape the transport never produces. Convert it to plain JSON first.`, 'badArgs');
    }

    const symbols = Object.getOwnPropertySymbols(object);
    if (symbols.length > 0) {
      throw new PolicyError(`The value at ${path} carries ${symbols.length} symbol-keyed propert${symbols.length === 1 ? 'y' : 'ies'}. JSON drops them, so the fingerprint would ignore them, and two requests that differ only there would be treated as the same request. Move that data to string keys or remove it.`, 'badArgs');
    }

    const record = object as Record<string, unknown>;
    const keys = Object.keys(record).sort();
    let out = `o${keys.length}:`;
    for (const key of keys) {
      out += `k${key.length}:${key};`;
      out += encode(record[key], `${path}.${key}`, seen);
    }
    return `${out};`;
  } finally {
    seen.delete(object);
  }
}

function describeConstructor(value: object): string {
  const name = (value.constructor as { name?: string } | undefined)?.name;
  return typeof name === 'string' && name.length > 0 ? name : 'non-plain object';
}

/** Stable identity for one action plus one argument snapshot. */
export function fingerprintOf(action: string, args: JsonValue): string {
  const canonical = `arp1;a${action.length}:${action};${canonicalize(args, '$')}`;
  return `arp1:${createHash('sha256').update(canonical, 'utf8').digest('hex').slice(0, 32)}`;
}

/* -------------------------------------------------------------------------- */
/* Placeholders                                                                */
/* -------------------------------------------------------------------------- */

/**
 * Three template dialects are recognised, which covers what planners and
 * prompt templates actually emit. A fresh regex is built per call on purpose:
 * a shared global regex carries lastIndex between calls and would skip
 * matches in whichever string happened to be scanned second.
 */
function placeholderPattern(): RegExp {
  return /\{\{[\s\S]*?\}\}|\$\{[\s\S]*?\}|<%[\s\S]*?%>/g;
}

export interface PlaceholderSite {
  /** Where in the argument tree the token was found. */
  readonly path: string;
  /** The token itself, exactly as it appeared. */
  readonly token: string;
}

/** Every template token still present in a value, including in object keys. */
export function findPlaceholders(value: unknown, path = '$'): PlaceholderSite[] {
  const sites: PlaceholderSite[] = [];
  scan(value, path, sites);
  return sites;
}

function scan(value: unknown, path: string, sites: PlaceholderSite[]): void {
  if (typeof value === 'string') {
    for (const match of value.matchAll(placeholderPattern())) {
      sites.push({ path, token: match[0] });
    }
    return;
  }
  if (value === null || typeof value !== 'object') return;
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) scan(value[i], `${path}[${i}]`, sites);
    return;
  }
  const proto = Object.getPrototypeOf(value) as unknown;
  if (proto !== Object.prototype && proto !== null) return;
  for (const key of Object.keys(value as Record<string, unknown>)) {
    // Keys are scanned too. A template key such as {"{{field}}": "x"} decides
    // which column gets written, so leaving it unresolved is at least as bad
    // as leaving a value unresolved.
    scan(key, `${path}.<key:${key}>`, sites);
    scan((value as Record<string, unknown>)[key], `${path}.${key}`, sites);
  }
}

const WHOLE_PLACEHOLDER = /^(?:\{\{([\s\S]*?)\}\}|\$\{([\s\S]*?)\}|<%([\s\S]*?)%>)$/;

function innerExpression(token: string): string {
  if (token.startsWith('{{')) return token.slice(2, -2).trim();
  if (token.startsWith('${')) return token.slice(2, -1).trim();
  return token.slice(2, -2).trim();
}

/**
 * Interpolate a plan template against its bindings, exactly once.
 *
 * Two behaviours here are load bearing.
 *
 * A placeholder that is the whole string yields the bound value with its type
 * intact, so "{{amount}}" bound to 25000 becomes the number 25000 rather than
 * the string "25000". A rule that escalates transfers above a threshold
 * compares numbers, and a numeric comparison against a string either throws or
 * silently comes out false depending on how it is written. Neither is a
 * decision anyone wants.
 *
 * A missing binding throws instead of leaving the literal token in place.
 * Leaving it is the failure this whole module is about: the arguments look
 * resolved, no rule matches the placeholder text, and the action is allowed.
 */
export function resolveTemplate(
  template: JsonValue,
  bindings: Record<string, JsonValue>,
): JsonValue {
  const resolved = resolveNode(template, bindings, '$');

  // Interpolation runs once and is deliberately not repeated. Re-expanding
  // would let a binding value reach a second binding, which turns any
  // attacker-supplied string into a template with the planner's privileges.
  // But a single pass can still leave template syntax behind, so the result
  // is rescanned and refused rather than shipped.
  const leftover = findPlaceholders(resolved, '$');
  if (leftover.length > 0) {
    const first = leftover[0]!;
    throw new PolicyError(`After interpolation the arguments still contain the template token ${first.token} at ${first.path}, because a binding value carried template syntax of its own. Interpolation runs once by design, so this token will reach the tool exactly as written, and any rule reading that path is judging text that is not final. Escape the token in the binding value, or resolve it before passing the bindings in.`, 'unresolvedPlaceholder');
  }
  return resolved;
}

function resolveNode(node: JsonValue, bindings: Record<string, JsonValue>, path: string): JsonValue {
  if (node === null || typeof node === 'boolean' || typeof node === 'number') return node;
  if (typeof node === 'string') return resolveString(node, bindings, path);
  if (Array.isArray(node)) return node.map((item, i) => resolveNode(item, bindings, `${path}[${i}]`));

  const out: Record<string, JsonValue> = {};
  const sourceOfKey = new Map<string, string>();
  for (const key of Object.keys(node)) {
    const resolvedKey = resolveKey(key, bindings, path);
    const previous = sourceOfKey.get(resolvedKey);
    if (previous !== undefined) {
      throw new PolicyError(`The keys ${JSON.stringify(previous)} and ${JSON.stringify(key)} at ${path} both interpolate to ${JSON.stringify(resolvedKey)}, so one of the two values would silently overwrite the other and the surviving value would depend on key order. Rename one of the template keys, or bind them to different names.`, 'badArgs');
    }
    sourceOfKey.set(resolvedKey, key);
    out[resolvedKey] = resolveNode(node[key] as JsonValue, bindings, `${path}.${key}`);
  }
  return out;
}

function resolveKey(key: string, bindings: Record<string, JsonValue>, path: string): string {
  const resolved = resolveString(key, bindings, `${path}.<key:${key}>`);
  if (typeof resolved === 'string') return resolved;
  if (typeof resolved === 'number' || typeof resolved === 'boolean') return String(resolved);
  throw new PolicyError(`The template key ${JSON.stringify(key)} at ${path} resolves to ${resolved === null ? 'null' : 'an object or array'}, which cannot name a field. Bind it to a string.`, 'badArgs');
}

function resolveString(text: string, bindings: Record<string, JsonValue>, path: string): JsonValue {
  const whole = WHOLE_PLACEHOLDER.exec(text);
  if (whole !== null) {
    const expression = (whole[1] ?? whole[2] ?? whole[3] ?? '').trim();
    return lookup(bindings, expression, text, path);
  }

  const pattern = placeholderPattern();
  if (!pattern.test(text)) return text;

  return text.replace(placeholderPattern(), (token) => {
    const expression = innerExpression(token);
    const value = lookup(bindings, expression, token, path);
    if (value === null || typeof value === 'object') {
      throw new PolicyError(`The token ${token} at ${path} sits inside a longer string, but ${JSON.stringify(expression)} is bound to ${value === null ? 'null' : 'an object or an array'}. There is no single obvious way to splice that into text, and picking one would put a value into the executed arguments that nobody chose. Bind it to a string, a number or a boolean, or make the token the entire value so its type survives.`, 'badArgs');
    }
    return String(value);
  });
}

function lookup(
  bindings: Record<string, JsonValue>,
  expression: string,
  token: string,
  path: string,
): JsonValue {
  if (expression.length === 0) {
    throw new PolicyError(`The token ${token} at ${path} has an empty expression, so there is nothing to look up. Remove it or name a binding inside it.`, 'badArgs');
  }

  const segments = expression.split('.');
  let cursor: JsonValue = bindings as JsonValue;

  for (const segment of segments) {
    if (cursor === null || typeof cursor !== 'object') {
      throw unbound(token, expression, path, `${JSON.stringify(segment)} was reached through a value that is not an object`);
    }
    if (Array.isArray(cursor)) {
      const index = Number(segment);
      if (!Number.isInteger(index) || index < 0 || index >= cursor.length) {
        throw unbound(token, expression, path, `${JSON.stringify(segment)} is not a valid index into an array of length ${cursor.length}`);
      }
      cursor = cursor[index] as JsonValue;
      continue;
    }
    // Own properties only. A dotted expression must never climb the prototype
    // chain, or "constructor" and "__proto__" would resolve to something and
    // the action would run with a value nobody bound.
    if (!Object.prototype.hasOwnProperty.call(cursor, segment)) {
      throw unbound(token, expression, path, `no binding named ${JSON.stringify(segment)} was supplied`);
    }
    cursor = (cursor as Record<string, JsonValue>)[segment] as JsonValue;
  }

  if (cursor === undefined) {
    throw unbound(token, expression, path, `the binding is present but its value is undefined`);
  }
  return cursor;
}

function unbound(token: string, expression: string, path: string, why: string): PolicyError {
  return new PolicyError(
    `The token ${token} at ${path} cannot be resolved: ${why}. Leaving the literal text in place would be worse than failing here, because the arguments would look finished, no rule would recognise ${JSON.stringify(expression)} as a recipient or an amount or a target, and the action would be allowed on the strength of a match that never happened. Supply a binding for ${JSON.stringify(expression)}, or drop the token from the template.`,
    'unboundPlaceholder',
  );
}

/* -------------------------------------------------------------------------- */
/* Paths                                                                       */
/* -------------------------------------------------------------------------- */

export interface PathHit {
  readonly found: boolean;
  readonly value: JsonValue;
}

const PATH_SEGMENT = /^[A-Za-z0-9_-]+$/;

export function assertPathSyntax(path: string, where: string): void {
  const segments = path.split('.');
  const bad = path.length === 0 || segments.some((segment) => !PATH_SEGMENT.test(segment));
  if (bad) {
    throw new PolicyError(`The path ${JSON.stringify(path)} in ${where} is not a valid argument path. Paths are dot separated names, with array positions written as numbers, for example "recipients.0.email". A path that never matches anything would make its rule silently inert, so it is rejected at compile time rather than at decision time.`, 'badConfig');
  }
}

/** Read a dotted path out of an argument tree, own properties only. */
export function readPath(root: JsonValue, path: string): PathHit {
  let cursor: JsonValue = root;
  for (const segment of path.split('.')) {
    if (cursor === null || typeof cursor !== 'object') return { found: false, value: null };
    if (Array.isArray(cursor)) {
      const index = Number(segment);
      if (!Number.isInteger(index) || index < 0 || index >= cursor.length) {
        return { found: false, value: null };
      }
      cursor = cursor[index] as JsonValue;
      continue;
    }
    if (!Object.prototype.hasOwnProperty.call(cursor, segment)) return { found: false, value: null };
    cursor = (cursor as Record<string, JsonValue>)[segment] as JsonValue;
  }
  return { found: true, value: cursor };
}
