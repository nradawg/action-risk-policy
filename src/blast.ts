/**
 * Blast radius: how much of the world a single call touches, read off the
 * resolved arguments.
 *
 * The counting rules here are all written to fail in the safe direction,
 * because the natural reading of an argument tree fails in the unsafe one.
 * A delete with no filter is not a delete of nothing, it is a delete of
 * everything. An empty filter object is not narrower than a populated one, it
 * is the widest filter there is. A recipient list containing "*" is not one
 * recipient. Counting the obvious way returns 0, 0 and 1 for those three, and
 * every threshold rule written against them then reads low risk.
 *
 * There is also a third answer besides a number and "everything": rows behind
 * a real filter cannot be counted without querying the system this module has
 * no access to. That is reported as unknown rather than guessed, and the
 * policy layer treats unknown as something a human should look at.
 */

import { PolicyError, readPath, type JsonValue } from './args.js';

export type Reversibility = 'reversible' | 'recoverable' | 'irreversible';
export type Exposure = 'internal' | 'external' | 'public';

export const REVERSIBILITY_VALUES: readonly Reversibility[] = [
  'reversible',
  'recoverable',
  'irreversible',
];
export const EXPOSURE_VALUES: readonly Exposure[] = ['internal', 'external', 'public'];

const EXPOSURE_RANK: Record<Exposure, number> = { internal: 0, external: 1, public: 2 };

export type TargetCount =
  | { readonly kind: 'exact'; readonly count: number }
  | { readonly kind: 'unknown' }
  | { readonly kind: 'unbounded' };

export interface ActionDescriptor {
  /** Dotted action name, for example "email.send" or "db.rows.delete". */
  readonly action: string;
  readonly reversibility: Reversibility;
  /** Floor for exposure. A public post is public whoever the audience is. */
  readonly exposure?: Exposure;
  /** Paths whose values name the individual things the action touches. */
  readonly targetPaths?: readonly string[];
  /** Paths holding a filter. An absent or empty filter selects everything. */
  readonly selectorPaths?: readonly string[];
  /** Paths holding addresses or URLs, checked against the internal domains. */
  readonly audiencePaths?: readonly string[];
  /** Paths holding a numeric magnitude: money moved, rows rewritten. */
  readonly amountPaths?: readonly string[];
}

export interface BlastRadius {
  readonly targets: TargetCount;
  readonly reversibility: Reversibility;
  readonly exposure: Exposure;
  /** Sum of magnitudes over the declared amount paths, or null when none were present. */
  readonly amount: number | null;
  /** Plain sentences explaining every unknown and every unbounded reading. */
  readonly notes: readonly string[];
}

const WILDCARDS = new Set(['*', '**', 'all', 'any']);

function isWildcard(value: string): boolean {
  return WILDCARDS.has(value.trim().toLowerCase()) || value.includes('*');
}

export function estimateBlastRadius(
  descriptor: ActionDescriptor,
  args: JsonValue,
  internalDomains: ReadonlySet<string>,
): BlastRadius {
  const notes: string[] = [];
  const targets = countTargets(descriptor, args, notes);
  const exposure = readExposure(descriptor, args, internalDomains, notes);
  const amount = sumAmounts(descriptor, args);

  return { targets, reversibility: descriptor.reversibility, exposure, amount, notes };
}

/* -------------------------------------------------------------------------- */
/* Targets                                                                     */
/* -------------------------------------------------------------------------- */

function countTargets(
  descriptor: ActionDescriptor,
  args: JsonValue,
  notes: string[],
): TargetCount {
  let exact = 0;
  let counted = false;
  let unknown = false;
  let unbounded = false;

  const mark = (kind: 'unknown' | 'unbounded', note: string): void => {
    if (kind === 'unknown') unknown = true;
    else unbounded = true;
    notes.push(note);
  };

  for (const path of descriptor.targetPaths ?? []) {
    const hit = readPath(args, path);
    if (!hit.found) {
      // A declared target path that is absent is a malformed call, not a call
      // that touches nothing. Reporting zero here would make the safest
      // looking decision the one made about the least well formed request.
      mark('unknown', `The declared target path "${path}" is missing from the arguments, so the number of things this call touches is not known.`);
      continue;
    }
    const contribution = countValue(hit.value, path, mark);
    if (contribution !== null) {
      exact += contribution;
      counted = true;
    }
  }

  for (const path of descriptor.selectorPaths ?? []) {
    const hit = readPath(args, path);
    if (!hit.found) {
      mark('unbounded', `No filter was supplied at "${path}", and an absent filter selects every record rather than none.`);
      continue;
    }
    countSelector(hit.value, path, mark);
  }

  if (unbounded) return { kind: 'unbounded' };
  if (unknown) return { kind: 'unknown' };
  if (!counted) return { kind: 'unknown' };
  return { kind: 'exact', count: exact };
}

type Mark = (kind: 'unknown' | 'unbounded', note: string) => void;

function countValue(value: JsonValue, path: string, mark: Mark): number | null {
  if (typeof value === 'string') {
    if (value.trim().length === 0) {
      mark('unknown', `The target at "${path}" is an empty string, which names nothing in particular.`);
      return null;
    }
    if (isWildcard(value)) {
      mark('unbounded', `The target at "${path}" is the wildcard ${JSON.stringify(value)}, which expands to every match rather than to one.`);
      return null;
    }
    return 1;
  }

  if (typeof value === 'number') return 1;

  if (Array.isArray(value)) {
    if (value.length === 0) {
      mark('unknown', `The target list at "${path}" is empty, so it is not clear whether this call touches nothing or whether the list failed to populate.`);
      return null;
    }
    let total = 0;
    let any = false;
    for (let i = 0; i < value.length; i++) {
      const item = countValue(value[i] as JsonValue, `${path}.${i}`, mark);
      if (item !== null) {
        total += item;
        any = true;
      }
    }
    return any ? total : null;
  }

  if (value === true) {
    mark('unbounded', `The target at "${path}" is true, which reads as every candidate rather than as one.`);
    return null;
  }

  mark('unknown', `The target at "${path}" is ${value === null ? 'null' : value === false ? 'false' : 'an object'}, which does not identify what the call touches and cannot be counted here.`);
  return null;
}

function countSelector(value: JsonValue, path: string, mark: Mark): void {
  if (value === null) {
    mark('unbounded', `The filter at "${path}" is null, which reads as no filter at all and therefore selects every record.`);
    return;
  }
  if (value === true) {
    mark('unbounded', `The filter at "${path}" is true, which matches every record.`);
    return;
  }
  if (typeof value === 'string' && isWildcard(value)) {
    mark('unbounded', `The filter at "${path}" is the wildcard ${JSON.stringify(value)}, which matches every record.`);
    return;
  }
  if (value === false || typeof value === 'string' || typeof value === 'number') {
    mark('unknown', `The filter at "${path}" is ${JSON.stringify(value)}, which this module cannot interpret without running it against the system it refers to.`);
    return;
  }
  if (Array.isArray(value)) {
    if (value.length === 0) {
      mark('unbounded', `The filter list at "${path}" is empty, which imposes no constraint and therefore selects every record.`);
      return;
    }
    mark('unknown', `The filter list at "${path}" has ${value.length} clause${value.length === 1 ? '' : 's'}, and the records they match cannot be counted without querying.`);
    return;
  }
  const keys = Object.keys(value);
  if (keys.length === 0) {
    // This is the one that reads as safe and is not. {"where": {}} is what a
    // planner emits when it means "I have not narrowed this yet", and the
    // database reads it as every row.
    mark('unbounded', `The filter at "${path}" is an empty object, which imposes no constraint and therefore selects every record.`);
    return;
  }
  mark('unknown', `The filter at "${path}" constrains ${keys.length} field${keys.length === 1 ? '' : 's'}, and the records it matches cannot be counted without querying.`);
}

/* -------------------------------------------------------------------------- */
/* Exposure                                                                    */
/* -------------------------------------------------------------------------- */

function readExposure(
  descriptor: ActionDescriptor,
  args: JsonValue,
  internalDomains: ReadonlySet<string>,
  notes: string[],
): Exposure {
  let exposure: Exposure = descriptor.exposure ?? 'internal';
  const raise = (next: Exposure, note: string): void => {
    if (EXPOSURE_RANK[next] > EXPOSURE_RANK[exposure]) exposure = next;
    notes.push(note);
  };

  for (const path of descriptor.audiencePaths ?? []) {
    const hit = readPath(args, path);
    if (!hit.found) continue;
    for (const { value, at } of flattenStrings(hit.value, path)) {
      if (isWildcard(value)) {
        raise('public', `The audience entry at "${at}" is the wildcard ${JSON.stringify(value)}, which reaches an audience this module cannot enumerate.`);
        continue;
      }
      const domain = domainOf(value);
      if (domain === null) {
        raise('external', `The audience entry at "${at}" is ${JSON.stringify(value)}, which has no domain that can be checked against the internal list, so it is treated as outside the organisation.`);
        continue;
      }
      if (!internalDomains.has(domain)) {
        raise('external', `The audience entry at "${at}" is on the domain ${JSON.stringify(domain)}, which is not in the internal domain list.`);
      }
    }
  }

  return exposure;
}

function flattenStrings(value: JsonValue, path: string): Array<{ value: string; at: string }> {
  if (typeof value === 'string') return [{ value, at: path }];
  if (Array.isArray(value)) {
    return value.flatMap((item, i) => flattenStrings(item as JsonValue, `${path}.${i}`));
  }
  if (value === null || typeof value !== 'object') {
    throw new PolicyError(
      `The audience value at "${path}" is ${value === null ? 'null' : `a ${typeof value}`}, but audience paths must hold addresses as strings, or arrays of them. An unreadable audience would be scored as internal, which is the wrong direction to be wrong in. Fix the argument shape or remove "${path}" from the action descriptor.`,
      'badArgs',
    );
  }
  return Object.keys(value).flatMap((key) =>
    flattenStrings((value as Record<string, JsonValue>)[key] as JsonValue, `${path}.${key}`),
  );
}

/**
 * The domain of an email address or a URL, lowercased, or null.
 *
 * URLs are tested first. A URL can carry userinfo, so "https://u@host/p" has an
 * at sign in it, and reading that as an email address yields "host/p" as the
 * domain: never in the internal list, so it scores external, which is the safe
 * direction but for the wrong reason and with a domain nobody can read.
 */
export function domainOf(value: string): string | null {
  const scheme = /^[a-z][a-z0-9+.-]*:\/\//i.exec(value);
  if (scheme !== null) {
    const rest = value.slice(scheme[0].length);
    const host = rest.split(/[/?#]/, 1)[0] ?? '';
    const withoutAuth = host.slice(host.lastIndexOf('@') + 1);
    const withoutPort = withoutAuth.split(':', 1)[0] ?? '';
    return withoutPort.length > 0 ? withoutPort.toLowerCase() : null;
  }
  const at = value.lastIndexOf('@');
  if (at > 0 && at < value.length - 1) {
    const domain = value.slice(at + 1).trim().toLowerCase();
    return domain.length > 0 && domain.includes('.') ? domain : null;
  }
  return null;
}

/* -------------------------------------------------------------------------- */
/* Amount                                                                      */
/* -------------------------------------------------------------------------- */

function sumAmounts(descriptor: ActionDescriptor, args: JsonValue): number | null {
  let total = 0;
  let seen = false;

  for (const path of descriptor.amountPaths ?? []) {
    const hit = readPath(args, path);
    if (!hit.found) continue;
    const value = hit.value;
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new PolicyError(`The amount at "${path}" is ${JSON.stringify(value)}, which is not a finite number. A threshold rule compares numbers, and comparing a threshold against a string is false in JavaScript as often as it is true, so a large transfer written as text would slip under a limit written as a number. Send the amount as a number, or drop "${path}" from the action descriptor.`, 'badArgs');
    }
    // Magnitudes, not signed values. Summing signed numbers lets a negative
    // fee cancel a large transfer: 25000 and -20000 would read as 5000 and
    // slip under a threshold of 10000 while 25000 still moves.
    total += Math.abs(value);
    seen = true;
  }

  return seen ? total : null;
}

/* -------------------------------------------------------------------------- */
/* Comparisons                                                                 */
/* -------------------------------------------------------------------------- */

/**
 * Whether a target count is known to reach a threshold.
 *
 * Unknown deliberately answers false rather than true. Answering true would
 * make every threshold rule fire on every uncountable call, including the
 * allow rules, and an allow rule firing because the count is unknown is the
 * exact failure this module exists to prevent. Unknown is handled instead by
 * the escalation step in the policy layer, which raises an allow to a
 * confirm whenever the radius could not be bounded.
 */
export function targetsAtLeast(targets: TargetCount, threshold: number): boolean {
  if (targets.kind === 'unbounded') return true;
  if (targets.kind === 'unknown') return false;
  return targets.count >= threshold;
}

export function describeTargets(targets: TargetCount): string {
  if (targets.kind === 'unbounded') return 'an unbounded number of targets';
  if (targets.kind === 'unknown') return 'an unknown number of targets';
  return `${targets.count} target${targets.count === 1 ? '' : 's'}`;
}
