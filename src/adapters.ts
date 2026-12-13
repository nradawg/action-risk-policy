/**
 * Adapters: take the tool calls a model actually emits and put them through
 * the policy, without the caller translating shapes by hand.
 *
 * Nobody has a ResolvedAction lying around. What an agent loop has is an
 * Anthropic message with tool_use blocks, an OpenAI message with tool_calls,
 * a Responses API output list, or an MCP tools/call request. The translation
 * between those and this module is where the hand written glue goes wrong, and
 * it goes wrong in the same direction as everything else here:
 *
 *   OpenAI sends arguments as a JSON string. Glue that passes the string
 *   through hands the policy one opaque scalar. Every target path, selector
 *   path and amount path reads as absent, and whatever the rules were meant to
 *   catch is judged against nothing.
 *
 *   One model turn can carry several calls. Glue that throws on the first bad
 *   one never looks at the rest, and glue that catches and continues tends to
 *   continue into executing them.
 *
 *   Provider tool names cannot contain dots, so "email_send" is what arrives
 *   and "email.send" is what the rules were written about. An unmapped name
 *   is an undeclared action, and that has to end as a refusal rather than as
 *   a call the policy never heard of.
 *
 * So decideToolCalls returns one verdict per call and never throws for a
 * reason that belongs to a single call. Anything the policy cannot judge
 * comes back as a deny with the error attached, which is the only safe thing
 * to do with a call nobody could read.
 */

import { PolicyError, type JsonValue } from './args.js';
import type { Approval, CertifyOptions, Decision, Outcome, Policy, ResolvedAction } from './policy.js';

export type ToolCallFormat = 'anthropic' | 'openai-chat' | 'openai-responses' | 'mcp';

export interface NormalizedToolCall {
  /** The provider's id for this call, which the tool result has to echo. Null for MCP params. */
  readonly id: string | null;
  /** The tool name exactly as the model emitted it. */
  readonly tool: string;
  /** The arguments as JSON, with an OpenAI argument string already parsed. */
  readonly args: JsonValue;
  readonly format: ToolCallFormat;
}

export interface ToolCallOptions extends CertifyOptions {
  /**
   * Maps a provider tool name to the action name the policy declares, as a
   * record or a function. A name with no mapping is used as it is, and if the
   * policy does not declare it the verdict is a deny.
   */
  readonly actionFor?: Readonly<Record<string, string>> | ((tool: string) => string | undefined);
}

export interface ToolCallVerdict {
  readonly call: NormalizedToolCall;
  /** The policy action the tool name mapped to. */
  readonly action: string;
  /** Deny when the call could not be judged at all, so a caller switching on this fails closed. */
  readonly outcome: Outcome;
  readonly reason: string;
  /** Null when the call could not be judged. */
  readonly decision: Decision | null;
  readonly resolved: ResolvedAction | null;
  /** Why the call could not be judged: undeclared action, unparseable arguments, leftover template syntax. */
  readonly error: PolicyError | null;
}

const badCall = (message: string): PolicyError => new PolicyError(message, 'badArgs');

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

/* -------------------------------------------------------------------------- */
/* Recognising shapes                                                          */
/* -------------------------------------------------------------------------- */

interface RawCall {
  readonly id: string | null;
  readonly tool: string;
  readonly format: ToolCallFormat;
  /** Unparsed: a JSON string for the OpenAI shapes, a value for the others. */
  readonly rawArgs: unknown;
}

function idOf(value: unknown): string | null {
  return typeof value === 'string' && value.length > 0 ? value : null;
}

function recognise(call: unknown): RawCall | null {
  if (!isRecord(call)) return null;

  // Anthropic Messages API: { type: 'tool_use', id, name, input }
  if (call.type === 'tool_use' && typeof call.name === 'string') {
    return { id: idOf(call.id), tool: call.name, format: 'anthropic', rawArgs: call.input };
  }

  // OpenAI Responses API: { type: 'function_call', call_id, name, arguments: '<json>' }
  if (call.type === 'function_call' && typeof call.name === 'string') {
    return { id: idOf(call.call_id) ?? idOf(call.id), tool: call.name, format: 'openai-responses', rawArgs: call.arguments };
  }

  // OpenAI Chat Completions: { id, type: 'function', function: { name, arguments: '<json>' } }
  if (isRecord(call.function) && typeof call.function.name === 'string') {
    return { id: idOf(call.id), tool: call.function.name, format: 'openai-chat', rawArgs: call.function.arguments };
  }

  // MCP: a tools/call request, or its params: { name, arguments: { ... } }
  if (call.method === 'tools/call' && isRecord(call.params) && typeof call.params.name === 'string') {
    return { id: null, tool: call.params.name, format: 'mcp', rawArgs: call.params.arguments ?? {} };
  }
  // The bare params form needs its arguments object to count. A chat message
  // can carry a "name" of its own, and reading that as a call would invent one.
  if (call.type === undefined && call.role === undefined && typeof call.name === 'string' && isRecord(call.arguments)) {
    return { id: null, tool: call.name, format: 'mcp', rawArgs: call.arguments };
  }

  return null;
}

/**
 * Find the tool calls in whatever the caller has: a single call, an array of
 * calls, an Anthropic message (content blocks), an OpenAI chat message
 * (tool_calls), a chat completion (choices), or a Responses API result
 * (output). Text blocks, reasoning items and server side tool blocks are
 * skipped, because they are not calls this process is about to execute.
 */
function locate(source: unknown): RawCall[] {
  const single = recognise(source);
  if (single !== null) return [single];

  if (Array.isArray(source)) {
    return source.flatMap((item) => {
      const raw = recognise(item);
      return raw === null ? [] : [raw];
    });
  }

  if (isRecord(source)) {
    if (Array.isArray(source.tool_calls)) return locateAll(source.tool_calls, 'tool_calls');
    if (Array.isArray(source.content)) return locate(source.content);
    if (Array.isArray(source.output)) return locate(source.output);
    if (Array.isArray(source.choices)) {
      return source.choices.flatMap((choice) => (isRecord(choice) && isRecord(choice.message) ? locate(choice.message) : []));
    }
    // A chat message with no tool calls is a plain reply, and that is not an error.
    if (typeof source.role === 'string') return [];
  }

  throw badCall(`That value is not a tool call or a message containing tool calls in any shape this module recognises. Accepted: an Anthropic tool_use block or message, an OpenAI tool call, chat message, chat completion or Responses output, and an MCP tools/call request. Treating an unrecognised shape as "no calls" would report an empty, clean turn for a message nobody could read, so it is refused instead.`);
}

function locateAll(items: readonly unknown[], where: string): RawCall[] {
  // tool_calls is a list of calls and nothing else, so an entry that is not
  // recognisable is a call that would run unjudged if it were skipped.
  return items.map((item, i) => {
    const raw = recognise(item);
    if (raw === null) throw badCall(`Entry ${i} of ${where} is not a tool call in any shape this module recognises. Skipping it would leave one call in the turn that no rule looked at.`);
    return raw;
  });
}

function parseArgs(raw: RawCall): JsonValue {
  if (raw.format === 'anthropic' || raw.format === 'mcp') {
    if (!isRecord(raw.rawArgs)) {
      throw badCall(`The ${raw.format === 'anthropic' ? 'input' : 'arguments'} of the ${JSON.stringify(raw.tool)} call is ${raw.rawArgs === null ? 'null' : Array.isArray(raw.rawArgs) ? 'an array' : `a ${typeof raw.rawArgs}`} rather than an object. That is usually a streamed block read before it finished, and judging half of an argument object reads every missing field as absent.`);
    }
    return raw.rawArgs as JsonValue;
  }

  if (typeof raw.rawArgs !== 'string') {
    throw badCall(`The arguments of the ${JSON.stringify(raw.tool)} call are ${raw.rawArgs === null ? 'null' : `a ${typeof raw.rawArgs}`}, but the OpenAI shapes carry arguments as a JSON string. If they were parsed already, pass { name, arguments } on its own or build the call with policy.certify.`);
  }
  // Some compatible servers send "" for a tool with no parameters. Reading it
  // as {} is the safe direction: every selector path then reads as absent,
  // and an absent filter is scored as selecting everything.
  if (raw.rawArgs.trim().length === 0) return {};
  try {
    return JSON.parse(raw.rawArgs) as JsonValue;
  } catch (cause) {
    throw badCall(`The arguments of the ${JSON.stringify(raw.tool)} call are not valid JSON (${cause instanceof Error ? cause.message : String(cause)}). The model wrote that string, and a truncated or malformed one is common. It cannot be judged, and whatever the executor would make of it is not what any rule read, so the call is refused.`);
  }
}

/** Normalise one tool call. Throws when the shape or its arguments cannot be read. */
export function normalizeToolCall(call: unknown): NormalizedToolCall {
  const raw = recognise(call);
  if (raw === null) {
    throw badCall(`That value is not a tool call in any shape this module recognises: an Anthropic tool_use block, an OpenAI chat tool call, an OpenAI Responses function_call item, or an MCP tools/call request.`);
  }
  return { id: raw.id, tool: raw.tool, args: parseArgs(raw), format: raw.format };
}

/** Every tool call in a message, normalised. Throws on the first one that cannot be read. */
export function extractToolCalls(source: unknown): NormalizedToolCall[] {
  return locate(source).map((raw) => ({ id: raw.id, tool: raw.tool, args: parseArgs(raw), format: raw.format }));
}

/* -------------------------------------------------------------------------- */
/* Deciding                                                                    */
/* -------------------------------------------------------------------------- */

function actionFor(tool: string, options: ToolCallOptions): string {
  const map = options.actionFor;
  if (map === undefined) return tool;
  if (typeof map === 'function') return map(tool) ?? tool;
  // Own properties only, so a tool the model chose to call "constructor" does
  // not map to whatever Object.prototype happens to hold under that name.
  return Object.prototype.hasOwnProperty.call(map, tool) ? (map[tool] as string) : tool;
}

/**
 * Decide about every tool call in a model turn.
 *
 * One verdict comes back per call, in the order the model emitted them. A call
 * that cannot be judged, because its action is not declared, its arguments do
 * not parse, or template syntax is still in them, comes back as a deny with
 * the error attached rather than as a throw, so the other calls in the same
 * turn are still judged and a caller that only reads outcome fails closed.
 *
 * It throws only when the message itself is unreadable, since then there is
 * no list of calls to attach verdicts to.
 */
export function decideToolCalls(policy: Policy, source: unknown, options: ToolCallOptions = {}): ToolCallVerdict[] {
  return locate(source).map((raw) => {
    let call: NormalizedToolCall = { id: raw.id, tool: raw.tool, args: null, format: raw.format };
    let action = raw.tool;
    try {
      action = actionFor(raw.tool, options);
      call = { ...call, args: parseArgs(raw) };
      const resolved = policy.certify(action, call.args, { literalPlaceholders: options.literalPlaceholders });
      const decision = policy.decide(resolved);
      return { call, action, outcome: decision.outcome, reason: decision.reason, decision, resolved, error: null };
    } catch (error) {
      if (!(error instanceof PolicyError)) throw error;
      return { call, action, outcome: 'deny', reason: error.message, decision: null, resolved: null, error };
    }
  });
}

/**
 * The execution gate, in the provider's shape.
 *
 * Call it immediately before running a tool, with the call that is about to
 * run. That is deliberately a second argument rather than verdict.call: the
 * point of the gate is that the call in hand at execution time may not be the
 * one that was judged, and passing the judged one back in would compare it
 * with itself.
 */
export function assertToolCallExecutable(policy: Policy, verdict: ToolCallVerdict, callAboutToRun: unknown, approval?: Approval, options: ToolCallOptions = {}): void {
  if (verdict.decision === null) {
    throw verdict.error ?? new PolicyError(`The ${JSON.stringify(verdict.call.tool)} call was never judged, so there is no decision for it to run under.`, 'denied');
  }
  const current = normalizeToolCall(callAboutToRun);
  policy.assertExecutable(verdict.decision, actionFor(current.tool, options), current.args, approval);
}

/* -------------------------------------------------------------------------- */
/* Telling the model                                                           */
/* -------------------------------------------------------------------------- */

/**
 * The tool result to send back for a call that did not run, in the shape the
 * provider expects for the shape the call arrived in.
 *
 * A refused call still needs a result. Anthropic and OpenAI both reject the
 * next request when a tool call has no matching result, and a loop that drops
 * the call instead leaves the model believing it ran.
 */
export function refusalResult(verdict: ToolCallVerdict, text?: string): Record<string, JsonValue> {
  if (verdict.outcome === 'allow') {
    throw badCall(`The ${JSON.stringify(verdict.call.tool)} call was allowed, so there is nothing to refuse. Sending the model a refusal for a call the policy let through would have it route around a block that does not exist.`);
  }
  const body =
    text ??
    (verdict.outcome === 'deny'
      ? `Not run. Denied by policy: ${verdict.reason}`
      : `Not run. Held for human approval: ${verdict.reason}`);
  const { format, id, tool } = verdict.call;

  if (format === 'mcp') return { content: [{ type: 'text', text: body }], isError: true };
  if (id === null) {
    throw badCall(`The ${JSON.stringify(tool)} call has no id, and a ${format} tool result has to echo the id of the call it answers. Without one the provider cannot pair the refusal with the call.`);
  }
  if (format === 'anthropic') return { type: 'tool_result', tool_use_id: id, content: body, is_error: true };
  if (format === 'openai-responses') return { type: 'function_call_output', call_id: id, output: body };
  return { role: 'tool', tool_call_id: id, content: body };
}
