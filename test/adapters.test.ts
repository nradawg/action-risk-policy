import { describe, expect, it } from 'vitest';
import {
  PolicyError,
  assertToolCallExecutable,
  compilePolicy,
  decideToolCalls,
  estimateBlastRadius,
  extractToolCalls,
  normalizeToolCall,
  refusalResult,
  type ToolCallVerdict,
} from '../src/index.js';

/* -------------------------------------------------------------------------- */
/* Fixtures: the shapes as the providers send them                             */
/* -------------------------------------------------------------------------- */

const policy = compilePolicy({
  actions: [
    { action: 'email.send', reversibility: 'irreversible', targetPaths: ['to'], audiencePaths: ['to'] },
    { action: 'db.rows.delete', reversibility: 'irreversible', selectorPaths: ['where'] },
    { action: 'notes.write', reversibility: 'reversible', targetPaths: ['noteId'] },
    { action: 'payments.transfer', reversibility: 'irreversible', targetPaths: ['destination'], amountPaths: ['amount', 'fee'] },
  ],
  rules: [
    { id: 'external-mail', actions: ['email.send'], when: { exposureIn: ['external', 'public'] }, outcome: 'confirm', reason: 'This mail leaves the company.' },
    { id: 'internal-mail', actions: ['email.send'], when: { exposureIn: ['internal'] }, outcome: 'allow', reason: 'Mail that stays inside the company.' },
    { id: 'bulk-delete', actions: ['db.rows.delete'], when: { targetsUnbounded: true }, outcome: 'deny', reason: 'No unbounded deletes.' },
    { id: 'notes', actions: ['notes.write'], outcome: 'allow', reason: 'Notes are cheap.' },
    { id: 'large-transfer', actions: ['payments.transfer'], when: { amountAtLeast: 10_000 }, outcome: 'confirm', reason: 'Large transfer.' },
    { id: 'small-transfer', actions: ['payments.transfer'], outcome: 'allow', reason: 'Small transfer.' },
  ],
  defaultOutcome: 'confirm',
  internalDomains: ['example.com'],
});

const actionFor = {
  email_send: 'email.send',
  db_rows_delete: 'db.rows.delete',
  notes_write: 'notes.write',
  payments_transfer: 'payments.transfer',
};

const anthropicMessage = {
  id: 'msg_01',
  type: 'message',
  role: 'assistant',
  stop_reason: 'tool_use',
  content: [
    { type: 'text', text: 'I will write the note and then clear the table.' },
    { type: 'tool_use', id: 'toolu_01', name: 'notes_write', input: { noteId: 'n-1', body: 'hello' } },
    { type: 'tool_use', id: 'toolu_02', name: 'db_rows_delete', input: { table: 'leads' } },
  ],
};

const openaiMessage = {
  role: 'assistant',
  content: null,
  tool_calls: [
    { id: 'call_1', type: 'function', function: { name: 'email_send', arguments: '{"to":["buyer@acme.test"],"subject":"hi"}' } },
    { id: 'call_2', type: 'function', function: { name: 'email_send', arguments: '{"to":["ops@example.com"]}' } },
  ],
};

const responsesOutput = {
  output: [
    { type: 'reasoning', id: 'rs_1', summary: [] },
    { type: 'function_call', id: 'fc_1', call_id: 'call_9', name: 'notes_write', arguments: '{"noteId":"n-2"}' },
    { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'done' }] },
  ],
};

const only = (verdicts: ToolCallVerdict[]): ToolCallVerdict => {
  expect(verdicts).toHaveLength(1);
  return verdicts[0]!;
};

/* -------------------------------------------------------------------------- */
/* Normalising                                                                 */
/* -------------------------------------------------------------------------- */

describe('reading provider tool calls', () => {
  it('reads tool_use blocks out of an Anthropic message and skips the text', () => {
    expect(extractToolCalls(anthropicMessage)).toEqual([
      { id: 'toolu_01', tool: 'notes_write', args: { noteId: 'n-1', body: 'hello' }, format: 'anthropic' },
      { id: 'toolu_02', tool: 'db_rows_delete', args: { table: 'leads' }, format: 'anthropic' },
    ]);
  });

  it('parses the argument string of an OpenAI chat tool call', () => {
    const calls = extractToolCalls(openaiMessage);
    expect(calls.map((c) => c.format)).toEqual(['openai-chat', 'openai-chat']);
    expect(calls[0]!.args).toEqual({ to: ['buyer@acme.test'], subject: 'hi' });
  });

  it('finds the message inside a whole chat completion', () => {
    expect(extractToolCalls({ id: 'chatcmpl-1', choices: [{ index: 0, message: openaiMessage }] })).toHaveLength(2);
  });

  it('reads function_call items out of a Responses API output and uses call_id', () => {
    expect(extractToolCalls(responsesOutput)).toEqual([
      { id: 'call_9', tool: 'notes_write', args: { noteId: 'n-2' }, format: 'openai-responses' },
    ]);
  });

  it('reads an MCP tools/call request and its bare params', () => {
    const request = { jsonrpc: '2.0', id: 7, method: 'tools/call', params: { name: 'notes_write', arguments: { noteId: 'n-3' } } };
    expect(normalizeToolCall(request)).toEqual({ id: null, tool: 'notes_write', args: { noteId: 'n-3' }, format: 'mcp' });
    expect(normalizeToolCall(request.params).format).toBe('mcp');
  });

  it('returns no calls for a plain reply rather than failing', () => {
    expect(extractToolCalls({ role: 'assistant', content: 'All done.' })).toEqual([]);
    expect(extractToolCalls({ role: 'assistant', content: [{ type: 'text', text: 'All done.' }] })).toEqual([]);
  });

  it('does not mistake a named chat message for a call', () => {
    expect(extractToolCalls({ role: 'assistant', name: 'planner', content: 'hi' })).toEqual([]);
  });

  it('refuses a value that is not a message at all', () => {
    expect(() => extractToolCalls('email_send')).toThrowError(PolicyError);
    expect(() => extractToolCalls({ nothing: 'here' })).toThrowError(/not a tool call or a message/);
  });

  it('refuses an unreadable entry in tool_calls instead of skipping it', () => {
    expect(() => extractToolCalls({ role: 'assistant', tool_calls: [{ id: 'call_1', type: 'custom' }] })).toThrowError(/Entry 0 of tool_calls/);
  });

  it('reads an empty OpenAI argument string as an empty object', () => {
    const call = normalizeToolCall({ id: 'c', type: 'function', function: { name: 'db_rows_delete', arguments: '' } });
    expect(call.args).toEqual({});
  });
});

/* -------------------------------------------------------------------------- */
/* Deciding                                                                    */
/* -------------------------------------------------------------------------- */

describe('deciding about a model turn', () => {
  it('demonstrates the trap: an unparsed argument string hides every path', () => {
    const descriptor = { action: 'email.send', reversibility: 'irreversible' as const, targetPaths: ['to'], audiencePaths: ['to'] };
    const raw = openaiMessage.tool_calls[0]!.function.arguments;
    // The external recipient is in there, and nothing can see it.
    expect(estimateBlastRadius(descriptor, raw, new Set(['example.com'])).exposure).toBe('internal');
  });

  it('gives one verdict per call, in order, with the name mapped', () => {
    const verdicts = decideToolCalls(policy, openaiMessage, { actionFor });
    expect(verdicts.map((v) => [v.call.id, v.action, v.outcome])).toEqual([
      ['call_1', 'email.send', 'confirm'],
      ['call_2', 'email.send', 'allow'],
    ]);
    expect(verdicts[0]!.decision!.decisiveRuleId).toBe('external-mail');
    expect(verdicts[0]!.decision!.blastRadius.exposure).toBe('external');
  });

  it('judges every call in an Anthropic turn and denies the delete with no filter', () => {
    const verdicts = decideToolCalls(policy, anthropicMessage, { actionFor });
    expect(verdicts.map((v) => v.outcome)).toEqual(['allow', 'deny']);
    expect(verdicts[1]!.decision!.blastRadius.targets).toEqual({ kind: 'unbounded' });
  });

  it('accepts a function as the name mapping', () => {
    const verdicts = decideToolCalls(policy, responsesOutput, { actionFor: (tool) => tool.replace(/_/g, '.') });
    expect(only(verdicts).action).toBe('notes.write');
    expect(only(verdicts).outcome).toBe('allow');
  });

  it('denies an undeclared tool without throwing, and still judges its neighbours', () => {
    const message = {
      role: 'assistant',
      content: [
        { type: 'tool_use', id: 'toolu_a', name: 'shell_exec', input: { cmd: 'rm -rf /' } },
        { type: 'tool_use', id: 'toolu_b', name: 'notes_write', input: { noteId: 'n-1' } },
      ],
    };
    const verdicts = decideToolCalls(policy, message, { actionFor });
    expect(verdicts.map((v) => v.outcome)).toEqual(['deny', 'allow']);
    expect(verdicts[0]!.decision).toBeNull();
    expect(verdicts[0]!.error!.code).toBe('unknownAction');
  });

  it('denies a call whose argument string is truncated JSON', () => {
    const message = { role: 'assistant', tool_calls: [{ id: 'call_x', type: 'function', function: { name: 'email_send', arguments: '{"to":["buyer@acme.te' } }] };
    const verdict = only(decideToolCalls(policy, message, { actionFor }));
    expect(verdict.outcome).toBe('deny');
    expect(verdict.error!.code).toBe('badArgs');
    expect(verdict.reason).toMatch(/not valid JSON/);
  });

  it('denies a call that still carries template syntax', () => {
    const message = { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_t', name: 'email_send', input: { to: ['{{lead.email}}'] } }] };
    const verdict = only(decideToolCalls(policy, message, { actionFor }));
    expect(verdict.outcome).toBe('deny');
    expect(verdict.error!.code).toBe('unresolvedPlaceholder');
  });

  it('does not resolve a tool name through the prototype chain', () => {
    const message = { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_c', name: 'constructor', input: {} }] };
    const verdict = only(decideToolCalls(policy, message, { actionFor }));
    expect(verdict.action).toBe('constructor');
    expect(verdict.error!.code).toBe('unknownAction');
  });

  it('reads an empty argument string as a delete with no filter, which is denied', () => {
    const message = { role: 'assistant', tool_calls: [{ id: 'call_e', type: 'function', function: { name: 'db_rows_delete', arguments: '' } }] };
    expect(only(decideToolCalls(policy, message, { actionFor })).outcome).toBe('deny');
  });
});

/* -------------------------------------------------------------------------- */
/* Executing and refusing                                                      */
/* -------------------------------------------------------------------------- */

describe('gating and refusing in the provider shape', () => {
  it('lets an allowed call through when the call about to run is the one judged', () => {
    const verdicts = decideToolCalls(policy, openaiMessage, { actionFor });
    expect(() => assertToolCallExecutable(policy, verdicts[1]!, openaiMessage.tool_calls[1], undefined, { actionFor })).not.toThrow();
  });

  it('does not care about key order in a reserialised argument string', () => {
    const verdict = decideToolCalls(policy, openaiMessage, { actionFor })[0]!;
    const approval = policy.approve(verdict.decision!, 'nick');
    const reserialised = { id: 'call_1', type: 'function', function: { name: 'email_send', arguments: '{"subject":"hi","to":["buyer@acme.test"]}' } };
    expect(() => assertToolCallExecutable(policy, verdict, reserialised, approval, { actionFor })).not.toThrow();
  });

  it('catches a re-planned retry that arrives as a fresh tool call', () => {
    const verdict = decideToolCalls(policy, openaiMessage, { actionFor })[1]!;
    const retry = { id: 'call_3', type: 'function', function: { name: 'email_send', arguments: '{"to":["everyone@acme.test"]}' } };
    expect(() => assertToolCallExecutable(policy, verdict, retry, undefined, { actionFor })).toThrowError(/not the ones this decision was made about/);
  });

  it('requires an approval for a confirm and refuses a call that was never judged', () => {
    const confirm = decideToolCalls(policy, openaiMessage, { actionFor })[0]!;
    expect(() => assertToolCallExecutable(policy, confirm, openaiMessage.tool_calls[0], undefined, { actionFor })).toThrowError(/needs a human/);

    const unjudged = decideToolCalls(policy, { type: 'tool_use', id: 'toolu_z', name: 'shell_exec', input: {} })[0]!;
    expect(() => assertToolCallExecutable(policy, unjudged, { type: 'tool_use', id: 'toolu_z', name: 'shell_exec', input: {} })).toThrowError(/not declared/);
  });

  it('builds the refusal each provider expects', () => {
    const anthropic = decideToolCalls(policy, anthropicMessage, { actionFor })[1]!;
    expect(refusalResult(anthropic)).toEqual({
      type: 'tool_result',
      tool_use_id: 'toolu_02',
      content: 'Not run. Denied by policy: No unbounded deletes.',
      is_error: true,
    });

    const chat = decideToolCalls(policy, openaiMessage, { actionFor })[0]!;
    expect(refusalResult(chat)).toEqual({
      role: 'tool',
      tool_call_id: 'call_1',
      content: 'Not run. Held for human approval: This mail leaves the company.',
    });

    const responses = only(decideToolCalls(policy, { type: 'function_call', call_id: 'call_7', name: 'db_rows_delete', arguments: '{}' }, { actionFor }));
    expect(refusalResult(responses, 'No.')).toEqual({ type: 'function_call_output', call_id: 'call_7', output: 'No.' });

    const mcp = only(decideToolCalls(policy, { name: 'db_rows_delete', arguments: {} }, { actionFor }));
    expect(refusalResult(mcp)).toMatchObject({ isError: true });
  });

  it('will not build a refusal for an allowed call', () => {
    const allowed = decideToolCalls(policy, openaiMessage, { actionFor })[1]!;
    expect(() => refusalResult(allowed)).toThrowError(/nothing to refuse/);
  });
});

/* -------------------------------------------------------------------------- */
/* Amounts                                                                     */
/* -------------------------------------------------------------------------- */

describe('amount magnitudes', () => {
  it('does not let a negative fee cancel a large transfer under the threshold', () => {
    const call = { type: 'tool_use', id: 'toolu_p', name: 'payments_transfer', input: { destination: 'acct-9', amount: 25_000, fee: -20_000 } };
    const verdict = only(decideToolCalls(policy, call, { actionFor }));
    expect(verdict.decision!.blastRadius.amount).toBe(45_000);
    expect(verdict.outcome).toBe('confirm');
  });

  it('scores a negative amount by its size', () => {
    const call = { type: 'tool_use', id: 'toolu_q', name: 'payments_transfer', input: { destination: 'acct-9', amount: -25_000 } };
    expect(only(decideToolCalls(policy, call, { actionFor })).outcome).toBe('confirm');
  });
});
