// One turn of an agent loop with the policy in the only place that performs calls.
//
//   npm run build && node examples/agent-loop.mjs
//
// The model turn below is a recorded Anthropic Messages API response, so this
// runs with no network and no API key. Swap it for a real client.messages.create
// result (or an OpenAI message with tool_calls) and nothing else changes.

import { assertToolCallExecutable, compilePolicy, decideToolCalls, refusalResult } from '../dist/index.js';

const policy = compilePolicy({
  actions: [
    { action: 'email.send', reversibility: 'irreversible', targetPaths: ['to'], audiencePaths: ['to'] },
    { action: 'db.rows.delete', reversibility: 'irreversible', selectorPaths: ['where'] },
    { action: 'notes.write', reversibility: 'reversible', targetPaths: ['noteId'] },
  ],
  rules: [
    { id: 'external-mail', actions: ['email.send'], when: { exposureIn: ['external', 'public'] },
      outcome: 'confirm', reason: 'This mail leaves the company.' },
    { id: 'bulk-delete', actions: ['db.rows.delete'], when: { targetsUnbounded: true },
      outcome: 'deny', reason: 'A delete with no bound on how many rows it removes is never run unattended.' },
    { id: 'notes', actions: ['notes.write'], outcome: 'allow', reason: 'Writing a note is reversible and touches one record.' },
  ],
  defaultOutcome: 'confirm',
  internalDomains: ['example.com'],
});

// Provider tool names cannot contain dots, so say which action each one is.
const actionFor = { email_send: 'email.send', db_rows_delete: 'db.rows.delete', notes_write: 'notes.write' };

const tools = {
  notes_write: (input) => `wrote note ${input.noteId}`,
  email_send: (input) => `sent to ${input.to.join(', ')}`,
  db_rows_delete: () => 'deleted',
};

const modelTurn = {
  role: 'assistant',
  stop_reason: 'tool_use',
  content: [
    { type: 'text', text: 'Logging the call, mailing the buyer, then clearing the old leads.' },
    { type: 'tool_use', id: 'toolu_01', name: 'notes_write', input: { noteId: 'n-42', body: 'Called Acme.' } },
    { type: 'tool_use', id: 'toolu_02', name: 'email_send', input: { to: ['buyer@acme.test'], subject: 'Quote' } },
    { type: 'tool_use', id: 'toolu_03', name: 'db_rows_delete', input: { table: 'leads' } },
    { type: 'tool_use', id: 'toolu_04', name: 'shell_exec', input: { cmd: 'ls' } },
  ],
};

// Stand in for a real approval prompt. Show the person verdict.decision.blastRadius.
const askHuman = (verdict) => (verdict.action === 'email.send' ? 'nick' : null);

const toolResults = [];
for (const verdict of decideToolCalls(policy, modelTurn, { actionFor })) {
  const { call } = verdict;
  let approval;

  if (verdict.outcome === 'confirm') {
    const approver = askHuman(verdict);
    if (approver !== null) approval = policy.approve(verdict.decision, approver);
  }

  if (verdict.outcome === 'deny' || (verdict.outcome === 'confirm' && approval === undefined)) {
    console.log(`${verdict.outcome.padEnd(7)} ${call.tool}: ${verdict.reason.split('. ')[0].replace(/\.$/, '')}.`);
    toolResults.push(refusalResult(verdict));
    continue;
  }

  // The gate, immediately before the call, with the block that is about to run.
  const block = modelTurn.content.find((b) => b.id === call.id);
  assertToolCallExecutable(policy, verdict, block, approval, { actionFor });

  const output = tools[call.tool](block.input);
  console.log(`${verdict.outcome.padEnd(7)} ${call.tool}: ran${approval ? ` (approved by ${approval.approver})` : ''}, ${output}`);
  toolResults.push({ type: 'tool_result', tool_use_id: call.id, content: output });
}

// Every tool_use gets a tool_result, refused or not, so the next request is valid.
console.log('\nnext user message:');
console.log(JSON.stringify({ role: 'user', content: toolResults }, null, 2));
