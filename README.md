# action-risk-policy

Decide which actions an agent may run unattended, which need a human, and which never run at all. The decision is made about fully resolved arguments, it carries an estimate of how much the call touches, and it is bound to the exact argument snapshot it describes.

```ts
import { compilePolicy } from 'action-risk-policy';

const policy = compilePolicy({
  actions: [
    { action: 'email.send', reversibility: 'irreversible',
      targetPaths: ['to'], audiencePaths: ['to'] },
    { action: 'db.rows.delete', reversibility: 'irreversible', selectorPaths: ['where'] },
  ],
  rules: [
    { id: 'external-mail', actions: ['email.send'],
      when: { exposureIn: ['external', 'public'] },
      outcome: 'confirm', reason: 'This mail leaves the company.' },
    { id: 'bulk-delete', actions: ['db.rows.delete'],
      when: { targetsUnbounded: true }, priority: 50,
      outcome: 'deny', reason: 'A delete with no bound on how many rows it removes is never run unattended.' },
  ],
  defaultOutcome: 'confirm',
  internalDomains: ['example.com'],
});

const resolved = policy.resolve(
  'email.send',
  { to: ['{{lead.email}}'] },                 // the plan, still a template
  { lead: { email: 'buyer@acme.test' } },     // the bindings
);

const decision = policy.decide(resolved);
// outcome: 'confirm', decisiveRuleId: 'external-mail',
// blastRadius: { targets: { kind: 'exact', count: 1 }, exposure: 'external', ... }

const approval = decision.requiresHuman ? policy.approve(decision, 'nick') : undefined;

// Immediately before the call, with the arguments actually being sent:
policy.assertExecutable(decision, 'email.send', resolved.args, approval);
```

## Straight from a model turn

An agent loop does not have a `ResolvedAction`. It has an Anthropic message with `tool_use` blocks, an OpenAI message with `tool_calls`, a Responses API `output` list, or an MCP `tools/call` request. `decideToolCalls` takes any of those as they arrive and returns one verdict per call:

```ts
import { assertToolCallExecutable, decideToolCalls, refusalResult } from 'action-risk-policy';

// Provider tool names cannot contain dots, so say which action each one is.
const actionFor = { email_send: 'email.send', db_rows_delete: 'db.rows.delete' };

for (const verdict of decideToolCalls(policy, message, { actionFor })) {
  if (verdict.outcome === 'deny') { results.push(refusalResult(verdict)); continue; }

  const approval = verdict.outcome === 'confirm'
    ? policy.approve(verdict.decision, await askHuman(verdict))
    : undefined;

  // Immediately before the call, with the block that is about to run:
  assertToolCallExecutable(policy, verdict, blockAboutToRun, approval, { actionFor });
  results.push(await run(blockAboutToRun));
}
```

The glue this replaces goes wrong in the usual direction. OpenAI sends `arguments` as a JSON string, and a policy handed that string sees one opaque scalar: every target, selector and amount path reads as absent, and the external recipient inside it is scored internal. So the string is parsed here, and one that does not parse is a verdict, not a guess.

A call that cannot be judged comes back as `outcome: 'deny'` with `decision: null` and the `PolicyError` in `error`. That covers a tool the policy does not declare, truncated argument JSON, and leftover template syntax. It is a verdict rather than a throw because one turn can carry several calls: a throw on the first never looks at the rest, and a caller that only switches on `outcome` still fails closed.

`refusalResult` builds the reply for a call that did not run, in the shape the call arrived in: a `tool_result` block with `is_error` for Anthropic, a `tool` message for chat completions, a `function_call_output` for Responses, an `isError` result for MCP. A refused call still needs one. Both APIs reject the next request when a call has no matching result, and a loop that drops the call instead leaves the model believing it ran.

`assertToolCallExecutable` takes the call about to run as its own argument on purpose. Passing `verdict.call` back in would compare the judged call with itself.

`npm run example` runs [examples/agent-loop.mjs](examples/agent-loop.mjs): one recorded turn with an allowed call, an approved one, a denied one and an undeclared one, with no network and no API key.

Streamed calls have to be complete before they are judged, and the Vercel AI SDK part shapes are not read yet; map those to `{ name, arguments }` yourself.

## The check and the call are about different arguments

That is the whole problem. A policy check is a statement about a specific request, and there are two moments where the request in front of the checker is not the request that runs. Both of them fail open, which is the only kind of failure that matters here.

**Before interpolation the rule reads placeholder text.** The planner emits `{"to": "{{lead.email}}"}` and the policy runs on that. The rule that escalates mail leaving the company looks up the recipient domain, gets nothing a domain parser recognises, matches nothing, and returns allow. Every rule written in terms of recipients, amounts or targets is inert against template syntax, so nothing errors and nothing is logged. The send goes out to a real external address that no rule ever saw.

There is no way to write a rule that catches this, because the rule is not the broken part. So this module refuses to judge unresolved arguments at all. `decide` accepts only a `ResolvedAction`, and constructing one scans the whole argument tree, including object keys, for `{{...}}`, `${...}` and `<%...%>`. If any token remains, it throws and names every one with its path. If a token really is literal content, you list that exact token in `literalPlaceholders`. There is no boolean that turns the check off, because a boolean gets set during a debugging session and never unset.

`policy.resolve` does the interpolation itself and is stricter than a templating library in three ways that matter:

- A missing binding throws. Leaving the literal token in place is the failure above.
- A placeholder that is the whole string yields the bound value with its type intact, so `"{{amount}}"` bound to `25000` becomes the number `25000`. A threshold rule compares numbers, and a comparison against `"25000"` is false as often as it is true depending on how it was written.
- Interpolation runs once. A binding value that itself contains template syntax is refused rather than expanded, because expanding it would let any attacker-supplied string reach a second binding, and shipping it would put a token in front of the tool that the rules judged as if it were final text.

**After a retry the arguments have moved on.** The check passes, the call fails, the agent re-plans, and the retry carries different arguments. The decision object in hand is still perfectly valid looking. So is the human approval collected in between, which now authorises a request nobody read.

Every decision carries `fingerprint`, the canonical hash of the action name plus that exact argument snapshot. `assertExecutable` is called at the moment of the call, with the arguments about to be sent, recomputes the fingerprint and refuses on any difference. An `Approval` carries the same fingerprint, so a signature cannot survive a change to what was signed for. Both also carry `policyId`, so a decision made under one rule set cannot be executed under another.

The fingerprint is not `JSON.stringify`. Two properties are load bearing:

- Object keys are sorted, so a harmless reserialization between the check and the call is not mistaken for tampering. Array order is preserved, because there order is meaning.
- `undefined` is refused rather than dropped. `JSON.stringify({where: undefined})` and `JSON.stringify({})` are the same string, and that collision runs in the dangerous direction: an approval for a delete with no filter would carry over to a delete whose filter key exists. `NaN`, `Infinity`, cyclic references, class instances such as `Date` and `Map`, and symbol-keyed properties are all refused for the same reason, each with a message saying which value and why.

Every scalar carries a type tag and every string carries its length. Without the length prefix `{"ab": "c"}` and `{"a": "bc"}` flatten to the same bytes.

## First match wins is stable until it is not

The obvious evaluation loop walks the rules in order and returns the first that matches. That works while the rules are an array literal in a source file, and V8 keeps string keys in insertion order, so it also appears to work when the rules are an object keyed by id. It stops working the moment the ids look like numbers:

```js
const rules = {};
rules['10'] = denyBulkDelete;
rules['2']  = allowRoutine;
Object.keys(rules);   // ['2', '10'], never the order you wrote
```

Integer-like keys are enumerated first, in ascending numeric order, ahead of every string key. A rule set loaded from JSON and numbered by hand silently inverts, first match wins reaches the allow before the deny, and nothing throws. A `Map` has the opposite problem: it holds insertion order faithfully and hides a duplicate id by overwriting it.

So first match wins is not used. Every rule is evaluated, and the outcomes are combined by severity: `allow < confirm < deny`, taking the maximum. A deny anywhere in the matching set denies, and no allow can cancel it. That combination is a lattice join, so it does not depend on enumeration order at all.

Order is used for exactly one thing: choosing which rule to cite as the reason, by priority descending and then by id ascending. That is a total order over a set with unique ids, so the citation is stable too. `decision.matched` lists every rule that fired, not only the cited one.

Two related refusals at compile time. A rules container that is not an array is rejected with a message explaining the reordering. A rule whose action patterns match none of the declared actions is rejected, because the effect of a typo in a pattern is a rule that appears in the policy, reads in review as protection, and never runs.

## Blast radius

The rules read a structured estimate rather than raw arguments, because the useful predicates are about scale and reversibility, not about field names.

Counting the obvious way is wrong three times over, and each mistake reads as low risk:

| Arguments | Obvious reading | What it actually does |
| --- | --- | --- |
| `db.rows.delete {}` | no filter, 0 rows | deletes every row |
| `db.rows.delete { where: {} }` | empty, 0 rows | deletes every row |
| `email.send { to: ['*@corp'] }` | 1 recipient | mails everyone |

So an absent selector, a null selector, an empty selector object and an empty selector array all read as `{ kind: 'unbounded' }`, and a wildcard target reads the same way.

There is also a third answer besides a number and everything. A populated filter selects some number of rows that cannot be known without querying a system this module has no access to, so it reads as `{ kind: 'unknown' }`. Unknown deliberately does not satisfy `targetsAtLeast`, because a threshold rule firing on an unmeasured count would fire the allow rules too. Instead, an outcome of allow over a radius that is unknown or unbounded is raised to confirm, and `decision.escalated` says so. Set `escalateUnboundedBlastRadius: false` to turn that off explicitly.

Exposure is derived from the audience paths against `internalDomains`. An address whose domain cannot be read at all counts as external rather than internal, since being wrong in that direction costs a confirmation and being wrong in the other costs a leak. URLs are parsed before email addresses: `https://user@host/path` contains an at sign, and reading it as an address yields `host/path` as the domain.

Amounts are summed as magnitudes. Summing signed values lets a negative fee cancel a transfer: `amount: 25000, fee: -20000` would read as 5000 and pass under a threshold of 10000 while 25000 still moves.

An amount path holding a string throws instead of comparing. `"25000" >= 10000` is true, `"9000" >= 10000` is false, and `"25000" >= "10000"` is false, so a threshold silently means something different depending on which side got stringified.

## Known limitations

**Placeholder detection is syntactic and covers three dialects.** `{{...}}`, `${...}` and `<%...%>`. Single-brace `{name}` is not detected, because too much ordinary content contains braces and a false positive here blocks a legitimate call. If your planner emits single-brace templates, resolve them before calling `certify`; the fingerprint gate will still catch a mismatch, but the pre-interpolation check will not.

**A template escape is not provided.** There is no way to write a literal `{{` inside a template passed to `resolve`. Use `certify` with `literalPlaceholders` for arguments that legitimately contain template syntax.

**Negative zero is folded into zero.** A transfer of `-0` and a transfer of `0` produce the same fingerprint. Distinguishing them would invalidate approvals over a difference no approver can see.

**The blast radius is read off the arguments alone.** Nothing here queries a database, expands a group address or resolves a glob. A filter that matches one row and a filter that matches ten million are both `unknown`. If you can count them, decide with the count already in the arguments.

**`assertExecutable` is a call you have to make.** Nothing forces it. If the executor is handed `decision.outcome` and never calls the gate, the retry problem comes straight back. The gate is the mechanism; wiring it into the one place that performs calls is yours.

**Rule conditions are a small fixed set,** not an expression language: target counts, reversibility, exposure, amount, `argExists` and structural `argEquals`. That is deliberate, so a rule set can round trip through JSON without carrying code, but it means predicates like "the recipient is not in this list" have to be expressed as several rules or resolved into the arguments beforehand.

**This module has not been through an adversarial review.** The tests below are written against the failures described above, and there are certainly failures not described above.

## Test

```bash
npm install
npm test   # 122 tests: argument snapshots, canonical fingerprints, rule ordering, blast radius, provider tool calls
```

The tests demonstrate the traps before demonstrating the fixes: that `Object.keys` reorders numeric ids, that `JSON.stringify` erases `undefined`, and that a template recipient parses to no domain at all.

## License

MIT
