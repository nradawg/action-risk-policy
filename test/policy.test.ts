import { describe, expect, it } from 'vitest';
import {
  Policy,
  PolicyError,
  ResolvedAction,
  canonicalize,
  compilePolicy,
  domainOf,
  estimateBlastRadius,
  findPlaceholders,
  fingerprintOf,
  matchesPattern,
  readPath,
  resolveTemplate,
  targetsAtLeast,
  type ActionDescriptor,
  type JsonValue,
  type PolicyConfig,
  type Rule,
} from '../src/index.js';

/* -------------------------------------------------------------------------- */
/* Fixtures                                                                    */
/* -------------------------------------------------------------------------- */

const ACTIONS: ActionDescriptor[] = [
  {
    action: 'email.send',
    reversibility: 'irreversible',
    targetPaths: ['to'],
    audiencePaths: ['to'],
  },
  {
    action: 'db.rows.delete',
    reversibility: 'irreversible',
    selectorPaths: ['where'],
  },
  {
    action: 'db.rows.update',
    reversibility: 'recoverable',
    selectorPaths: ['where'],
  },
  {
    action: 'payments.transfer',
    reversibility: 'irreversible',
    targetPaths: ['destination'],
    amountPaths: ['amount', 'fee'],
  },
  {
    action: 'notes.write',
    reversibility: 'reversible',
    targetPaths: ['noteId'],
  },
];

const RULES: Rule[] = [
  {
    id: 'external-mail',
    actions: ['email.send'],
    when: { exposureIn: ['external', 'public'] },
    outcome: 'confirm',
    reason: 'This mail leaves the company.',
    priority: 10,
  },
  {
    id: 'bulk-delete',
    actions: ['db.rows.delete'],
    when: { targetsUnbounded: true },
    outcome: 'deny',
    reason: 'A delete with no bound on how many rows it removes is never run unattended.',
    priority: 50,
  },
  {
    id: 'large-transfer',
    actions: ['payments.transfer'],
    when: { amountAtLeast: 10_000 },
    outcome: 'confirm',
    reason: 'Transfers of ten thousand or more need a second pair of eyes.',
    priority: 20,
  },
  {
    id: 'internal-mail',
    actions: ['email.send'],
    when: { exposureIn: ['internal'] },
    outcome: 'allow',
    reason: 'Mail that stays inside the company.',
  },
  {
    id: 'notes-are-cheap',
    actions: ['notes.write'],
    outcome: 'allow',
    reason: 'Writing a note is reversible and touches one record.',
  },
];

function makePolicy(overrides: Partial<PolicyConfig> = {}): Policy {
  return compilePolicy({
    actions: ACTIONS,
    rules: RULES,
    defaultOutcome: 'confirm',
    internalDomains: ['example.com'],
    ...overrides,
  });
}

/* -------------------------------------------------------------------------- */
/* Canonical encoding and fingerprints                                         */
/* -------------------------------------------------------------------------- */

describe('canonical encoding', () => {
  it('ignores object key order', () => {
    expect(canonicalize({ a: 1, b: 2 })).toBe(canonicalize({ b: 2, a: 1 }));
    expect(fingerprintOf('x', { a: 1, b: 2 })).toBe(fingerprintOf('x', { b: 2, a: 1 }));
  });

  it('respects array order', () => {
    expect(fingerprintOf('x', ['a', 'b'])).not.toBe(fingerprintOf('x', ['b', 'a']));
  });

  it('cannot be confused by string concatenation across keys', () => {
    // Without a length prefix these two flatten to the same bytes.
    expect(canonicalize({ ab: 'c' })).not.toBe(canonicalize({ a: 'bc' }));
    expect(canonicalize(['a', 'bc'])).not.toBe(canonicalize(['ab', 'c']));
  });

  it('separates a number from a numeric string', () => {
    expect(canonicalize({ amount: 1 })).not.toBe(canonicalize({ amount: '1' }));
  });

  it('separates an explicit null from a missing key', () => {
    expect(canonicalize({ where: null })).not.toBe(canonicalize({}));
  });

  it('separates an empty object from an empty array', () => {
    expect(canonicalize({})).not.toBe(canonicalize([]));
  });

  it('refuses undefined rather than dropping it the way JSON does', () => {
    expect(JSON.stringify({ where: undefined })).toBe(JSON.stringify({}));
    expect(() => canonicalize({ where: undefined })).toThrowError(
      /undefined[\s\S]*drops undefined properties/,
    );
  });

  it('refuses NaN and Infinity', () => {
    expect(() => canonicalize({ amount: Number.NaN })).toThrowError(PolicyError);
    expect(() => canonicalize({ amount: Number.POSITIVE_INFINITY })).toThrowError(/Infinity/);
  });

  it('refuses a cyclic argument tree instead of overflowing the stack', () => {
    const cyclic: Record<string, unknown> = { name: 'loop' };
    cyclic['self'] = cyclic;
    expect(() => canonicalize(cyclic)).toThrowError(/cyclic/);
  });

  it('refuses class instances such as Date and Map', () => {
    expect(() => canonicalize({ at: new Date(0) })).toThrowError(/Date/);
    expect(() => canonicalize({ rows: new Map() })).toThrowError(/Map/);
  });

  it('refuses symbol-keyed properties, which JSON would silently drop', () => {
    const args = { to: 'a@example.com' } as Record<string | symbol, unknown>;
    args[Symbol('hidden')] = 'payload';
    expect(() => canonicalize(args)).toThrowError(/symbol-keyed/);
  });

  it('refuses a bigint', () => {
    expect(() => canonicalize({ amount: 10n })).toThrowError(/bigint/);
  });

  it('folds negative zero into zero', () => {
    expect(fingerprintOf('t', { amount: -0 })).toBe(fingerprintOf('t', { amount: 0 }));
  });

  it('reports the path of the offending value', () => {
    expect(() => canonicalize({ outer: { inner: [1, Number.NaN] } })).toThrowError(
      /\$\.outer\.inner\[1\]/,
    );
  });
});

/* -------------------------------------------------------------------------- */
/* Placeholders and interpolation                                              */
/* -------------------------------------------------------------------------- */

describe('placeholder detection', () => {
  it('finds all three template dialects, including inside object keys', () => {
    const sites = findPlaceholders({ '{{field}}': 'x', a: '${b}', c: ['<%d%>'] });
    expect(sites.map((s) => s.token).sort()).toEqual(['${b}', '<%d%>', '{{field}}']);
  });

  it('finds a token embedded in surrounding text', () => {
    expect(findPlaceholders({ subject: 'Invoice for {{customer.name}} is ready' })).toHaveLength(1);
  });

  it('is not confused by scanning the same value twice', () => {
    // A module level regex with the global flag keeps lastIndex between calls
    // and would miss the match on the second pass.
    const value = { a: '{{x}}', b: '{{x}}' };
    expect(findPlaceholders(value)).toHaveLength(2);
    expect(findPlaceholders(value)).toHaveLength(2);
  });

  it('reports nothing for ordinary text with braces', () => {
    expect(findPlaceholders({ body: 'function f() { return 1; }' })).toHaveLength(0);
  });
});

describe('interpolation', () => {
  it('preserves the type when the placeholder is the whole value', () => {
    const out = resolveTemplate({ amount: '{{payment.amount}}' }, { payment: { amount: 25_000 } });
    expect(out).toEqual({ amount: 25_000 });
    expect(typeof (out as { amount: unknown }).amount).toBe('number');
  });

  it('substitutes into surrounding text', () => {
    expect(resolveTemplate({ subject: 'Hi {{user.name}}' }, { user: { name: 'Ada' } })).toEqual({
      subject: 'Hi Ada',
    });
  });

  it('resolves object keys as well as values', () => {
    expect(resolveTemplate({ '{{field}}': 1 }, { field: 'status' })).toEqual({ status: 1 });
  });

  it('refuses when two template keys collide after resolution', () => {
    expect(() => resolveTemplate({ '{{a}}': 1, '{{b}}': 2 }, { a: 'k', b: 'k' })).toThrowError(
      /both interpolate to "k"/,
    );
  });

  it('throws on an unbound placeholder instead of leaving the literal text', () => {
    let error: unknown;
    try {
      resolveTemplate({ to: '{{lead.email}}' }, { lead: {} });
    } catch (caught) {
      error = caught;
    }
    expect(error).toBeInstanceOf(PolicyError);
    expect((error as PolicyError).code).toBe('unboundPlaceholder');
    expect((error as PolicyError).message).toMatch(/the action would be allowed/);
  });

  it('does not climb the prototype chain for a binding', () => {
    expect(() => resolveTemplate({ x: '{{constructor}}' }, {})).toThrowError(
      /no binding named "constructor"/,
    );
    expect(() => resolveTemplate({ x: '{{__proto__.x}}' }, {})).toThrowError(/unbound|no binding/i);
  });

  it('indexes into a bound array', () => {
    expect(resolveTemplate({ to: '{{leads.1}}' }, { leads: ['a@x.test', 'b@y.test'] })).toEqual({
      to: 'b@y.test',
    });
    expect(() => resolveTemplate({ to: '{{leads.5}}' }, { leads: ['a@x.test'] })).toThrowError(
      /not a valid index/,
    );
  });

  it('refuses to splice an object into surrounding text', () => {
    expect(() => resolveTemplate({ s: 'x {{o}} y' }, { o: { a: 1 } })).toThrowError(
      /no single obvious way to splice/,
    );
  });

  it('interpolates once and refuses a binding value that is itself a template', () => {
    let error: unknown;
    try {
      resolveTemplate({ to: '{{lead.email}}' }, { lead: { email: '${admin.email}' } });
    } catch (caught) {
      error = caught;
    }
    expect((error as PolicyError).code).toBe('unresolvedPlaceholder');
    expect((error as PolicyError).message).toMatch(/Interpolation runs once by design/);
  });
});

/* -------------------------------------------------------------------------- */
/* The wrong argument snapshot: before interpolation                           */
/* -------------------------------------------------------------------------- */

describe('deciding on the pre-interpolation snapshot', () => {
  it('is refused, where the naive implementation would return allow', () => {
    const policy = makePolicy();
    const template: JsonValue = { to: ['{{lead.email}}'] };

    // The naive check: no rule reads "{{lead.email}}" as an external address,
    // so nothing matches and the send goes out unattended. Prove the trap is
    // real before proving this module avoids it.
    const naive = estimateBlastRadius(ACTIONS[0]!, template, new Set(['example.com']));
    expect(naive.exposure).toBe('external');
    expect(domainOf('{{lead.email}}')).toBeNull();

    let error: unknown;
    try {
      policy.certify('email.send', template);
    } catch (caught) {
      error = caught;
    }
    expect((error as PolicyError).code).toBe('unresolvedPlaceholder');
    expect((error as PolicyError).message).toMatch(/every rule written to catch those returns nothing/);
  });

  it('names every token and its path', () => {
    const policy = makePolicy();
    expect(() => policy.certify('email.send', { to: ['{{a}}', '${b}'] })).toThrowError(
      /\{\{a\}\} at \$\.to\[0\][\s\S]*\$\{b\} at \$\.to\[1\]/,
    );
  });

  it('refuses a placeholder hiding in an object key', () => {
    const policy = makePolicy();
    expect(() => policy.certify('db.rows.update', { where: { '{{column}}': 1 } })).toThrowError(
      /\{\{column\}\}/,
    );
  });

  it('accepts a token the caller certifies is literal, and only that token', () => {
    const policy = makePolicy();
    const args = { to: ['ops@example.com'], body: 'Use ${HOME} in the script' };
    const ok = policy.certify('email.send', args, { literalPlaceholders: ['${HOME}'] });
    expect(ok.fingerprint).toBe(fingerprintOf('email.send', args));

    expect(() =>
      policy.certify(
        'email.send',
        { to: ['ops@example.com'], body: 'Use ${PATH} here' },
        { literalPlaceholders: ['${HOME}'] },
      ),
    ).toThrowError(/\$\{PATH\}/);
  });

  it('resolve then decide reaches the rule the template hid', () => {
    const policy = makePolicy();
    const resolved = policy.resolve(
      'email.send',
      { to: ['{{lead.email}}'] },
      { lead: { email: 'buyer@acme.test' } },
    );
    const decision = policy.decide(resolved);
    expect(decision.outcome).toBe('confirm');
    expect(decision.decisiveRuleId).toBe('external-mail');
    expect(decision.blastRadius.exposure).toBe('external');
  });

  it('decide refuses anything that is not a ResolvedAction', () => {
    const policy = makePolicy();
    const notResolved = { action: 'email.send', args: {}, fingerprint: 'arp1:0' };
    expect(() => policy.decide(notResolved as unknown as ResolvedAction)).toThrowError(
      /requires a ResolvedAction/,
    );
  });
});

/* -------------------------------------------------------------------------- */
/* The wrong argument snapshot: after a retry re-plans                         */
/* -------------------------------------------------------------------------- */

describe('deciding then executing different arguments', () => {
  const policy = makePolicy();

  function decideOn(args: JsonValue) {
    return policy.decide(policy.certify('email.send', args));
  }

  it('catches a retry that re-planned the recipient', () => {
    const checked = { to: ['ops@example.com'] };
    const decision = decideOn(checked);
    expect(decision.outcome).toBe('allow');

    // The call failed, the agent re-planned, and the retry carries a different
    // recipient. Nothing about the decision object says so.
    let error: unknown;
    try {
      policy.assertExecutable(decision, 'email.send', { to: ['everyone@acme.test'] });
    } catch (caught) {
      error = caught;
    }
    expect((error as PolicyError).code).toBe('argsChanged');
    expect((error as PolicyError).message).toMatch(/the agent re-planned/);
  });

  it('catches a change buried deep in the argument tree', () => {
    const decision = decideOn({ to: ['a@example.com'], meta: { thread: { id: 1 } } });
    expect(() =>
      policy.assertExecutable(decision, 'email.send', {
        to: ['a@example.com'],
        meta: { thread: { id: 2 } },
      }),
    ).toThrowError(/argsChanged|not the ones this decision/);
  });

  it('catches an extra key that was added after the check', () => {
    const decision = decideOn({ to: ['a@example.com'] });
    expect(() =>
      policy.assertExecutable(decision, 'email.send', { to: ['a@example.com'], bcc: ['x@y.test'] }),
    ).toThrowError(PolicyError);
  });

  it('says so when the executed arguments are the template itself', () => {
    const decision = decideOn({ to: ['buyer@acme.test'] });
    expect(() =>
      policy.assertExecutable(decision, 'email.send', { to: ['{{lead.email}}'] }),
    ).toThrowError(/pre-interpolation snapshot/);
  });

  it('does not trip on a harmless reserialization that reorders keys', () => {
    const decision = decideOn({ to: ['a@example.com'], meta: { x: 1, y: 2 } });
    expect(() =>
      policy.assertExecutable(decision, 'email.send', { meta: { y: 2, x: 1 }, to: ['a@example.com'] }),
    ).not.toThrow();
  });

  it('does trip when an array is reordered, because order is meaning there', () => {
    const decision = decideOn({ to: ['a@example.com', 'b@example.com'] });
    expect(() =>
      policy.assertExecutable(decision, 'email.send', { to: ['b@example.com', 'a@example.com'] }),
    ).toThrowError(PolicyError);
  });

  it('refuses to carry a decision across to a different action', () => {
    const decision = decideOn({ to: ['a@example.com'] });
    expect(() =>
      policy.assertExecutable(decision, 'notes.write', { to: ['a@example.com'] }),
    ).toThrowError(/A decision is about one action/);
  });

  it('refuses a decision produced by a different policy', () => {
    const other = makePolicy({ internalDomains: ['other.test'] });
    const decision = other.decide(other.certify('notes.write', { noteId: 'n1' }));
    expect(() => policy.assertExecutable(decision, 'notes.write', { noteId: 'n1' })).toThrowError(
      /different policy/,
    );
  });
});

/* -------------------------------------------------------------------------- */
/* Approvals                                                                   */
/* -------------------------------------------------------------------------- */

describe('approvals', () => {
  const policy = makePolicy();
  const args: JsonValue = { destination: 'acct-9', amount: 25_000 };

  it('requires one when the outcome is confirm', () => {
    const decision = policy.decide(policy.certify('payments.transfer', args));
    expect(decision.requiresHuman).toBe(true);
    let error: unknown;
    try {
      policy.assertExecutable(decision, 'payments.transfer', args);
    } catch (caught) {
      error = caught;
    }
    expect((error as PolicyError).code).toBe('approvalRequired');
    expect((error as PolicyError).message).toMatch(/second pair of eyes/);
  });

  it('lets the call through once approved', () => {
    const decision = policy.decide(policy.certify('payments.transfer', args));
    const approval = policy.approve(decision, 'nick');
    expect(approval.acknowledged).toContain('large-transfer');
    expect(() => policy.assertExecutable(decision, 'payments.transfer', args, approval)).not.toThrow();
  });

  it('does not let an approval cover arguments the approver never saw', () => {
    const decision = policy.decide(policy.certify('payments.transfer', args));
    const approval = policy.approve(decision, 'nick');
    const rePlanned: JsonValue = { destination: 'acct-9', amount: 250_000 };
    const reDecision = policy.decide(policy.certify('payments.transfer', rePlanned));

    let error: unknown;
    try {
      policy.assertExecutable(reDecision, 'payments.transfer', rePlanned, approval);
    } catch (caught) {
      error = caught;
    }
    expect((error as PolicyError).code).toBe('approvalMismatch');
    expect((error as PolicyError).message).toMatch(/not what is about to be sent/);
  });

  it('does not let an approval for one action cover another', () => {
    const transfer = policy.decide(policy.certify('payments.transfer', args));
    const approval = policy.approve(transfer, 'nick');
    const mail: JsonValue = { to: ['buyer@acme.test'] };
    const mailDecision = policy.decide(policy.certify('email.send', mail));
    expect(() =>
      policy.assertExecutable(mailDecision, 'email.send', mail, approval),
    ).toThrowError(/do not transfer between actions/);
  });

  it('refuses to approve a denial', () => {
    const decision = policy.decide(policy.certify('db.rows.delete', { where: {} }));
    expect(decision.outcome).toBe('deny');
    expect(() => policy.approve(decision, 'nick')).toThrowError(/not something an approval can lift/);
  });

  it('refuses to approve an allow', () => {
    const decision = policy.decide(policy.certify('notes.write', { noteId: 'n1' }));
    expect(decision.outcome).toBe('allow');
    expect(() => policy.approve(decision, 'nick')).toThrowError(/nothing to approve/);
  });

  it('refuses an unattributed approval', () => {
    const decision = policy.decide(policy.certify('payments.transfer', args));
    expect(() => policy.approve(decision, '   ')).toThrowError(/needs an approver/);
  });

  it('refuses to approve a decision from another policy', () => {
    const other = makePolicy({ escalateUnboundedBlastRadius: false });
    const decision = other.decide(other.certify('payments.transfer', args));
    expect(() => policy.approve(decision, 'nick')).toThrowError(/different policy/);
  });
});

/* -------------------------------------------------------------------------- */
/* Rule ordering                                                               */
/* -------------------------------------------------------------------------- */

describe('rule ordering', () => {
  it('demonstrates that a record keyed by id reorders itself', () => {
    const record: Record<string, string> = {};
    record['10'] = 'deny-rule';
    record['2'] = 'allow-rule';
    record['zz'] = 'other';
    // Insertion order was 10, 2, zz. V8 hands back 2, 10, zz, and first match
    // wins over that enumeration reaches the allow before the deny.
    expect(Object.keys(record)).toEqual(['2', '10', 'zz']);
  });

  it('refuses a rules container that is not an array', () => {
    const asRecord = { '10': RULES[1], '2': RULES[3] } as unknown as Rule[];
    let error: unknown;
    try {
      compilePolicy({ actions: ACTIONS, rules: asRecord, defaultOutcome: 'confirm' });
    } catch (caught) {
      error = caught;
    }
    expect((error as PolicyError).code).toBe('badConfig');
    expect((error as PolicyError).message).toMatch(/integer-like keys first/);
  });

  it('reaches the same outcome whatever order the rules are listed in', () => {
    const forward = compilePolicy({
      actions: ACTIONS,
      rules: RULES,
      defaultOutcome: 'confirm',
      internalDomains: ['example.com'],
    });
    const reversed = compilePolicy({
      actions: ACTIONS,
      rules: [...RULES].reverse(),
      defaultOutcome: 'confirm',
      internalDomains: ['example.com'],
    });
    const args: JsonValue = { where: {} };
    const a = forward.decide(forward.certify('db.rows.delete', args));
    const b = reversed.decide(reversed.certify('db.rows.delete', args));
    expect(a.outcome).toBe(b.outcome);
    expect(a.decisiveRuleId).toBe(b.decisiveRuleId);
    expect(a.policyId).toBe(b.policyId);
  });

  it('lets a deny win over an allow no matter where each sits', () => {
    const build = (rules: Rule[]): Policy =>
      compilePolicy({ actions: ACTIONS, rules, defaultOutcome: 'allow' });
    const allow: Rule = { id: 'a-allow', actions: ['notes.write'], outcome: 'allow', reason: 'cheap' };
    const deny: Rule = {
      id: 'z-deny',
      actions: ['notes.write'],
      outcome: 'deny',
      reason: 'notes are frozen during the migration',
      priority: -100,
    };
    for (const rules of [[allow, deny], [deny, allow]]) {
      const policy = build(rules);
      const decision = policy.decide(policy.certify('notes.write', { noteId: 'n1' }));
      expect(decision.outcome).toBe('deny');
      expect(decision.decisiveRuleId).toBe('z-deny');
    }
  });

  it('reports every rule that matched, not only the decisive one', () => {
    const policy = makePolicy();
    const decision = policy.decide(policy.certify('db.rows.delete', { where: {} }));
    expect(decision.matched.map((m) => m.id)).toContain('bulk-delete');
    expect(decision.outcome).toBe('deny');
  });

  it('breaks a tie by priority and then by id', () => {
    const rules: Rule[] = [
      { id: 'b', actions: ['notes.write'], outcome: 'confirm', reason: 'B', priority: 1 },
      { id: 'a', actions: ['notes.write'], outcome: 'confirm', reason: 'A', priority: 1 },
      { id: 'c', actions: ['notes.write'], outcome: 'confirm', reason: 'C', priority: 9 },
    ];
    const policy = compilePolicy({ actions: ACTIONS, rules, defaultOutcome: 'allow' });
    const first = policy.decide(policy.certify('notes.write', { noteId: 'n1' }));
    expect(first.decisiveRuleId).toBe('c');

    const withoutTop = compilePolicy({
      actions: ACTIONS,
      rules: rules.filter((r) => r.id !== 'c'),
      defaultOutcome: 'allow',
    });
    expect(withoutTop.decide(withoutTop.certify('notes.write', { noteId: 'n1' })).decisiveRuleId).toBe('a');
  });

  it('matches a family pattern without leaking into a neighbour', () => {
    expect(matchesPattern('db.*', 'db.rows.delete')).toBe(true);
    expect(matchesPattern('db.*', 'database.drop')).toBe(false);
    expect(matchesPattern('*', 'anything.at.all')).toBe(true);
    expect(matchesPattern('email.send', 'email.sendLater')).toBe(false);
  });
});

/* -------------------------------------------------------------------------- */
/* Compilation                                                                 */
/* -------------------------------------------------------------------------- */

describe('compilation', () => {
  const base = { actions: ACTIONS, defaultOutcome: 'confirm' as const };

  it('refuses duplicate rule ids', () => {
    const dup: Rule = { id: 'external-mail', actions: ['notes.write'], outcome: 'allow', reason: 'x' };
    expect(() => compilePolicy({ ...base, rules: [...RULES, dup] })).toThrowError(/used twice/);
  });

  it('refuses a rule that matches no declared action', () => {
    const typo: Rule = { id: 'typo', actions: ['emai.send'], outcome: 'deny', reason: 'x' };
    expect(() => compilePolicy({ ...base, rules: [typo] })).toThrowError(
      /matches none of the declared actions/,
    );
  });

  it('refuses a partial wildcard pattern', () => {
    const bad: Rule = { id: 'bad', actions: ['em*il.send'], outcome: 'deny', reason: 'x' };
    expect(() => compilePolicy({ ...base, rules: [bad] })).toThrowError(/Partial wildcards/);
  });

  it('refuses a rule with no reason', () => {
    const bad: Rule = { id: 'bad', actions: ['notes.write'], outcome: 'confirm', reason: '  ' };
    expect(() => compilePolicy({ ...base, rules: [bad] })).toThrowError(/approved on reflex/);
  });

  it('requires a default outcome', () => {
    expect(() =>
      compilePolicy({ actions: ACTIONS, rules: RULES } as unknown as PolicyConfig),
    ).toThrowError(/defaultOutcome must be one of/);
  });

  it('refuses a duplicate action declaration', () => {
    expect(() =>
      compilePolicy({ ...base, actions: [...ACTIONS, ACTIONS[0]!], rules: [] }),
    ).toThrowError(/declared twice/);
  });

  it('refuses an action with no reversibility', () => {
    const bad = { action: 'x.y' } as unknown as ActionDescriptor;
    expect(() => compilePolicy({ ...base, actions: [bad], rules: [] })).toThrowError(
      /declares reversibility/,
    );
  });

  it('refuses a malformed path in a descriptor', () => {
    const bad: ActionDescriptor = { action: 'x.y', reversibility: 'reversible', targetPaths: ['a..b'] };
    expect(() => compilePolicy({ ...base, actions: [bad], rules: [] })).toThrowError(
      /not a valid argument path/,
    );
  });

  it('refuses a non-integer priority', () => {
    const bad: Rule = {
      id: 'bad',
      actions: ['notes.write'],
      outcome: 'allow',
      reason: 'x',
      priority: 1.5,
    };
    expect(() => compilePolicy({ ...base, rules: [bad] })).toThrowError(/not an integer/);
  });

  it('refuses an unreachable numeric threshold', () => {
    const bad: Rule = {
      id: 'bad',
      actions: ['payments.transfer'],
      when: { amountAtLeast: Number.NaN },
      outcome: 'confirm',
      reason: 'x',
    };
    expect(() => compilePolicy({ ...base, rules: [bad] })).toThrowError(/not a finite number/);
  });

  it('gives two identical configurations the same policy id', () => {
    expect(makePolicy().policyId).toBe(makePolicy().policyId);
    expect(makePolicy().policyId).not.toBe(makePolicy({ defaultOutcome: 'deny' }).policyId);
  });
});

/* -------------------------------------------------------------------------- */
/* Blast radius                                                                */
/* -------------------------------------------------------------------------- */

describe('blast radius', () => {
  const domains = new Set(['example.com']);
  const find = (name: string): ActionDescriptor => ACTIONS.find((a) => a.action === name)!;

  it('reads a missing filter as everything, not as nothing', () => {
    const blast = estimateBlastRadius(find('db.rows.delete'), {}, domains);
    expect(blast.targets).toEqual({ kind: 'unbounded' });
    expect(blast.notes[0]).toMatch(/selects every record rather than none/);
  });

  it('reads an empty filter object as everything', () => {
    expect(estimateBlastRadius(find('db.rows.delete'), { where: {} }, domains).targets).toEqual({
      kind: 'unbounded',
    });
  });

  it('reads a null filter as everything', () => {
    expect(estimateBlastRadius(find('db.rows.delete'), { where: null }, domains).targets).toEqual({
      kind: 'unbounded',
    });
  });

  it('reads a populated filter as unknown rather than guessing a count', () => {
    expect(
      estimateBlastRadius(find('db.rows.delete'), { where: { status: 'draft' } }, domains).targets,
    ).toEqual({ kind: 'unknown' });
  });

  it('counts a recipient list exactly', () => {
    const blast = estimateBlastRadius(
      find('email.send'),
      { to: ['a@example.com', 'b@example.com', 'c@example.com'] },
      domains,
    );
    expect(blast.targets).toEqual({ kind: 'exact', count: 3 });
  });

  it('reads a wildcard recipient as unbounded, not as one recipient', () => {
    const blast = estimateBlastRadius(find('email.send'), { to: ['*@example.com'] }, domains);
    expect(blast.targets).toEqual({ kind: 'unbounded' });
  });

  it('reads a missing declared target path as unknown', () => {
    expect(estimateBlastRadius(find('email.send'), {}, domains).targets).toEqual({ kind: 'unknown' });
  });

  it('reads an empty target list as unknown rather than zero', () => {
    expect(estimateBlastRadius(find('email.send'), { to: [] }, domains).targets).toEqual({
      kind: 'unknown',
    });
  });

  it('marks an outside domain as external and an inside one as internal', () => {
    expect(estimateBlastRadius(find('email.send'), { to: ['a@example.com'] }, domains).exposure).toBe(
      'internal',
    );
    expect(estimateBlastRadius(find('email.send'), { to: ['a@acme.test'] }, domains).exposure).toBe(
      'external',
    );
  });

  it('treats an address with no readable domain as external', () => {
    expect(estimateBlastRadius(find('email.send'), { to: ['bare-string'] }, domains).exposure).toBe(
      'external',
    );
  });

  it('keeps a declared public exposure even when the audience looks internal', () => {
    const descriptor: ActionDescriptor = {
      action: 'blog.publish',
      reversibility: 'recoverable',
      exposure: 'public',
      audiencePaths: ['notify'],
    };
    expect(estimateBlastRadius(descriptor, { notify: ['a@example.com'] }, domains).exposure).toBe(
      'public',
    );
  });

  it('sums the declared amount paths', () => {
    const blast = estimateBlastRadius(
      find('payments.transfer'),
      { destination: 'acct-1', amount: 900, fee: 100 },
      domains,
    );
    expect(blast.amount).toBe(1000);
  });

  it('refuses an amount sent as a string', () => {
    expect(() =>
      estimateBlastRadius(find('payments.transfer'), { destination: 'a', amount: '25000' }, domains),
    ).toThrowError(/is false in JavaScript as often as it is true/);
  });

  it('reports null when no amount path is present', () => {
    expect(estimateBlastRadius(find('payments.transfer'), { destination: 'a' }, domains).amount).toBe(
      null,
    );
  });

  it('does not let a numeric threshold match an unknown count', () => {
    expect(targetsAtLeast({ kind: 'unknown' }, 1)).toBe(false);
    expect(targetsAtLeast({ kind: 'unbounded' }, 1_000_000)).toBe(true);
    expect(targetsAtLeast({ kind: 'exact', count: 3 }, 3)).toBe(true);
  });

  it('reads domains out of URLs and addresses', () => {
    expect(domainOf('a@Example.COM')).toBe('example.com');
    expect(domainOf('https://user@Hooks.Slack.com:443/services/x')).toBe('hooks.slack.com');
    expect(domainOf('not-an-address')).toBeNull();
  });
});

/* -------------------------------------------------------------------------- */
/* Deciding                                                                    */
/* -------------------------------------------------------------------------- */

describe('deciding', () => {
  it('applies the default when nothing matches', () => {
    const policy = compilePolicy({ actions: ACTIONS, rules: [], defaultOutcome: 'deny' });
    const decision = policy.decide(policy.certify('notes.write', { noteId: 'n1' }));
    expect(decision.outcome).toBe('deny');
    expect(decision.decisiveRuleId).toBe(null);
    expect(decision.reason).toMatch(/No rule matched notes.write/);
  });

  it('raises an allow to a confirm when the radius could not be bounded', () => {
    const rules: Rule[] = [
      { id: 'updates-ok', actions: ['db.rows.update'], outcome: 'allow', reason: 'routine' },
    ];
    const policy = compilePolicy({ actions: ACTIONS, rules, defaultOutcome: 'deny' });
    const decision = policy.decide(policy.certify('db.rows.update', { where: {} }));
    expect(decision.outcome).toBe('confirm');
    expect(decision.escalated).toBe(true);
    expect(decision.decisiveRuleId).toBe(null);
    expect(decision.reason).toMatch(/unbounded number of targets/);
    expect(decision.matched.map((m) => m.id)).toEqual(['updates-ok']);
  });

  it('raises an allow to a confirm when the count is merely unknown', () => {
    const rules: Rule[] = [
      { id: 'updates-ok', actions: ['db.rows.update'], outcome: 'allow', reason: 'routine' },
    ];
    const policy = compilePolicy({ actions: ACTIONS, rules, defaultOutcome: 'deny' });
    const decision = policy.decide(policy.certify('db.rows.update', { where: { id: 7 } }));
    expect(decision.outcome).toBe('confirm');
    expect(decision.blastRadius.targets).toEqual({ kind: 'unknown' });
  });

  it('leaves the allow alone when escalation is turned off deliberately', () => {
    const rules: Rule[] = [
      { id: 'updates-ok', actions: ['db.rows.update'], outcome: 'allow', reason: 'routine' },
    ];
    const policy = compilePolicy({
      actions: ACTIONS,
      rules,
      defaultOutcome: 'deny',
      escalateUnboundedBlastRadius: false,
    });
    expect(policy.decide(policy.certify('db.rows.update', { where: {} })).outcome).toBe('allow');
  });

  it('does not escalate a deny into anything softer', () => {
    const policy = makePolicy();
    expect(policy.decide(policy.certify('db.rows.delete', { where: {} })).outcome).toBe('deny');
  });

  it('matches on reversibility', () => {
    const rules: Rule[] = [
      {
        id: 'irreversible-needs-eyes',
        actions: ['*'],
        when: { reversibilityIn: ['irreversible'] },
        outcome: 'confirm',
        reason: 'This cannot be undone.',
      },
    ];
    const policy = compilePolicy({ actions: ACTIONS, rules, defaultOutcome: 'allow' });
    expect(policy.decide(policy.certify('notes.write', { noteId: 'n1' })).outcome).toBe('allow');
    expect(policy.decide(policy.certify('email.send', { to: ['a@b.test'] })).outcome).toBe('confirm');
  });

  it('compares argEquals structurally, so key order cannot decide it', () => {
    const rules: Rule[] = [
      {
        id: 'prod-only',
        actions: ['notes.write'],
        when: { argEquals: [{ path: 'target', value: { env: 'prod', region: 'us' } }] },
        outcome: 'deny',
        reason: 'Production notes are frozen.',
      },
    ];
    const policy = compilePolicy({ actions: ACTIONS, rules, defaultOutcome: 'allow' });
    const args: JsonValue = { noteId: 'n1', target: { region: 'us', env: 'prod' } };
    expect(policy.decide(policy.certify('notes.write', args)).outcome).toBe('deny');
    const other: JsonValue = { noteId: 'n1', target: { region: 'eu', env: 'prod' } };
    expect(policy.decide(policy.certify('notes.write', other)).outcome).toBe('allow');
  });

  it('matches on argExists', () => {
    const rules: Rule[] = [
      {
        id: 'has-attachment',
        actions: ['email.send'],
        when: { argExists: ['attachment'] },
        outcome: 'confirm',
        reason: 'Mail with an attachment gets a look.',
      },
    ];
    const policy = compilePolicy({ actions: ACTIONS, rules, defaultOutcome: 'allow' });
    expect(policy.decide(policy.certify('email.send', { to: ['a@b.test'] })).outcome).toBe('allow');
    expect(
      policy.decide(policy.certify('email.send', { to: ['a@b.test'], attachment: 'q3.pdf' })).outcome,
    ).toBe('confirm');
  });

  it('refuses an action nobody declared', () => {
    const policy = makePolicy();
    let error: unknown;
    try {
      policy.certify('shell.exec', { cmd: 'ls' });
    } catch (caught) {
      error = caught;
    }
    expect((error as PolicyError).code).toBe('unknownAction');
    expect((error as PolicyError).message).toMatch(/its blast radius would come out as nothing/);
  });

  it('refuses an empty action name', () => {
    expect(() => new ResolvedAction('', {})).toThrowError(/action name is required/);
  });

  it('reads a path out of an argument tree, own properties only', () => {
    expect(readPath({ a: { b: [10, 20] } }, 'a.b.1')).toEqual({ found: true, value: 20 });
    expect(readPath({ a: 1 }, 'a.b')).toEqual({ found: false, value: null });
    expect(readPath({}, 'constructor')).toEqual({ found: false, value: null });
  });

  it('runs the documented end to end flow', () => {
    const policy = makePolicy();
    const resolved = policy.resolve(
      'payments.transfer',
      { destination: '{{invoice.account}}', amount: '{{invoice.total}}' },
      { invoice: { account: 'acct-42', total: 12_500 } },
    );
    const decision = policy.decide(resolved);
    expect(decision.outcome).toBe('confirm');
    expect(decision.blastRadius.amount).toBe(12_500);
    const approval = policy.approve(decision, 'nick');
    expect(() =>
      policy.assertExecutable(decision, 'payments.transfer', resolved.args, approval),
    ).not.toThrow();
  });
});

describe('targetsUnbounded: false', () => {
  const rules: Rule[] = [
    {
      id: 'bounded-delete',
      actions: ['db.rows.delete'],
      when: { targetsUnbounded: false },
      outcome: 'allow',
      reason: 'A delete with a filter that bounds it.',
    },
  ];

  it('does not match a rule that says the targets must not be unbounded', () => {
    const policy = makePolicy({ rules, defaultOutcome: 'deny' });
    const decision = policy.decide(policy.certify('db.rows.delete', { where: {} }));
    expect(decision.matched.map((m) => m.id)).not.toContain('bounded-delete');
    expect(decision.outcome).toBe('deny');
  });

  it('matches that rule when the delete is bounded', () => {
    const policy = makePolicy({ rules, defaultOutcome: 'deny' });
    const decision = policy.decide(policy.certify('db.rows.delete', { where: { status: 'draft' } }));
    expect(decision.matched.map((m) => m.id)).toContain('bounded-delete');
  });

  it('reads targetsUnknown: false the same way', () => {
    const unknownExcluded: Rule[] = [{ ...rules[0]!, when: { targetsUnknown: false } }];
    const policy = makePolicy({ rules: unknownExcluded, defaultOutcome: 'deny' });
    const filtered = policy.decide(policy.certify('db.rows.delete', { where: { status: 'draft' } }));
    expect(filtered.matched.map((m) => m.id)).not.toContain('bounded-delete');
  });

  it('gives an explicit false its own policy id and leaves unset rules where they were', () => {
    const unset: Rule[] = [{ ...rules[0]!, when: {} }];
    expect(makePolicy({ rules }).policyId).not.toBe(makePolicy({ rules: unset }).policyId);
  });
});
