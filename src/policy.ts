/**
 * The policy itself: compile a rule set, decide about a resolved action, and
 * gate the moment of execution.
 *
 * Two design choices here are the ones that matter.
 *
 * FIRST MATCH WINS IS NOT USED. The obvious loop walks the rules in order and
 * returns the first that matches. That is fine while the rules are an array
 * literal, and it stops being fine the moment the same rules arrive as JSON
 * keyed by id. Object.keys puts integer-like keys first, in ascending numeric
 * order, ahead of every string key in insertion order, so a rule set written
 * as {"10": deny, "2": allow} enumerates as 2 then 10 and the deny is never
 * reached. Nothing throws. The behaviour just quietly inverts, and it inverts
 * only for rule sets that happen to be numbered. So every matching rule is
 * evaluated and the outcomes are combined by severity, which cannot depend on
 * order at all. Order decides one thing only: which rule is cited as the
 * reason, by priority and then by id.
 *
 * SECOND, A DECISION IS BOUND TO AN ARGUMENT SNAPSHOT. Deciding and executing
 * are separate moments, and an agent that retries after a failure re-plans in
 * between. The retry carries different arguments, and the decision in hand,
 * along with any human approval attached to it, describes a request that no
 * longer exists. assertExecutable recomputes the fingerprint of the arguments
 * about to be sent and refuses when it differs from the one the decision was
 * made about.
 */

import {
  PolicyError,
  assertPathSyntax,
  canonicalize,
  findPlaceholders,
  fingerprintOf,
  readPath,
  resolveTemplate,
  type JsonValue,
} from './args.js';
import {
  EXPOSURE_VALUES,
  REVERSIBILITY_VALUES,
  describeTargets,
  estimateBlastRadius,
  targetsAtLeast,
  type ActionDescriptor,
  type BlastRadius,
  type Exposure,
  type Reversibility,
} from './blast.js';

export type Outcome = 'allow' | 'confirm' | 'deny';

const OUTCOME_RANK: Record<Outcome, number> = { allow: 0, confirm: 1, deny: 2 };
const OUTCOME_VALUES: readonly Outcome[] = ['allow', 'confirm', 'deny'];
const ACTION_NAME = /^[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*$/;

const badConfig = (message: string): PolicyError => new PolicyError(message, 'badConfig');

export interface RuleCondition {
  readonly targetsAtLeast?: number;
  readonly targetsUnbounded?: boolean;
  readonly targetsUnknown?: boolean;
  readonly reversibilityIn?: readonly Reversibility[];
  readonly exposureIn?: readonly Exposure[];
  readonly amountAtLeast?: number;
  readonly argEquals?: ReadonlyArray<{ readonly path: string; readonly value: JsonValue }>;
  readonly argExists?: readonly string[];
}

export interface Rule {
  readonly id: string;
  /** Patterns: an exact action, a "prefix.*" family, or "*" for everything. */
  readonly actions: readonly string[];
  readonly when?: RuleCondition;
  readonly outcome: Outcome;
  /** Shown to whoever has to approve. Written for a person, not a log grep. */
  readonly reason: string;
  readonly priority?: number;
}

export interface PolicyConfig {
  readonly actions: readonly ActionDescriptor[];
  readonly rules: readonly Rule[];
  /** Applied when no rule matches. Required, because a silent default is a policy. */
  readonly defaultOutcome: Outcome;
  readonly internalDomains?: readonly string[];
  /** Raise an allow to a confirm when the radius could not be bounded. Default true. */
  readonly escalateUnboundedBlastRadius?: boolean;
}

export interface MatchedRule {
  readonly id: string;
  readonly outcome: Outcome;
  readonly reason: string;
  readonly priority: number;
}

export interface Decision {
  readonly action: string;
  readonly fingerprint: string;
  readonly policyId: string;
  readonly outcome: Outcome;
  readonly requiresHuman: boolean;
  readonly reason: string;
  /** The rule cited as the reason, or null when the default or an escalation applied. */
  readonly decisiveRuleId: string | null;
  /** Every rule that matched, not only the decisive one. */
  readonly matched: readonly MatchedRule[];
  readonly blastRadius: BlastRadius;
  /** True when an allow was raised because the radius could not be bounded. */
  readonly escalated: boolean;
}

export interface Approval {
  readonly action: string;
  readonly fingerprint: string;
  readonly policyId: string;
  readonly approver: string;
  /** The rule ids the approver was shown. */
  readonly acknowledged: readonly string[];
}

export interface CertifyOptions {
  /**
   * Tokens the caller certifies are literal content rather than an unresolved
   * placeholder, listed exactly. There is no blanket switch on purpose: a
   * boolean that turns the check off gets set once during a debugging session
   * and never unset.
   */
  readonly literalPlaceholders?: readonly string[];
}

/**
 * An action whose arguments have been checked for leftover template syntax and
 * fingerprinted. Constructing one always runs both, so a value of this type
 * cannot be a template that slipped through.
 */
export class ResolvedAction {
  readonly action: string;
  readonly args: JsonValue;
  readonly fingerprint: string;

  constructor(action: string, args: JsonValue, options: CertifyOptions = {}) {
    if (typeof action !== 'string' || action.trim().length === 0) {
      throw new PolicyError(`An action name is required and must be a non-empty string, but ${JSON.stringify(action)} was given. Without a name there is no descriptor to look up and no rule can apply, so the call would be judged against nothing at all.`, 'badArgs');
    }

    const allowed = new Set(options.literalPlaceholders ?? []);
    const sites = findPlaceholders(args, '$').filter((site) => !allowed.has(site.token));
    if (sites.length > 0) {
      const listed = sites.map((site) => `${site.token} at ${site.path}`).join(', ');
      throw new PolicyError(`The arguments for ${JSON.stringify(action)} still contain template syntax: ${listed}. Deciding now would judge the placeholder text instead of the value that will be sent, and placeholder text matches no recipient, no amount and no target, so every rule written to catch those returns nothing and the action is allowed. Interpolate first, for example with policy.resolve, or if ${sites[0]!.token} is genuinely literal content then list it in literalPlaceholders.`, 'unresolvedPlaceholder');
    }

    this.action = action;
    this.args = args;
    // canonicalize throws on anything with no stable JSON form, so a
    // ResolvedAction that exists is one that can be compared later.
    this.fingerprint = fingerprintOf(action, args);
  }
}

interface CompiledRule extends Rule {
  readonly priority: number;
  readonly when: RuleCondition;
}

export class Policy {
  private readonly descriptors: Map<string, ActionDescriptor>;
  private readonly rules: readonly CompiledRule[];
  private readonly internalDomains: ReadonlySet<string>;
  private readonly defaultOutcome: Outcome;
  private readonly escalate: boolean;
  readonly policyId: string;

  constructor(config: PolicyConfig) {
    if (!Array.isArray(config.actions) || config.actions.length === 0) {
      throw badConfig(`A policy needs at least one action descriptor, supplied as an array. Without one every call lands on the unknown action path, and a policy that rejects everything is no more useful than one that allows everything.`);
    }
    if (!Array.isArray(config.rules)) {
      // A record keyed by rule id is the tempting shape and it is unsafe:
      // Object.keys hoists integer-like keys ahead of string keys in ascending
      // numeric order however they were written, and a repeated key silently
      // discards a rule instead of reporting it.
      throw badConfig(`Rules must be an array, but a ${config.rules === null ? 'null' : typeof config.rules} was given. A record keyed by rule id looks equivalent and is not: JavaScript enumerates integer-like keys first and in ascending numeric order regardless of how they were written, and a repeated key drops a rule with no error at all. Convert the rules to an array whose contents you control, for example with Object.values sorted the way you intend.`);
    }
    if (!OUTCOME_VALUES.includes(config.defaultOutcome)) {
      throw badConfig(`defaultOutcome must be one of ${OUTCOME_VALUES.join(', ')}, but ${JSON.stringify(config.defaultOutcome)} was given. It is required rather than defaulted because what happens to an action nobody wrote a rule for is the most consequential line in any policy, and it should be written down.`);
    }

    this.descriptors = new Map();
    for (const d of config.actions) {
      if (!ACTION_NAME.test(d.action)) {
        throw badConfig(`The action name ${JSON.stringify(d.action)} is not usable. Names are dot separated words such as "email.send". Rule patterns match on those dots, so a name that does not follow the shape cannot be targeted by a family pattern and would only ever be caught by the default.`);
      }
      if (this.descriptors.has(d.action)) {
        throw badConfig(`The action ${JSON.stringify(d.action)} is declared twice. One descriptor would win and the other would have no effect, and which one wins depends on array order rather than on anything you decided. Remove the duplicate.`);
      }
      if (!REVERSIBILITY_VALUES.includes(d.reversibility)) {
        throw badConfig(`The action ${JSON.stringify(d.action)} declares reversibility ${JSON.stringify(d.reversibility)}, which is not one of ${REVERSIBILITY_VALUES.join(', ')}. Every action has to state whether it can be undone, because that is what separates a call worth confirming from a call worth logging.`);
      }
      if (d.exposure !== undefined && !EXPOSURE_VALUES.includes(d.exposure)) {
        throw badConfig(`The action ${JSON.stringify(d.action)} declares exposure ${JSON.stringify(d.exposure)}, which is not one of ${EXPOSURE_VALUES.join(', ')}.`);
      }
      for (const group of ['targetPaths', 'selectorPaths', 'audiencePaths', 'amountPaths'] as const) {
        for (const path of d[group] ?? []) assertPathSyntax(path, `${group} of action ${JSON.stringify(d.action)}`);
      }
      this.descriptors.set(d.action, d);
    }

    const seen = new Set<string>();
    const compiled: CompiledRule[] = [];
    for (const rule of config.rules) {
      if (typeof rule.id !== 'string' || rule.id.trim().length === 0) {
        throw badConfig(`Every rule needs a non-empty id, but one rule has ${JSON.stringify(rule.id)}. Ids are what a decision cites, what an approval records, and the final tiebreak between rules of equal priority, so an unnamed rule makes the citation unstable.`);
      }
      if (seen.has(rule.id)) {
        throw badConfig(`The rule id ${JSON.stringify(rule.id)} is used twice. Ids break ties between rules of equal priority, so two rules sharing one leaves the cited reason dependent on array order, and an approval recording that id would not say which rule was shown to the approver.`);
      }
      seen.add(rule.id);
      if (!OUTCOME_VALUES.includes(rule.outcome)) {
        throw badConfig(`Rule ${JSON.stringify(rule.id)} has outcome ${JSON.stringify(rule.outcome)}, which is not one of ${OUTCOME_VALUES.join(', ')}.`);
      }
      if (typeof rule.reason !== 'string' || rule.reason.trim().length === 0) {
        throw badConfig(`Rule ${JSON.stringify(rule.id)} has no reason. The reason is what a person reads when they are asked to approve something, and an approval prompt with no explanation gets approved on reflex.`);
      }
      if (rule.priority !== undefined && !Number.isInteger(rule.priority)) {
        throw badConfig(`Rule ${JSON.stringify(rule.id)} has priority ${JSON.stringify(rule.priority)}, which is not an integer. Priorities are compared exactly, and a fractional or non-numeric priority orders unpredictably against the rest.`);
      }
      if (!Array.isArray(rule.actions) || rule.actions.length === 0) {
        throw badConfig(`Rule ${JSON.stringify(rule.id)} must list at least one action pattern. A rule that targets nothing never fires, and a rule that never fires reads in review as protection that is not there.`);
      }

      let reach = 0;
      for (const pattern of rule.actions) {
        assertPattern(rule.id, pattern);
        for (const action of this.descriptors.keys()) if (matchesPattern(pattern, action)) reach++;
      }
      if (reach === 0) {
        throw badConfig(`Rule ${JSON.stringify(rule.id)} matches none of the declared actions. Usually that is a typo in a pattern, and the effect of a typo is a rule that appears in the policy, reads as if it protects something, and silently never runs. Fix the pattern, or declare the action it refers to.`);
      }

      compiled.push({ ...rule, priority: rule.priority ?? 0, when: validateCondition(rule) });
    }

    // Priority descending, then id ascending: a total order that does not
    // depend on the order the rules arrived in, which is the entire point.
    compiled.sort((a, b) => b.priority - a.priority || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

    this.rules = compiled;
    this.defaultOutcome = config.defaultOutcome;
    this.escalate = config.escalateUnboundedBlastRadius ?? true;
    this.internalDomains = new Set((config.internalDomains ?? []).map((d) => d.trim().toLowerCase()));
    this.policyId = fingerprintOf('policy', policyShape(config, compiled));
  }

  /** Interpolate a plan template and certify the result in one step. */
  resolve(action: string, template: JsonValue, bindings: Record<string, JsonValue>): ResolvedAction {
    this.descriptorFor(action);
    return new ResolvedAction(action, resolveTemplate(template, bindings));
  }

  /** Certify arguments that were interpolated somewhere else. */
  certify(action: string, args: JsonValue, options: CertifyOptions = {}): ResolvedAction {
    this.descriptorFor(action);
    return new ResolvedAction(action, args, options);
  }

  decide(resolved: ResolvedAction): Decision {
    if (!(resolved instanceof ResolvedAction)) {
      throw new PolicyError(`decide requires a ResolvedAction. A bare argument object would skip the check for leftover template syntax and the fingerprint that binds the decision to those arguments, which are the two things keeping the decision about the call that actually runs. Build one with policy.resolve or policy.certify.`, 'badArgs');
    }

    const descriptor = this.descriptorFor(resolved.action);
    const blastRadius = estimateBlastRadius(descriptor, resolved.args, this.internalDomains);

    const matched: MatchedRule[] = [];
    for (const rule of this.rules) {
      if (!rule.actions.some((pattern) => matchesPattern(pattern, resolved.action))) continue;
      if (!conditionHolds(rule.when, blastRadius, resolved.args)) continue;
      matched.push({ id: rule.id, outcome: rule.outcome, reason: rule.reason, priority: rule.priority });
    }

    // Severity is a lattice and the combination is a maximum, so the result is
    // the same whatever order the matches arrived in. A deny anywhere in the
    // set denies, and no allow can cancel it.
    let outcome =
      matched.length === 0
        ? this.defaultOutcome
        : matched.reduce<Outcome>((worst, m) => (OUTCOME_RANK[m.outcome] > OUTCOME_RANK[worst] ? m.outcome : worst), 'allow');

    const decisive = matched.find((m) => m.outcome === outcome) ?? null;
    let reason = decisive?.reason ?? `No rule matched ${resolved.action}, so the policy default of ${outcome} applies.`;

    let escalated = false;
    if (this.escalate && outcome === 'allow' && blastRadius.targets.kind !== 'exact') {
      // An allow granted over a radius nobody could bound is an allow granted
      // on the strength of a measurement that was never taken.
      outcome = 'confirm';
      escalated = true;
      reason = `Raised to confirm: the rules allow ${resolved.action}, but the call reaches ${describeTargets(blastRadius.targets)}. ${blastRadius.notes[0] ?? ''}`.trim();
    }

    return {
      action: resolved.action,
      fingerprint: resolved.fingerprint,
      policyId: this.policyId,
      outcome,
      requiresHuman: outcome === 'confirm',
      reason,
      decisiveRuleId: escalated ? null : decisive?.id ?? null,
      matched,
      blastRadius,
      escalated,
    };
  }

  /** Record a human decision, bound to the exact arguments they were shown. */
  approve(decision: Decision, approver: string): Approval {
    if (typeof approver !== 'string' || approver.trim().length === 0) {
      throw new PolicyError(`An approval needs an approver, but ${JSON.stringify(approver)} was given. An unattributed approval cannot be audited afterwards, which is most of the reason for collecting one.`, 'badArgs');
    }
    if (decision.policyId !== this.policyId) {
      throw new PolicyError(`That decision came from a different policy (${decision.policyId} rather than ${this.policyId}). Approving it here would attach a human signature to a rule set that was not the one evaluated. Re-decide with this policy first.`, 'approvalMismatch');
    }
    if (decision.outcome === 'deny') {
      throw new PolicyError(`The decision for ${decision.action} is deny, and a denial is not something an approval can lift: ${decision.reason} If this action should be possible, change the rule that denies it rather than approving around it.`, 'denied');
    }
    if (decision.outcome === 'allow') {
      throw new PolicyError(`The decision for ${decision.action} is allow, so there is nothing to approve. Collecting a signature on an allowed action trains approvers to sign without reading, and it hides the fact that no rule asked for a human here. Pass the decision straight to assertExecutable.`, 'badArgs');
    }
    return {
      action: decision.action,
      fingerprint: decision.fingerprint,
      policyId: decision.policyId,
      approver,
      acknowledged: decision.matched.map((m) => m.id),
    };
  }

  /**
   * The last gate, called with the arguments that are about to be sent.
   *
   * This is where a re-planned retry is caught. Deciding and executing are
   * different moments; anything can happen in between, and the most common
   * anything is a failure followed by a fresh plan with different arguments.
   */
  assertExecutable(decision: Decision, action: string, args: JsonValue, approval?: Approval): void {
    if (decision.policyId !== this.policyId) {
      throw new PolicyError(`That decision came from a different policy (${decision.policyId} rather than ${this.policyId}), so it says nothing about what the current rules would do with this call. Re-decide with this policy.`, 'approvalMismatch');
    }
    if (decision.action !== action) {
      throw new PolicyError(`The decision covers ${JSON.stringify(decision.action)} but ${JSON.stringify(action)} is about to run. A decision is about one action, and carrying it across to another is how an approval for sending a draft becomes an approval for dropping a table. Decide again for ${JSON.stringify(action)}.`, 'argsChanged');
    }

    const fingerprint = fingerprintOf(action, args);
    if (fingerprint !== decision.fingerprint) {
      const templated = findPlaceholders(args, '$');
      const extra =
        templated.length > 0
          ? ` The arguments about to be sent still contain the template token ${templated[0]!.token}, so this looks like the pre-interpolation snapshot rather than the resolved one.`
          : ` This is what a retry after a failed call looks like: the agent re-planned, the arguments changed, and the decision in hand describes a request that no longer exists.`;
      throw new PolicyError(`The arguments for ${JSON.stringify(action)} are not the ones this decision was made about (${fingerprint} rather than ${decision.fingerprint}).${extra} Run decide again on the current arguments, and collect a fresh approval if it asks for one.`, 'argsChanged');
    }

    if (decision.outcome === 'deny') {
      throw new PolicyError(`${JSON.stringify(action)} is denied by this policy: ${decision.reason} It would have reached ${describeTargets(decision.blastRadius.targets)}.`, 'denied');
    }

    if (decision.outcome === 'confirm') {
      if (approval === undefined) {
        throw new PolicyError(`${JSON.stringify(action)} needs a human before it runs: ${decision.reason} It reaches ${describeTargets(decision.blastRadius.targets)}, it is ${decision.blastRadius.reversibility}, and its exposure is ${decision.blastRadius.exposure}. Show that to a person, call policy.approve with this decision, and pass the approval here.`, 'approvalRequired');
      }
      if (approval.policyId !== this.policyId || approval.action !== action) {
        throw new PolicyError(`The approval on hand is for ${JSON.stringify(approval.action)} under policy ${approval.policyId}, not for ${JSON.stringify(action)} under ${this.policyId}. Approvals do not transfer between actions or between rule sets.`, 'approvalMismatch');
      }
      if (approval.fingerprint !== fingerprint) {
        throw new PolicyError(`The approval by ${JSON.stringify(approval.approver)} covers a different set of arguments (${approval.fingerprint} rather than ${fingerprint}). Whatever was on the confirmation screen is not what is about to be sent, so the signature does not apply to it. Decide again, and ask again.`, 'approvalMismatch');
      }
    }
  }

  private descriptorFor(action: string): ActionDescriptor {
    const descriptor = this.descriptors.get(action);
    if (descriptor === undefined) {
      throw new PolicyError(`The action ${JSON.stringify(action)} is not declared in this policy. An undeclared action has no reversibility, no target paths and no audience paths, so its blast radius would come out as nothing and every rule written in terms of it would sit idle. Add a descriptor for it, even one that only states how reversible it is.`, 'unknownAction');
    }
    return descriptor;
  }
}

export function compilePolicy(config: PolicyConfig): Policy {
  return new Policy(config);
}

function assertPattern(ruleId: string, pattern: string): void {
  if (pattern === '*') return;
  if (pattern.endsWith('.*') ? ACTION_NAME.test(pattern.slice(0, -2)) : ACTION_NAME.test(pattern)) return;
  throw badConfig(`Rule ${JSON.stringify(ruleId)} uses the action pattern ${JSON.stringify(pattern)}, which is not supported. A pattern is an exact name such as "email.send", a family such as "db.*", or "*" for everything. Partial wildcards such as "em*il" are rejected because two people reading one disagree about what it covers, and a rule nobody can read is a rule nobody maintains.`);
}

export function matchesPattern(pattern: string, action: string): boolean {
  if (pattern === '*') return true;
  // "db.*" covers "db.rows.delete" but not "database.drop": the dot belongs to
  // the prefix, so a family cannot leak into a differently named neighbour.
  if (pattern.endsWith('.*')) return action.startsWith(pattern.slice(0, -1));
  return pattern === action;
}

function validateCondition(rule: Rule): RuleCondition {
  const when = rule.when ?? {};
  const id = JSON.stringify(rule.id);

  if (when.targetsAtLeast !== undefined && (!Number.isInteger(when.targetsAtLeast) || when.targetsAtLeast < 0)) {
    throw badConfig(`Rule ${id} sets targetsAtLeast to ${JSON.stringify(when.targetsAtLeast)}, which is not a non-negative integer. Target counts are whole numbers, and a threshold no count can reach makes the rule inert.`);
  }
  if (when.amountAtLeast !== undefined && !Number.isFinite(when.amountAtLeast)) {
    throw badConfig(`Rule ${id} sets amountAtLeast to ${JSON.stringify(when.amountAtLeast)}, which is not a finite number. Every comparison against it would be false, so the rule would never fire and the limit it describes would not exist.`);
  }
  for (const value of when.reversibilityIn ?? []) {
    if (!REVERSIBILITY_VALUES.includes(value)) throw badConfig(`Rule ${id} lists reversibility ${JSON.stringify(value)}, which is not one of ${REVERSIBILITY_VALUES.join(', ')}.`);
  }
  for (const value of when.exposureIn ?? []) {
    if (!EXPOSURE_VALUES.includes(value)) throw badConfig(`Rule ${id} lists exposure ${JSON.stringify(value)}, which is not one of ${EXPOSURE_VALUES.join(', ')}.`);
  }
  for (const path of when.argExists ?? []) assertPathSyntax(path, `argExists of rule ${id}`);
  for (const clause of when.argEquals ?? []) {
    assertPathSyntax(clause.path, `argEquals of rule ${id}`);
    canonicalize(clause.value, `the argEquals value for "${clause.path}" in rule ${id}`);
  }
  return when;
}

function conditionHolds(when: RuleCondition, blast: BlastRadius, args: JsonValue): boolean {
  if (when.targetsAtLeast !== undefined && !targetsAtLeast(blast.targets, when.targetsAtLeast)) return false;
  // An explicit false is a condition too: the rule holds only when the targets are not of that kind.
  if (when.targetsUnbounded !== undefined && (blast.targets.kind === 'unbounded') !== when.targetsUnbounded) return false;
  if (when.targetsUnknown !== undefined && (blast.targets.kind === 'unknown') !== when.targetsUnknown) return false;
  if (when.reversibilityIn !== undefined && !when.reversibilityIn.includes(blast.reversibility)) return false;
  if (when.exposureIn !== undefined && !when.exposureIn.includes(blast.exposure)) return false;
  if (when.amountAtLeast !== undefined && (blast.amount === null || blast.amount < when.amountAtLeast)) return false;
  for (const path of when.argExists ?? []) if (!readPath(args, path).found) return false;
  for (const clause of when.argEquals ?? []) {
    const hit = readPath(args, clause.path);
    // Structural equality through the canonical encoding, so key order in the
    // arguments cannot decide whether a rule fires.
    if (!hit.found || canonicalize(hit.value, clause.path) !== canonicalize(clause.value, clause.path)) return false;
  }
  return true;
}

/**
 * A JSON shape of the compiled policy, fingerprinted so a decision and an
 * approval both carry the identity of the rule set that produced them. Fields
 * are listed explicitly rather than spread: an explicitly-undefined property in
 * a caller's condition object would otherwise reach canonicalize and fail the
 * compile with an error about entirely the wrong thing.
 */
function policyShape(config: PolicyConfig, rules: readonly CompiledRule[]): JsonValue {
  return {
    defaultOutcome: config.defaultOutcome,
    escalate: config.escalateUnboundedBlastRadius ?? true,
    internalDomains: [...(config.internalDomains ?? [])].map((d) => d.trim().toLowerCase()).sort(),
    actions: config.actions
      .map((d) => ({
        action: d.action,
        reversibility: d.reversibility,
        exposure: d.exposure ?? 'internal',
        targetPaths: [...(d.targetPaths ?? [])],
        selectorPaths: [...(d.selectorPaths ?? [])],
        audiencePaths: [...(d.audiencePaths ?? [])],
        amountPaths: [...(d.amountPaths ?? [])],
      }))
      .sort((a, b) => (a.action < b.action ? -1 : 1)),
    rules: rules.map((rule) => ({
      id: rule.id,
      actions: [...rule.actions],
      outcome: rule.outcome,
      priority: rule.priority,
      when: {
        targetsAtLeast: rule.when.targetsAtLeast ?? null,
        // Unset stays false so existing fingerprints do not move; an explicit false gets its own value.
        targetsUnbounded: rule.when.targetsUnbounded === false ? 'excluded' : rule.when.targetsUnbounded === true,
        targetsUnknown: rule.when.targetsUnknown === false ? 'excluded' : rule.when.targetsUnknown === true,
        reversibilityIn: [...(rule.when.reversibilityIn ?? [])],
        exposureIn: [...(rule.when.exposureIn ?? [])],
        amountAtLeast: rule.when.amountAtLeast ?? null,
        argExists: [...(rule.when.argExists ?? [])],
        argEquals: (rule.when.argEquals ?? []).map((c) => ({ path: c.path, value: c.value })),
      },
    })),
  } as JsonValue;
}
