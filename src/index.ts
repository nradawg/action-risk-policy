/**
 * action-risk-policy: decide which actions need a human, on fully resolved
 * arguments, with blast radius estimation.
 *
 * The whole module is organised around one failure. A policy check is a
 * statement about a specific request, and there are two moments where the
 * request in front of the checker is not the request that will run.
 *
 * Before interpolation, the arguments are still a template. A rule that
 * escalates mail sent outside the company inspects "{{user.email}}", finds no
 * domain it recognises, matches nothing, and the call is allowed. Every rule
 * written in terms of recipients, amounts or targets is inert against
 * placeholder text, so the check does not fail loudly, it passes wrongly.
 *
 * After a retry, the arguments have moved on. The call failed, the agent
 * re-planned, and the arguments it will send now are not the ones that were
 * checked. Any human approval collected in between is attached to a request
 * that no longer exists.
 *
 * So a decision here can only be made about a ResolvedAction, which cannot be
 * constructed while template syntax remains, and it carries the fingerprint of
 * the exact argument snapshot it describes. assertExecutable recomputes that
 * fingerprint at the moment of the call and refuses when it differs.
 *
 *   import { compilePolicy } from 'action-risk-policy';
 *
 *   const policy = compilePolicy({
 *     actions: [
 *       { action: 'email.send', reversibility: 'irreversible',
 *         targetPaths: ['to'], audiencePaths: ['to'] },
 *     ],
 *     rules: [
 *       { id: 'external-mail', actions: ['email.send'],
 *         when: { exposureIn: ['external', 'public'] },
 *         outcome: 'confirm', reason: 'Mail to an address outside the company.' },
 *     ],
 *     defaultOutcome: 'allow',
 *     internalDomains: ['example.com'],
 *   });
 *
 *   const resolved = policy.resolve('email.send', { to: ['{{lead.email}}'] },
 *                                   { lead: { email: 'buyer@acme.test' } });
 *   const decision = policy.decide(resolved);
 *   const approval = decision.requiresHuman ? policy.approve(decision, 'nick') : undefined;
 *   policy.assertExecutable(decision, 'email.send', resolved.args, approval);
 */

export {
  PolicyError,
  canonicalize,
  findPlaceholders,
  fingerprintOf,
  readPath,
  resolveTemplate,
  type JsonValue,
  type PlaceholderSite,
  type PolicyErrorCode,
} from './args.js';

export {
  describeTargets,
  domainOf,
  estimateBlastRadius,
  targetsAtLeast,
  EXPOSURE_VALUES,
  REVERSIBILITY_VALUES,
  type ActionDescriptor,
  type BlastRadius,
  type Exposure,
  type Reversibility,
  type TargetCount,
} from './blast.js';

export {
  Policy,
  ResolvedAction,
  compilePolicy,
  matchesPattern,
  type Approval,
  type CertifyOptions,
  type Decision,
  type MatchedRule,
  type Outcome,
  type PolicyConfig,
  type Rule,
  type RuleCondition,
} from './policy.js';

export {
  assertToolCallExecutable,
  decideToolCalls,
  extractToolCalls,
  normalizeToolCall,
  refusalResult,
  type NormalizedToolCall,
  type ToolCallFormat,
  type ToolCallOptions,
  type ToolCallVerdict,
} from './adapters.js';
