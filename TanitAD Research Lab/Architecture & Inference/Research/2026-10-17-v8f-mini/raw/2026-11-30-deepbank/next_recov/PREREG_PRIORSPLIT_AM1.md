# PREREG_PRIORSPLIT amendment 1 (MM, 2026-12-06): the plan object, written AFTER a development read (disclosed)

Written after the build agent's development read of the primary on the banked dumps (below) and before the full run. Names, bars,
estimator and controls of `PREREG_PRIORSPLIT.md` (sha256 e637f496...) are unchanged.

## What this fixes
The prereg says "at the readout tick". C1 pins the plan to the dumped executed path `cl` (beta 0.946182076837039), and `cl` is not one
tick's plan: its knots 10n..10n+9 come from tick n's plan, n = 0, 1, 2. So the prior is put "in the plan's place" the same way: knots
10n..10n+9 come from tick n's prior `upsample_prior(p30)`, through the same executed-pose mapping. `res = plan - prior`, as written; it
includes the lead rule's edits (about 9-10 % of ticks), and the O-only and rule-only parts are reported beside, naming nothing.
This object follows from C1. It was not chosen for its value.

## Disclosure (MEASURED by the build agent on banked dumps, development only; the full run decides)
* Before the object was fixed: tick-0-only betas, plan 0.9785, prior 1.0014, O-only (no lead rule) 1.0546. Reported beside, names nothing;
  under that object the name could differ, and it is not used.
* After: the primary on the object above, beta_prior 0.9538 [0.837, 1.048], G +0.0076 [0.0018, 0.0128]. Under the fixed order that reads
  UNRESOLVED (lower CI of beta_prior below 0.85). The 0.85 bar stays.
* Dev re-roll of 64 T6_s0 windows: C2 0.0 m, C3 1.85e-6 m, C4 0.0 (`priorsplit/DEV_RERUN_CHECK.json`).
