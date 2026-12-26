# HANDOFF -- PRIORSPLIT instrument (H-ST-PRIORSPLIT-1), built 2026-12-06 ~18:30Z

PREREG `next_recov/PREREG_PRIORSPLIT.md` untouched (sha256 e637f496..., checked at every run by `verify_inputs`).

## State
Instrument built, tests green (18 passed with the dev scratch present; 16 passed + 2 live-recheck skips after the scratch was deleted, `pytest_run.log`), dev re-roll controls pass. The FULL run is a detached driver:
`run_priorsplit.cmd` (pid in the hand-back). It waits (poll 60 s, cap 24 h) for `next_recov/dose/run_dose.rc`, gates on free commit >= 8 GiB,
re-rolls T6_s0 and T6_s1 aged (about 8-10 min each, CPU) into `rerun/`, writes `RESULT_PRIORSPLIT.json`, `PRIORSPLIT.done`, `run_priorsplit.rc` (0 read, 2 a control failed -> BLOCKED, 1 run failed),
then deletes `rerun/` by literal path (path and bytes in `DELETIONS.log` here).
Check: `type PRIORSPLIT.done`, `type run_priorsplit.rc`. If it died: read `run_priorsplit.out`; delete a stale `PRIORSPLIT.done` only if it says FAILED, then relaunch with `python F:/TanitAD-scratch/rollhist/deepbank/kit7/launch_wmi.py <the .cmd>`.

## Reading of the prereg (the one place it was not literal -- MM please confirm or amend by an AM)
The prereg's "plan" is `cl` (C1 pins beta 0.946182076837039 on it). `cl` is NOT one plan: it is the 30-step EXECUTED path; knots 10n..10n+9 are the first 10 knots of the plan issued at tick n (n=0,1,2, replan every 10 steps),
mapped to the logged frame at t0 (verified: rebuilt tick by tick it equals `cl` to float noise on all valid windows). "The prior on the same tick, same inputs, put on the plan's knot grid as the dump puts the plan" is therefore applied
tick by tick: prior_track = the same mapping of P_n (tick n's prior knots through tick n's executed pose). beta_prior = statepart4's `beta()` on that track. res_track = plan_track - prior_track = O's residual plus the lead rule's change.
Two facts the prereg did not state: (1) the plan the model issues passes through the lead rule (RR form), so plan != prior + O's residual on ~9-10 % of ticks; the primary keeps the prereg's `res = plan - prior` (rule included) and the split into O-only
and rule-only is reported beside (`beside.O_only_before_rule`). (2) C2 is bit-exact (0.0) only when the re-roll's batch composition equals the banked run's; the full run uses all 1271 windows per seed, i.e. the banked chunks.
Disclosure: before fixing the object I printed betas of the tick-0-only objects on the banked dumps (plan 0.9785, prior 1.0014, O 1.0546; exploration scripts in the session scratchpad); the tick-by-tick object was chosen because it is the one `cl` is made of, not for its value.
Dev read of the primary on the banked dumps (not the run): beta_plan 0.946182, beta_prior 0.9538 [0.8366, 1.0479], G +0.0076 [0.0018, 0.0128], would name UNRESOLVED (lower CI of beta_prior < 0.85). The full run's name is the one that counts.

## Files
`priorsplit.py` (instrument), `priorsplit_roll.py` (read-only re-roll hook: head_o forward hook + TickRecorder wrapper; no tree or pinned tool edited), `test_priorsplit.py`, `run_priorsplit.py/.cmd`, `DEV_RERUN_CHECK.json`.
Known sensitivity: C3 track-level tolerance 1e-5 m is one half float32 ulp at 128-256 m; a plan coordinate above 256 m would need the ulp stated.

## Deleted (own scratch, re-creatable)
see `DELETIONS.log`.
