# REPORT_B - G-EVAL in the capture preflight (MM 2026-12-08)

**Result: G-EVAL cannot be judged faithfully at bind time without the gate's smoke. Stopped at a written design (a valid result per the brief). No deliverable code changed; baseline preflight/tests untouched. The three-control run was therefore not executed for G-EVAL.**

## Record source (file:line, tree 1fd86c8c; c030884d identical here)
* `eval_identity` (launch_gate.py:10522) takes its run record from `latest_smoke_config(ctx)` (:10372, `<out_dir>/smoke/*/config.json`) or `ctx.options["eval_stamps"]` (:10539); with neither it returns "G-EVAL needs the launch's own run record" (:10553).
* `train()` writes config.json only at refc_v3_train.py:11958 (and :12022+), after the data build. The capture stop is the first data call (:10695, `refuse_eval_clips_in_train`), so it never exists at capture.
* The record is not just argv. refcv7_loader.py:508-512 raises SystemExit if `config.tac_goal_stats.pos_weight/census` is absent (R10-SCR has `--w-tac-v6 1.0`); :979 needs `agent_join_stats.train.agent_pad`. These are train-split, data-derived values. A synthetic record would be fabricated, and `stamps_written_for` (:10459) compares record argv to the smoke-rule argv.
* After the identity checks, eval_identity builds a real eval dataset and forwards a real batch (L.build_eval_dataset, :10620ff; 23,772 windows in the 1fd86c8c evidence) from `--eval-cache`/`--eval-labels`. None of that data is on the dev box. A crash there replaces `reasons` (job_model :10150), so the `_w_*` rows could not be read out without frame-introspection hacks, i.e. re-implementing the judgement.
* Other needs: `eval_loader` option (cmd_run :13017; absent in the preflight ctx), `eval_kit`/`REFCV6_KIT` (:10308), remap overrides (:10311). CPU-safe, but all moot.

## Measured (dev box, CPU, real model, c030884d, one build, ~43 s each, free commit 6.1 GB)
`job_model(ctx,["G-DVB","G-EVAL"])` with the current preflight ctx: G-DVB PASS; G-EVAL FAIL "GateError: eval loader . not found" (option unset). With `eval_loader` set: G-EVAL FAIL "needs the launch's own run record". So no G-EVAL control (PASS / `_w_r10` FAIL) is reachable. 1fd86c8c and b2f076ce were not built (nothing to discriminate).

## Design that would work
1. Cheapest: a launch_gate change (owned by another change) splitting out the static half of eval_identity (strict load, state_dict, `_w_*` attributes, param_breakdown) as a function taking (T, model, args, stamps) with no dataset; the preflight feeds it stamps from the last banked config.json of the same lineage (A1X-C), tac_goal_stats only.
2. Or a CPU unit test on the tiny rig: trainer-built vs loader-built model attribute parity (`_w_*`), run in the suite. This catches the 1fd86c8c class at test time, not bind time.
3. The gate's own smoke remains the faithful judge.

## Tests / mutant
Not extended: preflight code is unchanged, so there is no G-EVAL parsing, `--path-map`, or mutant to pin. Baseline 10 passed was not re-run.

## Manifest
`C:/Users/Admin/r10_bindpf/REPORT_B.md` only. Probe copies lived in gb/ (deleted).

## Deletions
See bottom.
- C:/Users/Admin/r10_bindpf/gb/ (1.4 GB; exports of c030884d/1fd86c8c/b2f076ce + probe copies). No basetemps created.
