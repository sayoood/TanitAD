# FIXES_S3 -- every check that refuses R10-RL, and every fix still needed (mirror commit `ed4b13e1`; line numbers of that commit)

## A. Reader `r10_read.py` (`FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-07-r10-arm-read/code/`) -- would refuse R10-RL

| # | where | refusal | smallest pre-data fix |
|---|---|---|---|
| A1 | `r10_read.py:517-519` (`ARMS.get(arm) or S3.ARMS.get(arm)` None -> `R10Refusal "arm ... not encoded"`), `:713` (`--arm choices=sorted(ARMS)+sorted(S3.ARMS)`) | `--arm r10rl` is not a known arm | register an arm entry. DONE at run time in `r10rl_s3_read.py` (adds `S3.ARMS["r10rl"]`; `--help` lists `r10rl`, MEASURED). Permanent form: add the entry to `r10_s3.py:47-59` `ARMS` |
| A2 | `r10_read.py:528-529` | `arm_step != ctrl_step` -> refused. The RL arm is "A1X-C EMA 21,837 + 1,422 RL updates" | pass both as 21,837 (the base step); the tail records and CHECKS `rl_update` 1,422 against `summary.json` and `halt_status.json` (`r10rl_s3_read.py` controls `rl_run_done_at_the_checkpoint_update`). Permanent: an `rl_update` field in the arm entry |
| A3 | `r10_read.py:402-403` (`FINAL_STEP = 24956`, S2 path) | an RL run cannot satisfy `done and final_step == 24956` | NOT reached: an S3-style arm skips `run_record` (`:515-690` returns at the `carm.get("s3")` branch) |
| A4 | `r10_s3.py:111-131` `check_run_finished`, `:98-108` `stop_plan`, `:135-147` `load_run` (needs `config.json` argv `--stop-at-step`; RL run is `--steps 1422`, no stop-at-step) | refused by name | NOT reached: the wrapper replaces `finish_read` (`:211`), which is the only caller (`run_record_s3` -> `load_run`). The RL tail checks `halt_status.json` halted false, `summary.json` done + final_step 1422, `zerograd_gate` PASS, `DOSE.json` present |
| A5 | `r10_s3.py:211-252` `finish_read` returns `outcome "BESIDE-ONLY"`, no `lever_pass` | the card's LEVER-PASS is never computed for an S3 arm | the wrapper's tail computes `RR.lever_pass` + `metric_guard` + `cap_guard` (same functions as the S2 arms, `r10_read.py:~575-590`) and PASS = stage-2 OFFLINE-PASS and LEVER-PASS (card sec. 7) |
| A6 | `r10_read.py:~556-560` control `read_step_is_A1XC_read_step`, `:551` `F_inf` record | read with A2's mapping both read 21,837 = chosen step: pass | none (same F_inf record as R10-H: `results/navtest_r10s3h_s0_2026-12-20/F_INF_A1XC_THOR.json` shape; re-measured by phase `f_inf`) |
| A7 | `r10_read.py:462-497` `families_block` file name `families_<ARM.upper()>_minus_A1XC_<seed>.json` | missing file -> families "NOT COMPUTED", `presentable` false | `run_read_r10rl.sh` phase `families` writes `families_R10RL_minus_A1XC_R8_LEGAL[_s1].json` |
| A8 | `r10_read.py:~701-728` `--glive-json/--glive-metrics` required unless S3 arm | S3-style arm: optional | none |
| A9 | `r10_s3.py:65-70` `resolve_arm` needs `--train-seed` int | wrapper passes `--train-seed 0` | none |

The card's own reader `stack/scripts/r10rl_read.py` has **no navtest mode**: its inputs are the eight stage-2 dump dirs + `--halt` + `--dose` (`:715-724`) and it prints "PASS needs LEVER-PASS on navtest, which this reader does not read" (`:47`, `:122`). So the navtest read goes through the wrapper above. Permanent fix (post-data-neutral, for the MM to land): move the wrapper's arm entry and tail into `r10_s3.py` / a new `r10_rl_navtest.py` with a test that goes RED when the tail's `lever_pass` call is deleted (a "built, tested, unreachable" check: the wrapper's tail must be proven reached -- not yet done, no data; suggested: a stand-in run with R10-H's seams as "arm", expect `outcome` NO_VERDICT without `--s2-read`).

## B. Thor script `thor_r10rl_s3.sh` -- open items (no code defect found by the dry run)

| # | item | file:line | who |
|---|---|---|---|
| B1 | PI's go for THIS step; the script refuses without `--go-file` | `thor_r10rl_s3.sh` `preflight` (`ZZREFUSE_no_go_file`) | MM / PI |
| B2 | stage 2 must end OFFLINE-PASS; `stage2/read.json` does not exist yet | `preflight` (`ZZREFUSE_stage2_read_missing`, `_not_offline_pass`, `_stage2_alive`) | wait |
| B3 | HYPOTHESIS: `TANITAD_R10_EVAL_RANK=blended` is inert on the plain bridge (no R10 scorer heads). Set because `thor_r10rl_pilot_env.sh` sets it; `refcv10_scorer.py:48,205` | `bridge_env` | EQ-A1XC |
| B4 | HYPOTHESIS: battery dir `$C/batt` + tree `launch_tree_r10rl_d3e50e9a3666` reproduce A1X-C's plans (R10-H's read used a per-tree battery `tp_batt` and `stack/ops/refcv8nt_eval_remap_thor.json`). Discriminated by stage `eq` (A1X-C under this env vs the banked SMOKE20 rows, <= 1e-4 m); on FAIL the control must be re-read on this tree (a new go) | `inner_eq` | EQ-A1XC |
| B5 | HYPOTHESIS: K0/KD cuda controls (`r8ns_cuda_controls.py`) accept the split config/model. Not exercised by a dry run | `roll` | stage `smoke` |
| B6 | config choice: `bridge_config_r10rl_split.json` (211-token argv, loads the split ckpt, `split_load_test` PASS per `D-R10RL-THORWIRE-1`) vs the run's own `config.json` (280 argv incl. training joins, sha `6c8d003d...`) which stage 2's RL dump passes as `--config`. Same model by construction; if they differ in a bridge-visible lever the stage-2 and stage-3 builds differ. Not read: `diff` of the two arg lists | `CFG` | MM (cheap CPU check) |
| B7 | `$C/batt`, `$R/overlay_scipy` on `PYTHONPATH` ordering as `x2x3_env.sh`; the pilot env deliberately has NO scipy overlay (label workers) -- the bridge roll has no label workers, kept as the A1X-C read | `bridge_env` | none |
| B8 | families STRATEGIC + distance keeping UNAVAILABLE on this bridge; closing needs a navtest `--family-inputs` probe (~4.9 h GPU ESTIMATED) | RUNBOOK sec. 6 | PI decision (GPU) |
| B9 | the first line of `FIXES` A5 permanent fix + test (reachability of the tail) | `r10rl_s3_read.py:rl_tail` | MM |
