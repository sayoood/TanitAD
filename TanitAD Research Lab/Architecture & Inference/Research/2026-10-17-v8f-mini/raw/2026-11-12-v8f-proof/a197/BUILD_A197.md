# a197 build: `--o-speed-feat-clamp` (O's ego-speed feature bound), branch tip and ADD194 run tree

This report follows the build agent's NOTES.md (landed beside it) and records the checks run after the agent stopped.

## What it is
`--o-speed-feat-clamp X` (m/s, default None = off). On every row where v > X, O's ego-conditioning features are rebuilt from min(v, X), using the a196 inference hook's arithmetic, inside `V8FMini.run_o`. The bound applies at training and at inference, and the checkpoint's cfg records it. P10's prior, S's and T's ego tokens and the executor are untouched.

## Change after the agent: the evaluator is left unchanged
* The agent's patch also added a header key to `stack/scripts/v8f_t1_eval.py`.
* Four scripts pin that tool's sha256 (61e140edb9da...): `v8f_t1_speedsub.py`, `v8f_speedsub_t1_pin.py`, `v8f_speedsub_t1_fit.py` and `test_v8f_speedsub_t1_pin.py`. The edit therefore turned 28 `test_v8f_t1_speedsub` tests from pass to error or fail (MEASURED, `compare3.log`).
* The header edit was dropped (`edit_drop_evalhdr.py`). The tool is byte-identical to the base, and the checkpoint's cfg is the record of the bound. The new test now asserts that the header is unchanged.

## Branch tip (base 171293b4; the patched files are unchanged up to 483dbe5f)
Patch: `PATCH_TIP.diff`. Touched:
* `v8f_mini.py`, `v8f_mini_train.py`;
* the field pins in `test_v8f_flat.py` and `test_v8f_oacc.py`;
* new: `test_v8f_o_speed_clamp.py` (19 tests) and `v8f_mini_tip_snapshot_ospeed.txt`.

MEASURED, CPU, the 44 test files that import the three modules:
| run | passed | failed | errors | skipped |
|---|---|---|---|---|
| before (base, `suite_before.log`) | 1776 | 96 | 27 | 600 |
| after, eval edit kept (`suite_after3.log`) | 1788 | 94 | 36 | 600 |

After the eval edit was dropped, five files were re-run (`suite_fix.log`): the new file, `test_v8f_t1_speedsub`, `test_v8f_speedsub_t1_pin`, `test_v8f_speedavg` and `test_v8f_window_start`.
* Result: **232 passed, 1 failed, 1 skipped**.
* The one failure, `test_v8f_window_start::test_default_model_is_the_saved_pre_amendment_model_bit_for_bit`, also fails on the base. It is the stale field-set pin named in NOTES.md.
* Against `junit_before.xml` (`compare_fix.log`): **no test moved from pass to fail or error**. 21 tests in speedavg and window_start moved from fail or error to pass. HYPOTHESIS: run order or the environment; not diagnosed.
* 71 test ids appear only in this run: the 19 new tests, plus the 52 of `test_v8f_speedsub_t1_pin`, which was not in the 44-file list. All 52 passed with the tool at its pinned sha256.

## ADD194 run tree (3e264bbf; not an ancestor of the tip)
* The ADD194 parents were trained at 3e264bbf (the stop-aux side branch). So that ADD197 changes nothing but the bound, the same change was three-way merged onto 3e264bbf's files.
* Tool: `git merge-file` (3e264bbf, tip, patched tip). There were 11 conflicts, all from two additions at the same place. `resolve_3e.py` keeps both sides. Three cases needed more than that:
  * the `make_config` keyword list was joined;
  * the second probe got its own `try`;
  * the checkpoint cfg line calls `M.ckpt_cfg`, whose filter keeps 3e264bbf's STOPAUX rule as well.
* `test_v8f_stopaux.py`'s key-set test re-implemented the old inline filter. It now reads `M.ckpt_cfg` (`edit_stopaux_3e.py`).
* Patch: `PATCH_3E.diff`. The patched sha256s are `v8f_mini_train.py` 2f6ec80625d6fa89... and `v8f_mini.py` 72ace5a4d1693517...

MEASURED, CPU, the same 5 files: flat, oacc, launch_intent, stopaux, stopbal.
| tree | passed | failed | skipped |
|---|---|---|---|
| 3e264bbf unpatched (`suite_t3eb.log`) | 259 | 6 | 214 |
| 3e264bbf + bound, with the new test file (`suite_t3e2.log`) | 274 | 10 | 214 |

* The same 6 tests fail on both trees: 3 in flat and 3 in oacc. They load saved tip-era modules, which carry fields 3e264bbf lacks, and one needs an hblend file absent from this export.
* The other 4 failures are new-file tests that pin the tip's key set (`goal_pos_weight_stop`, `lon_class_weight_stop`). They cannot hold on 3e264bbf by construction.
* The new file's other 15 tests pass on 3e264bbf. Among them are the reach test, the mutation-backed refusal, the a196 cross-check and the G-DVB and G-LIVE refusals.

## Not verified
* GPU and bf16.
* A real-data trainer smoke.
* The box-2 tree's sha256 against 3e264bbf, which must be checked before the overlay.
* The flat and oacc saved-module failures on 3e264bbf are pre-existing and were not diagnosed further.
