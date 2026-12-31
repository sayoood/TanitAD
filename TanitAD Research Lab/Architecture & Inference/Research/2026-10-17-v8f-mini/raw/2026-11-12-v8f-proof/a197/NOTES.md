# a197: `--o-speed-feat-clamp` (H-V8F-PROOF-292 training card), patch in a scratch copy

**Base:** `agent/arch-inf-20260803` @ `171293b4d593de435d88e7977f1a4236778a3731` (`ls-remote` = mirror tip). **CONFIRMED (git):**
* `v8f_t1_eval.py` is byte-identical to 3e264bbf (blob 3a516754).
* `v8f_mini.py` (6666ef94 vs 4b974cd1) and `v8f_mini_train.py` (591142ad vs 4e8d4932) are **NOT** identical.
* 3e264bbf is **not an ancestor** of the tip. It lives on `agent/v8f-stopaux-20261112`, and its extra content is the STOPAUX/STOPBAL levers, which are absent on the tip.
* So a196's `m.py:` line numbers are off by about 35 lines on the tip. The hook semantics are unchanged: `run_o` ego token, prior from `b["p10f"]`.

Export: `git -c core.autocrlf=false archive` of `stack/`, `taniteval/**/*.py`, `PREREG_V8F_*.md`, and the small v8f-mini Research Lab files that the tests read (`code/`, 3 `.ref`, orecover, dagger-train, hist/a1, eval-grid/join/kin, p10_yaw).

## Changes (file:line in `tree/`)
`stack/tanitad/models/v8f_mini.py`
* :162 `OSPEED_CFG_FIELDS`
* :235 config field `o_speed_feat_clamp: float | None = None`
* :267-269 validation: None, or finite > 0, not bool
* :295 `clamp_speed_feats(f8, vmax)`: a196 `_ego_clamped` arithmetic verbatim. Float64 recompute of v, v², v·a, v·k, v²k from min(v, X); a, k, a·k kept; `torch.where`, so rows with v ≤ X are bit-identical.
* :307 `ckpt_cfg(cfg)`: records the field only when set (3e264bbf's STOPAUX_CFG_FIELDS precedent). A flag-off checkpoint keeps the tip's key set.
* :857-859 `run_o`: **one line** applies the clamp to O's ego token only. P10 prior, S, T and executor are untouched.
* :1154-1155 `built_levers` reports `o_speed_feat_clamp` only when set.

`stack/scripts/v8f_mini_train.py`
* :112-114 FLAG_CHECKS `"o_speed_feat_clamp": "lever:o_speed_feat_clamp"`
* :168-172 `--o-speed-feat-clamp` (float, default None)
* :332 `make_config`
* :671 `INIT_CKPT_MATCH += ("o_speed_feat_clamp",)`. A bounded checkpoint cannot be fine-tuned unbounded. An unbounded (older) checkpoint may start a bounded run, because the key is absent there.
* :952 `bad_ospeed` (G-DVB)
* :967 `o_speed_clamp_probe` (G-LIVE). It runs on a copy with O's head woken:
  * forced bound at the batch median: every row above it moves and no other row moves;
  * declared bound: rows at or below it are identical;
  * bound above every row reads exactly 0.0, and the P10 prior reads exactly 0.0.
* :1025 wired into `declared_vs_built`
* :2664-2668 probe call (refusal string `ZZDVB-REFUSEDZZ o-speed-clamp`)
* :2699-2700 selfcheck entry, on-only
* :2725-2726 and :2743 run totals plus resume
* :2748 checkpoint `"cfg": M.ckpt_cfg(cfg)`
* :2759-2760 checkpoint totals, on-only
* :2822-2825 loop counter
* :2907-2910 summary keys, on-only

`stack/scripts/v8f_t1_eval.py:566-567`: the header gets `o_speed_feat_clamp` only when the checkpoint's cfg carries it. The model is already built by `V8FMiniConfig(**ck["cfg"])` (:506), as are the other v8f evaluators.

## Gate pins touched, and why
The binding gate for the **v8f-mini** trainer is in-trainer: FLAG_CHECKS, `declared_vs_built`, and the G-LIVE probes. `launch_gate.py` has no profile for `v8f_mini_train.py`. CONFIRMED by grep: its `v8f` profiles are the refc_v3 rung-alpha recipe.

The memory note's five pins are refc_v3-only (CONFIRMED: none of the five files mention v8f_mini):
* `test_declared_vs_built` / `test_r9_e1_bx_arms` REGISTRY count;
* the box/eval attach censuses;
* `REFC_WEIGHT_GATES`.

They are therefore **not** touched.

v8f-mini pins that grep found:
* `tests/test_v8f_flat.py:186,189` (`PRE_FLAT_OFF`, `OFF_ABSENT_FROM_BUILT`) and `tests/test_v8f_oacc.py:248,251` (`PRE_OACC_OFF`, `OFF_ABSENT_FROM_BUILT`): additions-only field pins. Edited to add `o_speed_feat_clamp: None`.
* `dests == set(FLAG_CHECKS)` in 5 test files: satisfied by the new entry.
* `test_v8f_mixo.py:191` and `test_v8f_window_start.py:211`: field-set pins that are already stale on the tip (they lack level/lead). Both FAIL on the unmodified base and were left as is.

## Tests
New: `stack/tests/test_v8f_o_speed_clamp.py` (19 tests) and `stack/tests/v8f_mini_tip_snapshot_ospeed.txt` (base model, sha256 5fd4baea…, = blob 6666ef94).

**MEASURED, CPU:**
* New file in full: **18 passed, 1 failed** (an evaluator-test bug). After the fix, that test passed alone (`-k evaluator`, 1 passed). The whole file was **not** re-run after the fix (blocked, see below).
* **Mutation** (clamp line deleted, `mut/` tree, `mutation.log`): 5 failed, 3 errors, 11 passed.
  * The reach test goes RED: 0 of 16 rows moved against 8 expected.
  * The trainer refuses: `ZZDVB-REFUSEDZZ o-speed-clamp ... 0 of 8 rows above 7.970 m/s moved`.
* **Cross-check against a196** (`xcheck_a196.py`, `xcheck_a196.log`): the model-level bound equals the a196 hook on every tensor output at X = 8.04 / 7.11 / 19.4 (rows moved 16 / 24 / 0 of 32).
* `test_v8f_launch_intent.py` on the patched tree: **36 passed**.

Suite (the 44 test files importing the three modules):
* **BEFORE** (base): 1776 passed, 96 failed, 27 errors, 600 skipped (`suite_before.log`, `junit_before.xml`). The failures are pre-existing in this partial tree. They concentrate in kindx_s1 (49), lora/lora_ar2 (32), window_start (16), speedavg (5), ra1_hjepa (4), mixo (3), and 7 others. **HYPOTHESIS:** missing env files; not diagnosed per test.
* **AFTER: NOT OBTAINED.**
  * Run 1 died with a Windows access violation inside `live_check` backward, in a flag-off launch-intent test (`suite_after_crash139.log`). That file passes 36/36 alone.
  * Run 2 died because C: was full.
  * **Cause: my own pytest basetemps filled C:** (bt_before 10.5 GB, bt_after 6.5 GB, bt_after2 2.4 GB). The permission system denied my deletes.

## Not verified
* The before/after comparison.
* GPU / bf16 autocast.
* A real-data run.
* Thor.
