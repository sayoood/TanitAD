# HANDOFF: E3 final-read orchestrator (hold_r9_e3read), 2026-11-29

**State.** BUILT and tested on synthetic data; NOT landed (staged under `code/`, repo-relative paths), NEVER run on Thor (E3 was at step ~33,000 of 73,280; Thor touched read-only). Mirror tip used: 32032d47. The sealed judge `r9_e3_verdict.py`, its bars and its test are unedited.
Gap trace: `code/TanitAD Research Lab/.../e3/e3read/E3READ_TRACE.md` (18 INPUTS files; per key producer, argv, status, template file:line).

**Estimated Thor GPU (ESTIMATED from the D1 read's ROLL_STATUS, DEV 2,397 windows x 1.98 for all 4,754):** one lock hold ~8.6 h = battery roll x2 arms ~5.4 h + camera-blind x2 seeds ~0.9 h + HOLD dumps x2 ~0.7 h + MAPSEL x4 ~1.6 h. `--extra-arm` adds ~2.7 h. Thor CPU after the lock ~0.5 h (evals ~13 min each). Dev box CPU (S6c-HOLD x4 traces, w12, kbase): tens of minutes each. Disk ~4 GB; Thor `/` had 25 GB free (98 % full).

## Before the done-marker (all CPU, no Thor python)
1. MM lands `code/` (new files only; no existing path edited). Then on the dev box: `git -c core.autocrlf=false archive <C> stack taniteval > overlay.tar` (files changed since launch commit 9b71d987; members must be under `stack/` and `taniteval/`), `git ls-tree -r <C> -- stack taniteval > manifest.txt`; copy both to Thor.
2. On Thor: `bash stack/ops/r9e3_read/r9e3_make_read_tree.sh /home/nvidia/r8ns/r9e3/launch_tree /home/nvidia/r8ns/r9e2/inputs/kit_pkgs overlay.tar manifest.txt <C 40-hex>` (blob check 0/0/0, writes `<tree>.commit`).
3. Dry run (no python): `source r9e3_read_env.thor.sh <C12>; bash $R9E3_TREE/stack/ops/r9e3_read/r9e3_roll.sh --dry`.
4. Decide (E3READ_TRACE section 3): egofloor floor-dump writer (MISSING, blocks W5), MAP-4 band names + `R9E3_DRV_LEVEL`, per-arm P=R gate, kbase (run `r9e3_kbase.py` with the existing REDERIVED table now).

## Launch (after `<run>/summary.json` has "done": true, final_step 73280)
```
source /path/r9e3_read_env.thor.sh <C12>
export R9E3_DRV_LEVEL=<decided> R9E3_FLOOR_DUMP_ROOT=<floor dumps s0,s1>      # optional: R9E3_V72_LABELS, R9E3_OWN_PLANES_R8
nohup setsid bash "$R9E3_TREE/stack/ops/r9e3_read/r9e3_roll.sh" [--extra-arm NAVG=<ckpt>] < /dev/null > "$R9E3_OUT.log" 2>&1 &
```
The roll refuses (exit 6) while E3 is not done / a trainer or compute app is alive / disk < 15 GB. It stops with exit 5 + `$R9E3_OUT/AWAIT_OFFTHOR` after the Thor CPU stages. Then pull `read/`, `E3_{R9,R8}_mapsel/`, `E3_R9_pf/s6_s{0,1}/` to the dev box and run `r9e3_s6c_resume.sh` (pins in its header): S6c-HOLD, compliance, W1/W2, K-BASE, INPUTS, verdict.
Tests (CPU, `CUDA_VISIBLE_DEVICES=-1`, via memgate): `stack/tests/test_r9e3_read.py` 33 passed, `test_r9e3_inputs.py` 38 passed, with the judge test 66 passed + 3 skipped (seal docs not in the export).

## Deletions (my own temp, literal paths)
see the report; nothing of the PI's, no Thor file, no scratchpad file was deleted.

## ⛔ CORRECTION 2026-11-30 (MM 4a3d05, hold_r9_w5_floorclock): the W5 floor is now the CORRECTED-CLOCK table, and the roll builds its dump

* **Supersedes** `R9E3_FLOOR_DUMP_ROOT=<floor dumps s0,s1>` in the Launch block above, and the shipped `/home/nvidia/r8ns/r9e3/floor_dump` (table sha256 99cabded...).
  * That table reproduced REF-1 on the UNSHIFTED pose clock. Its `g` is up to 0.1876 m off a corrected-clock dump, so the reader REFUSED it (`r9e3_floor.py` G_ATOL 1e-4).
  * W5 would have come back incomplete.
* **Now:**
  * The pre-lock input is the TABLE `/home/nvidia/r8ns/r9e3/floor_table/FLOOR_S2_eval139_corrclock.npz`, sha256 `d5bc28ed93c84c65cae474713fc08c08b92fe97273ae81e30652bb67b36eac78`. It is REF-1's ridge, unchanged in method, on the corrected clock: n_train 4,212, DIRECT lambda 0.1, ADE on 4,754 windows 0.2680516 m vs the unshifted 0.2723659.
  * The roll builds the floor DUMP itself from that table and its own R8 dump, right after the R8 roll (`FLOOR-DUMP-DONE`).
  * Do NOT set `R9E3_FLOOR_DUMP_ROOT` to the old dump. Leave it unset: the default is `$R9E3_OUT/floor_dump`.
* The dev-box source of the table is `F:/refcv9_e3/w5_floorclock/FLOOR_S2_eval139_corrclock.npz`. The MM ships it to Thor and verifies the sha256.
* ⚠ Preview, indicative only: D1 vs this floor, DEV 2,397 windows, T1, seeds 0 / 1:
  * `ade_m` +0.0168 / +0.0148, NOT separated better;
  * `LON_speed_mae` +0.030, separated WORSE.
  * W5 is AT RISK for E3; see `H-R9-W5-FLOORCLOCK-1`.


## ⛔ ADDITION 2026-11-30 (MM 4a3d05, hold_r9_w12_clock): W1 / W2 read with `--b-gt-from-a`; the three dev-box inputs

* **Why.** refcv9's S6 dumps are on the CORRECTED pose clock; the registered baseline (refcv8 EMA-48,852 + H2cn) is on the UNSHIFTED one, so `r9_e3_w12.py` REFUSED the pairing (GT `g` up to 0.717 m apart).
  * Decision: `e3/w12clock/DECISION_W12_GT_CLOCK_2026-11-30.md`; register row `H-R9-W12-CLOCK-1`.
* **What `r9e3_s6c_resume.sh` now does.** The w12 step ALWAYS passes `--b-gt-from-a`.
  * The baseline's GT and v0 come from the refcv9 dump; its plan stays the banked `H2CN_DEPLOY8` npz; the window sets must still match exactly; the population mask stays `S6_compliant`.
  * Each w12 row then carries `clock_bias` (baseline rate on a's GT minus on its own GT) and `ci_conservative` (both bounds shifted up by max(0, bias)). The judge reads `ci_conservative` for W1 / W2 and REFUSES a `gt_source "a"` record without it.
* **Dev-box values (set all three; the read cannot start without them):**
  * `R9E3_W12_B_DUMP_ROOT=C:/Users/Admin/refcv8_eval_archive/battery/step48852ema_pf` (holds `s6_s0`, `s6_s1`).
  * `R9E3_W12_B_PLAN_DIR=C:/Users/Admin/w12b_tip/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv8-ship-r8-h2cn-factored/out/arms/h2cn/H2CN_DEPLOY8` (any tree holding that directory).
  * `R9E3_BATTERY_CODE=C:/Users/Admin/w12b_tip/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-15-refcv8-milestone-battery/code`. The default battery-code dir is absent from a stack / taniteval / tools export.
