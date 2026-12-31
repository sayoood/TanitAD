# V0 package (rung V0 of PREREG_R9_PROGRESS_RESIDUAL, sealed sha256 ee4657ae8fdc5b415820bcfbbe32573a400eee03caf3b1e62825db440233b202)

Land at `.../e3/progres/v0/`. Read `V0_RESULT.md` first, then `AMBIGUITIES.md` (every reading chosen, written before the cell it touches).

## What is here
| file | what |
|---|---|
| `V0_RESULT.md`, `v0_result.json` | verdicts, controls, every cell with CI and n, families, tier, evidence classes |
| `AMBIGUITIES.md` | A1-A10 and the two A1 amendments (the prior's clock; the IC3 tolerance) |
| `v0_lib.py` | seal check (REFUSES on any other prereg hash), loaders, the post-cap re-timing emulation using the tip's own `refcv9_progress` / `kinematic_prior` functions, cell-dump writer |
| `v0_controls_geom.py` | identity controls IC1 / IC2 / IC5 / IC6 / IC7 / IC8 -> `raw/ic_geom.json` |
| `v0_run.py` | `controls` (IC3: V0-A reproduces banked `w12_s*.json` and `egofloor_s*.json`, writes `REFUSED.md` and exits 2 on failure) and `cells B C D E P C_ego P_ego` |
| `v0_crossfit.py` | V0-E cross-fit (`l1_fit_score.h2n_fit` unchanged, zero-width z, 5 outer episode folds) |
| `v0_report.py`, `v0_finish.py` | aggregation to `V0_RESULT.md`; detached finisher for V0-E |
| `raw/` | `controls.json`, `ic_geom.json`, `ic6b.json`, per cell and seed: `w12_<cell>_s<S>.json`, `egofloor_<cell>_s<S>.json`, `cell_<cell>_s<S>.json`, `crossfit_info.json` |
| `DELETIONS.log` | every deletion (path, size) |

## Inputs (not in the package)
* S6 dumps (local): `C:/Users/Admin/e3read_work/pull/E3_R9_pf/s6_s{0,1}`; refcv8 S6 dump `C:/Users/Admin/refcv8_eval_archive/battery/step48852ema_pf/s6_s{0,1}`; baseline plan `.../2026-10-26-refcv8-ship-r8-h2cn-factored/out/arms/h2cn/H2CN_DEPLOY8/DEPLOY8_POS_step48852ema_pf_s{0,1}.npz` (from `C:/Users/Admin/w12b_tip`, sha equal to the banked record).
* S2 dumps and floor (pulled from Thor, read-only, 43 MB): `/home/nvidia/r8ns/r9e3/runs/E3_READ/E3_R9_pf/dump_s{0,1}` and `/home/nvidia/r8ns/r9e3/runs/E3_READ/floor_dump/s{0,1}` (the floor the banked `egofloor_s*.json` used).
* Banked references: `C:/Users/Admin/e3read_work/pull/read/{w12,egofloor}_s{0,1}.json`.
* Instruments exported from mirror tip `ee797111` into `tree/` (`git archive` / `git show`): `stack/scripts/{r9_e3_w12,r9_e3_verdict,r9_e2_families,r9_e2_distkeep}.py`, `stack/ops/r9e3_read/r9e3_readers.py`, `taniteval/`, `stack/tanitad`, the battery `s6_lon_decomp.py` + `cruise_brake_retime_r8.py`, `DEV_HOLD_SPLIT.json`, the `l1_fit_score.py` fit.

## Commands (cwd = this directory, CUDA hidden, every job < 1 GB RAM)
```
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
export CUDA_VISIBLE_DEVICES=-1
$PY -I -X utf8 v0_controls_geom.py            # IC1 IC2 IC5 IC6 IC7 IC8
$PY -I -X utf8 v0_run.py controls             # IC3 (V0-A == banked), REFUSED.md + rc 2 on failure
$PY -I -X utf8 v0_run.py cells B C D P C_ego P_ego
$PY -I -X utf8 v0_crossfit.py                 # ~30 min CPU, then:
$PY -I -X utf8 v0_run.py cells E
$PY -I -X utf8 v0_report.py                   # V0_RESULT.md + v0_result.json
```
Pulling S2 + floor: `ssh -n -o ConnectTimeout=20 tanitad-thor-wifi "cd /home/nvidia/r8ns/r9e3/runs/E3_READ && tar cf - E3_R9_pf/dump_s0 E3_R9_pf/dump_s1 floor_dump" | tar xf - -C pull`.
