# HANDOFF: PREREG_NAVGATE stage B on the dev box (build-and-launch agent, 2026-11-29 21:15 local)

State: inputs verified, runner + chain staged and tested to the lock wait. The FULL RUN HAS NOT LAUNCHED: the GPU smoke is queued behind another session's lock (`devbox_gpu.lock` job `refe-ens-ens_ens1`, pid 616, held since 20:49). Nothing committed or pushed. Bars untouched.

## Running now (detached, WMI; cheap pollers, no model in memory)
* Smoke runner: `python run_stageb_devbox.py --smoke` (cmd pid 27408). Gate copy GL done; waiting on `gpu_lock.acquire` (never breaks a foreign lock). Status: `F:/refcv9_e3/navgate_b/NAVGATE_B_SMOKE/ROLL_STATUS.txt`; result `NAVGATE_B_SMOKE/smoke_report.json` (wall s, 1 clip, dump-key check vs banked D1 dump).
* Chain: `chain_stageb_devbox.py` (cmd pid 44384, log `F:/refcv9_e3/navgate_b/chain_runner.log`). Polls the smoke every 60 s (max 24 h). Launches the FULL run ONLY if keys_match_all AND estimate <= 14 h for 5 arms (BRIEF item 4); it writes `F:/refcv9_e3/navgate_b/NAVGATE_B_DEV_CHAIN.json` with decision, estimate and the full-run pid either way.
* Full run (if launched): log `F:/refcv9_e3/navgate_b/NAVGATE_B_DEV_runner.log`, status `NAVGATE_B/ROLL_STATUS.txt`, finish marker `F:/refcv9_e3/navgate_b/NAVGATE_B_DEV.done` (`NAVGATE_B_DEV.ABORTED` on abort). Lock held per arm, order GL G0 G1 G3 G10.

## Estimate basis
Thor D1 read: DEV = 70 clips / 2,397 windows; seed-0 roll 4,047 s, whole arm 82 min on Thor. Dev-box speed unmeasured until the smoke; chain computes s/window per seed from the smoke `roll_s*.json` x 2,397 plus fixed overhead.

## Thor path -> dev-box path
| Thor | dev box |
|---|---|
| `/home/nvidia/venvs/tanitad-train/bin/python` | `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -X utf8` |
| `$T` read tree `read_tree_57abcfe2bb8d_d1` | `F:/refcv9_e3/navgate_b/tree_57abcfe2` (git archive stack+taniteval, FlyWheels pkgs; 5,313 files blob-verified, 0 mismatches) |
| `r9e3-K2DC02-d1/{model_ema.pt,config.json}` | `F:/refcv9_e3/navgate_b/inputs/d1/` (sha256 equal to Thor) |
| `R9E2_SPLIT r9dump/DEV_HOLD_SPLIT.json` | `inputs/split/DEV_HOLD_SPLIT.json` (ca5af020, equal) |
| `R8_EVAL_KIT=/home/nvidia` (eval cache, labels) | `E:/refcv6_eval_kit` (cache: 141 names+sizes equal; labels sha256 equal) |
| `R9E2_REMAP ..a2_thor.json` | `inputs/refcv8_eval_remap_devbox_navgate.json` (7 flags; extrinsics, clock, vis1, tau, v9 labels, pose-sync sha256 equal to Thor; join-defect config = the tree's blob) |
| `R9E2_BASE_CWD basecwd/D:/...refcv5cmp/out` | not needed: `r8_battery_patch.ARTIFACT_ROOTS` falls to `E:/Projects/TanitAD-artifacts/refcv5cmp/out` (3 dumps, 284 files each, name+size equal) |
| `R9E2_PF_CODE`, `PF_R8_CODE`, `PF_NF_HOLD` | the tree's `FlyWheels/.../2026-10-20-refcv8-perframe-final/code`, `...milestone-battery/code`, `...nav-feed-fix` (blobs 05276aa0, ccd6c53c as on Thor) |
| `R9E2_LEAD_BLOCK` | `inputs/lead/...psync.npz` (sha256 equal; post step only) |
| `R9E2_S2 s2_windows.json` | sha256 equal locally (`C:/Users/Admin/refcv8_pf/perc8/stage/`); the ROLL does not read it |
| flock thor_gpu.lock + GPU-empty loop | `gpu_lock.acquire` on `C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock` |
| `;` vs `:` PYTHONPATH | `;` |

## Next step (exact)
1. Read `NAVGATE_B_DEV_CHAIN.json` once it exists. If `NOT-LAUNCHED`, read `why` and `smoke_report.json`; decide (MM).
2. When `NAVGATE_B_DEV.done` exists: score with `e2_strategic_navcomp.py --ref GL` on `F:/refcv9_e3/navgate_b/NAVGATE_B/<arm>/E2_K2_pf/dump_s{0,1}` (C3 REF-REF = 0.0 first); per-arm `read/families_s*.json` already hold families + distance keeping vs GL.
3. G-c (S6c) stays NOT-COMPUTED (needs a MAPSEL roll). Gate copies are kept (386 MB each).
