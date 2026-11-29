# VAGT-TRK B-stage build report (CPU only; 2026-11-29)

Source of code: remote tip `c3c71d944159b7a8a62f8f83ee8f406508b74bd5` (branch agent/arch-inf-20260803), exported to `vagt/tip/` (scratch). Nothing of the VDAC-TRK launch closure
(`vdt_train.py`, `launch_gate.py`, `aux_drivable_head.py`, `model.py` and their imports) was edited; `vdt_train` is IMPORTED. No git add/commit/push was run. No GPU, no long job.

## 1. Overlap count (MEASURED: `vagt/build/vagt_overlap_count.py` -> `vagt/OVERLAP_COUNT.json`)
Tokens with a label in the agent store AND a frame-map entry in the VDAC-TRK frame index (`vdt_frame_index/1`, sha256 eddf3284...d674, same as pinned in vdt_gate):

| group | logs | labelled tokens | labelled AND in frame index |
|---|---|---|---|
| train, non-HC40 (all are in POOL50) | 239 | 22,582 | 22,582 |
| HC40 calibration | **13 of 40** | **1,046** | 1,046 |
| store total | 252 | 23,628 | 23,628 |

**HEADLINE FINDING: training is viable (22,582 tokens, 239 logs; the VDAC-TRK pool is 49,841 keys), but HC40 calibration is thin: only 13 of the 40 HC40 logs have a local nuPlan DB, so
27 HC40 logs have NO agent labels in the store** (tau for the veto would be set on 1,046 tokens unless the other 27 logs' labels are built from the HC40 pickles' gt_boxes, which the
design draft says carry them). Index membership is NOT on-disk frame presence (POOL50 frames are still streaming). The frame index was opened read-only (`rb`) from `F:/vdactrk_meta/frame_index_564.json`
(the one F:/vdactrk_* read; the brief names that path in MANIFEST.json; flagged in the handback).

## 2. What is built (all under `vagt/build/`)
| file | what |
|---|---|
| `vagt_paths.py` | import roots (`$TANITAD_REFE_PKG`, `$TANITAD_STACK`; default = the tip export) |
| `agent_head.py` | `VagtHead`: 64 queries, `qsa` self-attention, 2 x REFe `CrossBlock(256, 8)` over `visual_ctx` (CrossBlock has its own query self-attention), heads: existence, class {vehicle, pedestrian, bicycle, static}, box (x, y, sin, cos, l, w), velocity, optional 8 x (dx, dy, dyaw). 2,390,797 params (f0), 2,396,965 (f8). `vagt_loss` = `agent_slots.match_slots` (REUSED, no second matcher) + BCE exist (NO_OBJECT_W) + CE class + L1 box/vel/fut masked by validity, per-term with counts |
| `vagt_labels.py` | store -> targets through ONE reader (`read_log`; `$VAGT_LABEL_STORE`); BEV range filter, class map, future offsets from `fut/fmask` (default) or `sc_fut/sc_mask` |
| `vagt_overlap_count.py` | the count above |
| `vagt_train.py` | trainer reusing `vdt_train` (EpochStream, FrameReader, FileFrameIndex, CalibTable, visual_ctx, load_trunk, state_sha256, lr_at, read_list). Every lever is a `--vagt-*` flag with NO disabling default; production needs a gate token (fail-closed until `vagt_gate` is registered); gate-only `--vagt-smoke-*`, `--vagt-build-only` |
| `vagt_gate.py` + `patches/launch_gate_vagt.diff` | profiles `refe_vagt_f0` / `refe_vagt_f8` (PROPOSED, `mintable: False`, no card), G-HYG / G-DVB (every parser dest has an entry) / G-LIVE / G-EVAL / G-CKPT / G-SUITE, regression arms; the diff registers it in an exported copy of launch_gate.py (4 hunks; verified: both profiles appear in `PROFILES`, runner "vagt"); NOT applied to the repo |
| `vagt_checker.py` | predicted agents (existence > tau) -> NAVSIM observation (Agent/StaticObject + occupancy maps, modes cv_heading / cv_vel / fut / gt_sc) + copies of ttc_dump's `nc_run` / `ttc_geometry` / `ttc_run` (attributed) |
| `vagt_checker_control.py`, `make_smoke_fixture.py`, `run_smoke.sh`, `run_gate_sweep.cmd` | control / fixture / smoke / detached gate sweep |
| `tests/test_agent_head.py`, `tests/test_vagt_checker_geo.py`, `tests/test_vagt_gate.py` | tests |

## 3. Test results (exact)
* `tests/test_agent_head.py` (tanitad venv, pytest): **14 passed in 96.12 s**. Includes the deliberate-regression arm (a head fitted on (ctx, targets) has loss `good < 0.6 x first`; the same head on PERMUTED targets is higher by > 0.1), the gradient probe (every head parameter non-zero; frozen trunk EXACTLY 0.0; positive control: attached ctx gives the armed trunk a non-zero gradient), a mutation (detached head output -> no gradient), a weight-0 control (all head grads exactly 0.0), the matcher-reuse test, the surplus-target drop count.
* `tests/test_vagt_checker_geo.py`: **8 passed** (geometry: CV forecast incl. backward velocity, static never moves, fut keyframes/interpolation/CV beyond horizon, gt_sc absence/frozen single obs, world transform, veto semantics, pred decode). Re-run by the sweep chain below.
* CPU smoke of `vagt_train.py`, 20 updates, tiny random 2-camera trunk, REAL labels of the 13 HC40 logs (`--vagt-smoke-pool hc40`), SYNTHETIC frames (`smoke/s0`, `smoke/s8`, `logs/smoke_f8.log`):
  f0: 20/20 train rows, all of exist/cls/box/yaw/vel finite, `n_matched` > 0, `trunk_unchanged` True, ctx parity max|diff| 0.0; probe: live head 53/53 params with gradient, 0 exactly-zero, trunk grad 0.0 (0/225 armed); weight-0 control head grad 0.0; positive control trunk grad 3.90 on 50 params.
  f8: same with the future term finite (2.56 at step 20), head 55/55, trunk 0.0, positive control 3.95.
* `tests/test_vagt_gate.py` (every check PASS on the unmutated fixture, every regression arm FAIL): **MEASURED 2026-11-29 (sweep ended 16:52Z): 11 / 11 sections rc 0 (base, hyg, dvb, live, eval, ckpt, suite, refusals, trainer, pytest_agent_head, pytest_checker_geo); SUMMARY lines 10 + 1 + 9 + 1 + 2 + 4 + 7 + 2 + 3 = 39 passed, 0 failed** (`logs/GATE_SWEEP_STATE.txt`, `logs/gate_<section>.log`). Gate run on a tiny random trunk and synthetic frames: it proves the gate logic and wiring, not learnability.
* Checker control (`vagt_checker_control.py` -> `CHECKER_CONTROL.json`, NAVSIM venv, 6 navtest tokens x 64 proposals = 384; reference = ttcveto smoke arrays): cache observation through the copied loops = ttcveto's `c`: **384/384 NC, 384/384 TTC**. GT labels through the adapter, mode gt_sc vs ttcveto variant d: **NC 376/384, TTC 344/384**; mode cv_heading vs variant a: **NC 376/384, TTC 375/384**. Regression arm (every agent +3 m): NC 358/384, TTC 320/384, i.e. it DROPS (control is not vacuous). So the adapter reproduces the scorer on most proposals but NOT exactly: the mismatches sit in 3 of 6 tokens where the label feed holds fewer t0 agents than the cache (e.g. 20 vs 25, 59 vs 61, 40 vs 46) and the C-OBS control is FAIL on the store (102/15,568). Cause of the residual mismatch is UNVERIFIED (missing label agents vs interpolation vs C-OBS); not diagnosed.

## 4. UNVERIFIED / not done
* **No real-frame, real-C1 smoke.** C1's checkpoint lives at `F:/safehead_cache/...` and the frames at `F:/vdactrk_frames` (both forbidden paths) and no HC40 frame tree is readable elsewhere; ViT-L on CPU also exceeds the ~3 GB RSS cap. The smoke used a tiny random trunk + synthetic frames: it proves the wiring (flags -> head -> loss terms -> gradients -> save/load), NOT that C1 tokens are learnable. `FrameReader.load` (cv2, needs the driverl-eval interpreter) was not exercised.
* `vagt_gate.py` recipe values (batch 8, 5,000 updates, lr 2e-4, weights) are PROPOSALS copied from VDAC-TRK; `max_updates 5000` because 10,000 is unreachable with 22,582 keys at batch 8 x 2 epochs. `pool_keys` (22,582) moves if the store is rebuilt.
* The gate was tested only on the tiny fixture; the real-C1 `proj` probe scope and G-SUITE with the real suite are untested.
* The trainer's real (non-smoke) loop was never run beyond `--vagt-smoke-steps`; no checkpoint of a trained head exists.
* The C-OBS store failure (102/15,568) is the MM's; nothing here depends on its resolution, but the checker-control residuals may.


## MM addendum (2026-11-29): the checker-control residual is EXPLAINED
The d / a mismatches in `CHECKER_CONTROL.json` (TTC 344 / 384 for d) come from NAVSIM's metric cache, which places a track seen in only ONE 2 Hz frame at every step, t0 included. 16 / 16 cache step-0 objects missing from the label feed were absent from the t0 frame and seen in exactly one pickle frame (`build/diag_t0set.py`, MEASURED). ttcveto's d / a took the t0 set from the cache step 0, so they include these phantoms; the label feed (t0 annotations) is the camera-realistic set. The TTC dump now adds phantom-free d0 / a0 (`ttcveto/ttc_dump.py`).

## 2026-11-29 addendum: label derangement + replicate / shuffled gate profiles (CPU only, staged)
* **`--vagt-label-derange <k>`** (`vagt_train.py`): REQUIRED, no disabling default (CLAUDE.md "check the DEFAULT"); 0 = off, k >= 1 = each training token keeps its image but gets the labels of a DIFFERENT token through `label_derangement(n, k)` (Sattolo: one n-cycle, so no fixed points, a bijection so the label distribution is kept, a pure function of (n, k) so identical every epoch). Recorded in `built.json["label_derange"]` (seed, applied, n, fixed_points, perm_sha256) and in the smoke `done.json` (dataset-level fixed points). NOTE: the card draft §13 said `{0,1}`; the implementation takes any seed, with 1 = HA-SHUF.
* **G-DVB** entry `vagt_label_derange: built`; the check recomputes the permutation and compares its sha256, requires fixed_points 0 over the pool keys; **G-LIVE** requires the served dataset to have 0 own-label items when on and all own-label when off. Regression arm `vagt_dvb_derange_identity` (flag set, identity map) makes both FAIL.
* **Profiles** (`ARMS`): `refe_vagt_f0` (0,0,0), `refe_vagt_f8` (8,0,0) = s0 UNCHANGED recipe (its argv now names `--vagt-label-derange 0`), `refe_vagt_f8_s1` (8,1,0), `refe_vagt_f8_shuf` (8,0,1); (fut-steps, seed, derange). All `mintable: False`. `profile_name_for_argv` routes by all three; an unregistered triple is refused. Card §13's spec names `_s0` map to the existing `refe_vagt_f8`.
* **Tests** (`test_vagt_gate.py`, new sections `derange`, `arms`; BASE also runs s1 and shuf): the unit test of the map (no fixed points, deterministic, seed-sensitive, bijection) PASSES on the real function and FAILS (16 findings) on the identity arm.
* **Sweep (MEASURED 2026-11-29, `logs/GATE_SWEEP_STATE.txt`): 13 / 13 sections rc 0.** SUMMARY lines: base 20, hyg 2, dvb 9, live 4, eval 1, ckpt 1, suite 2, refusals 7, trainer 3, derange 8, arms 12 = **69 passed, 0 failed**; pytest_agent_head 14 passed; pytest_checker_geo 8 passed. Previous sweep: 39 passed / 0 failed (`GATE_SWEEP_STATE.prev.txt`).
* UNVERIFIED: no real-C1 / real-frame run; the derangement spans the whole pool, including cross-log pairs (a label from another log's scene), which is intended. `patches/launch_gate_vagt.diff` only had its comment line changed; the diff was not re-applied to a fresh export in this pass.
