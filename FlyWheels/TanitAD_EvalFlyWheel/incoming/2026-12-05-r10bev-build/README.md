# R10-BEV build package (refcv10 L3, branch F) — built, tests WRITTEN BUT NOT EXECUTED (memory gate), NOT trained, NOT landed
Base: mirror tip `ff285a7d19b4e43511f97767020f142067143987` (`refs/heads/agent/arch-inf-20260803`); `stack/` is byte-identical to the A1X-C launch commit `e56b7d72` (MEASURED: `git diff --stat e56b7d72 ff285a7d -- stack` empty). Nothing was committed, pushed, `git add`ed or landed; nothing ran on Thor or a pod; only git READ routes were used.

## What it is
R10-BEV = A1X-C's argv + ONE lever: a BEV semantic head (7 NAVSIM/TransFuser classes) on A1's own pooled `map_hires_pool` BEV (`out['perception']['bev_feats']`, `[B,96,120,64]`, the BEV `bev_wp` samples), trained with cross-entropy on NAVSIM BEV-semantic labels built offline from the nuPlan map + t0 annotations. Training-only head (55,815 parameters, 4 tensors); the eval/inference forward is A1X-C's bit for bit. Design, bars, outcomes and every unfixed choice: `PREREG_R10BEV.md` (DRAFT).

## Files (full copies at repo paths under `code/stack/`, diffs of the 4 changed files in `code/diffs/`)
| file | status | what |
|---|---|---|
| `tanitad/refs/refcv10_bevsem_labels.py` | NEW | the rasteriser (TransFuser's builder, parameterised by frame), `rasterize_scene` (nuPlan layer), the npz store writer/reader |
| `tanitad/refs/refcv10_bevsem.py` | NEW | the head, CE, flag contract (`add_arguments`, `pin_args`, `attach`, `attach_dataset`, `item_fields`, `loss_term`, `stamp`), G-DVB entries |
| `tanitad/refs/refcv10_bev_resume.py` | NEW | the ONE exempt warm restart (A1's ckpt.pt has no head): model / optimiser / EMA (the R10-SCR module with prefix `_perception.r10_bev_sem.`) |
| `scripts/build_r10_bev_labels.py` | NEW | the offline label builder (NAVSIM build + nuplan-devkit; CPU) |
| `scripts/refc_v3_train.py` | CHANGED (+44) | flags, `REFC_WEIGHT_GATES` row, pin, attach before the optimiser, dataset join, loss term, exempt resume + EMA extend, config stamp |
| `scripts/launch_gate.py` | CHANGED (+43) | `LIVE_WEIGHT_RULES["w_r10_bev_sem"]`, profile `r10bev` (x4c + the lever; 2 open items `R10B-PREREG`, `R10B-LABELS`) |
| `tanitad/eval/refcv7_loader.py` | CHANGED (+1) | builds the head before the strict load (G-EVAL) |
| `tests/test_r10_bevsem.py`, `tests/test_r10_bevsem_labels.py`, `tests/test_r10_bev_gate.py` | NEW | |
| `tanitad/train/bev_dose_ctl.py` | NEW (v3) | the K2DC share controller attached to the `r10_bev_sem` term (design: `K2DC_R10BEV_DESIGN.md`) |
| `tanitad/train/grad_share.py` | CHANGED (v3, +4) | `TERMS` gains `r10_bev_sem` (last), `weights_of` reads `_w_r10_bev_sem` |
| `tests/test_r10_bev_dose_ctl.py` | NEW (v3) | reachability / update / static-weight control / mutations / G-DVB / gate / OFF |
| `tests/test_declared_vs_built.py` | CHANGED | registry count pin 342 -> 350 (359 if R10-SCR lands too: +4 BEV head, +4 BEV dose) |
| `ops/runs.d/nt-r10bev-s0.argv.json` | NEW | = `ARGV_r10bev_s0.json`; `ARGV_DIFF_vs_A1XC.txt` is the whole difference |
| `tools/bevsem_devkit_parity.py` | NEW | the real-token fidelity control + the size / cost measurement (needs the NAVSIM install) |

## Reachability proof (hop table; each hop asserted in `tests/test_r10_bevsem.py`)
1 argparse `_r10b.add_arguments(g8)` (`--r10-bev-sem` / `--w-r10-bev-sem` / `--r10-bev-labels` / `--r10-bev-labels-md5`, defaults off / 0.0 / None / None) -> 2 `_r10b.pin_args` (both directions) -> 3 `_r10b.attach(model, args)` right after `_p3f.attach`, before `build_optimizer` -> `model._perception.r10_bev_sem` + `model._w_r10_bev_sem` -> 4 `_r10b.attach_dataset` (joins EVERY window at launch) -> `ds._r10_bev` -> `V3Dataset.__getitem__` -> `item_fields` (`r10_bev_sem` uint8 [240,128] + `r10_bev_label`) -> 5 forward `out['perception']['bev_feats']` -> 6 `compute_losses_v3`: `_r10b.loss_term(...)` -> `loss = loss + term` -> 7 backward.
Controls: dose 0 -> gradient on the head EXACTLY 0.0; an unlabelled batch -> loss and head/BEV gradient EXACTLY 0.0 (attached zero); the term ALONE -> non-zero gradient on the head, `bev_pool.proj`, the 0.25 m encoder and the trunk; three deleted-emission / detached-input mutations go RED; lever off = no new key, no moved init, eval and dose-0 training loss bit-identical.

## Tests run
**NONE WERE EXECUTED** — the free-commit-memory gate (>= 10 GB) never opened (3,983–9,526 MB over ~45 min, `logs/commit_gate_poll.log`). `logs/STATUS.md` says so in full; `bash tools/run_r10bev_tests.sh <work dir>` runs everything, gate-checked before each process. Until it has, every claim above that says "tested" means "a test was WRITTEN for it", not that it passed.

## Label size and cost (every number's evidence class stated)
| quantity | value | class |
|---|---|---|
| frame | x 0..60 m, y ±16 m, 0.25 m cells = 240 x 128 (the planner BEV's extent at 2x its 0.5 m); TransFuser's own is 32 m x ±32 m, 128 x 256 | arithmetic from `bev_raster.GRID_DEFAULT` / `transfuser_config.py` (devkit read on the dev box) |
| raw per token | 30,720 B (uint8) | arithmetic, exact |
| raw, 99,824 tokens | 3.07 GB | arithmetic, exact |
| stored (zlib level 9 per record, one npz) | **ESTIMATED 0.5–2 kB/token = 50–200 MB total** (the synthetic-scene unit test only bounds it below 2 kB) | ESTIMATED; the real number is `planner_zlib9_bytes` of `bevsem_devkit_parity.py` on real tokens (NOT RUN) |
| storage proposal | uint8 class maps, zlib-9, ONE npz, header carries frame / classes / provenance; no per-token files (the exFAT / Thor-inode cost of 99,824 files is avoided); packing 7 classes into 3 bits is possible but not needed at this size | design |
| 0.5 m-native alternative | 7,680 B raw/token, 0.77 GB raw total (~4x smaller, thin classes lose a cell) | arithmetic |
| disk on Thor | negligible against 37 GB free (R10-SCR's cache needs 42 GB; this lever needs 0.2 GB + the 3 GB raw only transiently if built there, which it need not be) | arithmetic |
| build CPU cost | **ESTIMATED 0.05–0.3 CPU-s/token, i.e. ~1.4–8 CPU-h for 99,824 tokens** (nuPlan `get_proximal_map_objects` x4 layer sets within a 63 m radius + shapely affine + cv2 fills); wall ~0.5–2 h at 4 workers | ESTIMATED, UNMEASURED; `bevsem_devkit_parity.py` prints `ours_planner_cpu_s_per_token` and the devkit's own |
| build memory | each worker holds the nuPlan maps it touches (UNMEASURED; hundreds of MB per map): size `--workers` to RAM; do not build on Thor while it trains | UNVERIFIED |
| training overhead | head 55,815 params; conv3x3 + conv1x1 + CE on [16,96,120,64] -> [16,7,240,128]: ESTIMATED < 1 % of 9.146 s/step; dataloader decompress 30 kB/item ~0.1 ms | ESTIMATED from FLOP arithmetic; read at G-LIVE |
