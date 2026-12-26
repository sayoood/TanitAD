# FEASIBILITY_LEVEL2: no-download pool, label route, cache vs on-the-fly (read-only inventory, 2026-12-02)

Evidence: **M** MEASURED (probe today, path named) / **I** INHERITED (another doc, not re-verified) / **E** ESTIMATED / **U** UNVERIFIED. No GPU, no download, nothing staged or committed. Probes: `level2/probe/probe_oos.py`, `probe_db_oos2.py` (plus small exported inputs `reserve_sessions.json`, `navtrain.yaml`, `sft_heldout_logs.txt`, read from tip `5455de1d` via `git cat-file`).

## 0. Verdict
A **no-download Level 2 pool exists: 7,760 tokens** that already have C1's 64 proposals (20x3), logits, post-decoder `s`, tracked labels (tr_nc/dac/ddc/ttc/ep/c/pdms) AND 4-camera pixels on local disk. The POOL50 key frames alone are **not** a ready pool: no C1 proposals, no tracked labels, and 427 of 524 logs lack a local nuPlan DB. Of the 7,760 tokens about 89 % are in C1's training set (in-sample); **823 tokens / 17 logs are out-of-sample** for C1 (P7 session reserve). Recommendation: on-the-fly trunk forward with all 5 CV fold models trained in the same pass, no 30 GB cache.

## 1. Pixels (M)
| item | result | evidence |
|---|---|---|
| cameras | CAM_F0, CAM_L0, CAM_R0, CAM_B0 for every key | `F:/vdactrk_meta/frame_index_564.json` `cams`; `F:/vdactrk_frames/FRAMES_VERIFY.json` per_cam 49,841 each (POOL50), 3,482 (HC40), `complete: true`, 0 missing |
| source resolution | 1920x1080 jpg (4 files of one key: 159-303 KB) | PIL probe on 1 key |
| C1 input | 960x512 (4 cams, patch 16, 1,920 patches/cam, 7,680 tokens); the loader resizes | `vdt_train.py` `FrameReader.load`: `cv2.imread` then `cv2.resize(im,(self.w,self.h))[:,:,::-1]`, /255, `[n_cam,3,H,W]` (`vagt/tip/.../refe/vdt_train.py:396-409`); `visual_ctx(model,img,calib)` at :436-447 = `scene_proj(backbone(img)+_pos3d)`; the VAGT trainer reuses it (`vagt/build/vagt_train.py:5,268,492`) |
| calibration | per-log rig `F:/vdactrk_meta/calib_table_564.json` (564 logs) | frame-index report |
| counts | POOL50 **524 logs / 49,841 keys**; HC40 **40 logs / 3,482 keys**; disjoint; all in the 564-log index (53,323 keys) | probe over `POOL50_logs.txt`, `HC40.txt`; 300 random POOL50 keys x 4 files exist (0 missing) |
| disk dirs | 567 = 564 logs + `FRAMES_VERIFY*.json` + `_fetch` | `ls` |

## 2. C1 proposals on those keys
| where | content | covers POOL50? |
|---|---|---|
| `F:/vdactrk_hc40_c1/hc40_dump.npz` | token, log, `props8 [3482,64,8,3]`, `s_plan [3482,64,6]`, k_ship, ego, cmd | HC40 only. props8 is 8x3, not the 20x3 trajectory `score_q_mlp` reads (`model.py:560-562,706`), so unusable for a scorer without a re-forward (U whether 20x3 is recoverable) |
| `F:/vdactrk_trk_c1/full/trk_*.npz` (50 parts) | tracked states `[250,64,41,3]` per part | navtest 12,146 tokens; 0 pool/HC40 logs |
| `F:/safehead_cache/out/*.npz` (35 logs, 2,272 tokens) and `.../x150/out/*.npz` (150 logs, 9,541 tokens) | `props [n,64,20,3]`, `props8`, `logits [n,64,6]`, `pick`, **`s [n,64,256]`**, tr_nc/dac/ddc/ttc/ep/c/pdms `[n,64]` | partly, see section 5 |
| `F:/vdactrk_run`, `build/{b1,b23,b2b,b45,b6}` | VDAC/VAGT head runs and HC40 forward code | **No C1 proposals or logits for any POOL50 key** (M: listings and np.load of every candidate) |

## 3. Tracked labels
- HC40 labels: `F:/vdactrk_trk_hc40/lab/<log>.lab.npz` (40 files; token, tr_nc..tr_pdms `[n,64]`), made by `vdactrk/build/b2b/mc_build_hc40.py` (NAVSIM `cache_scenarios` metric cache from the OpenScene metadata pickle), then `mc_label_hc40.py` (`transp_score.score_arms`), driver `hc40_mc_run.py`.
- DB route (used for the safehead cache): `F:/safehead_cache/code/sh_label.py` (build_scenarios_for_log, `metric_cache_parts`, `score_plans`); needs the log's nuPlan DB, maps (`F:/Archive/devbox-C/navsim/data/maps`) and the dump's props8.
- **POOL50 by route (M):** local trainval DBs `E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits/trainval` = 1,381 files; POOL50 logs with a local DB by name **97 logs / 9,778 keys**; without **427 logs / 40,063 keys**. (U: the frame-index report counts 239 DB logs in POOL50 under another DB root; not reconciled, so 97 is the verified floor.) Metadata-route logs need the OpenScene `*_metadata_trainval` pickles (ego, can_bus, command): the local `meta/*.json` hold **only frame paths**, and `F:/vdactrk_trk_hc40/navsim_logs/trainval` holds the 40 HC40 pickles only. Fetching the rest is a 7.05 GB stream = a download (PI go).
- CPU cost per token (M, logs): DB route `ZZLABEL` 11,328 s / 9,541 tokens = **1.19 s/token** (2 workers, x150); metadata route mc **2.36** + lab **1.20** = 3.56 s/token (HC40, 2 workers; `F:/vdactrk_trk_hc40/logs/{mc,lab}_*.log`). The `trk` stage (1.47 s/token) is not needed for Level 2.
- Proposals themselves: x150 dump **1.71 s/token** (16,350 s / 9,541, `F:/safehead_cache/x150/logs/dump.log`); HC40 forward 4.47 s/token (15,550 s / 3,482, includes GPU-lock and commit waits).

## 4. In-sample status (key finding)
- C1 = P7 + 2,000 steps on the **reserve-free** P7 bank (1,075 logs, 92,896 rank-0 scenes): `PREREG_P5C.md:37,72,85,112` (I). P7 carries the R-A session reserve (`MODEL_REGISTRY.md` 14.4; `raw/2026-10-22-p7-session-reserve/raw/reserve_sessions.json`: 16 sessions, **116 logs**, 10,141 scenes). So C1 trained on navtrain minus those 116 logs. VAGT D9 (`vagt/card/MM_DECISIONS.md:28`) calls HC40 "consistent with in-sample" and did not check the reserve.
- M overlaps (`probe_oos.py`): all 116 reserve logs are navtrain. POOL50: **57 logs / 5,361 keys are reserve = OUT of C1's training set**; 467 logs are in-sample. **HC40: 3 logs / 131 keys are out-of-sample** (`2021.06.09.19.40.26_veh-12_01241_01510`, `2021.06.14.13.27.42_veh-35_04793_04883`, `2021.06.23.17.31.36_veh-16_00016_00377`), so D9's "in-sample" holds for 37 of 40 logs. Of the 57 OOS POOL50 logs only 7 (1,188 keys) have a local DB.
- SFT held-out 24 logs: 0 overlap with the reserve (C1 trained on them); 14 are in POOL50.
- Caveat: "C1's bank excluded the reserve" is INHERITED from the P5C card, not checked against C1's argv.

## 5. DATA-SCALE cache `F:/safehead_cache` (read-only)
- Per-log npz (`out/`): log, token, split, props[n,64,20,3], props8, logits, pick, **s[n,64,256] fp32**, tr_* labels, meta (also separate `dump/`, `lab/`). Parent index 2,272 tokens / 35 logs; x150 index 9,541 / 150 logs. Parent pixels are **still local** at `F:/safehead_cache/frames/<log>/<CAM>/` for all 35 logs (4 cams); x150 frames were deleted (`x150/frames` empty).
- Intersection with the vdactrk frame index (log+token): parent 1,595 tokens / 22 logs; x150 **5,488 tokens / 72 logs** (5,063 / 64 inside POOL50, 425 / 8 inside HC40).
- **No-download Level-2 pool = parent 2,272 (own pixels) + x150 5,488 (vdactrk pixels) = 7,760 tokens**, labels reusable as is. Out-of-sample for C1 inside it: parent 43 + x150 780 = **823 tokens / 17 logs** (all marked `train` in the safehead index).
- The 13 DATA-SCALE held-out logs keep their fold rule (sorted-name mod 5).

## 6. Costs and disk
| item | number | evidence |
|---|---|---|
| trunk path s/token (4060) | **0.46** (3.70 s/update at batch 8, includes 4 JPEG decodes of 1920x1080, resize, ViT-L, frozen trunk, 2.4 M-param head) | M, `F:/vagt_run/logs/train_s0.log` step 5,000 `s_per_update` 3.7038; GPU was shared (U) |
| full C1 planner forward | 1.71 s/token (x150 dump); FEASIBILITY_L2 precedent 0.94 (I, older ckpt) | M / I |
| scorer fwd+bwd on ctx | ~10 GFLOP fwd per set, ~0.1 s/step at batch 16 | E (FEASIBILITY_L2 e) |
| `visual_ctx` cache | 3.93 MB/token bf16; 7,760 tokens = **30.5 GB**; 3,000 tokens = 11.8 GB | arithmetic from [7,680,256] bf16 |
| free now | **C 38 G, E 24 G, F 32 G** (F keeps a 20 GB floor, ~12 G usable) | `df` today |
| one epoch of 7,760 tokens, on-the-fly | ~60 min trunk time | E (7,760 x 0.46 s) |

## 7. Recommendations (not decisions)
1. **Pool:** the 7,760-token intersection (section 5): no download, no new forward, no new labels. Report in-sample (6,937) and out-of-sample (823) strata separately; a gain seen only in-sample is not evidence. Navtest stays the single final read. To add tokens without a download: the 97 POOL50 logs with a local DB (9,778 keys) need a C1 forward (~4.7 h at 1.71 s/token, E) plus DB-route labels (~3.2 CPU-h at 1.19 s/token); overlap with the 7,760 not computed (U).
2. **Labels:** reuse the safehead `tr_*`. Do not build the metadata route for POOL50 (7 GB pickle download, 3.56 CPU-s/token).
3. **Cache vs on-the-fly:** on-the-fly. The input is identical (frozen trunk), and a 30.5 GB cache does not fit E (24 G) and would leave ~7 G on C. The 5-fold `cv5m` rule multiplies epochs, so train the five fold models (plus seed and RED arms) in one pass with one trunk forward per batch (each token updates only the folds that train on it): ~1 h per epoch, ~8 epochs for 2,000 steps x 32 (E: ~8 h). If the PI wants the literal cache, cap it at ~3,000 tokens (11.8 GB on C), chosen by log across folds.
4. Gate before any number: reproduce the cached `logits` from (props, ctx) through `score_trajectories` (identity control), and the OOF guard on all five sub-scores (EP included).

## Deliverable manifest
`E:/Projects/TanitAD-artifacts/level2/FEASIBILITY_LEVEL2.md`; `E:/Projects/TanitAD-artifacts/level2/probe/{probe_oos.py,probe_db_oos2.py,reserve_sessions.json,navtrain.yaml,sft_heldout_logs.txt}`. Only copy, not in git. Deleted own temp (literal paths): `C:/Users/Admin/AppData/Local/Temp/reg_l2.md`, `C:/Users/Admin/AppData/Local/Temp/model_l2.py`.
