# WORKS_RECIPE — what reaches a high NAVSIM navtest PDMS (DD v1, DD v2, REFe P6)

Written 2026-12-02, read-only research agent. Input to the Master Mind's root-cause synthesis, not a report to the PI.
Evidence classes: **PUB** = PUBLISHED (paper, table/page) · **PUB-CODE** = released code at a pinned commit · **MEAS** = MEASURED (ours, artifact path) · **INH** = INHERITED (our doc, not re-verified here) · **EST** = ESTIMATED/derived · "not found (searched: ...)" where absent.

Source keys (all banked/paths on the git mirror `refs/heads/agent/arch-inf-20260803`):
- DD1 = arXiv 2411.15139 (`TanitAD Research Lab/Library/papers/2411.15139_...pdf`; text extracted to `tmp_a/dd1.txt`; page numbers are PDF pages).
- DD2 = arXiv 2512.07745 (text: `.../2026-09-05-diffusiondrive-v2-analysis/raw/2512.07745v1_text.txt` -> `tmp_a/dd2.txt`; page numbers from its `=== PAGE n ===` markers). Our reading: `.../2026-09-05-diffusiondrive-v2-analysis/RESULT.md` ("DD2-RES").
- GAC = claims register export `GOALS_tip_9eea618b.md` (row id given). REG = `MODEL_REGISTRY_tip_9eea618b.md` (section given).
- REFe plan dir `PK` = `TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan`.
- DriveZero = arXiv 2609.06055 (the paper REFe reproduces; INH via PK/SPEC_P6_PAPER_FAITHFUL.md, PK/REFE_MODEL.md; PDF not re-read by me).

⚠️ Scope caveat that travels with every row: DD v1/v2 are **camera + LiDAR (BEV raster)** planners with TransFuser perception (agent boxes + BEV semantics). REFe is **camera-only** (4 cams) with a **privileged-teacher + PDM-target scorer** recipe. NAVSIM "closed-loop" = 4-s LQR rollout vs non-reactive logged agents = T1-class (self-action open loop), not closed loop (GAC D-DDV2-RES-1).

---

## 1. Recipe table

| row | DiffusionDrive v1 (88.1) | DiffusionDriveV2 (91.2) | REFe P6 (91.20) |
|---|---|---|---|
| **sensors / modalities** | 3 forward-facing cameras, cropped+downscaled, concatenated to 1024x256, **+ rasterised BEV LiDAR** (range 32 m front/back/left/right). PUB DD1 §4.1 p.7, Supp. A p.12 | same as v1: 3 front cams 1024x256 + LiDAR BEV raster. PUB DD2 §5.2 p.6 | **4 cameras** CAM_F0/L0/R0/B0 at **512x960** each, per-sample PETR camera rig (undistorted frustum lifted to ego frame); **no LiDAR, no map, no BEV at inference** (map used only at label time). MEAS/INH REG §14.1 Architecture row; PK/SPEC_P6 row "map/BEV" |
| **ego-status inputs / injection** | cmd (4) + velocity (2) + acceleration (2), current frame only -> encoded once as the **65th key/value token** of the TransFuser decoder; reaches the diffusion head ONLY via `ego_query` cross-attention; `status_encoding` threaded into every diffusion layer is never read; no ego dropout/masking. PUB-CODE `hustvl/DiffusionDrive@9b52ed0` `transfuser_features.py:45-49`, `transfuser_model_v2.py:331` (GAC H-EGO-LIT-2) | identical (v1 files blob-identical, GAC D-DDV1-MECHANISM / D-DDV2-CODE-5) | 7 measured kinematic scalars (vx, vy, ax, ay, yaw_rate, tire steer, speed) + **nav command** (NAVSIM `driving_command` one-hot L/S/R/unknown, `--nav-mode command`) -> MLP -> **one ego token added to the 64 trajectory queries**. MEAS `refe/model.py` (REFeConfig `ego_dim=7`, `forward` l.763-772); P6 argv `--nav-mode command` (REG §14.3). (P7 later replaced slot 4 with measured yaw rate; P6 slot-5 content: see GAC D-PI-YAWRATE-3 amendment) |
| **backbone** | ResNet-34 (ImageNet init) + TransFuser LiDAR branch (same perception modules as Transfuser). PUB DD1 §4.2 p.7, Supp. A p.12 | ResNet-34, **unchanged** (backbone file 19,898 vs 19,896 B; only `num_groups=4` added). PUB DD2 §5.2; GAC D-REFC-DDAUDIT-5 | **DINOv3 ViT-L/16, frozen**, rank-32 LoRA on Q/V only; 16 learned register tokens per camera compress visual tokens to scene tokens (DrivoR). MEAS REG §14.1 Architecture; PK/REFE_MODEL.md |
| **total params** | **60M** total (Tab. 3 ID-6 / Tab. 2 "Dec. 60M" row, PUB DD1 p.6-7); TransfuserTD 102M UNet-decoder variant | not found (searched: DD2 text §5, supp.; DD2-RES §1.2). Backbone byte-identical to v1; generator decoder = **1 cascade layer** (v1: 2) PUB-CODE (GAC D-DDV2-CODE-4); selector adds a coarse 1-layer + fine 3-layer scorer at d=512 (DD2-RES §1.2 h) | **322,078,274 total / 18,998,850 trainable (5.90 %)**; ~306 M of it frozen backbone. MEAS REG §14.3 (pod `config.json`). Paper student 338.46 M / 18.58 M (INH, PK/REFE_MODEL.md §3) |
| **training data** | NAVSIM **navtrain** (1,192 scenes/logs; 103,288 tokens per REG §14.1); **100 epochs from scratch**, AdamW, total batch **512** (8x4090), LR **6e-4**; LR schedule/warm-up/WD not stated (searched: DD1 §4.2, Supp. A; DD2-RES recipe table). Samples seen EST ~10.3 M (100 x 103,288), ~20 k steps. PUB DD1 §4.2 p.7 | **cold start = released v1 88.1 checkpoint.** Stage I RL: 10 epochs navtrain, batch 512 (8 L20), LR 2e-4, WD 1e-4, 10 % warm-up, cosine. Stage II selector: 20 epochs, same config. PUB DD2 §5.2 + Tab. 7 p.12 | **navtrain 103,037 scenes / 167,300 bank tuples** (103,037 rank-0 teacher targets + 64,263 goal-augmented twins; 3-C commit-filtered) from the **privileged DriveRL teacher `checkpoint_2400`**; OpenScene pixels. **25 epochs over scenes = 10,075 optimiser steps = 2,575,925 sample-passes**, batch 4x64=256, AdamW **lr 2e-4 cosine to 0, no warm-up**, wd 0.01, clip 1.0, bf16+TF32 (declared departure from paper FP32), seed 0, from DINOv3 + fresh LoRA/heads. MEAS REG §14.3; PK/SPEC_P6 §0.2, §1 |
| **planner: anchors / vocabulary** | **20** k-means anchors over GT ego futures, 8 poses x 0.5 s, raw metres, frozen (`requires_grad=False`); speed fan 0.80 -> 11.91 m/s, no stationary anchor. PUB-CODE `@9b52ed0` (GAC D-DDV1-MECHANISM, MEAS from shipped `.npy` (20,8,2)) | same 20 anchors; RL rollout G=4 per anchor = 80 chains/scene; **inference fan = 10 groups x 20 = 200 denoised -> multiplicative-noise aug (n=3) -> 800 candidates**; selector training also mixes ~1 % GTRS vocabulary (~32/scene) PUB-CODE (GAC D-DDV2-CODE-4, D-DDV2-SHARPENINGS; DD2-RES §1.2 h,i) | **64 learned proposals** (queries, no k-means anchors), each [20 steps @ 5 Hz = 4 s, (x,y,yaw)]; winner-takes-all on L1. Executed plans resampled to 8 poses @ 0.5 s. MEAS REG §14.3; `refe/model.py` |
| **diffusion / denoising** | x0-prediction `DDIMScheduler(1000, scaled_linear)`; train t~U[0,50) (truncated 50/1000); infer from t=8 (hard-coded, not in paper), **2 steps**; 2 cascade decoder layers, weights not shared across layers (shared across timesteps), every layer re-scores, deep supervision, grads detached between layers. **No eps-prediction / denoising MSE term exists** (`diff_loss_weight=20` is dead code). PUB-CODE (GAC D-DDV1-MECHANISM, D-DDV1-NO-DENOISING-LOSS); paper: 2 steps PUB DD1 §4.2 | 2 steps at inference; **RL rollout 10 steps**; exploration noise = 2 scalars per anchor (along/lateral scale; additive branch x0); sigma floors 0.04 sample / 0.10 likelihood PUB-CODE (GAC D-DDV2-CODE-2, SHARPENINGS) | **none** — single-pass 4-layer proposal decoder (cross-attends scene tokens) + a separate scoring decoder; no denoising. MEAS `refe/model.py` (`dec_depth=4`, `n_proposals=64`) |
| **perception aux heads + losses** | TransFuser auxiliary perception: **3D object detection (30 agent queries) + 2D BEV semantic segmentation**; loss weights not found (searched: DD1 Supp. A p.12; DD2-RES). Object queries + BEV features feed the diffusion decoder. PUB DD1 Supp. A p.12 | frozen: trunk + agent/BEV heads are `requires_grad=False` and `.eval()` during RL; no new perception loss. PUB-CODE `_rl_agent.py:61-67` (DD2-RES §1.2 j) | **none** (P6 has no aux head). The S1 drivable-area head was NOT promoted (frozen visual feats reach navtest P1 IoU ~0.50 vs 0.80 bar); P7's drivable-area head did not help (91.07, -0.12 vs P6). MEAS PK/eval/PREREG_P6.md note; GAC D-REFE-P7-READ-1 |
| **trajectory losses** | matched-anchor **L1** (nearest-GT to the raw frozen anchor, not Hungarian) + **focal (g=2, a=0.25)** classification over anchors, per layer (code) — paper Eq. 6 says BCE+L1. PUB-CODE (GAC D-DDV1-MECHANISM d) | stage I: REINFORCE-style RL on PDM reward (below) + L1 IL pull on **all 80 samples** (lambda 0.1, state-dependent: 1.0 when no positive advantage); v1 classifier untrained/unused in V2. PUB DD2 Eq. 9, Tab. 7; PUB-CODE (GAC D-DDV2-CODE-3, SHARPENINGS) | WTA **L1 over points** on position (selection by position only) + separate yaw L1 on the selected proposal (weight 0.1; P6 uses **unwrapped** yaw) + scorer BCE on 6 PDM targets (weight 0.1). MEAS `refe/model.py` `wta_loss`; REG §14.3; PK/SPEC_P6 §1 |
| **selection / scoring at inference** | argmax of the classification score of the **last layer's emitted fan** (v1 scores the fan it emits); no post-processing. PUB DD1 §3.3-3.4 p.4-5; GAC D-REFC-DDAUDIT-3 | external **coarse-to-fine mode selector** predicting NC/DAC/TTC/C/EP sub-scores of the 800 candidates, score = sigma(NC)*sigma(DAC)*(5 TTC+5 EP+2 C)/12 (the PDMS formula on predictions); coarse -> top-32 -> fine. BCE per sub-score + margin-rank loss (m=0.05, weight 2) on EP pairs. PUB DD2 §4.6; PUB-CODE (DD2-RES §1.2 h) | learned scoring decoder -> 6 PDM components (NC, DAC, EP, TTC, C, DDC), rule `navsim_v1` = NC*DAC*(5EP+5TTC+2C)/12, argmax over 64. Scorer sees the trunk (un-detached context), candidates detached. Scorer targets = **NAVSIM PDM simulator on each sample's OWN current proposals, online, lag 0**. MEAS REG §14.3; PK/SPEC_P6 §1 |
| **RL stage** | none | **yes**: Intra-Anchor GRPO (G=4 per anchor) + Inter-Anchor Truncated advantage (collision -> -1; positive part only where reward > human GT's PDM score) + scale-adaptive multiplicative noise; reward = NAVSIM PDM simulator score (undefined in paper; `collision` = NC != 1 OR DAC != 1 in code); gamma 0.8. Estimator is plain REINFORCE with mismatched likelihood. PUB DD2 §4; PUB-CODE (GAC D-DDV2-CODE-1..3, SHARPENINGS) | none as RL. The scorer is trained by supervised BCE on simulator targets of its own proposals (this is the paper-faithful "DriveZero" scheme); the earlier u400 used a one-step expected-reward loss (`--b-mode expreward --lam 1.0`) = ZTRS-EPO equivalent (MEAS, GAC D-REFE-U400-RECIPE-1). Separate RL-S1 arms were killed by the TTC guard (§3) |
| **eval protocol** | NAVSIM v1 navtest, PDMS = NC*DAC*(5TTC+5EP+2C)/12, top-1 trajectory, 8 waypoints/4 s, non-reactive sim + LQR, no TTA. Token count not stated (searched: DD1 §4.1). PUB DD1 p.7 | NAVSIM v1 navtest 136 scenes/logs (PUB DD2 §5.1) 91.2; NAVSIM v2 **navtest** (single-stage) EPDMS 85.5; no other benchmark. PUB DD2 Tab. 1-2 p.7-8 | NAVSIM v1.1 PDMS, **all 12,146 navtest tokens / 136 logs**, harness PASS 12,146/12,146, T1-class; paired log-cluster bootstrap (10,000, seed 20260927); one checkpoint, one seed, deterministic planner. Seam: route/goal fix not applicable in command mode, A7 last-pose heading repair ON. MEAS REG §14.3, PK/PREREG_P6.md |
| **score** | **PDMS 88.1**: NC 98.2, DAC 96.2, TTC 94.7, Comf 100, EP 82.2. No interval. PUB DD1 Tab. 1 p.6 | **PDMS 91.2**: NC 98.3, DAC 97.9, TTC 94.8, Comf 99.9, EP 87.5 (+3.1 = EP +5.3, DAC +1.7). No interval. PUB DD2 Tab. 1 p.7 (GAC D-DDV2-RES-1) | **PDMS 91.20 [90.41, 91.98]**: NC 98.85, DAC 97.95, EP 87.03, TTC 95.08, C 100.00, (DDC 96.48 harness extra). MEAS `PK/raw/2026-11-09-p6-navtest-read/{P6_RESULT.md,level_ci.json}`; REG §14.3 |

Reference scores on the same benchmark (for context): paper's DriveZero ViT-L student **94.55** (Table A13, PUB via PK/SPEC_P6), logged human **94.55 [93.78, 95.23]** on our harness (MEAS GAC D-REFE-GAP-1b / REG), our DriveRL teacher **89.81 [88.56, 91.00]** vs paper's 95.8 (MEAS GAC D-REFE-TEACHER-NAVTEST-1).

---

## 2. Ablation effect sizes (each paper's OWN tables)

### 2a. DiffusionDrive v1 (DD1; PDMS on navtest; NC/DAC/TTC/C/EP shown only where they explain the delta)

| step / component | PDMS | delta | source |
|---|---|---|---|
| Transfuser (MLP planner, single mode) baseline | 84.0 | — | DD1 Tab. 2 p.6 |
| + vanilla diffusion policy (TransfuserDP, 20 DDIM steps, UNet) | 84.6 | **+0.6** (D +11 %) | Tab. 2 p.6; §4.4 text p.7 |
| + truncated diffusion (TransfuserTD, 2 steps, anchored Gaussian, UNet) | 85.7 | **+1.1** (D +59 %) | Tab. 2; §4.4 |
| + proposed diffusion decoder (= DiffusionDrive) | 88.1 | **+2.4** over TD; **+4.1** over Transfuser | Tab. 2, Tab. 3 ID-1 vs ID-6; §4.4-4.5 p.7 |
| Tab. 3 ID-2: decoder with ego-query only (no spatial / agent-map cross-attn, no cascade) | 55.1 | **-33.0 vs full** (collapsed decoder; NC 88.7, DAC 83.2, EP 43.3) | Tab. 3 p.7 |
| ID-3: + spatial cross-attention (waypoint-indexed BEV sampling) | 87.1 | **+32.0 over ID-2** | Tab. 3 p.7 |
| ID-4: agent/map cross-attention only (no spatial) | 85.1 | map-only (ID-3) vs agents-only (ID-4) = +2.0 | Tab. 3 p.7; GAC D-DDV1-TAB3-LINKS-1 |
| ID-5: spatial + agent/map cross-attn | 87.4 | +0.3 over ID-3 | Tab. 3 |
| ID-6: + cascade (2 layers) | 88.1 | +0.7 over ID-5 | Tab. 3 |
| Denoising steps 1 / 2 / 3 | 87.9 / 88.1 / 88.1 | step 2 vs 1 = +0.2; saturated | Tab. 4 p.7 |
| Cascade stages 1 / 2 / 4 | 87.4 / 88.1 / 88.2 | 2 vs 1 = +0.7; 4 vs 2 = +0.1 (65M) | Tab. 5 p.7 |
| N_infer samples 10 / 20 / 40 | 84.9 / 88.1 / 88.2 | 20 vs 10 = **+3.2**; 40 vs 20 = +0.1 | Tab. 6 p.7 |
| Driving prior: anchored Gaussian train+infer | 88.1 | — | Tab. 8 p.12 |
| prior: extrapolated trajectory (from current status) train+infer | 84.7 | **-3.4** | Tab. 8 p.12 |
| prior: mixed row (Infer = extrapolated) | 81.3 | **-6.8** | Tab. 8 p.12 (⚠ train/infer column assignment of this row read from layout-extracted text) |
| anchor count: 20 anchors vs VADv2 8192 anchors | 88.1 vs 80.9 (VADv2-V8192, Tab. 1) | +7.2 over VADv2 with 400x fewer anchors; +5.1 over Hydra-MDP (text) | §4.3 text p.7 |
| Hydra-MDP-V8192-W-EP (extra PDM-rule supervision + weighted conf. post-proc) | 86.5 | DD +1.6 PDMS, +3.5 EP, no post-processing | §4.3 p.7 |

**Not reported in DD1** (searched: Tabs. 1-9, §4.5, Supp. A-C; GAC for any LiDAR-removed DD number): any **LiDAR-removed / camera-only** ablation, any perception-aux-loss ablation, any ego-status ablation, any anchor-count sweep (only 20 vs 8192 in a cross-method table). The Tab. 3 magnitudes are **camera+LiDAR NAVSIM numbers** and transfer only as a ranking (GAC D-REFCV5-DD-ABLATION-RANKS-IT).

### 2b. DiffusionDriveV2 (DD2; all component ablations are on a REDUCED-EPOCH base of 90.1, never additive with the 91.2 headline — DD2 §5.4 p.8)

| component | without -> with | delta PDMS | source |
|---|---|---|---|
| whole RL + selector pipeline (v1 -> v2) | 88.1 -> 91.2 | **+3.1** (EP +5.3, DAC +1.7; NC/TTC/Comf <= 0.1) | Tab. 1 p.7 |
| selector alone on v1 (authors' control) | 88.1 -> 89.1 | **+1.0** (but NC 98.2->97.2, TTC 94.7->92.2, EP 82.2->86.8: the hackish direction) | Tab. 9 p.13 |
| => RL (v2 vs v1+selector) | 89.1 -> 91.2 | **~ +2.1** (derived from Tab. 9) | Tab. 9 p.13; DD2-RES |
| intra-anchor grouping (vs pooled across anchors) | 89.2 -> 90.1 | **+0.9** (NC +0.2, TTC +0.7, Comf +0.4) | Tab. 5 p.8 |
| inter-anchor truncated advantage | 89.5 -> 90.1 | **+0.6** (NC +0.4, TTC +0.9) | Tab. 6 p.8 |
| multiplicative vs additive exploration noise | 89.7 -> 90.1 | **+0.4** | Tab. 4 p.8 |
| selector: single-stage -> coarse-to-fine | 89.7 -> 89.9 | +0.2 | Tab. 8 p.13 |
| selector: + margin-rank loss | 89.9 -> 90.1 | +0.2 | Tab. 8 p.13 |
| raw-fan quality (20 trajs, pre-selector): PDMS@1 / @5 / @10 | DD 93.5 / 84.3 / 75.3 -> V2 94.9 / 91.1 / 84.4; diversity 42.3 -> 30.3 (**-28 %**) | @1 +1.4, @10 **+9.1** | Tab. 3 p.8 |
| NAVSIM v2 navtest EPDMS | V2 85.5 vs DriveSuprim 83.1 / Transfuser 76.7 / ego-status MLP 64.0 | EC 91.0 vs next-best 77.0 | Tab. 2 p.8 |

**Never ablated in DD2** (GAC D-DDV2-RES-1; DD2-RES): the reward definition, the >= GT mask, the all-modes IL pull, the 1-layer decoder, G, the 800-candidate fan. No interval on any number; no other benchmark. Competitor PDMS in Tab. 1 are PUBLISHED-SECONDARY to us (DriveSuprim 89.9, WoTE 88.3, DIVER 88.3, ARTEMIS 87.0, Hydra-MDP 86.5 R34 / 90.3 V2-99, GoalFlow 85.7 R34 / 90.3 V2-99).

### 2c. Ranking of lever size across the two papers (PUBLISHED magnitudes; LiDAR-based; for ranking only)

1. Waypoint-indexed spatial cross-attention in the decoder: +32.0 (88.1 vs 55.1 vs 87.1 base) [DD1 Tab. 3]
2. v1 -> v2 RL+selector pipeline: +3.1 (RL ~ +2.1, selector +1.0) [DD2 Tab. 1/9]
3. Truncated-diffusion anchored prior vs extrapolated prior: +3.4 (84.7 -> 88.1) [DD1 Tab. 8]
4. N_infer 10 -> 20 samples: +3.2 [DD1 Tab. 6]
5. Diffusion decoder vs UNet decoder: +2.4 [DD1 Tab. 2/3]

---

## 3. REFe's measured lever history (all MEAS; T1-class NAVSIM v1.1 PDMS x100; paired log-cluster bootstrap 136 logs, 10,000 draws, seed 20260927 unless stated; one training seed per arm — H-ESTIM-SEED-1)

### 3a. The ladder to P6 and beyond

| step | PDMS (level) | delta (paired CI) | what changed | source |
|---|---|---|---|---|
| REFe final run (DINOv3 ViT-L student, teacher-label scorer, no route fix) | 83.24 [81.77, 84.63] (full navtest; sub200 84.18) | vs stand-still +; floors STOP 61.82, CV 20.65 | 25-epoch paper-style IL on teacher targets, scorer on teacher's calculators | REG §14.1 Status row |
| + Amendment 9 route fix (`goal_fix=pdm_route`, NAVSIM route correction for the nav goal) | 84.46 [83.18, 85.77] | **+1.22 [+0.59, +2.07]** over 83.24 | test-time off-route goal repair | REG §14.1; PK/raw/2026-10-04-navtest-final/RESULT_ROUTEFIX_FULL_NAVTEST.md |
| SFT-1 (scorer-only, teacher labels) | held-out | arm A +0.01 [-0.20,+0.25]; arm B -0.65 [-1.47,+0.27] | FAILED stage 1 | GAC D-REFE-SFT-1 |
| SFT-3 (scorer-only, teacher labels, expected-score loss) | navtest 923 tokens 85.61 -> 85.40 | **-0.20 [-1.30,+0.92]** | FAILED: held-out gain did not transfer (labels were the defect) | GAC D-REFE-SFT-3 |
| **SFT-4 arm B u400** (scorer-only fine-tune on **NAVSIM PDM targets** + teacher lane output as 7th head + expected-reward loss lam 1.0; update 400 of 2,335; 146,185 labels) | **88.25 [87.05, 89.36]** | **+3.79 [+3.05, +4.54]** over 84.46; 0/21 long/lat components adverse; NC +0.81, DAC +1.87, EP +4.50, TTC +1.94 | the single largest REFe lever: supervise the scorer on the benchmark's own simulator scores | GAC D-REFE-SFT-4, D-REFE-GAP-CI |
| **P2** (joint fine-tune: PDM targets on all 174,912 sets, scorer context un-detached so PDM loss reaches LoRA; 3 epochs, lr 5e-5, 1,209 steps) | 88.82 [87.86, 89.77] | **+0.57 [+0.02, +1.18]** over u400 (EP +1.14; 3/21 longitudinal adverse). Seed replicate P2-s1: +0.90 vs u400 but TTC -0.49 adverse => NOT REPLICATED by rule; seed floor 0.33 | complete labels + un-detached context + joint LoRA (confounded) | GAC D-REFE-P2-R2, H-REFE-P2-REP-1; PK/eval/RESULT_P2.md |
| **P6** (paper-faithful FULL retrain: 25 epochs from DINOv3+fresh LoRA, **online PDM labels on each sample's own proposals lag 0**, un-detached scorer context, command nav, unwrapped yaw, lr 2e-4 full bank from step 0) | **91.20 [90.41, 91.98]** | **+2.95 [+2.19,+3.77] vs u400; +2.38 [+1.70,+3.05] vs P2.** EP +5.84, DAC +1.37 (vs u400); NC -0.09, TTC -0.54 not separated. 9/21 family comps adverse vs u400 (distances-to-human worse while PDMS rose) | a **bundle** — no per-lever attribution (labels-on-own-proposals, command nav, yaw unwrap, schedule, fresh init all moved together) | GAC PREREG_P6 RESULT; REG §14.3 |
| P7 (P6 + drivable-area aux head + session reserve + yaw input) | 91.07 [90.20, 91.93] | **-0.12 [-0.51,+0.28] vs P6** | NOT PROVEN, no gain | GAC D-REFE-P7-READ-1; REG §14.4 |
| P7field F / C (P7 + 2,000 steps, with / without field loss) | 91.15 / 91.24 | F-C -0.08 [-0.38,+0.20] | no effect | REG §14.5 |
| **P5-C C1** (P7 + 2,000 steps on optimised-privileged-driver tracker-aware labels RJ5->Tc20s->P5-R) | **92.55 [91.80, 93.26]** (C1r seed replicate 92.67) | **+1.17 [+0.67,+1.65] vs C0 (raw-label 2,000 steps, 91.38)**; EP +2.49; but transparent-frame -2.31; verdict **GUARD-FAIL TM+C, NOT ADOPTED**; seed floor F=0.116 | gain tracks NAVSIM's tracker (tracker-dependent +3.48) | REG §14.6; GAC D-REFE-P5C-READ-1 |
| human logged future (reference) | 94.55 [93.78, 95.23] | gap from C1 = 2.00; from P6 = 3.35 | — | REG §14.6; GAC D-P6-GAP-1 |

### 3b. Levers that FAILED or were inert (all MEAS)

| lever | result | source |
|---|---|---|
| SFT-1 / SFT-3 scorer fine-tune on **teacher** labels | no transfer (-0.20 on navtest) — labels, not optimiser, were the problem | GAC D-REFE-SFT-1, -3 |
| RL-S1 (EPO on u400) arms R0 / R0b / R0d | all killed by the pre-registered TTC guard: R0 +1.16 held-out but TTC -1.00; free-point R0B +0.55 navtest but NC -0.25, TTC -0.40 => "no zero-training scorer point deployable-safe" | GAC D-REFE-RLS1-R0, D-REFE-FREEPOINT-1 |
| SELRULE-DAC (re-weight scorer's own DAC head at selection) | +0.0235 [+0.0002,+0.0546], 11/12,146 picks changed: inert | GAC D-REFE-SELRULE-DAC-CONFIRM |
| S1 aux drivable-area head on frozen features / P7 head | not promoted (IoU ~0.50 vs 0.80 bar); P7 -0.12 | PK/PREREG_P6.md note; GAC D-REFE-P7-READ-1 |
| SCORER-FT T (head-level rank loss on C1) / P (pick-level rank loss) | T 91.77 vs C 92.67 = -0.90 [-1.20,-0.59]; P 90.13 = -2.55 [-3.05,-2.09]; both TTC/NC/DAC adverse | REG §14.6 |
| P2 seed replicate | NOT REPLICATED by rule (TTC adverse) | GAC H-REFE-P2-REP-1 |
| H-P6-SCORER-SPEED-1 | REFUTED as written: P6's slow-pick share 0.224 vs bar 0.20 (u400 0.412); pessimism reduced to ~40 %, not removed | GAC H-P6-SCORER-SPEED-1 RESULT |
| P4 teacher ceiling | teacher 89.81 [88.56,91.00] < P6 91.20: **student already exceeds the privileged teacher**; 87.2 % of teacher's DAC failures are NAVSIM tracker effects; tracker-compensated teacher plans 94.10 (EXPLORATORY) | GAC D-REFE-TEACHER-NAVTEST-1, D-REFE-TEACHER-REVIEW-1 |

### 3c. Where P6's remaining error sits (MEAS, point decomposition, no interval)

- human 94.55 - P6 91.20 = 3.35 = zeroed tokens (NC*DAC=0) **3.04** + TTC **1.53** + EP **-1.20** + comfort -0.02 (GAC D-P6-GAP-1). On non-zeroed tokens P6's EP 89.88 vs human 86.92.
- Selection quality (all 64 proposals scored on all 12,146 tokens): pick **91.20**, random proposal **67.37 [65.92, 68.80]**, best-of-64 **97.90 [97.46, 98.33]**; regret 6.70 = zero picks with non-zero alternative 2.81 + TTC-0 picks 1.58 + rest 2.32; best of P6's top-5 by its own rule 94.47 (P6_RESULT.md, `selection/`).
- u400: 86.0 % [80.2, 91.7] of its 529 zeroed tokens had a safe proposal in the fan => selection-bound (GAC D-REFE-C3-SCORERBOUND-1).
- The fan (generation) quality is not the limiter; the scorer's ability to rank proposals by simulator score is.

---

## 4. What REFe has that a hierarchical world model does not need to give up (only source-supported items)

1. **Vision-only at inference holds.** P6 is 4 cameras, no LiDAR, no map/BEV at inference, and still reaches 91.20 (vs DD v2's camera+LiDAR 91.2 with a ResNet-34 and a trained BEV head). MEAS REG §14.3; PK/SPEC_P6 §1 row "map / BEV information". (Same-benchmark, different protocol: not an ablation — no LiDAR-removed DD number exists, see §2a.)
2. **A navigation command is an admissible input** (PI 2026-09-28: nav commands IN; used in P6 via `--nav-mode command`). PK/SPEC_P6 §1 row "nav input".
3. **Privileged information is allowed at LABEL time, not inference** (PI 2026-08-03 ruling in CLAUDE.md) — REFe's whole recipe uses it: privileged DriveRL teacher for proposals, NAVSIM PDM simulator (map + future agents) for scorer targets. This is the same split DD v2 uses for its RL reward (PDM simulator at training only).
4. **Frozen foundation encoder + small trainable head works**: 18.99 M trainable (5.9 %) of 322 M, frozen DINOv3 ViT-L + rank-32 LoRA. MEAS REG §14.3.
5. **A learned fan-scorer trained on the benchmark's own simulator scores is the dominant lever**: SFT-4 +3.79, P6 +2.38 over P2 (bundle), vs a best-of-64 ceiling of 97.90. The proposal generator itself already holds the answer (best-of-64 97.90, random 67.37). MEAS (§3c). The analogous DD v2 lever: selector +1.0, RL ~+2.1 (§2b).
6. **Measured ego kinematics enter as one token added late to the queries** (REFe) — same late-injection pattern DD v1/v2 use (ego as one decoder key/value token, GAC H-EGO-LIT-1/2). No source here says early/per-anchor injection is needed. Caution for synthesis: the programme's vision-only-at-inference rule concerns what the classifier may see; P6 does take measured ego kinematics (7 scalars) — consistent with the PI's "inputs = measured ego motion" ruling (memory: pi-ruling-yaw-rate-not-steer), not a LiDAR-class privileged channel.

Not supported by the sources and therefore NOT claimed: that any hierarchy/world-model component adds or costs PDMS; that REFe's levers transfer to a non-NAVSIM benchmark; per-lever attribution inside P6's bundle.

---

## 5. Gaps / could-not-find

- DD v1 LR schedule, warm-up, weight decay and aux-loss weights: not found (searched: DD1 §4.2, Supp. A, DD2 §5.2 + Tab. 7, DD2-RES recipe table). DD v1 total params only as 60 M (Tab. 3/4).
- DD v2 total parameter count: not found (searched: DD2 text, supp., DD2-RES §1.2).
- Any LiDAR-removed / camera-only DiffusionDrive number: not found (DD1/DD2 tables, GAC).
- DD1 Table 8 row labels (train vs infer prior for the 81.3 row) are ambiguous in text extraction; PDF page rendering was unavailable (no pdftoppm).
- DD1 Tab. 1 competitor columns are misaligned in text extraction; only values stated in prose are quoted. The Tab. 2 per-sub-score rows were taken from prose deltas (84.0/84.6/85.7/88.1).
- SFT-4 sub-score deltas in §3a are derived by me from GAC D-REFE-SFT-4's before/after values (84.46 -> 88.25 pair).
- DriveZero paper (2609.06055) PDF itself not re-read; its numbers (94.55, Table A12/A13) are INH via PK/SPEC_P6_PAPER_FAITHFUL.md and GAC.
- P6 per-lever attribution does not exist (bundle). P6's slot-5 ego content: see GAC D-PI-YAWRATE-3 amendment (not read here).

## 6. Files written

- `E:/Projects/TanitAD-artifacts/mm/gapinv/WORKS_RECIPE.md` (this file)
- scratch text extracts in `E:/Projects/TanitAD-artifacts/mm/gapinv/tmp_a/`: `dd1.pdf`, `dd1.txt`, `dd2.txt`, `library.json`, `refe_model.py` (copies from the git mirror; the PDF is 26 MB).
