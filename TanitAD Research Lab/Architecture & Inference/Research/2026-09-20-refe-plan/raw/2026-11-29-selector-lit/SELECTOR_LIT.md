# NAVSIM selector literature pass (2026-11-29)

Scope: how published NAVSIM planners SELECT among candidate trajectories; what raised EP without losing NC/DAC/TTC; what each selector component is worth.
Library: `E:/Projects/TanitAD/TanitAD Research Lab/Library/` (tag `navsim-selector`). Every PDF below was read in full-text from the banked file (`pdftotext`), not from an aggregator.

Evidence classes: PUBLISHED = the paper's own table (cited as Tab.). INFERRED = my reading of a garbled table. HYPOTHESIS = no paper tests it. Splits: **nt-v1** = navtest PDMS; **nt-v2** = navtest EPDMS (NAVSIM v2 metrics on the navtest scenes); **nh** = navhard two-stage EPDMS; **nv** = navval PDMS. ⛔ EPDMS and PDMS totals are never compared below; deltas only inside one row group.

Our reference point (not published): C1 92.55 PDMS, oracle@64 99.35, perfect NC+DAC filter 94.89. Closest published analogue is CLOVER's DrivoR baseline: 64 proposals, argmax of PDMS on predicted sub-scores, **oracle@64 99.33, selected 93.69 (gap 5.64)** (CLOVER Tab.5, nt-v1). So our gap structure is the published norm, and the published frontier is 94.5 PDMS (NC 99.1 / DAC 99.0 / TTC 96.9 / EP 91.7, CLOVER Tab.1), i.e. EP is already at frontier level and NC/DAC are what is missing.

## 1. Findings by question

### Q1 Aggregation
* **Form.** Hydra-MDP (2406.06978 Eq.11): `cost = -(w1 log S_imi + w2 log S_NC + w3 log S_DAC + w4 log(5 S_TTC + 2 S_C + 5 S_EP))`; lowest cost chosen. Weights "by grid search", typical ranges w1 0.01-0.1, w2,w3 0.1-1, w4 1-10, "prioritize rule-based costs over imitation". The split used for the grid is NOT stated (UNVERIFIED). Hydra-MDP++ (2503.12820 Eq.9) generalises it (penalty metrics log-weighted, weighted metrics inside a log of a sum).
* **Published coefficients.** DriveSuprim (2506.06659 App. Tab.8, v1): imitation 0.05, NC 0.5, DAC 0.5, EP 5, TTC 5, C 2 (the outer weight of the averaged group is not tabulated: UNVERIFIED); v2 Tab.9: imitation about 0.02, NC/DAC 0.5, TTC/LK 5, with the other columns misaligned in the extraction (UNVERIFIED). WoTE (2504.01941): w1 0.1 (imitation), w2=w3 0.5 (NC, DAC), w4 1.0. DrivoR (2601.05083 App. Tab.8-10): all-1 (exact PDMS) for v1, retuned on navhard-warmup for v2 to get a "safety-oriented agent". CLOVER/SparseDriveV2: exact PDMS on predicted sub-scores. So **three families disagree**: exact PDMS (DrivoR, CLOVER), tuned log-weights with a small imitation term (Hydra family, WoTE), direct BCE on the composed PDMS (iPad Eq.4-5).
* **Value of the weights.** Hydra-MDP++ Tab.3 (R34, nt-v1): weighted confidence W on vs off = PDMS 85.0 -> 86.5, **DAC 92.0 -> 96.0, EP 80.4 -> 81.0**, NC 97.5 -> 97.4, TTC 91.8 -> 92.8. Hydra-MDP Tab.1 (V8192, nt-v1): 83.0 -> 85.7 with W (NC 97.9->98.1, DAC 91.7->96.1, EP 77.6->77.8, TTC 92.9->93.9). The "W off" aggregation is not defined in either paper (UNVERIFIED), so this is an effect of tuned-vs-untuned, not of log-sum-vs-product.
* **Components vs composed score.** DrivoR Tab.6 (nv, ViT-S, same decoders): predicting 6 sub-scores 90.0 vs one composed score 88.2 PDMS (+1.8). Row mapping INFERRED from the text; the table extraction is garbled. DrivoR also finds separating the scorer from the generator (stop-gradient + re-embedding the decoded trajectory) worth +3.5 (84.7 -> 86.8 -> 88.2, INFERRED rows).
* **Calibration (isotonic / temperature) before aggregating:** none found in the 20 NAVSIM papers I read or in two web sweeps (absence at two locations, not proof). Closest items: (a) the log-coefficients above act as a power transform of each probability (a temperature); (b) DriveSuprim Tab.13 compares soft-label schemes at training time, not post-hoc calibration; (c) CLOVER lists "score calibration" as future work.
* **Expected PDMS vs product of marginals:** no paper compares them. Every sub-score selector uses the product of marginals; NC and DAC are predicted by independent heads, and their joint is never modelled. HYPOTHESIS.

### Q2 Imitation / human-likeness term
* **Definition.** Hydra-MDP Eq.8-9: `y_i = softmax_i(-||T_human - T_i||^2)` over the vocabulary, trained with cross-entropy; inference uses `log S_imi` with a small weight (0.01-0.1). DriveSuprim adds a "soft" version (shifted human trajectory): Tab.12 nt-v2 EPDMS 82.6 (shift 0), 83.0 (0.5), 83.1 (1.0), 82.7 (2.0).
* **Measured effect of the term at selection (WoTE Tab.4, nt-v1, 20-epoch ablation, inference reward weights toggled):** simulation-reward-only NC 97.9 / DAC 92.5 / EP 77.7 / TTC 93.4 / PDMS 83.5; imitation-only NC 96.5 / DAC 94.7 / **EP 79.2** / TTC 90.1 / 83.6; both 98.0 / 94.7 / **79.9** / 93.4 / **85.6**. Row-to-column assignment INFERRED from checkmark placement. Reading: imitation raises EP and DAC and costs NC/TTC; rule rewards do the opposite; the pair is complementary, and the combination has the best EP.
* **Training-side evidence (DriveDPO 2509.17940 Tab.3, R34, nt-v1, policy distillation, not inference weights):** human-only 82.5 (EP 77.5, DAC 91.2), rule-only 87.2 (**EP 85.9**, NC 95.3, TTC 88.7), unified log-sum 88.8 (EP 84.0, NC 97.9, TTC 93.6). Rule-only gets EP and loses NC/TTC; the human term pays for safety with ~2 EP.
* **ZTRS (2510.24108 Tab.3, nt-v2):** the no-human-demonstration scorer has the lowest EP of its group (R34 80.1 vs DriveSuprim 88.4 / Hydra-MDP++ 83.1); the paper itself says imitation methods get higher EP by mimicking humans. Confounded by architecture.

### Q3 Coarse-to-fine / progressive selectors (ablation deltas)
| Component | Paper, table, split | PDMS or EPDMS | EP | NC | DAC | TTC |
|---|---|---|---|---|---|---|
| single-stage -> multi-stage (8192->256 filter, per-layer scoring) | DriveSuprim Tab.5, R34, nt-v2 | 81.4 -> 82.4 (+1.0) | 83.1 -> 87.0 (+3.9) | 97.2 -> 97.5 | 97.5 -> 96.4 (-1.1) | 96.5 -> 96.4 |
| + rotation aug | same, Tab.5 | 82.4 -> 82.7 (+0.3) | 87.0 -> 87.9 | 97.5 -> 96.9 (-0.6) | 96.4 -> 96.9 | 96.4 -> 96.0 |
| + EMA self-distillation (soft labels, clip 0.15) | same, Tab.5 | 82.7 -> 83.1 (+0.4) | 87.9 -> 88.4 | 96.9 -> 97.5 | 96.9 -> 96.5 | 96.0 -> 96.6 |
| decoder 3->6 layers only (control) | DriveSuprim Tab.6, nt-v2 | +0.3 | n/r | n/r | n/r | n/r |
| coarse-to-fine selector | DDv2 (2512.07745) Tab.8, R34, nt-v1 | 89.7 -> 89.9 (+0.2) | 85.4 -> 85.5 | 97.9 -> 98.0 | 97.4 -> 97.4 | 94.1 -> 94.3 |
| + margin-rank loss on continuous metrics | DDv2 Tab.8 | 89.9 -> 90.1 (+0.2) | -> 85.7 | -> 98.1 | -> 97.6 | -> 94.5 |
| swap selector only (DiffusionDrive -> DDv2 selector) | DDv2 Tab.9, nt-v1 | 88.1 -> 89.1 (+1.0) | 82.2 -> 86.8 (+4.6) | 98.2 -> 97.2 (-1.0) | 96.2 -> 97.0 | 94.7 -> 92.2 (-2.5) |
| soft-label threshold m=0 vs 0.15 | DriveSuprim Tab.11, nt-v2 | 82.6 vs 83.1 | n/r | n/r | n/r | n/r |
| soft labels vs label smoothing / temp-CE | DriveSuprim Tab.13, nt-v2 | 83.1 vs 82.5 / 82.7 | n/r | n/r | n/r | n/r |
| top-K to refine: 256 best | DriveSuprim Tab.10, nt-v2 | 83.1 (K=256), 82.9 (512), 83.0 (1024), 81.8 (64, 6 layers) | | | | |

* **What raised EP with no NC loss:** the DriveSuprim multi-stage step (EP +3.9, NC +0.3, but **DAC -1.1**) and its self-distillation (EP +0.5, NC +0.6, DAC -0.4). The DDv2 "selector swap" is the cautionary row: EP +4.6 with NC -1.0 and TTC -2.5.
* **Oracle top-K (DriveSuprim Tab.1, nt-v1, ViT-L):** top-1 91.9, top-4 94.5, top-16 96.1, top-256 98.7; human 94.8. A perfect filter to 16 candidates already beats humans.
* **CLOVER (2605.15120), 64 proposals, nt-v1:** selected 93.69 -> 94.13 (diversity supervision) -> 94.48 (closed-loop refinement); oracle 99.33 -> 99.76 -> 99.39 (Tab.5/6). Scorer is refit to **true sub-scores of its own generated proposals** with the evaluator in the training loop (train-only privilege, so admissible). Components: single-expert 93.7, diversity only 94.1, closed-loop only 93.8, full 94.5 (Tab.6). K=32/64/96: 93.9/94.5/94.4. Fixed-pool scorer diagnostic (Tab.20): train 95.0 vs test 92.4 selected PDMS for DINOv2-S; bigger/video backbones add 0.2-0.4 test. Seeds: 94.488/94.502/94.492 (n=3, spread <0.02, Tab.21). Cost: 4-5 days on 4xA100 with CPU evaluator in the loop (Tab.19).
* **Vocabulary density (SparseDriveV2 2603.29163 Tab.1, Hydra-MDP, nt-v2):** 1k 85.02, 2k 85.80, 4k 86.33, 8k 86.78, 16k 87.35 EPDMS; coverage is not our bottleneck (oracle 99.35), included for completeness. SparseDriveV2 itself: 92.0 PDMS (R34).
* **iPad** (2505.15111): single BCE on the composed PDMS, 91.7 PDMS (EP 88.0). Ablations are on the encoder/aux tasks, not on the scorer, so no selector delta.
* **TrajHF** (2503.10434): the "PDMS selector" row (94.3) is an oracle upper bound, not a deployable selector; its own EM selection from 15 samples gives 87.6. No lever.
* **GTRS** (2506.06664, navhard only): trained on coarse+fine vocabularies; Tab.1 shows dense-vocab training and vocabulary dropout worth +3 to +11 EPDMS on nh, with inference-vocabulary effects that do not transfer to navtest. Not usable as a navtest lever.

### Q4 Targeted / hard-scenario data
* **Rotation augmentation (DriveSuprim):** +0.3 EPDMS (nt-v2, Tab.5); turn-subset gains are larger: left turn >30 deg 68.7 -> 71.6 (+2.9), right 77.7 -> 79.7 (+2.0), near-straight 87.2 -> 88.1 (+0.9) (Tab.7, nt-v2, vs Hydra-MDP++ not vs its own ablation). The share of turning scenes is stated as 8 % in v1 and 18 % in v3: **the paper contradicts itself, cite neither**. GTRS-Aug (same augmentation + refinement training) 43.4 vs 40.6 baseline scorer on nh (+2.8, confounded with refinement).
* **Where planners lose points (published):** DriveSafer (2605.16737 Fig.5, navtest, DiffusionDrive): **653 of 12,146 scenes have PDMS = 0; 448 have DAC = 0**; collisions are the other main class. DriveSafer cuts these to 340 / 154 using the HD map at inference and a map-based safety scorer, so the *method* is inadmissible for us, the *diagnosis* (DAC-0 dominates) is usable. DriveSuprim Tab.7: turns lose most.
* **Failure-memory TTT (DriveVLA-M0 2608.10413 Tab.3-4, nt-v1, base 91.0):** map+agent retrieval + test-time tuning 92.3 (EP 87.7 -> 89.6, NC 98.4 -> 98.9, DAC 97.1 -> 97.7, TTC 95.2 -> 95.0). Needs gradient steps at inference and an ego-status embedding in the retrieval key (library note says ego at inference; admissibility UNVERIFIED).
* **Evaluator-filtered pseudo-experts (CLOVER Stage 1):** +0.4 selected PDMS, raises oracle to 99.76 and the low-score tail (Tab.5). Uses metric-cache privileges at train time only.
* **No paper reports navtrain hard-case mining or scenario-weighted sampling for a selector with an isolated ablation.** FlowDrive (2509.21961) shows trajectory-cluster balancing helps on nuPlan Val14, not NAVSIM, so it does not count.

### Q5 Ensembles / multiple heads
* Hydra-MDP (2406.06978 Tab.2, nt-v1): sub-score ensemble of three backbones; row C 91.0 vs best single B 90.3 (+0.7; NC 98.4 -> 98.7, DAC 97.8 -> 98.2, TTC 93.9 -> 95.0, EP 86.5 -> 86.5). Whether row C is the sub-score ensemble or a mixture-of-encoders model is UNVERIFIED (table layout).
* GTRS (Tab.2, nh Stage 1/final EPDMS): two-model GTRS-E-Lite 46.6 vs 43.4 / 44.7 singles; six-model GTRS-E 49.4 vs best single 45.3 (+4.1). Ensemble NC 98.9 / DAC 99.3 but EP 75.2 vs 72.8-77.2 for singles: ensembling mostly buys safety, not progress. nh numbers do not transfer to navtest.
* DriveVer (2607.00399, nt-v1): a 34 M-parameter verifier on top of DrivoR changes PDMS 93.7 -> 93.8 only; its confidence head is what prevents harm on strong planners (Tab.3). Not a lever for a 92.5+ planner.

## 2. Lever table

| # | Lever | Paper (library key) | Split | Delta PDMS / EP / NC / DAC | Needs | Admissible (vision-only, no HD map)? | Cost on our setup |
|---|---|---|---|---|---|---|---|
| L1 | Tuned log-weights on sub-scores (+ small imitation term 0.02-0.1) | 2406.06978 T1; 2503.12820 T3 | nt-v1 (R34) | +1.5 / +0.6 / -0.1 / +4.0 vs untuned (baseline undefined) | per-metric heads already exist; a held-out split to tune on | yes | inference only, 0 GPU; hours |
| L2 | Imitation-prior term vs rules only | 2504.01941 T4; 2509.17940 T3 | nt-v1 | WoTE both vs sim-only: +2.1 / +2.2 / +0.1 / +2.2 (20 ep, INFERRED rows); DriveDPO unified vs rule-only +1.6 / -1.9 / +2.6 / 0 | distance-to-human score head | yes (human label train-only) | small head; one retrain or a post-hoc fit |
| L3 | Soft-label EMA self-distilled score targets, threshold 0.15 | 2506.06659 T5, T11, T13 | nt-v2 | +0.4 / +0.5 / +0.6 / -0.4 | EMA teacher | yes | one scorer retrain; no inference cost |
| L4 | Margin-rank loss on continuous metrics (EP) | 2512.07745 T8 | nt-v1 | +0.2 / +0.2 / +0.1 / +0.2 | none | yes | loss term; scorer retrain |
| L5 | Coarse-to-fine, layer-wise scoring, top-K re-score | 2506.06659 T5-T6, T10; 2512.07745 T8 | nt-v2 / nt-v1 | +1.0 / +3.9 / +0.3 / -1.1 (nt-v2); +0.2 (nt-v1) | second scorer stage | yes | scorer retrain; at 64 proposals the filter is weak |
| L6 | Components not composed score; decoupled scorer (stop-grad + re-embed) | 2601.05083 T6 | nv | +1.8 for components; +3.5 for separate decoders + decoupling (INFERRED) | none | yes | only if C1 has not already done it |
| L7 | Rotation augmentation | 2506.06659 T5, T7 | nt-v2 | +0.3 / +0.9 / -0.6 / +0.5; turns +2.0 to +2.9 | image-level 2-D rotation; trajectory rotation | yes | retrain; image pipeline change |
| L8 | Scorer refit on own proposals' true sub-scores, closed loop | 2605.15120 T5, T6, T20 | nt-v1 | 93.7 -> 94.5 (diversity 94.1, closed-loop only 93.8) | evaluator in training loop | yes | 4-5 days on 4xA100; heavy |
| L9 | Multi-model sub-score ensemble | 2406.06978 T2 (UNVERIFIED row); 2506.06664 T2 | nt-v1 / nh | +0.7 (nt-v1); +1.9 to +4.1 (nh) | K scorer models | yes | xK inference of the scorer only |
| L10 | Aggressive 2nd regression target (progress) | 2601.05083 T7 | nv | +0.6 PDMS (v1); hurts v2 (-1.6 EPDMS) | spline-accelerated reference | yes | generator change; sub-scores not reported |
| L11 | Failure-memory test-time tuning | 2608.10413 T3 | nt-v1 | +1.3 / +1.9 / +0.5 / +0.6 | test-time gradient steps; ego embed | UNVERIFIED | high |
| L12 | Map-based safety rescoring | 2605.16737 | navtest | PDMS=0 cases 653 -> 340 | HD map | **no** | n/a |

## 3. Ranked shortlist for C1's selector

1. **L1 + L2: re-tune the aggregation weights with an imitation-prior term, on a held-out slice of navtrain, never on navtest.** Evidence: PUBLISHED that tuned weights moved DAC +4.0 and PDMS +1.5 (Hydra-MDP++), and that the imitation term raises EP by ~1.5 against rules-only (WoTE, INFERRED). For us: our refit made picks safer but slower (EP 91.9 -> 87.2); the published pattern says a human-likeness prior gives EP back at some NC/TTC cost, so a 2-D grid over (w_imi, safety exponent) traces the frontier at zero GPU cost. Expected effect on PDMS: ESTIMATED 0 to +0.5, sign uncertain; the grid itself is the experiment. Control: replicate by seed of the held-out split; the published CLOVER seed spread (<0.02) is not our floor.
2. **L3 (+ L4): soft-label EMA targets and a rank loss on EP/continuous sub-scores for the scorer heads.** PUBLISHED +0.4 EPDMS (+0.5 EP, +0.6 NC) and +0.2 PDMS respectively, no inference cost. ESTIMATED for C1: +0.2 to +0.4 PDMS, retrain of the heads only.
3. **L5: a second-stage re-scorer over the top-8 to 16 of the 64 proposals with layer-wise losses.** PUBLISHED +1.0 EPDMS with EP +3.9 and NC +0.3 (the one published EP gain without NC loss), but DAC -1.1 and designed for 8192 -> 256; the oracle top-16 is 96.1 vs top-1 91.9 (DriveSuprim Tab.1), so the headroom exists. ESTIMATED at 64 proposals: +0.2 to +0.5.
4. **L9 (cheap form): average sub-scores across K scorer heads or EMA/seed checkpoints before aggregating.** PUBLISHED only across models and mostly on nh (safety up, EP flat or down); on navtest +0.7. ESTIMATED +0.2 to +0.5, and it shrinks the NC/DAC miss rate, which is what C1 is missing (94.89 ceiling for a perfect filter).
5. **L7 + L8 (proposal-conditioned hard-case data):** rotation augmentation (+0.3 EPDMS, turns +2 to +3) and scorer refit on own-proposal true sub-scores (CLOVER 93.7 -> 94.5 with diversity). Highest published upside, highest cost; do after 1 to 4 and only if the residual loss concentrates in turns or DAC=0 scenes (check with our own per-scene failure table first).

Not recommended: L11/L12 (inference-time gradients, map), L6 unless C1 shares a trunk between generator and scorer, TrajHF's PDMS selector (oracle).

## 4. Caveats and open items
* No published calibration of sub-scores and no expected-PDMS-vs-product comparison exists in what I read: both are HYPOTHESIS for us; an isotonic fit per head on a held-out slice is cheap to pre-register.
* Table-extraction ambiguities (marked INFERRED / UNVERIFIED): Hydra-MDP Tab.2 row C, DrivoR Tab.6 row labels, WoTE Tab.4 row-to-column map, DriveSuprim v2 inference-coefficient columns, the baseline of "W off".
* Which weight-tuning split Hydra used is not stated; do not assume navtest-free.
* Deltas above are each from one training run in the source papers; except CLOVER (3 seeds, <0.02) none reports a replicate. Per our `H-ESTIM-SEED-1` rule, deltas under ~0.3 PDMS need our own replicate arm.

## 5. Manifest (banked, tag `navsim-selector`)
2406.06978 Hydra-MDP; 2503.12820 Hydra-MDP++; 2506.06659 DriveSuprim; 2506.06664 GTRS; 2510.24108 ZTRS; 2504.01941 WoTE; 2505.15111 iPad; 2512.07745 DiffusionDriveV2; 2509.17940 DriveDPO; 2605.15120 CLOVER; 2601.05083 DrivoR; 2603.29163 SparseDriveV2 (newly banked); 2503.10434 TrajHF; 2607.00399 DriveVer; 2605.16737 DriveSafer (newly banked); 2608.10413 DriveVLA-M0. All under `TanitAD Research Lab/Library/papers/`; `kb_add.py --verify` run at the end.
