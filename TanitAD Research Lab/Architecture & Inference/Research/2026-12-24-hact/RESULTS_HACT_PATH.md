# HAct reading each plan along its own path: result

Read 2026-12-25 on Thor. Card `PREREG_HACT_PATH.md` (sha256 d36bc781…, sealed before any training of arms P and PL), commit 35faff51, four launch-gate PASS files. All numbers are MEASURED by us unless marked.

**Tier:** NAVSIM v1.1 PDMS, open loop; the other vehicles replay their recording and do not react.
**Estimator:** paired bootstrap over logs, B 2,000, 95 %. The two training seeds share one draw of logs. It answers "another draw of logs", not "another training run".

## 1. Verdict: PATH-PASS, arm carried on: PL

P is arm B (no imagination, encoder frozen) plus the encoder's 26 x 64 patches along each plan's own path, each level its own stretch. PL is P with the world-model terms weighted by 0.0013.

| bar | needed | read | |
|---|---|---|---|
| 1. P minus the planner's own pick, R1 | at least +1.0, interval above 0 | **+2.70 [+1.80, +3.74]** | PASS |
| 2. P minus B, R2 | at least +0.5, interval above 0 | **+2.74 [+2.09, +3.54]** | PASS |
| 3. no safety or progress term separated worse than the planner, R1 | none | none; all four separated **better** | PASS |
| 4. balance, PL minus P, R2 | interval above 0, states spread | **+0.43 [+0.19, +0.66]**, spread 1.09 to 1.17 | PL is carried on |
| detail: path cells averaged to 8 x 20 must lose, R2 | interval below 0 | P -1.72 [-2.22, -1.22], PL -1.82 [-2.40, -1.31] | PASS |
| place: path cells of another drive must lose, R2 | interval below 0 | P -13.7 [-15.4, -12.3], PL -14.5 [-16.3, -13.0] | PASS |

K1 (untrained P changes no pick), K2 (banked scores) and K3 (room 8.29) pass. A second program with its own code and 20,000 draws gives the same means (within 5e-5) and the same verdicts on every row.

| set | arm | NC | DAC | TTC | EP | PDMS |
|---|---|---:|---:|---:|---:|---:|
| R1, 2,089 scenes, 30 logs | planner alone | 98.27 | 98.52 | 94.90 | 86.89 | 91.37 |
| | B, seeds 0 / 1 | 98.85 / 98.77 | 98.76 / 98.95 | 95.74 / 95.72 | 87.08 / 86.78 | 92.07 / 92.02 |
| | **P**, seeds 0 / 1 | 99.26 / 99.10 | 99.55 / 99.52 | 97.44 / 96.65 | 89.57 / 89.73 | **94.21 / 93.92** |
| | **PL**, seeds 0 / 1 | 99.03 / 99.23 | 99.23 / 99.59 | 96.67 / 96.79 | 89.82 / 90.13 | **93.81 / 94.20** |
| R2, 7,999 scenes, 90 logs | planner alone | 98.52 | 95.51 | 95.29 | 81.99 | 87.73 |
| | B, seeds 0 / 1 | 98.86 / 98.91 | 96.70 / 96.61 | 95.97 / 95.95 | 84.07 / 83.82 | 89.66 / 89.51 |
| | **P**, seeds 0 / 1 | 99.21 / 99.17 | 98.43 / 98.49 | 96.88 / 96.66 | 87.26 / 87.26 | **92.35 / 92.30** |
| | **PL**, seeds 0 / 1 | 99.23 / 99.19 | 98.60 / 98.81 | 96.73 / 96.71 | 88.02 / 88.00 | **92.70 / 92.80** |

Beside the bars:
* PL minus planner, R1: +2.64 [+1.87, +3.65]; NC +0.87, DAC +0.90, TTC +1.83, EP +3.09, all separated better.
* P minus B, R1 (no shared recordings with training): +2.02 [+1.25, +2.90]. PL minus B: +1.96 [+1.26, +2.76]. PL minus P on R1: -0.06 [-0.37, +0.24], so the balance gain shows on R2 only.
* PL minus planner, R2: +5.02 as difference of the level rows. The planner was trained on R2's scenes.
* All four runs clear +1.0 on R1 alone: +2.84, +2.55 (P), +2.44, +2.83 (PL), each interval above +1.6.
* Scenes with score 0 on R1 (collision or off the road): planner 3.16 %, B 2.25 %, P 1.26 %, PL 1.41 %.
* Share of the room taken on 6,000 of its own training scenes: B 0.27, P 0.53 / 0.52, PL 0.54 / 0.56. On R1: 0.33 for P, 0.32 for PL.

## 2. The hierarchy now carries weight at every level

One level's say removed at a time, R2. In V only the tactical level counted.

| removed | P | PL |
|---|---|---|
| operative, path 0.5 to 2 s | -0.34 [-0.62, -0.07] | **-0.65 [-0.91, -0.43]** |
| tactical, path 0.5 to 6 s | -1.10 [-1.44, -0.79] | **-1.15 [-1.45, -0.87]** |
| strategic, path 4.5 to 6 s | -0.60 [-0.87, -0.34] | **-0.64 [-0.89, -0.42]** |

This says that a finished model needs all three. It does not say that three levels beat one level of the same size; no such arm was trained.

**World-model terms.** At a weight of 0.0013 the terms still do their work: the inverse-dynamics losses end at 0.013, 0.39, 0.78 (O, T, S; PL0) against 0.010, 0.34, 0.71 at full weight (P0), and no level has collapsed (spread 1.09 to 1.17). The full weight cost 0.43 points on R2.

## 3. Four families, R1 (against the planner's pick, both against the logged human drive)

Four cells per arm: two training seeds times two inference seeds of the planner. Every separated-worse row is listed.

| family | metric | P | PL |
|---|---|---|---|
| LONGITUDINAL | target-speed error (planner 0.68 m/s) | **worse** by 0.14 to 0.17 m/s, 4 of 4 | **worse** by 0.14 to 0.18, 4 of 4 |
| | time gap after 2 s | **shorter** by 0.21 to 0.31 s, 4 of 4 | **shorter** by 0.29 to 0.41 s, 4 of 4 |
| | smallest headway; smallest time gap | not separated | not separated |
| | smallest time to collision | +0.21 to +0.33 s, above 0 in 3 of 4 | not separated |
| LATERAL | cross-track error (planner 0.37 m) | **worse** by 0.09 to 0.11 m, 4 of 4 | **worse** by 0.09 to 0.12, 4 of 4 |
| | heading error | not separated | not separated |
| | yaw-rate error | **worse** by 0.004 to 0.005 rad/s, 4 of 4 | **worse** by 0.005 to 0.006, 4 of 4 |
| | curvature error | **worse** by 0.002 1/m, 4 of 4 | **worse** by 0.002 to 0.003, 4 of 4 |
| TACTICAL | same lateral manoeuvre as the human (planner 95.3 %) | **worse** by 2.4 to 2.8 points, 4 of 4 | **worse** by 2.3 to 2.8, 4 of 4 |
| | same longitudinal manoeuvre | not separated | not separated |
| STRATEGIC | end-point error of the plan (planner 1.55 m) | **worse** by 0.35 to 0.40 m, 4 of 4 | **worse** by 0.35 to 0.40, 4 of 4 |
| | follows the turn command, n 645 | +0.03, above 0 in 1 of 4 | not separated |
| | heading at the goal | not computed: the stored plans hold x and y only | same |

As with A, B and V: the scorer is trained on the benchmark's score and moves away from what the human drove. It drives further (progress +3) and follows a lead more closely. Choice between routes is not scored: no scene has such a label.

## 4. Looking for a mistake, because the gain is four times what the diagnosis suggested

The diagnosis promised +0.66 [+0.27, +1.09] on top of V. Its small heads judged safety only, on 5,000 scenes. Progress (EP) alone rose by 3.3 points here, which those heads could not show (HYPOTHESIS for the difference).

| possible mistake | check | result |
|---|---|---|
| shared drives between training and R1 | tokens, logs, recordings | none shared |
| an image from after the decision time in R1 | the car's own turning dates the images: shift between R1's last two images against the logged turn per half second, 160 scenes | matches the half second before the decision: median error 0.0052 rad, against 0.0113 for the one after |
| the same in training and R2 | time stamps, gate check with a planted fault | present frame |
| the reader | second program | same means, same verdicts |
| the gain is not from the image | another drive's cells | costs 13.7 points |
| a part that never trained | optimiser census | 229 tensors, every one moved, all four runs |

**Two limits this search found.**

1. **R1 tests new drives, not new streets.** All of R1 is in Las Vegas, and its scenes lie 0.4 m (median) from a training scene. R2's too (median 0.4 m), and 54 of its 59 recordings have other logs in training. On R2, by distance to the nearest training scene of HAct (exploratory, planner trained on all of them):

| distance | scenes, logs | P minus B | PL minus B | PL minus planner |
|---|---|---|---|---|
| under 2 m | 6,642, 87 | +2.68 [+2.09, +3.45] | +3.06 [+2.44, +3.93] | +4.85 [+4.04, +5.94] |
| 2 to 10 m | 867, 61 | +2.47 [+0.96, +4.08] | +2.92 [+1.00, +4.88] | +5.75 [+2.85, +8.48] |
| 10 to 60 m | 375, 35 | +3.72 [-0.18, +7.24] | +5.33 [+1.36, +8.46] | +7.40 [+3.07, +12.20] |
| over 60 m | 115, 7 | +5.14 [+2.06, +6.96] | +4.06 [+1.33, +6.80] | +1.36 [-3.33, +3.96] |

The gain over B does not fade with distance. The gain over the planner is not shown beyond 60 m; 7 logs are too few to say more.

2. **The gain is largest where the planner is weakest.** PL minus planner on R2: Pittsburgh +11.3 [+3.3, +20.0], Singapore +9.2 [+4.9, +12.7], Las Vegas +3.9, Boston +3.7. On R1: left turns +4.9, right turns +4.7, straight +1.7, over 8 m/s +1.1 [-0.3, +2.6].

## 5. What follows

The card's row for PATH-PASS: one read on drives never read before, then arm A on top (does imagination help a scorer that sees?).

* **navtest** (12,146 scenes, 136 logs) is that set. HAct has never read it, and its images, labels and base scores are on Thor. The planner's own unread set is no substitute: HAct trained on 40 of its 108 logs. Draft card `DRAFT_CARD_HACT_NAVTEST.md`, about 2 h on Thor (ESTIMATED), needs the PI's go.
* **Arm A on top of PL** answers the world-model question. Until then the claim is about reading the scene along the plan, not about imagination.

## 6. Limits

* R1 and R2 have been read before, and this test was chosen because of those reads. Nothing is adopted on them.
* Two training seeds hint at the spread between runs; they do not measure it.
* Open loop, other traffic does not react.

## 7. Files

`read/READ_PATH.json`, `read/INDEP_PATH.json`, `read/FAMILIES_PATH.txt`; `read/WHERE_R1.txt`, `read/WHERE_R2.txt` (streets), `read/R1_IMAGE_TIME.txt`, `read/CENSUS_PATH.txt`; `read/gate/`, `read/curves/`; programs in `thor/`. Weights: Thor `/home/nvidia/hact/runs/{P0,P1,PL0,PL1}/final.pt` (sha256 eb9d5193…, 18ce0e43…, 4c5a0c93…, a46b5780…).
