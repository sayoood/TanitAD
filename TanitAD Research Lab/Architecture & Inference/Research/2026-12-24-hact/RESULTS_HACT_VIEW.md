# HAct with a finer view: result

Read 2026-12-24 on Thor. Card `PREREG_HACT_VIEW.md` (sha256 ee8629bc…, sealed before any training of arm V), commit 371d0f15, two launch-gate PASS files. All numbers are MEASURED by us unless marked.

**Tier:** NAVSIM v1.1 PDMS, open loop; the other vehicles replay their recording and do not react.
**Estimator:** paired bootstrap over logs, B 2,000, 95 %. The two training seeds share one draw of logs. It answers "another draw of logs", not "another training run".

## 1. Verdict: VIEW-FAIL

Arm V is arm B (no imagination) with 8 x 20 image cells in place of 4 x 10.

| bar | needed | read | |
|---|---|---|---|
| 1. V minus B, R2 | at least +0.5, interval above 0 | **+0.13 [-0.13, +0.40]** | FAIL |
| 2. V minus the planner's own pick, R1 | at least +1.0, interval above 0 | **+0.69 [-0.05, +1.65]** | FAIL |
| 3. no safety or progress term separated worse than the planner, R1 | none | none | PASS |
| K7. V with its cells blurred back must lose | interval below 0 | -0.08 [-0.25, +0.10] | **FAIL: the finer detail is not used** |
| share of the room on 6,000 of its own training scenes | 0.336 for "it learns more" | 0.278 (B seed 0: 0.269) | no rise |

K1 (untrained V changes no pick), K2 (banked scores) and K3 (room 8.29) pass. A second program with its own code and 20,000 draws gives the same means (within 5e-5) and the same verdicts.

| set | arm | NC | DAC | TTC | EP | PDMS |
|---|---|---:|---:|---:|---:|---:|
| R1, 2,089 scenes, 30 logs | planner alone | 98.27 | 98.52 | 94.90 | 86.89 | 91.37 |
| | B, seeds 0 / 1 | 98.85 / 98.77 | 98.76 / 98.95 | 95.74 / 95.72 | 87.08 / 86.78 | 92.07 / 92.02 |
| | V, seeds 0 / 1 | 98.59 / 98.78 | 98.83 / 99.09 | 95.14 / 95.33 | 87.01 / 87.51 | 91.84 / 92.26 |
| R2, 7,999 scenes, 90 logs | planner alone | 98.52 | 95.51 | 95.29 | 81.99 | 87.73 |
| | B, seeds 0 / 1 | 98.86 / 98.91 | 96.70 / 96.61 | 95.97 / 95.95 | 84.07 / 83.82 | 89.66 / 89.51 |
| | V, seeds 0 / 1 | 98.88 / 98.96 | 96.81 / 96.65 | 96.15 / 95.94 | 84.10 / 84.13 | 89.80 / 89.64 |

Beside the bars:
* R1, V minus B: PDMS +0.01 [-0.29, +0.44]; **TTC separated worse, -0.49 [-0.88, -0.11]**; progress separated better, +0.33 [+0.08, +0.69].
* R2, V minus planner +1.99 [+1.44, +2.56]. The planner was trained on R2's scenes.
* R1 per seed, V minus planner: +0.48 [-0.44, +1.58] and +0.90 [+0.28, +1.75].
* Levels of V on R2, one removed at a time: operative -0.15 [-0.35, +0.06], tactical -0.17 [-0.32, -0.02], strategic -0.04 [-0.19, +0.12].

## 2. Four families, R1 (V against the planner's pick, both against the logged human drive)

Four cells: two training seeds times two inference seeds of the planner. Every separated-worse row is listed.

| family | metric | V, range over 4 cells |
|---|---|---|
| LONGITUDINAL | target-speed error | **worse** by 0.14 to 0.17 m/s, 4 of 4 |
| | smallest headway to the lead | +0.08 to +0.15 m, above 0 in 4 of 4 |
| | smallest time gap; smallest time to collision | not separated |
| | time gap after 2 s | -0.07 to -0.15 s, below 0 in 1 of 4 |
| LATERAL | cross-track error | **worse** by 0.09 to 0.10 m, 4 of 4 |
| | heading error | **worse** in 1 of 4 |
| | yaw-rate error | **worse** by 0.003 rad/s, 4 of 4 |
| | curvature error | **worse** by 0.001 1/m, 4 of 4 |
| TACTICAL | same lateral manoeuvre as the human | **worse** by 1.9 to 2.2 points, 4 of 4 |
| | same longitudinal manoeuvre | not separated |
| STRATEGIC | end-point error of the plan | **worse** by 0.28 to 0.35 m, 4 of 4 |
| | follows the turn command, n 645 | not separated |
| | heading at the goal | not computed: the stored plans hold x and y only |

The same rows were worse for A and B: a scorer trained on the benchmark's score moves away from what the human drove. Choice between routes is not scored: no scene has such a label.

## 3. Why the finer view did not help (EXPLORATORY, made after the read)

The card leaves two suspects: the frozen features, and the way a plan reads them. Eight checks on the finished runs; the rules for the deciding ones were written before their numbers (`read/EXPECTATION_DIAG*.txt`). No weight of HAct was changed. The small heads below have 57,000 to 130,000 weights and were fitted in minutes on the CPU to the safety labels of 5,000 training scenes, a fifth of what HAct saw.

**Result: 8 x 20 cells were still too coarse where it matters. The gain sits in the encoder's own detail (26 x 64), read along each plan's path.**

### 3a. In points: what better safety estimates would add to HAct V

3,000 scenes of R2. HAct V alone gains +1.97 [+1.25, +2.74] there. The strength of each addition was chosen on 30 training logs the heads never fitted.

| added to V | points of PDMS on top of V |
|---|---|
| a new head on V's own finished state and plan code | +0.01 [-0.13, +0.17] |
| a head on the encoder's features, 8 x 20 cells, read as HAct reads (one query per plan) | +0.22 [+0.08, +0.38] |
| a head that looks along the plan's path, 4 x 10 cells | +0.14 [-0.07, +0.38] |
| the same, 8 x 20 cells | +0.18 [+0.01, +0.37] |
| **the same, 26 x 64 cells (the encoder's own patches)** | **+0.66 [+0.27, +1.09]** |
| true safety (ceiling) | +4.74 [+3.68, +5.91] |

The two path rows at 4 x 10 and 8 x 20 come from diagnosis 6 with one strength per seed; the 26 x 64 row read that way is +0.59 [+0.11, +1.09].

* **HAct's choice already uses what its state holds.** A better head on that state adds nothing.
* **Detail along the path adds the most.** The geometry explains it. The horizon is near row 195 of 416. In the 8 x 20 view one cell is 52 rows high, so all road beyond about 15 m shares one row of cells, and at 20 m a cell is about 2 m wide. An encoder patch is 16 pixels: about 0.65 m at 20 m.
* **The state loses a little.** Encoder features on the same cells add +0.22 where the state adds nothing.

### 3b. In ranking: safe above unsafe plans within a scene (AUC)

| who judges | cells | collision (NC) | leaves the road (DAC) | time to collision (TTC) |
|---|---|---:|---:|---:|
| HAct B / HAct V, 25,163 scenes | 4 x 10 / 8 x 20 | 0.852 / 0.845 | 0.945 / 0.947 | 0.853 / 0.848 |
| small head, plan shape only, no image | none | 0.822 | 0.861 | 0.821 |
| small head on V's finished state and plan code | 8 x 20 | 0.877 | 0.963 | 0.872 |
| small head on the encoder's features, one query per plan | 4 x 10 / 8 x 20 | 0.877 / 0.882 | 0.964 / 0.968 | 0.872 / 0.875 |
| small head along the plan's path | 4 x 10 / 8 x 20 | 0.877 / 0.886 | 0.968 / 0.975 | 0.874 / 0.884 |
| same | 26 x 64 | **0.893** | **0.978** | **0.890** |

HAct's own safety estimates are clearly worse than its state allows. By 3a that costs no points: the ranking counts all 149 plans, the choice only the few at the top. **So the ranking alone is not a guide to the next step**; it would have pointed at the scoring head.

### 3c. Also found

* **Planning hardly writes HAct's state.** Gradient on the layers every level shares, at the end of training: inverse dynamics 113 / 161, spread term 27 / 27, choice of plan and sub-scores together 0.22 / 0.96 (seeds 0 / 1), so 0.2 % and 0.6 % of the step. The two world-model terms were weighted as in v8F, where no planning loss competed. Worth at most the +0.22 above on this evidence.
* **The image counts.** With the image of another drive V loses 5.5 [4.9, 6.1] points on R2. The earlier frame is worth 0.38 [0.19, 0.59] on R2 and 0.82 [0.41, 1.30] on R1 (one inference seed).
* **The draw of training plans** (16 best, 16 random) costs a small head 0.003 to 0.009 of AUC against half safe, half unsafe.

Controls: the path head on a foreign image is not better than the one without an image (worse by 0.009 to 0.015). The projection of plan points into the image was checked by eye on three frames. HAct had seen the 30 logs used to choose the strengths. More scenes still help the path head: 2,500 to 5,000 adds 0.002 (DAC) and 0.004 (NC, TTC).

## 4. What this changes in the first result

`RESULTS_HACT.md` section 5 says the scorer sees too little, because the image is averaged to 4 x 10 cells. **The direction holds, the step taken from it was the wrong size:** 8 x 20 cells do not reach the detail that pays, and the geometry above could have told that before the test. Logged as `RETR-2026-12-24-HACTVIEW`.

## 5. What follows

The card's row for VIEW-FAIL names two changes: train the encoder's top layers, and let each plan read the cells along its path. The checks order them: **the path reading first, at the encoder's full detail, encoder frozen.** Each level reads its own stretch of the path. The balance of the training terms is the second arm. Draft card `DRAFT_CARD_HACT_PATH.md` (`H-HACT-PATH-1`), about 4.5 h on Thor (ESTIMATED), needs the PI's go.

## 6. Limits

* R1 (30 logs, 7 recordings) and R2 have been read before. A pass on them needs one read on new drives.
* The diagnosis was made after the read. It chooses the next test and claims nothing about driving.
* The small heads were judged on R2 only, which the planner was trained on. R1 was left untouched for the next card, so +0.66 is no forecast for new drives.
* Two training seeds hint at the spread between runs; they do not measure it. navtest was not read.

## 7. Files

`read/READ_VIEW.json`, `read/INDEP_VIEW.json`; `read/DIAG5_IMAGE.txt` (image swap), `DIAG6_PATH.txt` (path head), `DIAG7_GRAD.txt` (gradients), `DIAG8_POOLED.txt` (one query per plan), `DIAG9_DRAW.txt` (draw of plans), `DIAG10_STATE.txt` (finished state), `DIAG11_CODE.txt` (plan code), `DIAG12_GAIN.txt` (points); scripts `read/diag5…12*.py`; `read/gate/`, `read/curves/`. Weights: Thor `/home/nvidia/hact/runs/{V0,V1}/final.pt`.
