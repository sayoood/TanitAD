# HAct first test: result

Read 2026-12-24 on Thor. Card `PREREG_HACT.md` (sha256 cf32b149…, sealed before any data), training commit fe18671e, five launch-gate PASS files. All numbers are MEASURED by us unless marked.

**Tier:** NAVSIM v1.1 PDMS, open loop; the other vehicles replay their recording and do not react.
**Estimator:** paired bootstrap over logs, B 2,000, 95 %. The two training seeds share one draw of logs. It answers "another draw of logs", not "another training run".

## 1. Verdict: HACT-FAIL

| bar | needed | read | |
|---|---|---|---|
| 1. A (imagines) minus the planner's own pick, R1 | at least +1.0, interval above 0 | **+0.83 [+0.10, +1.75]** | FAIL: separated, but 0.17 short |
| 2. A minus B (same model without imagination), R2 | at least +0.5, interval above 0 | **+0.16 [-0.13, +0.48]** | FAIL |
| 3. no safety or progress term separated worse, R1 | none | none | PASS |

All five controls that can stop the verdict pass: K1 (untrained model changes no pick), K2 (scores equal the banked ones, difference 0.0), K3 (room 8.29 points), K4 (shuffled labels: -1.18 [-1.67, -0.68], no false gain), K5 (the imagination is alive). A second program with its own code and 20,000 draws gives the same means (within 5e-5) and the same ten verdicts.

An expectation was saved at 15:22Z, before any held-out inference: bar 2 would probably fail, bar 1 open. It was right on bar 2.

## 2. Scores (0 to 100)

| set | arm | NC | DAC | TTC | EP | PDMS |
|---|---|---:|---:|---:|---:|---:|
| R1, 2,089 scenes, 30 logs | planner alone | 98.27 | 98.52 | 94.90 | 86.89 | 91.37 |
| | A, seeds 0 / 1 | 98.80 / 98.76 | 99.21 / 99.07 | 95.86 / 95.74 | 86.93 / 86.99 | 92.21 / 92.18 |
| | B, seeds 0 / 1 | 98.85 / 98.77 | 98.76 / 98.95 | 95.74 / 95.72 | 87.08 / 86.78 | 92.07 / 92.02 |
| | X, shuffled labels | 97.40 | 98.13 | 93.63 | 85.86 | 90.18 |
| R2, 7,999 scenes, 90 logs | planner alone | 98.52 | 95.51 | 95.29 | 81.99 | 87.73 |
| | A, seeds 0 / 1 | 98.94 / 99.01 | 96.75 / 96.79 | 95.99 / 96.25 | 84.00 / 84.14 | 89.66 / 89.83 |
| | B, seeds 0 / 1 | 98.86 / 98.91 | 96.70 / 96.61 | 95.97 / 95.95 | 84.07 / 83.82 | 89.66 / 89.51 |

Beside the bars:
* R2: A minus planner +2.01 [+1.45, +2.65], B minus planner +1.85 [+1.31, +2.48]. The planner was trained on R2's scenes, so R2 is easier than new drives.
* R1: B minus planner +0.68 [-0.11, +1.63]; A minus B +0.16 [-0.18, +0.55].
* Both A seeds are separated above the planner on R1 (+0.85, +0.82). A minus B per seed on R2: -0.00 and +0.32, neither separated.
* R1 has 7 recordings only. That is below the floor of 8 for an interval over recordings, so none is given. By recording, A gains in 6 of 7.

## 3. Four families, R1 (against the logged human drive)

HAct ranks plans by the benchmark's score. Its picks therefore move away from what the human drove. Every row below that is separated worse is listed.

| family | metric (planner's level) | A, range over 4 cells | B, range over 4 cells |
|---|---|---|---|
| LONGITUDINAL | target-speed error (0.68 m/s) | **worse** by 0.14 to 0.17, 4 of 4 | **worse** by 0.13 to 0.19, 4 of 4 |
| | smallest headway to the lead, n 1,343 | +0.17 to +0.18 m, above 0 in 4 of 4 | +0.13 to +0.21 m, above 0 in 4 of 4 |
| | smallest time gap, n 1,272 | +0.03 s, above 0 in 2 of 4 | +0.02 to +0.05 s, above 0 in 1 of 4 |
| | smallest time to collision, n 1,343 | +0.17 to +0.28 s, above 0 in 2 of 4 | +0.20 to +0.29 s, above 0 in 2 of 4 |
| LATERAL | cross-track error (0.37 m) | **worse** by 0.06 to 0.08, 4 of 4 | **worse** by 0.07 to 0.11, 4 of 4 |
| | heading error (18.5 deg, dominated by standing scenes) | **worse** in 1 of 4 | **worse** in 2 of 4 |
| | yaw-rate error (0.026 rad/s) | **worse** by 0.003, 4 of 4 | **worse** by 0.003 to 0.004, 4 of 4 |
| | curvature error (0.013 1/m) | **worse** by 0.001 to 0.002, 4 of 4 | **worse** by 0.002, 4 of 4 |
| TACTICAL | same lateral manoeuvre as the human | **worse** by 1.3 to 1.8 points, 4 of 4 | **worse** by 2.1 to 2.3 points, 4 of 4 |
| | same longitudinal manoeuvre | not separated | not separated |
| STRATEGIC | end-point error of the plan (1.55 m) | **worse** by 0.29 to 0.34, 4 of 4 | **worse** by 0.27 to 0.39, 4 of 4 |
| | follows the turn command, n 645 | not separated | better in 2 of 4 (+4 points) |
| | heading at the goal | not computed: the stored plans hold x and y only | same |

A cell is one training seed times one inference seed of the planner. Choice between routes is not scored: no scene has such a label.

## 4. The world model and the hierarchy

* **It predicts the future.** Error against "nothing changes" is lower by 57 % (operative), 56 % (tactical) and 61 % (strategic) on R2, on both seeds. No collapse: spread of the states 1.05 to 1.13 (floor 0.5).
* **It reacts to the plan.** The imagined lead vehicle responds with 0.63 to 0.65 of the true effect; on another plan's future -0.01.
* **The score uses the plan's own future.** Judging a plan on another plan's future costs -0.32 [-0.48, -0.18].
* **And still it adds nothing over B.** B reaches the same score from the present two frames.
* **Two of three levels count** (R2, one removed at a time): operative -0.27 [-0.43, -0.12], tactical -0.35 [-0.52, -0.17], strategic -0.02 [-0.15, +0.12]. Each level alone beats the planner (+1.25, +1.56, +1.28).

HYPOTHESIS, not tested: the other vehicles replay their log, so the future does not depend on our plan apart from our own position. What matters about it can then be read from the present frames. A benchmark with reacting traffic, or pre-training on many unlabelled drives, is where imagination could pay.

## 5. Where the gain is lost (EXPLORATORY, made after the read, decides nothing)

`read/DIAG_POSTHOC.txt`, scripts `read/diag*.py`.

| question | reading |
|---|---|
| Does it memorise? | **No.** On 6,000 of its own training scenes it gains only +3.1 (A) and +3.3 (B) of 12.2 points of room. Off-road plans are told from safe ones equally well on training scenes and on R2 (AUC 0.946 against 0.945) |
| Is the mixing with the planner's score at fault? | **No.** Six strengths and three ways to use the predicted sub-scores give at most +0.9 on R1 and +2.1 on R2 |
| Is it the progress part? | **No.** Progress is 0 for unsafe plans by the benchmark's rule, so the progress head repeats safety: among safe plans it ranks progress at 0.19 to 0.30, plan length at 0.93. Rebuilding it from the length gives no gain |
| Is it safety? | **Yes.** True safety with the planner's own ranking would give +4.4 (R1) and +6.8 (R2); with the longest plan on top +7.2 and +9.8 |
| Is safety miscalibrated? | **No.** Predicted and true rates agree within 0.02 in eight bins on both sets. It is honest, but not sharp enough |
| Did a part stay untrained? | **No.** 310 (A) and 211 (B, X) tensors, every one moved |

**Reading:** the scorer sees too little. The image encoder is frozen, and its 26 x 64 patches are averaged to 4 x 10 cells, about 100 x 100 pixels each. The edge of the road cannot be placed precisely with that.

*Added after the finer-view test the same day: the direction holds, but 8 x 20 cells were not enough; the detail that pays is the encoder's own 26 x 64 patches along each plan's path (`RESULTS_HACT_VIEW.md`, sections 3 and 4).*

## 6. What follows

The card's row for HACT-FAIL: *"one more lever only: train the top layers of the image encoder and the world model together with the planning loss. If that also fails, the claim waits for the larger data step."* That needs a new card and the PI's go.

Proposal for the order (`H-HACT-VIEW-1`): first give the scorer a finer view from the same frozen encoder (8 x 20 cells in place of 4 x 10), arm B only, two seeds. It tests the reading in section 5 directly. ESTIMATED 2 to 4.5 hours on Thor: 35 min of features (MEASURED 48 ms per frame), 0.4 to 1.7 h per run (0.19 s per step now, at most four times more tokens). Training the encoder's top layers costs several times that, because the encoder then runs in every step.

The scorer itself is a small, clean gain over the planner (+0.8 on new drives, no safety term worse). It is not adopted on this read, because the bar was +1.0. No planning gain from the world model is claimed.

## 7. Limits

* R1: 30 logs of 7 recordings; the planner's checkpoint was chosen on R1, which works against HAct.
* 84 of the 90 R2 logs come from recordings that also have logs in train.
* The image is a stitch of three front cameras (416 x 1024).
* Two training seeds hint at the spread between runs; they do not measure it.
* navtest was not read.

## 8. Files

`read/READ.json` (sha256 31ddb092…), `read/INDEP.json`, `read/DIAG_POSTHOC.txt`, `read/EXPECTATION_BEFORE_READ.txt`, `read/gate/` (five PASS files, suite), `read/curves/` (training curves). Weights and per-plan scores: Thor `/home/nvidia/hact/runs/*/final.pt`, `/home/nvidia/hact/work/infer/`.
