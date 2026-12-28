# HAct 2 drives by what it sees, also where no driver ever was (H-HACT2-24)

2026-12-28. Card `PREREG_HACT2Y.md`, sealed 09:54Z before any of these scenes was given to HAct 2. MEASURED: official NAVSIM v2 scorer, 5,462 simulated second-stage scenes of 76 recordings, score per scene, mean over scenes (NOT the leaderboard's EPDMS, which weighs both stages). Tier: simulated start, open loop for 4 s, other traffic does not react. Paired bootstrap over recordings, B 2,000, 95 %: another draw of drives, not another training run; one training seed. Raw: `read/EGO_SIM.json`, `read/EGO_SIM_TERMS.txt`; scripts `thor/y_*.py`, `thor/y_run.sh`.

In these scenes the car was moved off the recorded path (up to 2 m and more, turned, faster or slower) and the picture was made anew from there. What a recorded driver did next is no answer there, and carrying the motion on is often wrong.

**DRIVES BY WHAT IT SEES, ALSO OFF THE RECORDED PATH: YES. All three marks pass.** HAct 2 drove alone: its own plans, no outside planner, no ranking.

| mark | asked | read | |
|---|---|---|---|
| 1 against the echo (best copy of speed, acceleration, yaw rate, command) | lower end at least +10 | **+21.16 [+18.93, +23.20]** (54.84 against 33.69) | PASS |
| 2 against holding the motion | lower end at least +10 | **+22.34 [+20.06, +24.46]** (32.51) | PASS |
| 3 the picture of another scene with the same command and nearly the same motion (1,000 scenes) | upper end below 0 | **-28.43 [-31.38, -25.73]** (53.40 to 24.98) | PASS |

With another picture it is worse than the echo's mean over all scenes: without the right picture nothing useful is left.

## Every term

| mean over the scenes | HAct 2 alone | echo | planner alone | HAct 2 minus echo | HAct 2 minus planner |
|---|---|---|---|---|---|
| **score** | **54.84** | 33.69 | 38.84 | +21.16 [+19.00, +23.20] | **+16.01 [+14.24, +17.79]** |
| no collision | 91.96 | 81.82 | 82.56 | +10.14 [+8.00, +12.19] | +9.40 [+7.54, +11.55] |
| on the road | 85.79 | 55.29 | 67.59 | +30.50 [+27.18, +33.27] | +18.20 [+15.99, +20.12] |
| traffic direction | 87.21 | 73.41 | 80.33 | +13.80 [+11.75, +15.59] | +6.88 [+5.22, +8.32] |
| traffic light | 98.66 | 98.81 | 98.54 | -0.15 [-0.47, +0.14] | +0.13 [-0.30, +0.63] |
| progress | 83.07 | 71.78 | 87.59 | +11.29 [+9.81, +12.86] | **-4.52 [-6.45, -2.65] worse** |
| time to collision | 89.58 | 79.33 | 79.24 | +10.25 [+8.09, +12.27] | +10.34 [+8.45, +12.63] |
| lane keeping | 53.37 | 43.54 | 49.32 | +9.83 [+7.68, +11.96] | +4.05 [+2.55, +5.56] |
| comfort against the past | 96.63 | 96.96 | 94.62 | **-0.33 [-0.56, -0.12] worse** | +2.01 [+1.39, +2.60] |
| comfort between two plans | 38.30 | 82.72 | 43.17 | **-44.42 [-47.23, -41.73] worse** | **-4.87 [-8.43, -1.25] worse** |

(The intervals of the terms come from a second program that reads the official rows anew; its score rows agree with the judge's to 0.1 at the ends.)

* **The planner comparison was not a mark.** It is the clearest sign so far that HAct 2 is worth more than choosing among another planner's plans: off the recorded path it beats that planner by 16 points without it.
* **Weak: comfort between two plans, 38 of 100.** Two successive plans do not fit each other. Lane keeping is right in half of the scenes. Both terms are new in NAVSIM v2 and were never in its training; the score it learned (v1.1) does not know them.

## By how far the car stands from the recorded path

| distance | scenes | HAct 2 alone | echo | holding | planner | HAct 2 minus echo |
|---|---:|---:|---:|---:|---:|---|
| 0 to 0.25 m | 1,095 | 64.7 | 41.8 | 39.7 | 49.1 | +23.0 [+20.0, +25.7] |
| 0.25 to 0.5 m | 1,146 | 60.3 | 34.9 | 34.6 | 43.2 | +25.4 [+21.5, +29.0] |
| 0.5 to 1 m | 1,718 | 53.6 | 32.1 | 31.7 | 37.8 | +21.5 [+18.8, +24.0] |
| 1 to 2 m | 1,489 | 44.9 | 28.7 | 26.7 | 29.1 | +16.2 [+13.0, +19.5] |
| over 2 m | 14 | 40.5 | 25.0 | 13.3 | 41.0 | +15.5 [+2.6, +29.8] |

It also gets worse with the distance (65 to 45 points): it was never trained with a start beside the path.

## Controls

The scorer repeats 204 stored rows exactly (2,040 cells). The echo repeats its places on D to 0.000004 m. The encoder on the processor against the graphics card on 40 navtest pictures: largest single difference 2.08 with a spread of 1.02 and a mean difference of 0.02, and all 20 picks are the same path to 0.0 m. Every scene has an official row. Three departures from the card's words: the 1,000 swapped scenes are drawn from the 5,448 that have a twin; 204 scenes instead of 200 in the scorer control; only one picture per scene is stored, so HAct 2 drove without the earlier one, as the card says.

## Both halves of the PI's question together

| | |
|---|---|
| Is it a copy of its own motion? | **No.** +24.7 points over the best copy on recordings, +21.2 where no driver was |
| Does the picture decide? | **Yes.** Another picture at equal motion costs 20.2 points on recordings, 28.4 on simulated scenes |
| Does it lean on what the driver is doing? | **A little.** 1.8 points without acceleration and yaw rate, more than half of it where the driver brakes (`RESULTS_HACT2W.md`, marks 3 and 5 there fail) |

## What follows

1. The six-camera arm hides the own motion in half of its training scenes (`PREREG_HACT2X.md`), for the last row above.
2. Starts beside the path: the trainer can turn and move the ground map (`turn`, `shift`), a training of its own, needs the PI's go. The 57,821 simulated training scenes brought nothing to recorded driving (`RESULTS_HACT2J.md`), but recorded driving does not test this; Zf0, which learned from them, can be read on these scenes without any training.
3. Comfort between two plans is a rule of the pick (hold on to the last plan), not of the training: worth a card on stored scores.
