# The joint arm Jf0 read (H-HACT2-15): the levels work and the cameras are free, but it costs 0.32 points and the price for the goal costs more

2026-12-28. MEASURED: NAVSIM v1.1 PDMS, open loop, other traffic does not react; one training seed; paired bootstrap over logs (clips for our own set), B 2,000: another draw of drives, not another training run. D = 8,424 scenes, 75 logs, R1 = 2,089 scenes, 30 logs, E = 973 scenes of 139 held-out clips of our own set. Card: `PREREG_HACT2P.md`. Raw: `read/H2_READ_JF0.{json,txt}`, `read/H2_FAMILIES_R1_JF0.txt`, `read/H2_LIMITS_JF0.txt`.

Jf0 = Tf0's recipe + goals up to 30 s and named manoeuvres + 16 scenes of our augmented set beside every 32 of navtrain + the picture cut into one to five cameras in half of the steps. 5,186 steps, 9.5 hours, finished 12:45Z. Its twin is Tf0, the adopted form.

**As sealed: LEVELS MEET THE DEFINITION: NO (mark E). CAMERAS ARE FREE: YES. ADOPT: NO (marks A and E).** Tf0 stays; navtest is not read with Jf0.

| mark | asked | read | |
|---|---|---|---|
| A score holds | D, Jf0 minus Tf0: at least -0.2, lower end at least -0.5 | **-0.32 [-0.56, -0.05]** (93.85 against 94.17) | **FAIL** |
| B strategic places | nearer than the blind table at 10, 20, 30 s | 8.5 / 26.2 / 47.4 m off, table 21.1 / 52.0 / 81.5; difference -12.7 [-13.5, -11.8], -25.8 [-28.5, -23.3], -34.0 [-38.4, -29.8] | PASS |
| C what comes next | more right than the table | 65.6 % against 47.8 %, +17.8 [+14.0, +20.9] | PASS |
| D named manoeuvres | mean over names above the table's, across and along | across 53.0 against 32.8, +20.2 [+17.9, +22.5]; along 70.5 against 37.1, +33.3 [+31.0, +35.6] | PASS |
| E the pick follows the tactical goal | price from R1; follows by at least 0.4 (lower end); costs at most 0.2 on D | price 0.04 (R1: +0.02); follows by 0.59 [0.56, 0.61]; **costs 0.52 [0.37, 0.67] on D** | **FAIL** (cost) |
| F cameras | two, three, five cameras at most 0.5 below one; 60 degrees and two of three above the planner | +0.13 [-0.26, +0.53], +0.30 [-0.09, +0.68], +0.13 [-0.31, +0.56]; +5.3 and +5.1 above the planner | PASS |

"Blind table" = the best guess without a picture for the same turn command and speed.

## 1. The score

| D | Tf0 | Jf0 | difference |
|---|---|---|---|
| no collision | 99.15 | 99.27 | +0.12 [-0.03, +0.27] |
| on the road | 99.19 | 98.99 | -0.20 [-0.41, +0.01] |
| time to collision | 97.09 | 97.02 | -0.07 [-0.34, +0.20] |
| progress | 90.35 | 89.87 | **-0.48 [-0.71, -0.21] worse** |
| **score** | **94.17** | **93.85** | **-0.32 [-0.56, -0.05] worse** |
| traffic direction / turn command | 97.79 / 94.03 | 97.67 / 93.89 | -0.12 [-0.27, +0.04] / -0.14 [-0.51, +0.27] |

* The loss sits nowhere in particular (`thor/joint_where.py`): left, straight, right -0.47, -0.22, -0.55; from standstill to over 9 m/s -0.13, -0.07, -0.29, -0.44, -0.69; no group is separated. 37 scenes lose more than 50 points, 30 win as much. R1: 95.55 against 95.78.
* The two models together do not beat Tf0 (beliefs averaged: 94.17 with a quarter of Jf0, 94.05 with half). Averaging Jf0's scores over several cuts of the same picture does not either (`thor/joint_views.py`, 1,685 scenes: one 93.51, four sets 93.78, +0.27 [-0.10, +0.63]; Tf0 93.70). Both were tried after the result was known.

## 2. The levels

| D | Jf0 | table |
|---|---|---|
| next: follow / turn left / turn right / stop | 65.5 / 62.2 / 48.2 / 72.9 % right | 46.3 / 48.0 / 11.5 / 60.4 |
| along: hold, creep, stop, follow, slow down, speed up, keep | 77.5, 71.6, 57.0, 64.3, 61.2, 81.9, 79.8 % | 0, 52.2, 41.3, 0, 28.3, 70.6, 67.7 |
| across: keep, turn left, turn right | 97.6, 82.9, 84.5 % | 97.4, 25.2, 41.2 |
| **across: lane change left (62), right (32)** | **0 and 0 %** | 0, 0 |
| light: none / red / green | 97.9 / 70.4 / 51.1 % | 95.4 / 17.3 / 0 |

* **It never names a lane change.** They are 1.1 % of the training scenes. The card foresaw weakness here.
* It knows where it is unsure (`thor/jdoubt.py`): the surest quarter of the 10 s places is 4.0 m off, the least sure 13.3 m; at 30 s 18.9 and 75.1 m; rank agreement 0.52 to 0.57.
* **On our own held-out clips (E, no mark)** it is weaker: places still beat the table (10 s 15.8 against 24.8 m, 30 s 105.9 against 129.8 m), manoeuvres along +16.7 points, but what comes next only +2.9 [-0.1, +6.3], with turn left and turn right right in 29 and 26 %. No scene there carries a light.

## 3. The pick and the goal

At price 0 the pick does not see the tactical goal at all (0.00), at 0.04 it follows by 0.59. On R1 that was free, on D it costs half a point, and every price costs (0.005: -0.10, 0.01: -0.15, 0.02: -0.34, 0.08: -0.70). A foreign goal is followed by only 0.13. It fits `RESULTS_HACT2T.md`: the goal is where the human went, and the score pays for driving farther than the human. The choice of the price on R1 (Las Vegas only) did not carry over to D.

## 4. Cameras

The same weights with the 120 degrees as one, two, three or five pictures give 93.51, 93.64, 93.81 and 93.64 (1,685 scenes). With 60 degrees only it loses 0.73 [0.16, 1.38], with one of three cameras missing 0.90 [0.35, 1.55], and stays 5 points above the planner's own pick. The plans come from the planner, which reads its own fixed picture: HAct 2 is free of the camera set, the whole system is not. No side or rear picture was in it, and the real pictures of the front camera alone could not be read (none stored for D).

## 5. Four families (R1, against the recorded human drive)

| family | Jf0 against Tf0 | Jf0 against PL |
|---|---|---|
| STRATEGIC (PARTIAL: no heading at the goal, no label of the human's route) | nothing separated | better: turn command followed +7.9 points [4.4, 11.5], end point 0.22 m nearer [0.10, 0.35] |
| LONGITUDINAL | speed error not separated. **More room:** all +0.06 m; steady following +0.34 m and +0.49 s at 2 s; the other leaves +0.09 s; unlabelled +0.09 s | better: speed error 0.09 m/s smaller. **Less room:** braking 0.57 s to collision; the other leaves 0.07 s and 0.56 s to collision; unlabelled 0.61 m and 0.89 s to collision. More: cut-in +0.17 s at 2 s |
| LATERAL | nothing separated | nothing separated |
| TACTICAL | nothing separated | nothing separated |

**Every separated-worse row of Jf0 against Tf0:** score and progress on D. On R1 none.

## 6. How it was read

The reading stopped once at 12:56Z: R1's list of pictures (`work2/p_r1/frames.json`) did not exist, because no arm before looked at R1's pictures itself. `thor/mk_frames_r1.py` makes it with the data program's own rule; fingerprint and cameras equal those of the stored rows. The other reads were then tried on four scenes before they ran (`thor/smoke_joint.sh`). The chain of the next arm would have taken the stop for a failed mark; it was stopped before it began, and `chain_own3.sh` refuses to choose without a reading. With A failed, the sealed rule of H-HACT2-17 gives the own-spaces arm the recipe of Tf0 (Ft0).

## 7. What follows

1. **What costs the 0.32 is not known:** three things were added at once. The card names the test: the same arm without the augmented set, then without the cuts. Each is a training of about 9 hours and needs the PI's go. The six-camera arm (`DRAFT_CARD_HACT2X.md`) stands on the cuts, so it should be built without the augmented set first; then its own mark 1 answers half of the question.
2. **The goal does not steer the pick for free.** The price is not the lever. Either the plans are drawn through the goal (as in H-HACT2-18, read on navtest now), or the goal learns what the score pays for.
3. **Lane changes** need more examples. The running download adds recorded moments; how many are lane changes is counted when it is through.

One training seed. The next seed was not run, so a difference of 0.3 may partly be the draw of the training.
