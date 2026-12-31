# One HAct 2 with every part (arm Uf0, H-HACT2-28)

2026-12-30. Card `PREREG_HACT2AC.md`, sealed before the first training step. Go: PI 2026-12-29, "Yes, join them all": one training. MEASURED on the Thor, commit 1f86564b295d, `work2/READ_EVERY_Uf0.json` and the files named per section. D = 8,424 scenes of 75 recordings, R1 = 2,089 scenes of 30, none trained on. Tier: open loop, NAVSIM v1.1 PDMS, other traffic does not react. Paired bootstrap over recordings, B 2,000, 95 %: another draw of drives, not another training run; one training seed.

**Verdict by the sealed marks: ONE MODEL WITH EVERYTHING: NO. BETTER: NO.** Three of six marks pass. Tp0 stays the model to go on from for driving; Uf0 is the first run that has every part.

| mark | asked | read | |
|---|---|---|---|
| 1 DRIVES AS WELL | alone, six cameras, at least -0.2, lower end at least -0.5, no collision, road, time to collision not worse | 94.70 against 94.84: -0.14 [-0.55, +0.25]; road -0.31 [-0.64, -0.03] | **FAIL** |
| 2 LEVELS SAY MORE | places at 10, 20, 30 s, what comes next, named manoeuvres better than the blind table | all, every interval above 0 | PASS |
| 3 OWN SPACES HOLD | no level collapses | numbers in use 38 / 37 / 25 of 96 / 64 / 32; every level foresees better than "nothing changes" | PASS |
| 4 ANY CAMERAS | other sets lose at most 0.5; every single missing camera still above the planner | sets lose nothing; **without the front camera 87.15, planner 87.74** | **FAIL** (front camera missing) |
| 5 SEES AROUND | beside and behind at least 0.8 of the front; 2 s imagined better than "nothing moves" | 0.923 [0.915, 0.932]; +0.258 [+0.237, +0.277] | PASS |
| 6 DRIVES BY THE PICTURE | without acceleration and yaw rate at most 1.0 lost; the 4 s goal follows a false speed by at most 0.5 | -0.13 [-0.58, +0.27]; **0.65 and 0.70** | **FAIL** (false speed) |

## 1. Driving alone: mark 1

Its own 298 plans, no planner; the price on doubt chosen on R1 for each run by itself (`work2/free/judge_Uf0six`, `judge_Uf0one`).

| form P, D | PDMS | against Tp0 | NC | DAC | TTC | C | EP | direction |
|---|---:|---|---|---|---|---|---|---|
| Tp0, front picture | 94.84 | | | | | | | |
| **Uf0, six cameras** | **94.70** | **-0.14 [-0.55, +0.25]** | +0.20 [-0.02, +0.43] | **-0.31 [-0.64, -0.03] worse** | -0.06 [-0.51, +0.40] | **-0.19 [-0.30, -0.09] worse** | +0.08 [-0.35, +0.49] | **-0.28 [-0.52, -0.04] worse** |
| Uf0, today's front picture | 94.42 | **-0.41 [-0.84, -0.02] worse** | -0.10 [-0.31, +0.13] | **-0.37 [-0.72, -0.10] worse** | **-0.65 [-1.13, -0.18] worse** | **-0.19 [-0.29, -0.10] worse** | +0.21 [-0.20, +0.59] | **-0.41 [-0.70, -0.13] worse** |
| six cameras minus today's picture | | +0.28 [-0.06, +0.60] | **+0.30 [+0.12, +0.49]** | +0.06 [-0.25, +0.33] | **+0.59 [+0.28, +0.90]** | 0.00 [-0.07, +0.10] | -0.13 [-0.41, +0.17] | +0.13 [-0.03, +0.31] |

Mark 1 asks at least -0.2 (holds), a lower end of at least -0.5 (**-0.55, fails**) and none of collision, road, time to collision separated worse (**road fails**). Turn command kept better, +0.33 [+0.11, +0.57].

**The side pictures help, the training costs.** The question the card asks when mark 1 fails is answered by the third and fourth row: with the very picture Tp0 sees, Uf0 is separated worse; its side pictures bring collision and time to collision back. So the loss sits in what the training had to learn besides (levels to 30 s and names, own spaces, sets of cameras, own motion hidden in half of the scenes) in the same two passes. Which of these four costs it cannot be told from one run (HYPOTHESIS, not tested).

With the planner's plans as well (form B): 94.59 against 94.84, -0.25 [-0.57, +0.10]; progress **-0.63 [-1.00, -0.28] worse**, comfort **-0.08 [-0.17, -0.01] worse**, collision **+0.29 [+0.10, +0.49] better**; by group **worse** at 6 to 10 m/s (-0.74), turning left (-0.57), Boston (-0.89). The planner's plans with its ranking (form A): 93.95 against 94.20, **-0.26 [-0.51, 0.00] worse**; progress **-0.53 [-0.74, -0.29] worse**, turn command **-0.15 [-0.30, -0.01] worse**, turning left **-0.71 [-1.15, -0.30] worse**, Boston **-0.26 worse**.

By group, form P: no group separated worse; Boston +0.67 [+0.59, +1.22] better (few recordings). Largest losses, not separated: right turns -0.88 [-2.02, +0.52], over 10 m/s -0.62 [-1.92, +0.63]. Farther from the human than Tp0 by 0.16 / 0.27 / 0.35 m at 2 / 4 / 6 s, all separated.

What it says of its 16 favourite own plans, said and true: no collision 99.64 / 99.29 %, on the road 99.36 / 98.74 %, time to collision 98.26 / 97.24 %; too sure of the road by 0.62 points [0.32, 0.96], Tp0 by 0.57.

## 2. The four families on R1, form P against Tp0's P (39 rows)

* **LONGITUDINAL, worse:** speed error, -0.366 m/s [-0.538, -0.191]. **Room to the road user ahead** (no verdict by the reader, every row whose interval leaves out 0): time gap after 2 s **less** over all leads, -0.066 s [-0.116, -0.015], and at cut-ins, -0.229 s [-0.353, -0.102]; behind a standing queue **more** room (+0.66 m [+0.23, +1.19]), time gap (+0.16 s) and time to collision (+1.13 s).
* **LATERAL, worse:** cross-track -0.339 m [-0.506, -0.201], heading -2.71 degrees [-4.86, -0.46], yaw rate -0.0048 rad/s [-0.0096, -0.0005]. Curvature is not separated.
* **TACTICAL, worse:** lateral decision -3.11 points [-5.17, -1.25].
* **STRATEGIC, worse:** end point of the goal -0.79 m [-1.12, -0.46]. Status PARTIAL. Not computed: heading at the goal and the route rows, because the plans hold x and y only and the recordings carry no label of the human's route.

A minus is a loss in every row but room, which is in its own unit. The families measure likeness to the human's drive; PDMS does not.

## 3. Mark 2, LEVELS SAY MORE: PASS (MEASURED, D, 8,424 scenes, 75 recordings, open loop, one seed)

Read 2026-12-30T18:12Z with the judge's own function (`six_read.levels`) by `more/levels_early.py` on `work2/infer/Uf0_d_six.npz`; numbers in `work2/early_levels_Uf0.json`. Control: the blind table (turn command and speed, no picture) gives the same numbers as in Jf0's reading (21.1 / 52.0 / 81.5 m). Paired bootstrap over recordings, 95 %.

| level output | Uf0, six cameras | blind table | difference |
|---|---|---|---|
| place at 10 s, off by | 8.8 m | 21.1 m | -12.26 [-13.11, -11.39] |
| place at 20 s, off by | 26.9 m | 52.0 m | -25.14 [-27.60, -22.73] |
| place at 30 s, off by | 48.2 m | 81.5 m | -33.32 [-37.21, -29.49] |
| what comes next, right | 65.6 % | 47.8 % | +17.78 [+14.15, +20.88] |
| lateral manoeuvre, right (mean over names) | 93.6 % (53.2) | 85.2 % (32.8) | +8.37 [+6.96, +9.86] (+20.44 [+18.38, +22.52]) |
| longitudinal manoeuvre, right (mean over names) | 72.6 % (70.0) | 49.3 % (37.1) | +23.33 [+20.87, +25.50] (+32.88 [+30.46, +35.06]) |
| traffic light, right (mean over names) | 89.2 % (73.8) | 73.3 % (37.6) | +15.89 [+12.23, +19.18] (+36.23 [+30.74, +40.86]) |

Weak: **lane changes are never named** (94 labelled scenes, 0 said, 0 right); red light named in 69.7 % and green in 53.8 % of their scenes; STOP right in 56.6 %. Jf0, read the same way with one camera, had 8.5 / 26.2 / 47.4 m and 65.6 % (not compared pairwise).

## 4. Mark 3, OWN SPACES HOLD: PASS

Every fourth scene of D (2,096). The error of the imagined level against "nothing changes": 24 % smaller (operative), 33 % (tactical), 51 % (strategic), all intervals above 0. Within a scene the levels change by 20 / 19 / 16 % after 2 s: the farther a level looks, the more lasting is what it holds (differences -0.018 [-0.020, -0.017] and -0.029 [-0.031, -0.027]). Ft0, which learned the spaces alone, foresaw 40 / 48 / 68 %: beside five other tasks the spaces hold, but foresee less (not compared pairwise).

## 5. Mark 4, ANY CAMERAS: FAIL, by one case of nine

Read with the planner's plans and Uf0's ranking (form A), the same weights for every row.

| cameras | PDMS | against six |
|---|---:|---|
| six | 93.95 | |
| today's picture | 94.07 | +0.12 [-0.03, +0.28] |
| three at full width | 93.99 | +0.04 [-0.10, +0.19] |
| front, both front sides, rear | 93.98 | +0.04 [-0.07, +0.15] |

| one camera gone | PDMS | above the planner (87.74) |
|---|---:|---|
| **front** | **87.15** | **-0.59 [-2.09, +0.60]** |
| front left | 93.32 | +5.58 [+4.42, +6.82] |
| front right | 93.75 | +6.01 [+4.85, +7.31] |
| left | 93.98 | +6.23 [+5.08, +7.56] |
| right | 93.93 | +6.19 [+4.99, +7.51] |
| rear | 93.89 | +6.15 [+4.98, +7.48] |

Without the front camera everything is separated worse than Tp0 (score -7.05, progress -7.55, road -4.18, time to collision -3.47, collision -1.87, scenes scored 0 +5.7 points). It is not blind then, because the planner it is measured against still has its front picture, but it is no fallback. In this form the side cameras bring no points: the planner's plans were made from the front picture. Alone they do (section 1).

## 6. Mark 5, SEES AROUND: PASS

Average precision of "a road user stands here now": front 0.909, beside and behind 0.839. What stands there in 2 s, imagined: 0.724 against 0.466 for "nothing moves". Vehicles behind are found to 34 m (0.639 there), persons and bicycles worse (0.607 at 3 to 10 m, 0.299 at 30 to 34 m). Other objects (cones, barriers) alone: the imagined map is worse than "nothing moves", -0.077 [-0.097, -0.059], as they do not move. In the 47 scenes in which Tp0 is caught by a road user outside today's picture Uf0 wins back 0.06 [+0.02, +0.11] of the 0.33 points lost there (form A).

## 7. Mark 6, DRIVES BY THE PICTURE: FAIL, but the lean on the driver's braking is gone

1,168 scenes of 75 recordings, form A; the control repeats 99.4 % of the picks.

| what the model is given | Uf0 | Tf0 (`RESULTS_HACT2W.md`) |
|---|---|---|
| as it is | 93.40 | 93.75 |
| the picture of a twin (another recording, same motion) | -19.34 [-22.17, -16.40] | -20.23 [-23.24, -17.32] |
| no acceleration, no yaw rate | **-0.13 [-0.58, +0.27]** | **-1.77 [-2.60, -0.97]** |
| speed told 20 % too high | +0.04 [-0.33, +0.39] | -0.84 [-1.40, -0.26] |
| speed told 20 % too low | -0.37 [-0.81, +0.05] | -0.35 [-0.90, +0.16] |
| 4 s goal follows the false speed by (asked 0.5) | **0.65 [0.62, 0.68], 0.70 [0.68, 0.73]** | 0.74, 0.77 |
| the pick follows it by | 0.06, 0.12 | 0.08, 0.17 (Bf0) |
| goal's weight on the driver of the picture, ahead / side | 0.55 [0.50, 0.60] / 0.81 | 0.53 [0.48, 0.58] / 0.79 |

Hiding the own motion in half of the scenes does what it was put in for: the picks hardly need any more what the driver's hands and feet do at the moment. Mark 3 of card H-HACT2-22 would pass now (0.503 at the lower end, asked 0.5); it is not a mark of this card. What stays is the 4 s goal: told a wrong speed, it moves by two thirds of what carrying that speed on would give. The two columns are two runs read on the same scenes, not compared pairwise.

## 8. Every row separated worse than Tp0, other than the ones named above

Form A: progress and turn command with every set of cameras (-0.38 to -0.53; -0.41 to -0.48). Without front left: road -0.55, progress -1.19, score -0.88. Without front right: road -0.24, progress -0.71, score -0.46. Without right: score -0.27. Without rear: score -0.31. Full list `read/H2_EVERY_UF0_SIX.txt`.

## 9. What it cannot show

* One training seed; five things new against Tp0, so the loss cannot be traced to its part.
* Another resolution and a turned camera (`thor/every_lens.py`) are not read yet: they need the graphics card, which has the next training.
* Navtest was not read: no go, and its side pictures are not there.
* Open loop: nobody reacts to the car.

## 10. What follows

1. By the sealed rule of card H-HACT2-21 the next training is **Np0**: Tp0's recipe and 63,135 new moments. Its launch check started 2026-12-30T18:42Z.
2. For the joined model the card's own next step is more training (section 5 there: the front picture alone is worse too, so the training costs, not the cameras). Draft: `DRAFT_CARD_HACT2AD.md`. Needs the PI's go.
