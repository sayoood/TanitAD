# Results H-HACT2-18: a price on HAct 2's own doubt brings the care back without the planner (no training)

Card `PREREG_HACT2S.md`, sealed 2026-12-27 before R1 was scored with plans of its own and before D was read with any price. MEASURED on the Thor's processor, 2026-12-27, model Bf0. Tier: NAVSIM v1.1 PDMS terms on recorded traffic, open loop, other vehicles do not react. Paired bootstrap over recordings, B 2,000, 95 %: another draw of drives, not another training run. One training seed, one set of shapes. Raw: `read/H2_DOUBT_R1.{txt,json}`, `read/H2_DOUBT_D.{txt,json}`; scripts `thor/free_r1.py`, `thor/free_d.py`.

**Verdict as sealed: CARE IS BACK: YES. BETTER THAN WITH THE PLANNER: NO** (lower end -0.12, needed above 0). Controls fine: stored picks repeated 99.76 % on R1, all picks of card H-HACT2-16 repeated 100 % on D.

## 1. The choice on R1 (2,089 scenes, 30 recordings, none of them in D)

| price c | 0 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 0.8 | **1.2** |
|---|---|---|---|---|---|---|---|---|
| own plans, against the adopted form (95.56) | -0.39 | -0.41 | -0.51 | -0.30 | -0.27 | -0.14 | -0.01 | **+0.19 [-0.30, +0.66]** |
| the planner's plans without its ranking | -0.62 | -0.55 | -0.42 | -0.25 | -0.21 | -0.15 | -0.26 | -0.15 [-0.75, +0.47] |

The largest value on the list won: an open end, as the card asks to say.

## 2. The test on D (7,943 scenes)

Points against the adopted form (the planner's plans with its ranking, 94.16).

| | own plans, no price | **own plans, price 1.2** | planner's plans, no ranking, price 1.2 |
|---|---|---|---|
| score | +0.07 [-0.42, +0.59] | **+0.35 [-0.12, +0.82]** (94.51) | +0.37 [-0.01, +0.75] (94.54) |
| no collision | -0.56 [-0.83, -0.28] worse | -0.21 [-0.42, +0.01] | -0.08 [-0.25, +0.10] |
| on the road | -0.42 [-0.75, -0.16] worse | -0.10 [-0.44, +0.17] | +0.10 [-0.16, +0.34] |
| time to collision | -1.45 [-1.86, -1.05] worse | -0.09 [-0.45, +0.27] | +0.19 [-0.27, +0.75] |
| comfort | -0.14 [-0.26, -0.05] worse | -0.08 [-0.14, -0.02] worse | 0.00 |
| progress | +2.42 [+1.58, +3.48] better | +1.13 [+0.37, +2.05] better | +0.59 [+0.16, +1.01] better |
| under 2 m/s | -0.45 [-1.27, +0.33] | -0.46 [-1.21, +0.19] | -0.02 [-0.60, +0.56] |
| 2 to 6 m/s | +0.20 [-0.38, +0.80] | +0.19 [-0.35, +0.73] | +0.34 [-0.01, +0.69] |
| 6 to 10 m/s | +1.32 [+0.36, +2.22] better | +1.85 [+1.03, +2.69] better | +1.02 [+0.47, +1.64] better |
| over 10 m/s | -3.05 [-6.00, -0.87] worse | -1.57 [-4.14, +0.42] | -0.44 [-2.93, +1.62] |
| left / straight / right | +1.17 better / -0.28 / -0.17 | +0.90 better / +0.07 / +0.77 | +0.43 / +0.34 / +0.48 |

"No collision" passes its mark narrowly (upper end +0.01).

## 3. The four families (R1, against the recorded human drive; own plans at price 1.2 minus the adopted form)

STRATEGIC PARTIAL (the stored plans hold no heading at the goal, and the set has no label of the human's route), the other three COMPUTED. No row against the human is separated better.

| family | separated worse | not separated |
|---|---|---|
| STRATEGIC | end point 0.84 m further off [0.67, 0.98] | turn command followed |
| LONGITUDINAL | speed error 0.33 m/s larger [0.26, 0.39] | |
| LATERAL | cross-track 0.24 m [0.17, 0.31]; yaw rate 0.0057 rad/s [0.0032, 0.0081]; curvature 0.0018 1/m [0.0009, 0.0028] | heading |
| TACTICAL | lateral manoeuvre as the human's 2.4 points less often [1.2, 3.6] | longitudinal manoeuvre |

**Room to the road user ahead** (the reader prints these rows without a verdict, because more room is not always better; every row whose interval leaves out 0):

| situation | less room | more room |
|---|---|---|
| all scenes with one | time gap after 2 s -0.25 s | nearest +0.22 m; to collision +0.41 s |
| braking | | nearest +0.63 m; time gap +0.07 s |
| stopped queue | | nearest +0.39 m; time gap +0.06 s; to collision +1.03 s |
| someone cuts in | after 2 s -0.35 s | |
| the other leaves | nearest -0.28 m; time gap -0.06 s; after 2 s -0.71 s | |
| unlabelled | | nearest +1.06 m; time gap +0.12 s |

Without a price the same rows against the human are worse by more (end point 1.16 m, speed 0.47 m/s, cross-track 0.38 m, yaw rate 0.0081, curvature 0.0020, lateral manoeuvre 6.3 points), and the time gap after 2 s is 0.43 s shorter. Against the planner's own pick, own plans without a price follow the turn command more often (+9.5 points [+4.0, +15.7]) and are worse on the same six rows.

## 4. What it says

1. On scenes no arm trained on, HAct 2 picks from plans of its own as well as with the planner's plans and ranking (within the 0.5 points of the card) and as carefully. It is not shown to be better.
2. The care that the ranking gave was a matter of weight: HAct 2's own doubt holds it.
3. The price of leaving the planner is distance from the human's path. The score does not measure it, so nothing pulls the pick back.

## 5. What follows

* As the card says, this form goes to navtest once, with Tf0. The numbers per picture patch for that were deleted after the last read and need the graphics card for about 20 minutes; the queued run Zf0 makes the same ones if it earns its own read. Else the step is put to the PI.
* Next lever, no training: a price on the distance from HAct 2's own goals, chosen on R1, read on D under a card of its own.
* Adoption without the planner is a change of the architecture and is put to the PI after both.
