# HAct 2 with two older pictures: read (H-HACT2-8)

2026-12-26. Card `PREREG_HACT2H.md`. MEASURED: NAVSIM v1.1 PDMS, open loop, other traffic does not react; one training seed per arm; paired bootstrap over logs, B 2,000 (another draw of drives, not another training run). D = 8,424 scenes, 75 logs, on which no arm trained (the planner did, so levels are not comparable with navtest). R1 = 2,089 scenes, 30 logs, Las Vegas. Raw: `read/H2_READ_OLDER.json`, `read/H2_READ_S8.json`.

**Outcome: not adopted. On the 4,772 scenes of D that have the pictures of 1.0 and 1.5 s ago, La0 gives -0.14 points [-0.70, +0.37]; +0.5 was the claim, +0.2 the step into the recipe, +0.2 to +0.8 expected. The full run Mf0 has gone on from step 7,584. The next lever is the picture encoder itself (`PREREG_HACT2I.md`).**

## 1. Bars, as written

| bar | needed | measured | met |
|---|---|---|---|
| 1. claim: La0 minus Ma0 where both pictures are there | at least +0.5, interval above 0 | **-0.14 [-0.70, +0.37]** | **no** |
| 2. recipe: the same | at least +0.2, interval above 0 | the same | **no: M** |
| 2. beside it | all of D not below 0; R1 not separated worse | all of D -0.15 [-0.53, +0.21]; R1 -0.36 [-0.87, +0.14] | no; yes |

| arm | D PDMS | no collision | on the road | distance kept | progress | direction | turn command | R1 PDMS | R1 distance kept |
|---|---|---|---|---|---|---|---|---|---|
| planner | 87.74 | 98.44 | 95.54 | 94.73 | 82.27 | 97.93 | 89.09 | 91.48 | 95.07 |
| PL (two seeds) | 91.79 | 99.04 | 97.86 | 96.11 | 87.41 | 96.53 | 87.34 | 94.02 | 96.72 |
| Ma0, parent | 92.86 | 98.80 | 98.81 | 95.00 | 89.90 | 97.39 | 94.51 | 93.87 | 94.83 |
| **La0** | 92.71 | 98.82 | 98.59 | 95.16 | 89.70 | 97.54 | 94.44 | 93.50 | 94.40 |

Where both pictures are there, distance kept +0.31 [-0.26, +0.89]; above 5 m/s PDMS +0.10 [-0.78, +0.96], distance kept +0.62 [-0.59, +1.72]; below 5 m/s PDMS -0.36 [-0.94, +0.18].

**Every separated-worse row**
* against the parent Ma0. D: none. R1: cross-track error 0.02 m larger [0.001, 0.040]; time gap at 2 s in steady following -0.11 s [-0.19, -0.01]; when the road user ahead leaves, time to collision -0.41 s [-0.76, -0.11] and time gap at 2 s -0.17 s [-0.32, -0.04].
* against PL. D: distance kept -0.96 [-1.79, -0.16]. R1: distance kept -2.32 [-3.20, -1.39], share of scenes with zero points +0.65 [+0.03, +1.38]; less room to the road user ahead: nearest gap over all -0.33 m [-0.43, -0.20], time gap -0.06 s, time to collision -0.43 s, time gap at 2 s -0.12 s; in steady following -0.54 m, -0.14 s, -0.93 s, -0.37 s; when braking -0.83 m, -0.14 s, -1.07 s, -0.23 s; in a queue -0.12 m; when someone cuts in -0.18 m, -0.04 s; when the other leaves -0.18 m, -0.09 s, -0.94 s, -0.26 s; in unlabelled scenes -1.01 m, -1.63 s to collision, -0.31 s at 2 s.
* against the planner on D: direction -0.39 [-0.67, -0.12]; 0.47 m further from the human after 4 s.

## 2. Does it use the older pictures? Yes. Do they tell it something new? Hardly.

Without the two pictures La0 loses 1.81 points [1.18, 2.43] and 3.23 of distance kept [2.42, 4.00] on these scenes, so it leans on them (`read/H2_NO_OLDER.txt`). With them it is where Ma0 is without them, and its belief in the distance kept is no better over all plans (log loss 0.330 against 0.320). What the picture of 0.5 s ago brings (1.42 points) is the motion of others; two more pictures of the same motion repeat it.

**Lesson for the next card:** what a model loses when an input is taken away is not what more of that input would bring. The leave-out test measures how much the model leans on it. It chose this lever, and the lever gave nothing.

## 3. Four metric families (R1; `read/H2_FAMILIES_R1_LA0.txt`, 39 rows each)

| family | against PL seed 0, separated | against the parent Ma0, separated |
|---|---|---|
| STRATEGIC (goal and route) | better: turn command followed in active turns +7.4 points; end point 0.18 m closer to the human's | none |
| LONGITUDINAL | better: speed error 0.065 m/s smaller; worse: room to the road user ahead, section 1 | worse: three rows of section 1 |
| LATERAL | none | worse: cross-track error, section 1 |
| TACTICAL (chosen against driven manoeuvre) | none | none |

Not computed: rows of the strategic family that need a route or map label of the human's choice; the set has none.

**Hierarchy and imagination** (D, points lost when removed): level O 0.55 [0.32, 0.81], T 9.08 [7.92, 10.23], S 0.78 [0.25, 1.27]; present map in place of the imagined one 7.22 [6.08, 8.45]; a random other scene's future 20.7. The imagined map of road users beats "nothing moves" by 8 to 21 % (level O, 0.5 to 2 s) and 15 to 33 % (level T, 1 to 6 s). As before these are disturbed models, not trained controls.

## 4. Several heads

Exploratory, on stored picks (`read/H2_DUO_S8.txt`): Ma0 and La0 together 93.15, +0.29 [+0.07, +0.51] over Ma0; with Ra0 93.33, +0.47 [+0.12, +0.77]; six small arms 93.63, and La0 as the seventh adds nothing (93.53).

## 5. Where this leaves the search

Five changes around the frozen encoder in a row gave nothing on D: room around a plan (92.67 against 92.86), the real drive (-0.04), both (92.73), scenes laid out anew (-0.15), older pictures (-0.14). What moved the score was how the beliefs are taught (Ma0) and averaging several heads. The published systems above 94.5 on navtest teach their encoder; DriveZero reports 94.8 and, with 237,000 simulated scenes more, 95.3 (PUBLISHED, arXiv 2609.06055, table 4). `PREREG_HACT2I.md` tests that next.
