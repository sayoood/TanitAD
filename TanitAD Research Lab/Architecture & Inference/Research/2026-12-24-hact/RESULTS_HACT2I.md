# The picture encoder learns: Tf0 and its twin Bf0 read (H-HACT2-9)

2026-12-26. MEASURED: NAVSIM v1.1 PDMS, open loop, other traffic does not react; one training seed per arm; paired bootstrap over logs, B 2,000 (another draw of drives, not another training run). D = 8,424 scenes, 75 logs, on which no arm trained (the planner did, so levels are not comparable with navtest). R1 = 2,089 scenes, 30 logs, Las Vegas. Raw: `read/H2_READ_EYES.{json,txt}`, `read/H2_READ_S10_D.txt`, `read/H2_READ_S10_R1.txt`, `read/H2_LEVELS_TF0.txt`, `read/H2_READ_Y3_D.txt`, `read/H2_READ_Y3_R1.txt`, `read/H2_BY_HEART_S11.txt`. Card: `PREREG_HACT2I.md`.

Tf0 goes on from the full run after 3 passes for 2 further passes over 82,977 scenes; its picture encoder learns through small added matrices (rank 32) in the last 8 of 14 blocks. Bf0 is its twin: the same start, scenes, order, steps and rates, the encoder as published. Mf0 is the full run as planned: 8 passes, the encoder as published.

**The claim is not met; the recipe is.** Teaching the encoder changes nothing on D: Tf0 minus Bf0 +0.03 [-0.16, +0.22], bar +0.5. Both short runs beat the full run by the same amount (Tf0 +0.44 [+0.15, +0.75], Bf0 +0.41 [+0.17, +0.69]). What helped is what they share: they stop after 5 passes over the scenes, the last two at a rate that falls again from 0.0002, where Mf0 makes 8.

**Why (exploratory, read after the bars): the last passes of the full run learn its scenes by heart.** The full run after 3 passes, the common start of Tf0 and Bf0, already scores 93.91 on D. Five more passes add 1.80 on scenes it trained on and nothing on new drives (-0.18 [-0.62, +0.23]).

| run | passes | 4,011 trained scenes | D | apart |
|---|---|---|---|---|
| start of both | 3 | 94.48 | 93.91 | 0.57 |
| Bf0 | 3 + 2 | 95.40 | 94.14 | 1.26 |
| Tf0 | 3 + 2 | 95.42 | 94.17 | 1.25 |
| Mf0 | 8 | 96.28 | 93.73 | 2.55 |

The planner itself is 0.7 lower on these trained scenes than on D. Deciding together does not help either (Tf0 and Bf0 +0.04 [-0.08, +0.17] over Tf0, Tf0 and Mf0 -0.05): the runs make the same mistakes. So neither longer training, nor a learning encoder, nor more copies of the model moves D now; other scenes are the lever that is left of those tried (83,000 in place of 25,000 gave +0.87), which is what `PREREG_HACT2J.md` tests.

## 1. The bars

| bar | difference on D | verdict |
|---|---|---|
| 1, claim: Tf0 minus Bf0 at least +0.5, interval above 0 | **+0.03 [-0.16, +0.22]**; R1 +0.22 [-0.00, +0.51] | **NOT MET** |
| 2, recipe: Tf0 minus Mf0 at least +0.2, interval above 0; collisions, road, distance and R1 not separated worse | +0.44 [+0.15, +0.75]; collisions +0.21, road +0.18, distance +0.97, none worse; R1 +0.48 [-0.05, +0.99] | MET |
| 3, form: Tf0 and Mf0 together if better than Tf0 alone by +0.2 | -0.05 [-0.22, +0.12] | Tf0 alone |

| arm | passes | D PDMS | no collision | on the road | distance kept | progress | direction | turn command | R1 PDMS | R1 distance kept |
|---|---|---|---|---|---|---|---|---|---|---|
| planner | | 87.74 | 98.44 | 95.54 | 94.73 | 82.27 | 97.93 | 89.09 | 91.48 | 95.07 |
| PL (two seeds) | | 91.79 | 99.04 | 97.86 | 96.11 | 87.41 | 96.53 | 87.34 | 94.02 | 96.72 |
| Mf0 | 8 | 93.73 | 98.94 | 99.01 | 96.12 | 90.58 | 97.88 | 94.51 | 95.30 | 96.27 |
| start (Mf0 after 3) | 3 | 93.91 | 99.30 | 99.06 | 97.19 | 89.76 | 97.61 | 93.89 | 95.25 | 97.56 |
| **Bf0** | 3 + 2 | 94.14 | 99.17 | 99.22 | 96.96 | 90.35 | 97.76 | 94.23 | 95.56 | 97.27 |
| **Tf0** | 3 + 2 | **94.17** | 99.15 | 99.19 | **97.09** | 90.35 | 97.79 | 94.03 | **95.78** | **97.46** |

* What both short runs bring over Mf0 is distance: Tf0 +0.97 [+0.59, +1.38], Bf0 +0.84 [+0.50, +1.20] on D; +1.20 [+0.63, +1.81] and +1.01 [+0.37, +1.63] on R1. For Tf0: too close in 2.9 % of the scenes of D instead of 3.9 %; fewer with standing cars, cars going the same way and objects; oncoming and crossing cars and people as before (0.5 % together). The belief about distance over all plans is better, too (log loss 0.253 against 0.273).
* Slow and fast alike: under 5 m/s +0.45 [+0.14, +0.76], over 5 m/s +0.43 [-0.06, +1.00].
* Tf0 and Bf0 know their training scenes 1.25 points better than new drives, Mf0 2.55 (table above).
* One seed per arm. Tf0 and Bf0 differ only in the encoder and gain the same over Mf0, so the gain of the shorter recipe shows in two runs; they share the start and the order of the scenes, so they are not two independent seeds.

**Every separated-worse row of Tf0**
* against Mf0. D: turn command -0.48 [-0.87, -0.14] (over 5 m/s -1.08 [-2.14, -0.19]; Pittsburgh -1.32 [-2.35, -0.49]); progress in Boston -0.23 [-0.80, -0.14] (2 logs). R1, families: heading error 0.64 degrees larger [0.01, 1.26].
* against its twin Bf0. D: turn command over 5 m/s -0.84 [-1.59, -0.22], in Pittsburgh -0.71 [-1.36, -0.09]. R1: none in the score's parts.
* the start after 3 passes against Mf0. D: progress -0.81 [-1.18, -0.42], direction -0.27 [-0.45, -0.10], turn command -0.62 [-1.14, -0.16]. R1: progress -1.24 [-1.88, -0.68].
* Bf0 against Mf0. D: progress in Boston -0.50 [-1.00, -0.42] (2 logs) and in Las Vegas -0.33 [-0.53, -0.12]; turn command in Pittsburgh -0.61 [-1.23, -0.16]. R1: progress over 5 m/s -1.04 [-1.90, -0.52].
* against PL. D: none. R1: less room to the road user ahead. Over all: nearest gap -0.15 m. Steady following: -0.32 m, -0.04 s, -0.89 s to collision, -0.28 s at 2 s. Braking: -0.62 s to collision. When the other leaves: -0.08 s, -0.62 s to collision. Unlabelled: -0.64 m, -1.10 s to collision, -0.23 s at 2 s. Every one of them is smaller than Mf0's.
* against the planner: 0.41 m further from the human after 4 s on D, 0.12 m on R1.

## 2. World model and levels

| D, points lost by the arm when | Mf0 | Tf0 |
|---|---|---|
| level O is silent | 0.49 [0.27, 0.76] | 0.67 [0.41, 0.96] |
| level T is silent | 9.60 [8.47, 10.73] | 9.85 [8.80, 10.90] |
| level S is silent | 1.09 [0.67, 1.48] | 1.46 [1.11, 1.80] |
| the present map stands in for the imagined one | 4.71 [3.90, 5.59] | 4.42 [3.72, 5.20] |
| another scene's future is imagined | 26.89 [25.48, 28.47] | 25.02 [23.78, 26.31] |

The imagined map of road users beats "nothing moves" by 14 to 29 % at level O (0.5 to 2 s) and 23 to 39 % at level T (1 to 6 s), as good as Mf0's in the ratio; its error is 1 % smaller at every time. All three levels count a little more than in Mf0 (the two columns were not compared with an interval). These are disturbed models, not trained controls: the claim that imagining makes the picks better still rests on H-HACT2-2 (+0.34, bar not met).

## 3. Four metric families (R1; `read/H2_FAMILIES_R1_TF0.txt`, 39 rows each)

| family | against PL seed 0, separated | against Mf0, separated |
|---|---|---|
| STRATEGIC (goal and route) | better: turn command followed in active turns +7.3 points; end point 0.23 m closer to the human's | none |
| LONGITUDINAL | better: speed error 0.097 m/s smaller, time gap at 2 s when someone cuts in +0.17 s; worse: section 1 | better: room to the road user ahead over all +0.15 m, +0.04 s, +0.28 s to collision, +0.08 s at 2 s, and in 19 of 24 rows of the six situations; worse: none |
| LATERAL | none | better: cross-track 0.017 m smaller; worse: heading 0.64 degrees |
| TACTICAL (chosen against driven manoeuvre) | none | none |

Bf0 against Mf0 (`read/H2_FAMILIES_R1_BF0.txt`): LONGITUDINAL better in 23 of 28 rows on room to the road user ahead (over all +0.13 m, +0.03 s, +0.27 s to collision, +0.06 s at 2 s), LATERAL cross-track 0.016 m smaller, no row worse. Tf0 against Bf0: three rows on room better (steady following at 2 s +0.05 s; unlabelled +0.28 m, +0.03 s), nothing else separated.

Not computed: rows of the strategic family that need a route or map label of the human's choice; the set has none.

## 4. What is still missing (exploratory, `read/H2_LIMITS_TF0.txt`)

Of the 5.83 points below 100 on D: progress alone 3.31 (96 % of the scenes), too close 0.89 (2.1 %), collision 0.83 (0.8 %), off the road 0.81 (0.8 %). The best of the 149 plans would score 99.14.

| the truth in place of its belief about | D PDMS |
|---|---|
| nothing | 94.17 |
| collisions | 94.81 |
| the road | 95.19 |
| progress | 96.00 (also tells which plans are unsafe; by itself 94.88, `DIAGNOSIS_HACT2_PROGRESS.md`) |
| distance kept | 96.09 |
| collisions and distance kept | 96.43 |

* Bf0 is short of the same things: collision 0.80, off the road 0.78, too close 0.95, progress 3.32; with the truth about distance 96.16, about progress 95.96 (`read/H2_LIMITS_BF0.txt`).
* The careful rule of the fifth card gives Tf0 -0.05 [-0.27, +0.17] on D (distance +0.64, progress -0.86): the arm is careful enough by itself now.
