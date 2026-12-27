# HAct 2 on all training scenes: first full run read (Mf0)

2026-12-26. MEASURED: NAVSIM v1.1 PDMS, open loop, other traffic does not react; one training seed; paired bootstrap over logs, B 2,000 (another draw of drives, not another training run). D = 8,424 scenes, 75 logs, on which no arm trained (the planner did, so levels are not comparable with navtest). R1 = 2,089 scenes, 30 logs, Las Vegas. Raw: `read/H2_READ_FULL0_D.json`, `read/H2_READ_FULL0_R1.json`, `read/H2_LEVELS_MF0.json`.

Mf0 is Ma0's design and recipe with 82,977 training scenes in place of 25,163 (8 passes in place of 10; frozen picture encoder). navtest was not touched: the cards allow one read, of the final form, after `PREREG_HACT2I.md`.

**Outcome: 93.73 on D, +1.94 [+1.25, +2.71] over the adopted scorer PL and +0.87 [+0.43, +1.27] over the same design on the small set. It is the first arm that would meet bar 3 of the first card (at least +1.0 over PL, interval above 0, R1 not separated worse: +1.28 [+0.50, +2.04]). The bar itself is read on the final form.**

## 1. What more scenes bring

| arm | training scenes | D PDMS | no collision | on the road | distance kept | progress | direction | turn command | R1 PDMS | R1 distance kept |
|---|---|---|---|---|---|---|---|---|---|---|
| planner | | 87.74 | 98.44 | 95.54 | 94.73 | 82.27 | 97.93 | 89.09 | 91.48 | 95.07 |
| PL (two seeds) | 25,163 | 91.79 | 99.04 | 97.86 | 96.11 | 87.41 | 96.53 | 87.34 | 94.02 | 96.72 |
| Ma0 | 25,163 | 92.86 | 98.80 | 98.81 | 95.00 | 89.90 | 97.39 | 94.51 | 93.87 | 94.83 |
| **Mf0** | **82,977** | **93.73** | 98.94 | 99.02 | 96.12 | 90.58 | 97.88 | 94.51 | **95.30** | 96.27 |

* Mf0 minus Ma0 on D: distance kept +1.12 [+0.52, +1.71], progress +0.68 [+0.28, +1.04], direction +0.49 [+0.25, +0.76]; collisions +0.14 and road +0.20, not separated. R1: PDMS +1.43 [+0.45, +2.44], distance kept +1.44 [+0.05, +2.86].
* Distance kept was the fault five arms in a row did not remove. It is now level with PL on D (+0.01 [-0.57, +0.60]); no term is separated worse than PL on D or R1. The belief in distance kept is better over all plans (log loss 0.273 against 0.322), so it is knowledge, not price.
* This is the answer to the fault of `RESULTS_HACT2G.md` (new drives): real scenes from more drives help, moved copies of the same scenes did not.
* One seed per arm. The two seeds of PL differ by 0.22 on D; +0.87 is four times that. Seed 1 of the full run is held back by `PREREG_HACT2I.md`.

**Every separated-worse row**
* against Ma0. D: none. R1, families: shortest time to collision over all scenes with someone ahead -0.23 s [-0.49, -0.004].
* against PL. D: none. R1: less room to the road user ahead. Over all: nearest gap -0.30 m, time gap -0.04 s, time to collision -0.63 s, time gap at 2 s -0.09 s. Steady following: -0.51 m, -0.12 s, -1.13 s, -0.41 s. Braking: -0.52 m, -0.08 s, -0.85 s, -0.16 s. When someone cuts in: time to collision -0.47 s. When the other leaves: -0.37 m, -0.12 s, -1.15 s. Unlabelled: -1.09 m, -1.86 s to collision, -0.22 s at 2 s.
* against the planner: 0.47 m further from the human after 4 s on D, 0.15 m on R1.

## 2. World model and levels

| D, points lost by Mf0 when | |
|---|---|
| level O is silent | 0.49 [0.27, 0.76] |
| level T is silent | 9.60 [8.47, 10.73] |
| level S is silent | 1.09 [0.67, 1.48] |
| the present map stands in for the imagined one | 4.71 [3.90, 5.59] |
| another scene's future is imagined | 26.89 [25.48, 28.47] |

The imagined map of road users beats "nothing moves" by 14 to 30 % at level O (0.5 to 2 s) and 24 to 40 % at level T (1 to 6 s); on the small set it was 8 to 21 % and 15 to 33 %. So the world model itself learns from the further scenes. These are disturbed models, not trained controls: the claim that imagining makes the picks better still rests on H-HACT2-2 (+0.34, bar not met).

## 3. Four metric families (R1; `read/H2_FAMILIES_R1_MF0.txt`, 39 rows each)

| family | against PL seed 0, separated | against Ma0, separated |
|---|---|---|
| STRATEGIC (goal and route) | better: turn command followed in active turns +7.8 points; end point 0.20 m closer to the human's | none |
| LONGITUDINAL | better: speed error 0.086 m/s smaller; worse: room to the road user ahead, section 1 | better: time gap at 2 s when braking +0.08 s; worse: one row of section 1 |
| LATERAL | none | none |
| TACTICAL (chosen against driven manoeuvre) | none | none |

Not computed: rows of the strategic family that need a route or map label of the human's choice; the set has none.

## 4. What is still missing (exploratory, `read/H2_LIMITS_MF0.txt`)

Of the 6.27 points below 100 on D: progress alone 3.04 (95 % of the scenes), too close 1.21 (2.8 %), collision 1.04 (1.0 %), off the road 0.99 (1.0 %). The best of the 149 plans would score 99.14.

| the truth in place of its belief about | D PDMS |
|---|---|
| nothing | 93.73 |
| collisions | 94.54 |
| the road | 94.87 |
| progress | 96.00 (also tells which plans are unsafe, `DIAGNOSIS_HACT2_PROGRESS.md`) |
| distance kept | 96.14 |
| collisions and distance kept | 96.34 |

* Knowing what others will do is still worth the most (+2.6). That is the world model's task, and more scenes and a taught encoder are the two levers with evidence for it.
* The careful rule of the fifth card gives Mf0 +0.22 [+0.03, +0.42] on D, distance kept +0.87, progress -0.63. It is decided on the final form.
* Mf0 with Ma0 together 93.75 (+0.02 [-0.24, +0.32]): a weaker head adds nothing any more.

**Expectation for navtest, written now and not a measurement:** PL is at 91.79 on D and 89.74 on navtest. The same distance puts Mf0 with the careful rule near 92. A navtest score of 95 needs about three points more on D.
