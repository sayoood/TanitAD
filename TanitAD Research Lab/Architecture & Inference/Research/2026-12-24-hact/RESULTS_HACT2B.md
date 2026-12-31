# HAct 2 without the free correction: imagined ground map against its control (H-HACT2-2)

2026-12-25. Card `PREREG_HACT2B.md`. MEASURED: NAVSIM v1.1 PDMS, open loop, other traffic does not react; one training seed per arm; paired bootstrap over logs, B 2,000 (it answers "another draw of drives", not "another training run"). D = 8,424 scenes, 75 logs, on which no arm trained (the planner did, so levels are not comparable with navtest). R1 = 2,089 scenes, 30 logs, Las Vegas. Raw: `read/H2_READ_S2.json`.

**Outcome: the design bar is met, by the arm with imagination: Ma0 92.86, +1.06 [+0.40, +1.78] over PL. The imagination bar is not met: +0.34 [-0.04, +0.69] over its control, +0.5 was needed. By the card the arm with imagination goes to the full run; nothing is claimed for imagination yet.**

## 1. Bars, as written

| bar | needed | measured | met |
|---|---|---|---|
| choice of the teaching | Qa0 or Na0, 0.44 margin | Na0 92.52, Qa0 91.98: without the planning loss | Ma0 is the imagined twin |
| 1. imagination: Ma0 minus Na0 | at least +0.5, interval above 0 | **+0.34 [-0.04, +0.69]** | **no** |
| side condition: imagined road users closer to the truth than the present map left as it is, 1 to 6 s | interval above 0 | 0.0554 [0.0467, 0.0633], 15 to 33 % closer | yes |
| side condition: with a random other scene's future Ma0 loses | interval below 0 | -22.7 [-24.0, -21.5] | yes |
| 2. design: better arm (Ma0) minus PL | at least +0.5, interval above 0 | **+1.06 [+0.40, +1.78]** | **yes** |

Luck of the run: +0.34 lies below 0.44, so seed 1 of both arms is needed before anything is claimed for imagination. Exploratory, not the card's test: over the two pairs trained so far (Wa0 and Ca0, Ma0 and Na0) the mean gain is **+0.37 [+0.12, +0.61]** on D and +0.42 [-0.13, +1.09] on R1, almost all of it progress (+0.70 [+0.47, +0.93] on D). The effect looks real and smaller than the bar asked for.

## 2. Levels and sub-scores

| D | PDMS | no collision | on the road | distance kept | progress | direction | turn command | m from the human, 4 s | scenes at 0 |
|---|---|---|---|---|---|---|---|---|---|
| planner | 87.74 | 98.44 | 95.54 | 94.73 | 82.27 | 97.93 | 89.09 | 1.72 | 5.82 % |
| PL (two seeds) | 91.79 | 99.04 | 97.86 | 96.11 | 87.41 | 96.53 | 87.34 | 2.39 | 3.04 % |
| Na0, control | 92.52 | 98.72 | 98.68 | 94.91 | 89.38 | 97.16 | 93.72 | 2.26 | 2.55 % |
| **Ma0**, imagined | **92.86** | 98.80 | 98.81 | 95.00 | 89.90 | 97.39 | 94.51 | 2.22 | 2.35 % |
| best plan offered | 99.14 | | | | | | | | |

| R1 | PDMS | no collision | on the road | distance kept | progress | direction | turn command | m from the human, 4 s |
|---|---|---|---|---|---|---|---|---|
| planner | 91.48 | 98.25 | 98.61 | 95.07 | 86.93 | 99.64 | 87.29 | 1.55 |
| PL | 94.02 | 99.13 | 99.43 | 96.72 | 89.99 | 99.61 | 90.08 | 1.92 |
| Na0 | 93.64 | 98.88 | 99.43 | 94.11 | 91.82 | 99.66 | 97.98 | 1.77 |
| Ma0 | 93.87 | 98.78 | 99.38 | 94.83 | 91.75 | 99.62 | 98.29 | 1.71 |

Ma0 minus PL on R1: PDMS -0.15 [-0.79, +0.48]. **The gain of D is not seen in Las Vegas**, where PL already stands at 94.0.

By city on D, points over the planner (PL, Na0, Ma0): Singapore 547 scenes +5.3, +6.2, +7.7; Pittsburgh 2,931 scenes +5.2, +6.9, +7.4; Las Vegas 4,687 scenes +3.2, +3.3, +3.5; Boston 259 scenes +4.1, +4.4, +3.6.

**Every separated-worse row of Ma0**
* against PL: distance kept -1.11 [-1.83, -0.45] on D, -1.89 [-2.90, -0.85] on R1.
* against the planner on D: direction of traffic -0.53 [-0.92, -0.24]; 0.50 m further from the human after 4 s [0.41, 0.60]. The first card's bar 4 asks that direction is not separated worse than the planner on navtest, so this row can still stop the final claim.
* against its control Na0: none.

## 3. Hierarchy (say of one level removed, D, points lost)

| level | Ma0, imagined | Na0, control |
|---|---|---|
| O, up to 2 s | 0.39 [0.18, 0.65] | 0.30 [0.10, 0.54] |
| T, 2.5 to 4 s | 9.35 [8.28, 10.33] | 9.70 [8.58, 10.76] |
| S, progress | 0.94 [0.44, 1.41] | 0.82 [0.38, 1.25] |

As trained, all three levels carry weight, in both arms; in the first card's arms that held only under a rule chosen afterwards. S buys progress (+5.1) and pays with distance kept (-2.4). Ma0 with the present map put in the place of the imagined one loses 4.33 [3.61, 5.15]: it plans with what it imagines, but a model trained without imagination comes close to it by other means.

## 4. Four metric families (R1, 2,089 scenes, against PL seed 0; `read/H2_FAMILIES_R1_S2.txt`, 39 rows)

| family | better, separated | worse, separated |
|---|---|---|
| STRATEGIC (goal and route) | turn command followed in active turns +7.9 points; end point 0.18 m closer to the human's | none |
| LONGITUDINAL | speed error 0.071 m/s smaller | with a road user ahead less room: nearest gap -0.31 m, time gap -0.06 s, time to collision -0.35 s, time gap at 2 s -0.09 s; the same rows in most slices |
| LATERAL | none | none (the first arms were separated worse in yaw rate and curvature) |
| TACTICAL (chosen against driven manoeuvre) | none | none; side manoeuvre as the human -1.05 points [-2.02, 0.00] |

Ma0 against Na0: end point 0.05 m closer, speed error 0.03 m/s smaller, both separated; nothing separated worse.
Not computed: rows of the strategic family that need a route or map label of the human's choice; the set has none.

## 5. Coming too close (`read/H2_CLOSE_S2_MA0.txt`, `H2_HONEST_S2_MA0.txt`)

Imagination does not cure it: 5.00 % of Ma0's picks on D come too close (Na0 5.09 %, PL 4.13 %), 72 % of them first 3 to 4 s ahead, mostly beside a car. The model gave these picks a chance of 99 % (median) of keeping away; it believes 98.9 % of its picks keep distance, 95.0 % do. That is the fault `PREREG_HACT2C.md` works on.

## 6. Next, by the cards

1. Ga0 (parent Ma0) trains now: reads where the car's two sides will be and predicts the metres left.
2. Then the full run on 83,000 scenes with the winner of Ga0 and Ma0; bars 3 to 5 of the first card.
3. Seed 1 of Ma and Na, before any word on imagination.
