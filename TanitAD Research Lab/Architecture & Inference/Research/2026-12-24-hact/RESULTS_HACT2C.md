# HAct 2 learns how much room a plan leaves: read (H-HACT2-3)

2026-12-25. Card `PREREG_HACT2C.md`. MEASURED: NAVSIM v1.1 PDMS, open loop, other traffic does not react; one training seed per arm; paired bootstrap over logs, B 2,000 (another draw of drives, not another training run). D = 8,424 scenes, 75 logs, on which no arm trained (the planner did, so levels are not comparable with navtest). R1 = 2,089 scenes, 30 logs, Las Vegas. Raw: `read/H2_READ_S3.json`.

**Outcome: not adopted. Distance kept +0.15 [-0.20, +0.51] over the parent Ma0, +0.5 was needed. By the card the full run is made with the parent's recipe (Mf0, gate PASS 23:22Z). What followed: the fault sits less in what the model sees of all plans than in the plan it picks, and a more careful rule over its own beliefs takes the fault away without training (section 4, sealed as `PREREG_HACT2E.md` before any full run is read).**

## 1. Bars on D, as written

| bar | needed | measured | met |
|---|---|---|---|
| 1. distance kept, Ga0 minus Ma0 | at least +0.5, interval above 0 | **+0.15 [-0.20, +0.51]** | **no** |
| 2. PDMS not below 0 | mean not below 0 | **-0.19 [-0.55, +0.13]** | **no** |
| 2. NC, DAC not separated worse | | -0.09 [-0.23, +0.06], -0.13 [-0.44, +0.14] | yes |

| arm | D PDMS | no collision | on the road | distance kept | progress | direction | turn command | R1 PDMS | R1 distance kept |
|---|---|---|---|---|---|---|---|---|---|
| planner | 87.74 | 98.44 | 95.54 | 94.73 | 82.27 | 97.93 | 89.09 | 91.48 | 95.07 |
| PL (two seeds) | 91.79 | 99.04 | 97.86 | 96.11 | 87.41 | 96.53 | 87.34 | 94.02 | 96.72 |
| Ma0, parent | 92.86 | 98.80 | 98.81 | 95.00 | 89.90 | 97.39 | 94.51 | 93.87 | 94.83 |
| **Ga0** | 92.67 | 98.71 | 98.68 | 95.16 | 89.53 | 97.57 | 94.06 | 93.57 | 94.21 |

By city on D, points over the planner (PL, Ma0, Ga0): Singapore +5.3, +7.7, +6.8; Pittsburgh +5.2, +7.4, +7.3; Las Vegas +3.2, +3.5, +3.2; Boston +4.1, +3.6, +5.8.

**Every separated-worse row of Ga0**
* against its parent Ma0: progress -0.37 [-0.69, -0.10] on D; on R1 with a road user ahead less room (nearest gap -0.09 m, time gap -0.03 s, time to collision -0.20 s; in steady following -0.36 m, -0.15 s, time gap at 2 s -0.28 s; time to collision at cut-ins -0.18 s).
* against PL: distance kept -0.96 [-1.69, -0.22] and collisions -0.33 [-0.70, -0.01] on D; distance kept -2.51 [-3.59, -1.51] and collisions -0.63 [-1.30, -0.14] on R1; less room to the road user ahead on R1 (nearest gap -0.40 m, time gap -0.09 s, time to collision -0.55 s, time gap at 2 s -0.12 s; the same in most slices).
* against the planner on D: direction -0.36 [-0.68, -0.06]; 0.47 m further from the human after 4 s.

## 2. Four metric families (R1, against PL seed 0; `read/H2_FAMILIES_R1_S3.txt`, 39 rows)

| family | better, separated | worse, separated |
|---|---|---|
| STRATEGIC (goal and route) | turn command followed in active turns +7.1 points; end point 0.21 m closer to the human's | none |
| LONGITUDINAL | speed error 0.085 m/s smaller | room to the road user ahead, as above |
| LATERAL | none | none |
| TACTICAL (chosen against driven manoeuvre) | none | none |

Not computed: rows of the strategic family that need a route or map label of the human's choice; the set has none.

## 3. Hierarchy and imagination in this arm (D, points lost when removed)

Level O 0.39 [0.20, 0.60], T 9.34 [8.28, 10.45], S 0.83 [0.35, 1.27]. The present map in place of the imagined one costs 5.02 [3.94, 6.17], a random other scene's future 21.7. Imagined road users are 7 to 31 % closer to the truth than the present map left as it is.

## 4. Why it missed, and what follows

* **The metres are learned, but not finely enough.** At the end of training the predicted room is off by 0.28 m on average, and the check is decided within the last 0.5 m. Ground cells are 1.3 to 1.7 m wide where a neighbouring car is.
* **Picking the best of 149 plans finds the plans on which the model errs upwards.** Ga0 says 98.9 % of its picks keep distance, 95.2 % do; over all plans it says 70.7 % and 70.0 % is true (Ma0: 98.9 / 95.0 and 70.6 / 70.0).
* **What perfect knowledge of one sub-score would be worth** (Ma0, D, 92.86 as it is): distance kept 95.70, road 94.21, progress 95.53 (its truth contains collisions and road). More than half of the too-close picks concern standing cars and objects: seeing, not foresight.
* **A more careful rule** (distance kept counts 15 instead of 5, direction 0.20 instead of 0.05, no training): distance kept +0.77 to +1.14 on D in all arms tried, PDMS 0.00 to +0.36 on D and +0.09 to +0.58 on R1, paid with 0.7 to 1.0 points of progress. Ma0 is then not separated worse any more than PL in distance kept, nor than the planner in direction. Exploratory; `PREREG_HACT2E.md` tests it on the full arms.
* **Two heads together** again: Ma0 and Ga0 93.07 on D, +1.28 [+0.60, +2.01] over PL, and 94.26 on R1.

**Next, by the cards:** the full run Mf0 and its second seed; the choice between joint pick and single picks (`PREREG_HACT2D.md`), then between the two rules (`PREREG_HACT2E.md`), then bar 3 and, if it holds, navtest. After that the lever the third card names: finer cells beside the car.
