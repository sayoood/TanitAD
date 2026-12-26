# HAct 2 on the drive the car makes of a plan: read (H-HACT2-6)

2026-12-26. Card `PREREG_HACT2F.md`. MEASURED: NAVSIM v1.1 PDMS, open loop, other traffic does not react; one training seed per arm; paired bootstrap over logs, B 2,000 (another draw of drives, not another training run). D = 8,424 scenes, 75 logs, on which no arm trained (the planner did, so levels are not comparable with navtest). R1 = 2,089 scenes, 30 logs, Las Vegas. Raw: `read/H2_READ_S5.json`.

**Outcome: neither arm is adopted. The real drive gives -0.04 points [-0.30, +0.24] over the parent, +0.5 was needed and +0.7 to +1.5 expected. With the sides and the metres on top: -0.12 [-0.48, +0.23]. By the card the recipe of the full runs stays Ma0's. What limits the picks was found the same night: new drives (section 4), and the next arm trains against that (`PREREG_HACT2G.md`).**

## 1. Bars on D, as written

| bar | needed | measured | met |
|---|---|---|---|
| 1. Da0 minus Ma0, PDMS | at least +0.5, interval above 0 | **-0.04 [-0.30, +0.24]** | **no** |
| 2. distance kept | interval above 0 | **+0.06 [-0.29, +0.45]** | **no** |
| 2. NC, DAC, EP not separated worse | | +0.08 [-0.12, +0.31], -0.06 [-0.24, +0.11], -0.07 [-0.33, +0.20] | yes |
| 3. Ea0 minus Da0 / minus Ma0 | +0.2 / +0.5, intervals above 0 | -0.09 [-0.40, +0.21] / -0.12 [-0.48, +0.23] | no: recipe M |

| arm | D PDMS | no collision | on the road | distance kept | progress | direction | turn command | R1 PDMS | R1 distance kept |
|---|---|---|---|---|---|---|---|---|---|
| planner | 87.74 | 98.44 | 95.54 | 94.73 | 82.27 | 97.93 | 89.09 | 91.48 | 95.07 |
| PL (two seeds) | 91.79 | 99.04 | 97.86 | 96.11 | 87.41 | 96.53 | 87.34 | 94.02 | 96.72 |
| Ma0, parent | 92.86 | 98.80 | 98.81 | 95.00 | 89.90 | 97.39 | 94.51 | 93.87 | 94.83 |
| **Da0** | 92.82 | 98.88 | 98.75 | 95.06 | 89.83 | 97.42 | 94.47 | 94.30 | 95.02 |
| **Ea0** | 92.73 | 98.71 | 98.81 | 95.10 | 89.58 | 97.63 | 94.34 | 94.11 | 94.69 |

R1 against Ma0: Da0 +0.43 [-0.12, +0.96], Ea0 +0.25 [-0.20, +0.69]. Against PL: +0.28 [-0.61, +1.02], +0.10 [-0.59, +0.76].

**Every separated-worse row**
* against the parent Ma0. D: none for either arm. R1, room to a road user ahead: Da0 in steady following -0.15 m nearest gap, -0.04 s and -0.11 s time gap, in unlabelled scenes -0.49 m and -0.06 s; Ea0 time to collision -0.18 s over all, in steady following -0.23 m, -0.11 s, -0.21 s and -0.32 s to collision, when the other leaves -0.34 s, in unlabelled scenes -0.85 s to collision.
* against PL. D: distance kept Da0 -1.05 [-1.70, -0.41], Ea0 -1.01 [-1.76, -0.32]; collisions Ea0 -0.33 [-0.68, -0.04]. R1: distance kept Da0 -1.70 [-2.76, -0.60], Ea0 -2.03 [-2.88, -1.12]; less room to the road user ahead (nearest gap -0.33 m and -0.36 m, time gap -0.06 s and -0.07 s, the same in most slices).
* against the planner on D: direction Da0 -0.51 [-0.80, -0.26], Ea0 -0.30 [-0.56, -0.04]; 0.49 and 0.51 m further from the human after 4 s.

## 2. Four metric families (R1, against PL seed 0; `read/H2_FAMILIES_R1_DA0.txt`, `read/H2_FAMILIES_R1_EA0.txt`, 39 rows each)

| family | better, separated (both arms) | worse, separated |
|---|---|---|
| STRATEGIC (goal and route) | turn command followed in active turns +8.1 points; end point 0.17 and 0.16 m closer to the human's | none |
| LONGITUDINAL | speed error 0.063 m/s smaller | room to the road user ahead, as above |
| LATERAL | none | none |
| TACTICAL (chosen against driven manoeuvre) | none | none |

Not computed: rows of the strategic family that need a route or map label of the human's choice; the set has none.

## 3. Hierarchy and imagination (D, points lost when removed)

| | level O | level T | level S | present map in place of the imagined one | a random other scene's future |
|---|---|---|---|---|---|
| Da0 | 0.44 [0.20, 0.70] | 8.87 [7.80, 9.91] | 0.88 [0.48, 1.30] | 4.42 [3.50, 5.38] | 19.8 |
| Ea0 | 0.49 | 9.19 | 0.77 | 4.31 | 20.6 |

Every level is used in both. The present-map column is a disturbed model, not a trained control: it does not show that imagination pays; Ka0 was not trained.

## 4. Why it missed, and what follows

* **The finding stands, the conclusion drawn from it did not.** True boxes explain the verdicts better on the driven path. The model had learned the difference between plan and drive from the scores already: over all plans Da0's log loss of the distance belief is 0.319, Ma0's 0.322.
* **What limits the picks is new drives** (`read/H2_BY_HEART.txt`): on 4,011 scenes they were trained on, Ma0 and Da0 leave 3.1 and 3.0 points against the best plan, on D 6.3; distance kept 99.1 and 95.0, believed 98.9 and 99.0 on both. The planner alone leaves 12.1 and 11.4, so the two sets are about equally hard. This comparison takes minutes and comes first from now on, before a new reading of the scene is built.
* **Two heads together** again: Da0 and Ea0 93.29 on D, +1.49 [+0.86, +2.15] over PL; Ma0 and Ea0 93.23, 94.62 on R1. Exploratory.
* The exact copy of NAVSIM's car (`stack/tanitad/models/vehicle.py`) stays in the code, unused by the recipe.

**Next:** Ra0, trained on mirrored, turned and moved scenes with dropout; then the two full runs with the better recipe.
