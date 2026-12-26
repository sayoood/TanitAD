# HAct 2 trained against learning scenes by heart: read (H-HACT2-7)

2026-12-26. Card `PREREG_HACT2G.md`. MEASURED: NAVSIM v1.1 PDMS, open loop, other traffic does not react; one training seed per arm; paired bootstrap over logs, B 2,000 (another draw of drives, not another training run). D = 8,424 scenes, 75 logs, on which no arm trained (the planner did, so levels are not comparable with navtest). R1 = 2,089 scenes, 30 logs, Las Vegas. Raw: `read/H2_READ_S6.json`.

**Outcome: not adopted. Mirrored, turned and moved training scenes with dropout give -0.15 points [-0.55, +0.23] on D; +0.5 was needed and +0.4 to +1.2 expected. The gap between known and new drives does shrink, but because the arm does worse on the scenes it knows, not better on new ones. By the card the full runs take the parent's recipe, one layout at inference; seed 0 has gone on from step 2,878.**

## 1. Bars on D, as written

| bar | needed | measured | met |
|---|---|---|---|
| 1. Ra0 minus Ma0, PDMS | at least +0.5, interval above 0 | **-0.15 [-0.55, +0.23]** | **no** |
| Sa0 (without dropout) trained? | only if Ra0 leaves more than 5.5 points on its training scenes | it leaves 3.85 | no |
| 3. recipe of the full runs | R if bar 1 holds, else M | | **M** |
| 4. four layouts at inference | at least +0.2 on the adopted small arm, interval above 0 | on Ra0 +0.12 [-0.00, +0.26]; on the adopted recipe Ma0 +0.03 and -0.22 (read before) | no: one layout |

| arm | D PDMS | no collision | on the road | distance kept | progress | direction | turn command | R1 PDMS | R1 distance kept |
|---|---|---|---|---|---|---|---|---|---|
| planner | 87.74 | 98.44 | 95.54 | 94.73 | 82.27 | 97.93 | 89.09 | 91.48 | 95.07 |
| PL (two seeds) | 91.79 | 99.04 | 97.86 | 96.11 | 87.41 | 96.53 | 87.34 | 94.02 | 96.72 |
| Ma0, parent | 92.86 | 98.80 | 98.81 | 95.00 | 89.90 | 97.39 | 94.51 | 93.87 | 94.83 |
| **Ra0** | 92.71 | 98.75 | 98.77 | 95.32 | 89.33 | 97.20 | 94.61 | 94.23 | 95.50 |
| Ra0, mean of four layouts | 92.83 | 98.85 | 98.84 | 95.42 | 89.42 | 97.27 | 94.47 | | |

R1: Ra0 minus Ma0 +0.36 [-0.33, +1.00], minus PL +0.21 [-0.55, +0.86].

**Every separated-worse row**
* against the parent Ma0: progress on D -0.57 [-0.93, -0.24]. R1: none.
* against PL. D: distance kept -0.79 [-1.42, -0.19], collisions -0.29 [-0.61, -0.01]. R1: distance kept -1.22 [-2.10, -0.31]; same sideways manoeuvre as the human -1.29 points [-2.31, -0.11]; less room to the road user ahead: nearest gap over all -0.22 m [-0.34, -0.09], in steady following -0.52 m, -0.08 s and -0.28 s time gap, when braking -0.45 m, -0.07 s, -0.13 s and -0.67 s to collision, when the other leaves -0.21 m, -0.08 s and -0.61 s to collision, in unlabelled scenes -1.48 s to collision.
* against the planner on D: direction -0.72 [-1.17, -0.35]; 0.49 m further from the human after 4 s.

## 2. Did it learn less by heart? Yes, at the price of learning less

| | points left against the best plan | distance kept | believed | log loss of the distance belief, all plans |
|---|---|---|---|---|
| Ma0, training scenes | 3.09 | 99.15 | 98.90 | 0.153 |
| Ra0, training scenes | 3.85 | 98.83 | 98.55 | 0.189 |
| Ma0, D | 6.28 | 95.00 | 98.93 | 0.322 |
| Ra0, D | 6.43 | 95.32 | 98.48 | **0.297** |

Over all plans of new drives its belief in the distance kept is better (log loss 8 % lower), and it is a little less sure of its picks. That does not reach the picks: they are made among the few best plans, where both arms are equally wrong. Ten passes were given to both arms; whether the harder scenes need more passes was not tested.

## 3. Four metric families (R1; `read/H2_FAMILIES_R1_RA0.txt`, 39 rows each)

| family | against PL seed 0, separated | against the parent Ma0, separated |
|---|---|---|
| STRATEGIC (goal and route) | better: turn command followed in active turns +7.3 points; end point 0.21 m closer to the human's | none |
| LONGITUDINAL | better: speed error 0.091 m/s smaller; worse: room to the road user ahead, section 1 | better: speed error 0.019 m/s smaller; time gap +0.03 s over all, +0.02 s in a queue, +0.04 s when someone cuts in |
| LATERAL | none | none |
| TACTICAL (chosen against driven manoeuvre) | worse: sideways -1.29 points | none |

Not computed: rows of the strategic family that need a route or map label of the human's choice; the set has none.

**Hierarchy and imagination** (D, points lost when removed): level O 0.38 [0.16, 0.64], T 8.58 [7.55, 9.64], S 0.99 [0.58, 1.38]; present map in place of the imagined one 3.75 [3.00, 4.62]; a random other scene's future 18.7. As before these are disturbed models, not trained controls.

## 4. What still costs points (D, no training, exploratory)

**One belief replaced by the truth** (`read/H2_LEVER.txt`; the pick follows the same rule):

| truth given for | Ma0 (92.86) | six small arms together (93.63) |
|---|---|---|
| the road (inside it or not) | +1.35 [+0.91, +1.86] | +1.16 [+0.69, +1.70] |
| distance kept | +2.84 [+2.11, +3.71] | +2.12 [+1.56, +2.78] |
| collisions and distance kept | +3.06 [+2.29, +3.98] | +2.43 [+1.84, +3.09] |
| progress (NAVSIM's number, which is 0 after a crash) | +2.67 [+2.18, +3.23] | +1.94 [+1.48, +2.49] |
| road, collisions and distance | +4.52 | +3.73 |
| all | +5.14, that is 98.00 | +4.37, 98.00 |

98.00 and not 99.14, because turn command, direction and the planner's ranking have a small price in the rule.

**Seeing or forecasting?** (`read/H2_SEEING.txt`; every third scene of D; the arm's belief joined with the gap to the recorded road users by a logistic fit, fitted on half of the logs and read on the other half)

| joined with | Ma0 (92.90) | six arms (93.92) |
|---|---|---|
| nothing (control: the refit alone) | +0.35 [+0.03, +0.65] | +0.05 [-0.08, +0.19] |
| where everybody is now, carried on straight | +0.82 [+0.43, +1.26] | +0.26 [-0.00, +0.53] |
| the same, only who is in the camera's view | +0.78 [+0.36, +1.20] | +0.29 [+0.05, +0.56] |
| the recorded future of those in view | +1.37 [+0.86, +1.92] | +0.57 [+0.31, +0.89] |
| the recorded future of all | +1.87 [+1.27, +2.53] | +1.20 [+0.78, +1.68] |

Over the control, knowing exactly where everybody is now brings about half a point for one arm and a quarter for six; more comes from what those in view will do (+0.59 and +0.28) and from those the three front cameras do not show (+0.50 and +0.63). A simple straight-line forecast from true boxes, without the arm, picks worse than the arm (-1.11 [-1.86, -0.40]). Speeds of now were taken from the first half second of the recording, so the second and third rows are slightly flattered.

**The misses are narrow** (`read/H2_MARGIN.txt`): a pick that breaks a rule lies 0.4 to 0.5 m (median) from a plan that keeps it; plans lie 0.25 m apart.

**Two ideas without training, both ruled out:**
* trusting a plan only as far as its near neighbours (`read/H2_NEIGHBOURS.txt`): -0.26 [-0.48, -0.03] at 15 cm, -0.87 at 25 cm. The arm's fine distinctions are knowledge.
* correcting the arm's overconfidence on drives it never saw (`read/H2_RECALIBRATE.txt`): all of D, three splits, +0.04 [-0.42, +0.47] for Ma0, -0.02 [-0.39, +0.38] for Ma0 and Na0 together; R1 +0.43 [-0.24, +1.12] and -0.04. The +0.35 of the control above, from a third of the scenes, does not hold on all of them. The careful rule stays the only form for `PREREG_HACT2E.md`.

**Several heads together** (`read/H2_DUO_S6.txt`), against Ma0 alone: Ma0 and Ra0 +0.34 [+0.07, +0.62], R1 +0.57 [+0.02, +1.04]; Ma0, Da0 and Ra0 +0.50 [+0.22, +0.78]; four +0.58 [+0.28, +0.88]; six +0.78 [+0.40, +1.17], R1 +1.04 [+0.38, +1.70]. Each further head adds 10.8 M weights on the same encoder.

## 5. What follows

1. **More scenes** is the one lever left that works against the fault found and is not yet measured: the full runs have 82,977 scenes instead of 25,163. Seed 0 trains.
2. Two heads together, by `PREREG_HACT2D.md`, as planned.
3. For the goal of 95 on navtest: with the true future of every road user this picker reaches about 95 on D, and PL's navtest score lies 2.1 points under its score on D. No single lever closes that. It takes the road, the road users' future and the progress together (ESTIMATED from the two tables).
