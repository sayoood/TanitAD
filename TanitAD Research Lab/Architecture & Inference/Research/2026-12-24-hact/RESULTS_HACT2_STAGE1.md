# HAct 2, first pair: imagined ground map against its control (H-HACT2-1, stage 1)

2026-12-25. Card `PREREG_HACT2.md`. MEASURED: NAVSIM v1.1 PDMS, open loop, other traffic does not react; one training seed per arm; paired bootstrap over logs, B 2,000 (it answers "another draw of drives", not "another training run"). D = 8,424 scenes, 75 logs, on which no arm trained (the planner did, so levels are not comparable with navtest). Raw: `read/H2_READ_S1.json`.

**Outcome: neither bar is met. No full run on this design. The fault is found (section 3), and the follow-up `PREREG_HACT2B.md` is running.**

## 1. Bars, as written

| bar | needed | measured | met |
|---|---|---|---|
| 1. imagination: Wa0 minus Ca0 | at least +0.5, interval above 0 | **+0.40 [-0.03, +0.82]** | no |
| side condition: imagined road users closer to the truth than the present map left as it is, 1 to 6 s | interval above 0 | 0.0410 [0.0348, 0.0467], 9 to 27 % closer | yes |
| side condition: with a random other scene's future Wa0 loses | interval below 0 | -14.3 [-15.6, -13.0] | yes |
| 2. design: better arm (Wa0) minus PL | at least +0.5, interval above 0 | **+0.24 [-0.41, +0.87]** | no |

The difference of bar 1 also lies below the card's limit for the luck of a run (0.44). Nothing is claimed for imagination from this pair.

## 2. Levels and sub-scores on D

| | PDMS | no collision | on the road | distance kept | progress | direction | turn command | m from the human, 4 s | scenes at 0 |
|---|---|---|---|---|---|---|---|---|---|
| planner | 87.74 | 98.44 | 95.54 | 94.73 | 82.27 | 97.93 | 89.09 | 1.72 | 5.82 % |
| PL (two seeds) | 91.79 | 99.04 | 97.86 | 96.11 | 87.41 | 96.53 | 87.34 | 2.39 | 3.04 % |
| **Wa0**, imagined | 92.03 | 98.56 | 98.11 | 94.94 | 89.03 | 97.08 | 94.34 | 2.15 | 3.28 % |
| **Ca0**, control | 91.63 | 98.46 | 97.98 | 95.04 | 88.15 | 97.01 | 94.72 | 2.07 | 3.50 % |

Separated worse than PL: Wa0 no collision -0.49 [-0.88, -0.14], distance kept -1.17 [-1.82, -0.55]; Ca0 no collision -0.59 [-1.00, -0.21], distance kept -1.07 [-1.70, -0.47]. Separated better than PL, both arms: turn command (+7.0, +7.4), progress (+1.6, +0.7), direction (+0.6, +0.5), distance to the human (0.24 and 0.32 m closer). Wa0 against Ca0: progress +0.89 [+0.47, +1.29]; 0.08 m further from the human [0.04, 0.12].

## 3. The fault (exploratory, found on D)

The score of a plan was its predicted true score plus extras learned by the planning loss (a free correction per level, a pull to the model's own guess of the human's place, a learned planner weight). On new drives the extras cost points. The same trained models, read by a fixed rule on their own predictions (rule in `PREREG_HACT2B.md`, section 2):

| | D (rule chosen here with Wa0) | against PL | R1, 2,089 scenes (rule not chosen here) | against PL |
|---|---|---|---|---|
| PL | 91.79 | | 94.02 | |
| Wa0 by the rule | 92.95 | +1.16 [+0.51, +1.86] | 94.40 | +0.39 [-0.21, +0.97] |
| Ca0 by the rule | 92.35 | +0.56 [+0.08, +1.04] | 94.26 | +0.24 [-0.36, +0.79] |
| Wa0 minus Ca0 by the rule | **+0.60 [+0.21, +1.03]** | | +0.14 [-0.53, +0.79] | |
| rule minus as trained | Wa0 +0.93 [+0.54, +1.31], Ca0 +0.72 [+0.38, +1.06] | | Wa0 +0.07 [-0.32, +0.47], Ca0 +0.55 [-0.08, +1.28] | |

R1 points the same way but separates nothing: it is a quarter of D's size and all Las Vegas, where the planner is already at 91.5. The control Ca0 had no part in choosing the rule and gains from it on D as well.

Beside the extras: too few scenes. By the rule Wa0 gains 8.3 points over the planner on its training scenes and 5.2 on D (`read/H2_GAP_WA0.txt`).

## 4. Hierarchy (say of one level removed, D, by the rule; points lost)

| level | Wa0 | Ca0 |
|---|---|---|
| O, up to 2 s | 0.27 [0.12, 0.46] | 0.33 [0.16, 0.49] |
| T, 2.5 to 4 s | 8.81 [7.70, 9.90] | 8.64 [7.57, 9.74] |
| S, progress | 1.03 [0.63, 1.44] | 0.60 [0.23, 0.96] |

As trained, O's say is not separated in Wa0 (0.16 [-0.06, 0.38]) nor O's and S's in Ca0 (0.18 each).

## 5. Four metric families (R1, 2,089 scenes, against PL seed 0; `read/H2_FAMILIES_R1.txt`, all 39 rows each)

| family | better, separated | worse, separated |
|---|---|---|
| STRATEGIC (goal and route) | turn command followed in active turns +8.7 points (Wa0), +8.5 (Ca0); end point 0.16 and 0.13 m closer to the human's | none |
| LONGITUDINAL | speed error 0.075 m/s smaller (Wa0); Ca0 not separated | with a road user ahead both keep less room: nearest gap -0.32 m (Wa0), -0.28 m (Ca0); time to collision -0.41 s, -0.44 s; time gap at 2 s -0.29 s, -0.17 s |
| LATERAL | none | yaw rate error +0.008 rad/s (Wa0), +0.005 (Ca0); curvature error +0.003 and +0.002 1/m; cross-track and heading not separated |
| TACTICAL (chosen against driven manoeuvre) | none | side manoeuvre as the human -1.4 points (Wa0); Ca0 and speed manoeuvre not separated |

Wa0 against Ca0: speed error 0.03 m/s smaller; separated worse: yaw rate error +0.003 rad/s, curvature error +0.001 1/m, side manoeuvre -0.7 and speed manoeuvre -0.6 points. By the rule Wa0 keeps the same room as PL (nearest gap -0.07 m [-0.17, +0.02]); yaw rate and curvature stay separated worse, at a quarter of the size.
Not computed: rows of the strategic family that need a route or map label of the human's choice; the set has none.

## 6. Next

Running under `PREREG_HACT2B.md`: Qa0 and Na0 (levels speak only through what they predict; with and without the planning loss), then the imagined twin of the better one. The plans and true scores of the other 57,814 training scenes are being made beside it.
