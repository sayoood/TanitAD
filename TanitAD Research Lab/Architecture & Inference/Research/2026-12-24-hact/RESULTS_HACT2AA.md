# Three trainings of HAct 2 choosing together (H-HACT2-26): more careful, fewer points; closed

2026-12-29. MEASURED on the Thor's processor, nothing trained. NAVSIM v1.1 PDMS by the official scorer, one pick per scene, open loop, other traffic does not react. D = 8,424 held-back scenes, 75 recordings. Paired bootstrap over recordings, B 2,000, 95 %: another draw of drives, not another training run. Card: `PREREG_HACT2AA.md`, sealed before any common pick was made. Raw: `read/H2_READ_TOGETHER.{txt,json}`; `thor/together.{py,sh}`.

**As sealed: 1 FAIL, 2 FAIL, 3 FAIL. The lever is closed.** Expected was +0.1 to +0.4; read is a separated loss.

| mark | asked | read | |
|---|---|---|---|
| 1 together is better | all three against Tp0 alone, the same 298 plans: lower end above 0 | **-0.27 [-0.39, -0.15]**, 94.37 against 94.64 | **FAIL** |
| 2 the recipe itself | Tf0 and Tf1 together against the mean of each alone: lower end above 0 | -0.10 [-0.28, +0.08] | **FAIL** |
| 3 worth carrying on | all three against Tp0's best form (94.84): at least +0.15 | **-0.47 [-0.68, -0.27]** | **FAIL** |

Control: the stored picks of card H-HACT2-25 repeat in 100 % for all three runs and both forms.

| D, same 298 plans | price from R1 | no collision | on the road | time to collision | progress | **score** | score 0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tp0 | 0.9 | 99.10 | 99.28 | 97.36 | 91.11 | **94.64** | 1.61 % |
| Tf0 | 3.4 | 99.28 | 99.26 | 97.90 | 89.57 | 94.23 | 1.45 % |
| Tf1 | 0.9 | 99.12 | 99.04 | 97.19 | 90.90 | 94.37 | 1.82 % |
| Tf0 and Tf1 | 4.5 | 99.42 | 99.30 | 98.03 | 89.24 | 94.20 | 1.27 % |
| **all three** | 2.6 | 99.27 | 99.34 | 97.72 | 89.98 | **94.37** | 1.39 % |

**What it says.** Together the runs make fewer of the single ones' faults (no collision +0.17 [+0.07, +0.28], time to collision +0.36 [+0.20, +0.52]) and pay more in progress (-1.14 [-1.32, -0.97]). The prices are chosen on R1 row by row and differ, so part of the shift is the price and not the mean; the card fixed this choice and no other price was read on D.

**Four families on R1, all three against Tp0 alone: no row is separated worse.** STRATEGIC (partly computed: no heading at the goal, no label of the human's route): end point 0.30 m nearer. LONGITUDINAL: speed error 0.07 m/s smaller; **more room to the road user ahead in 22 rows, less in none**: all +0.33 m, +0.08 s, to collision +0.26 s, after 2 s +0.08 s; steady +0.46 m, +0.09 s, +0.76 s, +0.16 s; braking +0.58 m, +0.10 s, +0.17 s, +0.12 s; stopped queue +0.22 m, +0.04 s, after 2 s +0.12 s; cut-in +0.29 m, +0.09 s, to collision +0.36 s; unlabelled +0.84 m, +0.16 s, +0.42 s, +0.11 s. LATERAL: cross-track 0.10 m and yaw rate 0.0015 rad/s better. TACTICAL: across +1.1 points better. **It drives more like the human and scores less**, the same trade as in `RESULTS_HACT2U.md`, in the other direction.

**What follows.** No mean of weights and no student of the three. The runs do not hold different knowledge that a mean could collect. What is left is new information: more recorded moments (+0.55 in the small test) and the six cameras. Both wait for room on the Thor's disk. If the PI ever wants a more careful driver, this row says what it costs: about half a point.
