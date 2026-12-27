# HAct 2 on navtest: 92.12, 2.88 points short of the goal of 95

Read 2026-12-27 on Thor, once for this form. Card `PREREG_HACT2.md` (bar 4), form fixed on D and R1 before the read (`RESULTS_HACT2I.md`): Tf0 alone, its built-in rule. All numbers are MEASURED by us unless marked.

**Tier:** NAVSIM v1.1 PDMS, official devkit, open loop; the other vehicles replay their recording and do not react.
**Estimator:** paired bootstrap over logs, B 2,000, 95 %. Mean over two inference seeds of the planner; one training seed of Tf0, two of PL. It answers "another draw of drives", not "another training run".
**Reads of navtest by a HAct scorer so far: 2** (PL on 2026-12-25, this one). Nothing was chosen by either.

## 1. Verdict: bar 4 PASS

| bar 4 | needed | read | |
|---|---|---|---|
| Tf0 minus PL | at least +1.0, interval above 0 | **+2.37 [+1.84, +2.92]** | PASS |
| no safety or progress term separated worse than PL | none | none; all four separated **better** | PASS |
| turn command and traffic direction not separated worse than the planner's | none | command +5.67 [+4.49, +6.77], direction +0.21 [-0.06, +0.47] | PASS |

12,146 scenes, 136 logs, four cities.

| | NC | DAC | TTC | EP | C | **PDMS** | score 0 | direction | turn command |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| planner alone | 97.75 | 94.08 | 93.82 | 79.06 | 100 | 85.11 | 7.81 % | 97.46 | 88.96 |
| PL (adopted 2026-12-25) | 98.49 | 97.42 | 95.44 | 83.94 | 99.99 | 89.75 | 3.90 % | 96.51 | 85.87 |
| **Tf0** | 99.11 | 98.20 | 96.44 | 87.50 | 100 | **92.12** | 2.65 % | 97.66 | 94.63 |
| Tf0 minus PL | +0.62 [+0.32, +0.94] | +0.78 [+0.42, +1.15] | +0.99 [+0.45, +1.52] | +3.56 [+3.08, +4.04] | +0.01 [0.00, +0.02] | **+2.37** | -1.26 [-1.76, -0.77] | +1.15 [+0.80, +1.51] | +8.76 [+6.99, +10.50] |
| Tf0 minus planner | +1.35 [+0.92, +1.82] | +4.13 [+3.20, +5.14] | +2.62 [+1.92, +3.33] | +8.44 [+7.35, +9.50] | 0.00 | **+7.00 [+5.98, +8.01]** | -5.17 [-6.13, -4.20] | +0.21 | +5.67 |

* Inference seeds alone: 92.13 and 92.11.
* The card expected 91 to 92.5, card 9 expected 92 to 94.5.
* The two weak points of PL, turn command and traffic direction, are repaired.
* Read beside, not candidates: Tf0 and Mf0 together 92.17 (Tf0 minus it -0.05 [-0.19, +0.09]); the careful rule 92.27. **The careful rule is separated better on navtest, +0.15 [+0.01, +0.30]** (collisions, road, distance and direction better, progress and turn command worse). On D it had read -0.05 [-0.27, +0.17], so the built-in rule was the form; choosing the other one now would be choosing by navtest.

## 2. What is missing to 95

| | NC | DAC | TTC | EP | PDMS | |
|---|---:|---:|---:|---:|---:|---|
| **Tf0** | 99.1 | 98.2 | 96.4 | 87.5 | **92.1** | MEASURED |
| Drive-JEPA, ViT-L (our reference) | 99.1 | 98.2 | 96.2 | 91.4 | 93.7 | PUBLISHED, arXiv 2601.22032 |
| DrivoR, training split | 98.9 | 98.3 | 96.2 | 89.1 | 93.1 | PUBLISHED, arXiv 2601.05083, table 1 |
| DrivoR, training and validation split | 99.0 | 98.9 | 96.7 | 90.0 | 93.7 | PUBLISHED, same table |
| DrivoR with 134,000 simulated scenes (on which of the two is not said) | 99.1 | 99.2 | 96.9 | 91.6 | 94.6 | PUBLISHED, same table |
| DriveZero with 237,000 simulated scenes | 99.2 | 99.4 | 97.3 | 92.5 | 95.3 | PUBLISHED, arXiv 2609.06055 |
| the logged human drive | 100 | 100 | 100 | 87.5 | 94.8 | PUBLISHED, same table |
| best of the planner's 149 plans per scene | | | | | 98.8 | not reachable by a car |

* **Safety is level with the reference; the whole gap to it is progress.** 3.9 points of EP weigh 3.9 x 5/12 x 0.97 = 1.6 points, which is 93.7 minus 92.1 (ESTIMATED from the terms; the papers' values are not paired with ours).
* To 95.3 it is progress (about 2.0 points), the road (about 1.1) and distance (about 0.4).
* Tf0 drives as far as the human does (87.5). The score measures progress against a rule-based reference driver that goes further.
* The gain over PL shrinks away from streets known from training: under 2 m from the nearest training scene +2.55 [+1.98, +3.17], 2 to 10 m +1.41 [+0.28, +2.39], 10 to 60 m +0.19 [-3.23, +4.04] (248 scenes), over 60 m 9 scenes of 3 logs, no interval. More of the world, not more passes, is what helps there.

| part of navtest | scenes | logs | planner | PL | Tf0 | Tf0 minus PL |
|---|---:|---:|---:|---:|---:|---|
| Singapore | 1,914 | 13 | 78.68 | 86.49 | 89.68 | +3.20 [+2.46, +3.89] |
| Pittsburgh | 2,437 | 22 | 81.32 | 87.61 | 90.94 | +3.34 [+1.90, +4.65] |
| Boston | 3,731 | 51 | 84.27 | 88.08 | 90.61 | +2.53 [+1.44, +3.70] |
| Las Vegas | 4,064 | 50 | 91.20 | 94.09 | 95.35 | +1.26 [+0.82, +1.75] |
| command left | 2,501 | 96 | 81.67 | 88.59 | 92.59 | +4.00 [+2.78, +5.34] |
| command straight | 8,070 | 134 | 87.18 | 90.71 | 92.29 | +1.58 [+1.11, +2.07] |
| command right | 1,575 | 93 | 80.03 | 86.65 | 90.49 | +3.84 [+2.47, +5.46] |

## 3. Four metric families (both against the logged human drive; two inference seeds; 39 rows each)

| family | Tf0 against PL (seed 0) | Tf0 against the planner's own pick |
|---|---|---|
| **STRATEGIC** (goal and route) | better: turn command followed in 4,076 turn scenes +8.6 and +9.1 points; end point 0.36 m closer | better: turn command +5.4 and +5.8 points. **Worse: end point 0.31 to 0.32 m further off** |
| **LONGITUDINAL** | better: speed error 0.14 m/s smaller. **Worse: room to the road user ahead**, listed below | **Worse: speed error 0.15 to 0.16 m/s larger; time gap after 2 s 0.50 to 0.53 s shorter**, listed below. Better: time to collision in a stopped queue +0.48 and +0.53 s |
| **LATERAL** | better: cross-track 0.11 to 0.12 m, heading 1.4 to 1.6 degrees, yaw rate 0.002 rad/s, curvature 0.0004 1/m | **Worse: cross-track 0.09 to 0.10 m, yaw rate 0.003 rad/s, curvature 0.001 1/m.** Heading not separated |
| **TACTICAL** (chosen against driven manoeuvre) | better: lateral +1.5 points; longitudinal +0.13 and +0.16, separated in one of two seeds | better: longitudinal +0.19 and +0.21 points; lateral not separated |

**Every separated-worse row on room to the road user ahead** (seed 0 / seed 1; * separated in that seed only)

| situation | Tf0 against PL | Tf0 against the planner |
|---|---|---|
| all scenes with one | nearest -0.27 / -0.27 m; time gap -0.03 / -0.03 s; to collision -0.42 / -0.47 s; after 2 s -0.08 / -0.08 s | after 2 s -0.50 / -0.53 s |
| steady following | nearest -0.20 / -0.25 m; after 2 s -0.23* s | nearest -0.23* m (seed 1); to collision -1.67 / -1.64 s; after 2 s -0.47 / -0.46 s |
| braking | nearest -0.72 / -0.70 m; time gap -0.10 / -0.09 s; to collision -1.26 / -1.23 s; after 2 s -0.21 / -0.20 s | after 2 s -0.25 / -0.25 s |
| stopped queue | nearest -0.16* m | after 2 s -0.75 / -0.71 s |
| someone cuts in | none | after 2 s -0.51 / -0.51 s |
| the other leaves | nearest -0.12 / -0.09 m; time gap -0.04* s; to collision -0.35* s | after 2 s -0.58 / -0.79 s |
| unlabelled | nearest -1.12 / -1.13 m; time gap -0.18 / -0.16 s; to collision -2.79 / -2.85 s; after 2 s -0.30 / -0.34 s | to collision -0.88 / -0.87 s; after 2 s -0.15 / -0.17 s |

Tf0 goes further than PL and so comes nearer to the car ahead, while the score's own check of distance is passed more often (+0.99). The scorer is taught the score, not the human's margin.

Not computed: heading at the goal and the route or map rows of the strategic family. The stored plans hold x and y only, and the set has no label of the human's route.

## 4. Is it real?

| control | read |
|---|---|
| our score of every pick against the official devkit, 12 sets | largest difference in any scene 0.000003 points |
| scenes, logs, recordings shared with training, D, R1, R2 | 0, 0, 0 |
| PL read again by this program | 89.75 (first read 89.74), +4.63 over the planner as before |
| second program from the official rows alone, own code, 20,000 draws (`read/INDEP_NT2.json`) | +2.373 [+1.846, +2.908]; every term the same to 0.01 |
| single scenes | 223 won by more than 50 points against PL, 95 lost by more than 50 |

## 5. What it says and does not say

* It says: a plan scorer built on a ground map and a world model on three clocks adds 7.0 points to the planner it sits on and 2.4 to PL, on scenes no part of it has seen.
* It does not say that imagining the future causes the gain. That comparison was read on D (+0.34 [-0.04, +0.69], bar +0.5 not met, `RESULTS_HACT2B.md`).
* It does not say that three levels beat one. On D each level's silence costs points (0.67, 9.85, 1.46), which is a disturbed model, not a trained control.
* One training seed. Open loop.
* **Size:** 293 M weights in use: planner 103.8 M, DINOv3 ViT-L up to block 14 177 M, HAct 2 with the encoder's corrections 11.7 M. Under the aim of 300 M.

## 6. What follows

Tf0 takes PL's place as the programme's plan scorer (bar 4 met). Running or fixed already: the first simulated scenes (`PREREG_HACT2K.md`), then all of them (`PREREG_HACT2J.md`). New from this read: progress is the term that is short. Its diagnosis on D (`DIAGNOSIS_HACT2_PROGRESS.md`) says why: the model does not know which of the longer plans are safe. Any arm from it gets its own card.

Raw: `read/READ_NT2.{txt,json}`, `read/INDEP_NT2.json`. Scripts: `thor/nt2_*.sh`, `thor/nt2_*.py`, `thor/indep_nt2.py`. Weights: Thor `/home/nvidia/hact/runs2/Tf0/final.pt` (sha256 ebe40420…), second copy on the dev box. Devkit rows: Thor `/home/nvidia/hact/work_nt/official2/Tf0_nts{0,1}.csv` (sha256 9d5c6c35…, faefeb57…).
