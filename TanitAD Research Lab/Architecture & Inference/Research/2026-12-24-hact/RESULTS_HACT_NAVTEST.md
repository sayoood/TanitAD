# HAct on navtest: result

Read 2026-12-25 on Thor, once. Card `PREREG_HACT_NAVTEST.md` (sha256 951102bf…, landed 7c8dfae6 before any navtest scene was read), code 87d50c66. All numbers are MEASURED by us unless marked.

**Tier:** NAVSIM v1.1 PDMS, open loop; the other vehicles replay their recording and do not react.
**Estimator:** paired bootstrap over logs, B 2,000, 95 %. Mean over two training seeds of HAct and two inference seeds of the planner, on one draw of logs. It answers "another draw of logs", not "another training run".

## 1. Verdict: NAVTEST-PASS

| bar | needed | read | |
|---|---|---|---|
| 1. PL minus the planner's own pick | at least +1.0, interval above 0 | **+4.63 [+3.87, +5.48]** | PASS |
| 2. no safety or progress term separated worse | none | none; all four separated **better** | PASS |

12,146 scenes, 136 logs, 44 recordings, four cities. Scored by the official devkit:

| | NC | DAC | TTC | EP | C | **PDMS** |
|---|---:|---:|---:|---:|---:|---:|
| planner alone, inference seeds 0 / 1 | 97.76 / 97.74 | 94.15 / 94.00 | 93.77 / 93.87 | 79.15 / 78.96 | 100 | **85.19 / 85.04** |
| **HAct PL**, mean | 98.49 | 97.42 | 95.44 | 83.94 | 99.99 | **89.74** |
| PL minus planner | +0.74 [+0.39, +1.10] | +3.35 [+2.58, +4.23] | +1.63 [+1.04, +2.25] | +4.88 [+4.06, +5.76] | -0.01 [-0.02, 0.00] | **+4.63** |

* Training seed x inference seed: 89.79, 89.75, 89.70, 89.75. Each cell alone gains 4.5 to 4.7, every interval above +3.7.
* Scenes with score 0 (collision or off the road): planner 7.81 %, PL 3.90 %.
* PL changes the planner's pick in 65 % of the scenes. It lost more than 50 points in 74 scenes and won more than 50 in 521.
* Expectation written before the read: +2 to +4. The result lies above it, so section 3 looks for a mistake.

| arm minus planner | PDMS |
|---|---|
| B (4 x 10 cells, no reading along the path) | +1.59 [+1.08, +2.08] |
| P (reads along each plan's path) | +4.45 [+3.74, +5.25] |
| **PL** (P with the world-model terms weighted 0.0013) | **+4.63 [+3.87, +5.48]** |
| PL minus B | +3.04 [+2.41, +3.75] |
| PL minus P | +0.17 [-0.01, +0.33], not separated |

## 2. Where the gain comes from

| part of navtest | scenes | logs | planner | PL minus planner |
|---|---:|---:|---:|---|
| Singapore | 1,914 | 13 | 78.68 | +7.81 [+5.45, +10.88] |
| Pittsburgh | 2,437 | 22 | 81.32 | +6.29 [+4.27, +8.91] |
| Boston | 3,731 | 51 | 84.27 | +3.81 [+2.90, +4.64] |
| Las Vegas | 4,064 | 50 | 91.20 | +2.89 [+2.17, +3.64] |
| under 2 m from HAct's nearest training scene | 8,538 | 132 | 85.87 | +4.49 [+3.56, +5.54] |
| 2 to 10 m | 2,090 | 114 | 84.27 | +4.40 [+3.26, +5.69] |
| 10 to 60 m | 1,164 | 75 | 82.57 | +6.07 [+4.37, +7.80] |
| over 60 m | 354 | 18 | 80.34 | +4.47 [+1.50, +7.02] |

The gain does not shrink with distance: familiar streets do not make it. Las Vegas on navtest (+2.89) agrees with R1 (+2.64), which is all Las Vegas.

**Hierarchy.** One level's say removed: operative -0.24 [-0.43, -0.06], tactical -1.52 [-1.83, -1.24], strategic -0.69 [-0.89, -0.48]. All three count. That three levels beat one level of the same size is still not tested (H-HIER-1).

## 3. Is it real?

| control | read | |
|---|---|---|
| K1 the planner's own picks against the banked devkit rows | largest difference in any scene 0.000003 points | PASS |
| K2 scenes, logs, recordings shared with training, R2, R1 | 0, 0, 0 | PASS |
| K3 picks changed by an untrained PL | 0 | PASS |
| K4 last two images against the car's logged turning | 0.0040 rad in the half second before the decision, 0.0200 after | PASS |
| K5 path cells of another drive minus own | -13.28 [-14.49, -12.11] | PASS |
| K6 looked-up scores against the devkit on PL's picks, four sets | largest difference 0.000003 points | PASS |
| second program, own code, 20,000 draws | same means (within 5e-5), same verdict on every row | PASS |
| rehearsal of the same code on R1 | repeats the landed +2.6366 [1.8689, 3.654] and all families | PASS |
| every column that knows the future scrambled, 960 scenes | no pick changes, no residual changes; scrambling the present speed changes 43 % of the picks | PASS |

Path cells averaged to 8 x 20: -2.15 [-2.55, -1.75]. The fine detail carries almost half of the gain.

## 4. Four families (against the planner's pick, both against the logged human drive)

Four cells: two training seeds times two inference seeds. Every separated-worse row is listed.

| family | metric | PL against the planner |
|---|---|---|
| LONGITUDINAL | target-speed error (planner 0.78 m/s) | **worse** by 0.29 to 0.32 m/s, 4 of 4 |
| | time gap after 2 s (5.29 s) | **shorter** by 0.34 to 0.43 s, 4 of 4 |
| | smallest headway (13.6 m), smallest time to collision (15.0 s) | larger by 0.22 to 0.26 m and 0.31 to 0.38 s, 4 of 4 |
| | smallest time gap | not separated in 3 of 4 |
| LATERAL | cross-track error (0.63 m) | **worse** by 0.20 to 0.21 m, 4 of 4 |
| | heading error (13.2 degrees) | **worse** by 1.2 to 1.6 degrees, 4 of 4 |
| | yaw-rate error (0.034 rad/s) | **worse** by 0.005 to 0.006, 4 of 4 |
| | curvature error (0.013 1/m) | **worse** by 0.001 to 0.002, 4 of 4 |
| TACTICAL | same lateral manoeuvre as the human (90.7 %) | **worse** by 1.4 to 1.7 points, 4 of 4 |
| | same longitudinal manoeuvre | not separated |
| STRATEGIC | follows the turn command, 4,076 scenes (89.1 %) | **worse** by 2.9 to 3.3 points, 4 of 4 |
| | end-point error of the plan (1.81 m) | **worse** by 0.67 to 0.71 m, 4 of 4 |
| | heading at the goal | not computed: the stored plans hold x and y only |

**The weak point.** PL follows the turn command less often, and it drives against the traffic direction more often: driving direction compliance falls from 97.46 to 96.51, -0.94 [-1.29, -0.59]. NAVSIM v1.1 gives that term no weight, and HAct was never taught it or the command. So part of its freedom is spent on plans the score does not punish. On scenes with a turn command the score itself still rises (left +6.92 [+5.11, +9.14], right +6.62 [+4.46, +9.05]). Exploratory, found after the read; it needs its own card.

## 5. How far from the best

| | encoder | PDMS on navtest | |
|---|---|---:|---|
| our planner alone | ResNet-101 | 85.1 | MEASURED |
| Drive-JEPA without perception labels | ViT-L | 89.0 | PUBLISHED, arXiv 2601.22032, p. 8 |
| **our planner with HAct PL** | ResNet-101 + frozen DINOv3 ViT-L | **89.7** | MEASURED, devkit |
| Hydra-MDP | ViT-L | 91.0 | PUBLISHED, arXiv 2406.06978, p. 4 |
| **Drive-JEPA, full** (our reference) | ViT-L | **93.7** | PUBLISHED, arXiv 2601.22032, p. 8 |
| the best of the planner's 149 plans in every scene | | 98.8 | MEASURED, not reachable by a car |

The published numbers are the papers' own, not paired with ours. 4.0 points are missing to the reference. Its terms are 99.1 NC, 98.2 DAC, 96.2 TTC, 91.4 EP; ours 98.5, 97.4, 95.4, 83.9. **About two thirds of the gap is progress** (EP: 3.0 of 4.5 points; ESTIMATED from the terms).

PL takes 34 % of the room on navtest, 32 % on R1 and 55 % on its own training scenes. The difference between 34 and 55 % is what more training scenes could bring: up to 2.9 points if it closed fully (ESTIMATED).

**Size.** Planner 103.8 M, DINOv3-L 303.1 M (frozen), HAct 7.5 M trainable: 414 M weights, above our aim of 300 M.

## 6. What this says and does not say

* It says: a scorer that looks along each plan's path with a frozen encoder adds 4.6 points on a public benchmark it had never read, in all four cities.
* It does not say that the world model helps. PL imagines nothing. Its states carry the inverse-dynamics and spread terms of v8F, and at low weight these cost nothing.
* It does not say that three levels beat one.
* Open loop: how the car drives when others react is not measured.
* The planner is one training run (seed 0).

## 7. What follows (decided in the card)

PL becomes the programme's plan scorer. Next is arm A on top of PL: does imagination help a scorer that sees? Its image features are on Thor. Then all navtrain scenes, with whichever arm is ahead. The turn command and the traffic direction need a new term in what HAct learns; that is a PI decision.

## 8. Deviations and stops

* K4 was made stricter than the card before the read: the last image must also not fit "half a second too late". It passes both ways.
* The run stopped three times on file handling, each time before HAct had been scored: navtest's metric cache carries a Windows file name (labeller, then packing), and one Python package was missing when the picks were written for the devkit. No model, weight, setting or bar was changed. Finished steps were kept.
* The planner's pass took 80 min (card: 70), features 20 min, the official scorer 31 min.
* Suite on 87d50c66 passes; 16 faults planted in the code and 7 in the result files were all caught.

Files: `read/READ_NAVTEST.json`, `read/INDEP_NAVTEST.json`, `read/BLIND.txt`, `read/TURNS_NAVTEST.txt`, `read/REHEARSAL_NAVTEST.txt`; scripts in `thor/`. Devkit rows of PL's picks: Thor `/home/nvidia/hact/work_nt/official/PL{0,1}_nts{0,1}.csv` (sha256 a8f2af76…, 5ba0b21d…, d8c564c2…, fba1befb…).
