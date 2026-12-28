# HAct 2 on navtest without the planner: 93.10, and 93.32 with all plans (H-HACT2-20)

2026-12-28. Card `PREREG_HACT2U.md`, sealed before any navtest scene was scored with these forms; rule and numbers fixed on R1. **Nothing was trained: the model is Tf0, the adopted one (92.12).** MEASURED: official NAVSIM v1.1 devkit, 12,146 scenes, 136 logs. Tier: open loop, other traffic does not react. Paired bootstrap over logs, B 2,000, 95 %: another draw of drives, not another training run; one training seed.

**Verdict as sealed: P HOLDS: YES. B IS BETTER: YES.** Both intervals lie above 0.

| form | plans | ranking of the planner | PDMS | against Tf0 as adopted |
|---|---|---|---:|---|
| Tf0 as adopted | the planner's 149 | used | 92.12 | |
| **P, no planner** | 298 of its own: through HAct 2's own goals, and fixed driven shapes | not used, there is no planner | **93.10** | **+0.98 [+0.55, +1.42]** |
| **B, all plans** | those 298 and the planner's 149 | not used | **93.32** | **+1.20 [+0.89, +1.55]** |
| the planner alone | its 149 | used | 85.11 | |

B minus P: +0.22 [-0.04, +0.51], not separated (`thor/nt_indep.py`, not a mark).

What this says: **goals, plans and choice all come from HAct 2 in form P, and that drives better than the same model that only chooses among another planner's plans.** The outside planner (103.8 M weights) and its fixed 120 degree picture are not needed for it: about 189 M weights in use instead of 293 M.

## 1. Every term

| | NC | DAC | TTC | C | EP | **PDMS** | score 0 | direction | turn command |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tf0 as adopted | 99.11 | 98.21 | 96.44 | 100 | 87.50 | 92.12 | 2.65 % | 97.66 | 94.63 |
| **P** | 99.02 | 98.23 | 96.90 | 99.93 | 89.44 | **93.10** | 2.72 % | 97.09 | 94.38 |
| **B** | 99.26 | 98.42 | 97.24 | 99.99 | 89.23 | **93.32** | 2.29 % | 97.75 | 96.22 |
| P minus Tf0 | -0.09 [-0.29, +0.11] | +0.03 [-0.33, +0.39] | **+0.46 [+0.07, +0.92]** | **-0.07 [-0.13, -0.02] worse** | **+1.94 [+1.10, +2.81]** | **+0.98** | +0.07 [-0.34, +0.48] | **-0.57 [-0.99, -0.17] worse** | -0.25 [-0.92, +0.48] |
| B minus Tf0 | +0.15 [-0.01, +0.32] | +0.21 [-0.05, +0.51] | **+0.81 [+0.43, +1.22]** | -0.01 [-0.03, 0.00] | **+1.74 [+1.17, +2.33]** | **+1.20** | -0.36 [-0.70, -0.05] | +0.08 [-0.22, +0.41] | **+1.59 [+1.10, +2.17]** |

The gain is progress, the term that was short, without more collisions.

| PDMS by part | P minus Tf0 | B minus Tf0 | P minus planner |
|---|---|---|---|
| Singapore | +2.85 [+1.93, +3.80] | +2.49 [+1.76, +3.31] | +13.9 [+11.3, +16.9] |
| Pittsburgh | +1.26 [+0.31, +2.35] | +1.42 [+0.66, +2.39] | +10.9 [+7.8, +14.7] |
| Boston | +0.58 [-0.22, +1.31] | +0.84 [+0.29, +1.34] | +6.9 [+5.1, +8.7] |
| Las Vegas | +0.31 [-0.34, +0.90] | +0.80 [+0.42, +1.19] | +4.5 [+3.3, +5.6] |
| left / straight / right | +1.45 / +0.77 / +1.36, all above 0 | +1.53 / +1.01 / +1.68, all above 0 | +12.4 / +5.9 / +11.8 |
| under 2 / 2 to 6 / 6 to 10 m/s | +0.70 / +0.62 / +1.84, all above 0 | +0.63 / +1.27 / +1.52, all above 0 | +6.3 / +9.1 / +8.9 |
| over 10 m/s | +0.05 [-1.75, +1.96] | +1.09 [-0.14, +2.32] | +3.4 [+0.5, +7.0] |

## 2. What is worse: it drives less like the human

Four families against the logged human drive, against Tf0 as adopted, both inference seeds of the planner (the values of seed 0 / seed 1; in these rows a minus is worse). The score rises while these fall: the human's own path is not what the score asks for.

| family | P | B |
|---|---|---|
| **STRATEGIC** (partly computed) | **end point error -1.71 / -1.72 m worse**; turn command followed not separated | **end point -0.62 / -0.63 m worse**; turn command +1.6 / +1.6 points better |
| **LONGITUDINAL** | **speed error -0.72 / -0.72 m/s worse** | **-0.22 / -0.23 m/s worse** |
| **LATERAL** | **cross-track -0.44 / -0.44 m, heading -1.6 / -1.6 degrees, yaw rate -0.010 / -0.010 rad/s, curvature -0.0025 / -0.0025 1/m, all worse** | **cross-track -0.17 / -0.17 m, yaw rate -0.010 / -0.010, curvature -0.0029 / -0.0029, worse**; heading not separated |
| **TACTICAL** (chosen against driven manoeuvre) | **lateral -2.8 / -2.9 points, longitudinal -0.25 / -0.31 points, worse** | **lateral -1.3 / -1.1 points worse**; longitudinal not separated |

Distance from the human's place: P +0.60 / +1.72 / +3.54 m after 2 / 4 / 6 s, B +0.28 / +0.63 / +1.07 m, all separated.

**Room to the road user ahead, every row whose interval leaves out 0 in both seeds (P, seed 0 / 1).** More room: nearest distance +0.22 / +0.20 m and time gap +0.06 / +0.05 s over all scenes with one, time to collision +0.55 / +0.46 s; braking +0.51 / +0.50 m and +0.07 / +0.07 s; stopped queue +0.37 / +0.33 m, +0.13 / +0.11 s, to collision +1.24 / +1.13 s; someone cuts in, to collision +0.50 / +0.49 s; unlabelled +0.50 / +0.51 m, +0.08 / +0.08 s. **Less: time gap after 2 s -0.19 / -0.19 s over all, -0.24 / -0.24 s in a stopped queue, -0.51 / -0.48 s when the other leaves.** B: `read/H2_NAVTEST_FREE.txt`.

Not computed: heading at the goal and the route or map rows of the strategic family (the stored plans hold x and y only, and the set has no label of the human's route).

## 3. Is it real?

| control | read |
|---|---|
| the program repeats the stored picks of Tf0 | 99.40 % and 99.35 % (asked: at least 99 %) |
| every scene has an official row | yes, 12,146 in each of three sets |
| the reference comes out as stored | 92.118, planner 85.115 |
| second program from the official rows alone, own formula and own draws (`thor/nt_indep.py`) | P +0.983 [+0.511, +1.429], B +1.202 [+0.870, +1.537]; every term the same to 0.001 |
| B in the two inference seeds | 93.35 and 93.29 |

Third read of navtest by a HAct scorer. No number of either form was chosen by it: price 1.2 and step price 0.006 come from R1. Expected before the read: P between -0.5 and +0.8, B between 0 and +0.8; both came out above. Why it gains more here than on D (+0.35 and +0.43) is not tested; the gain is largest in Singapore, where the planner is weakest.

## 4. Where that stands

| | PDMS | |
|---|---:|---|
| **HAct 2, all plans** | **93.3** | MEASURED |
| **HAct 2 without the planner** | **93.1** | MEASURED |
| DrivoR, training split | 93.1 | PUBLISHED, arXiv 2601.05083 |
| Drive-JEPA, ViT-L | 93.7 | PUBLISHED, arXiv 2601.22032 |
| DrivoR with 134,000 simulated scenes | 94.6 | PUBLISHED, arXiv 2601.05083 |
| DriveZero with 237,000 simulated scenes | 95.3 | PUBLISHED, arXiv 2609.06055 |

1.7 points are missing to the goal of 95. Progress is 89.4 against 91.4 to 92.5 in the papers above, the road 98.2 to 98.4 against up to 99.4 (ESTIMATED weight: about 0.8 to 1.3 points and about 1).

## 5. What follows

1. **A change of the architecture, for the PI:** HAct 2 drives alone (P), or keeps the planner's plans beside its own (B). P loses 0.2 points against B, not separated, and is the only form that works for a car without the planner's front picture, and so for the six cameras.
2. HAct 2 has never been trained on its own plans. Its price on doubt stands at the end of the list that was tried. Training on them is the next lever and needs the PI's go.
3. Traffic direction is worse in P (-0.57): the planner's plans carried it. On such plans it can be learned.
