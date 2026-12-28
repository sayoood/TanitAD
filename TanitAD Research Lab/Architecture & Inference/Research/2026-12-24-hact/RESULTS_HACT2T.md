# Results H-HACT2-19: tying the pick to HAct 2's own goals brings back the human's path and costs score (no training)

Card `PREREG_HACT2T.md`, sealed 2026-12-27 23:55Z before D was read with it. MEASURED on the Thor's processor from stored scores, model Bf0. Tier: NAVSIM v1.1 PDMS terms on recorded traffic, open loop. Paired bootstrap over recordings, B 2,000, 95 %: another draw of drives, not another training run. One training seed. Raw: `read/H2_TIE_R1.json` (all 336 settings), `read/H2_TIE_R1_FAMILIES.{txt,json}`, `read/H2_TIE_D.{txt,json}`; scripts `thor/pick_r1.py`, `thor/pick_far.py`, `thor/pick_d.py`.

**Verdict as sealed: N HOLDS: NO** (score lower end -0.79, bar -0.5). **M IS BETTER: NO** (lower end -0.50, bar 0). Controls fine: picks of both earlier cards repeated 100 %, their scores exactly.

## 1. D, 7,943 scenes, against the adopted form (94.16)

| | untied (H-HACT2-18) | N: own plans, tie 0.012 | M: own and the planner's plans, tie 0.012 | beside, B: as M, tie 0.006 |
|---|---|---|---|---|
| score | +0.35 [-0.12, +0.82] | **-0.43 [-0.79, -0.11] worse** | -0.17 [-0.50, +0.14] | +0.43 [+0.03, +0.84] better |
| no collision | -0.21 [-0.42, +0.01] | -0.03 [-0.17, +0.12] | -0.01 [-0.17, +0.17] | -0.11 [-0.29, +0.05] |
| on the road | -0.10 [-0.44, +0.17] | +0.01 [-0.32, +0.30] | +0.03 [-0.26, +0.28] | +0.10 [-0.17, +0.36] |
| time to collision | -0.09 [-0.45, +0.27] | +0.48 [+0.14, +0.83] better | +0.38 [+0.05, +0.72] better | +0.10 [-0.21, +0.43] |
| comfort | -0.08 [-0.14, -0.02] worse | -0.03 [-0.09, 0.00] | -0.03 [-0.09, 0.00] | -0.01 [-0.04, 0.00] |
| progress | +1.13 [+0.37, +2.05] better | -1.55 [-1.90, -1.19] worse | -0.81 [-1.13, -0.49] worse | +0.82 [+0.27, +1.51] better |
| under 2 m/s | -0.46 [-1.21, +0.19] | -0.50 [-1.02, -0.07] worse | -0.29 [-0.70, +0.13] | -0.30 [-0.93, +0.22] |
| 2 to 6 m/s | +0.19 [-0.35, +0.73] | -0.08 [-0.50, +0.36] | +0.28 [-0.12, +0.71] | +0.60 [+0.15, +1.07] better |
| 6 to 10 m/s | +1.85 [+1.03, +2.69] better | -0.18 [-0.79, +0.48] | -0.08 [-0.55, +0.44] | +1.42 [+0.82, +2.13] better |
| over 10 m/s | -1.57 [-4.14, +0.42] | -2.65 [-5.46, -0.77] worse | -2.20 [-4.63, -0.44] worse | -1.53 [-3.77, -0.03] worse |
| straight | +0.07 [-0.49, +0.67] | -0.83 [-1.34, -0.35] worse | -0.47 [-0.91, -0.04] worse | +0.24 [-0.21, +0.71] |
| left | +0.90 [+0.30, +1.46] better | +0.40 [-0.21, +0.95] | +0.36 [-0.14, +0.83] | +0.91 [+0.35, +1.46] better |
| right | +0.77 [-0.81, +2.18] | +0.15 [-1.03, +1.23] | +0.49 [-0.32, +1.42] | +0.54 [-1.02, +1.97] |
| off the human at 2 s (0.58 m) | +0.56 [+0.49, +0.64] m farther | +0.14 [+0.12, +0.16] farther | +0.08 [+0.07, +0.10] farther | +0.24 [+0.19, +0.31] farther |
| off the human at 4 s (2.13 m) | +1.50 [+1.22, +1.85] farther | -0.07 [-0.12, -0.01] nearer | -0.10 [-0.15, -0.05] nearer | +0.48 [+0.32, +0.72] farther |
| off the human at 6 s (4.53 m) | +3.13 [+2.53, +3.92] farther | -0.33 [-0.47, -0.18] nearer | -0.42 [-0.56, -0.27] nearer | +0.78 [+0.45, +1.24] farther |

HAct 2's own goals lie 0.46, 1.61 and 3.50 m from the human at 2, 4, 6 s on D: nearer than any pick.

## 2. The four families (R1, the set of the choice, so a little flattered; against the adopted form)

| family | N | M | B |
|---|---|---|---|
| STRATEGIC (PARTIAL: no heading at the goal, no route label) | turn command followed **-1.6 points [-2.7, -0.2] worse**; end point not separated | turn command +1.1 [+0.4, +2.0] better; end point not separated | turn command +1.2 [+0.5, +2.2] better; **end point 0.15 m farther worse** |
| LONGITUDINAL | speed error 0.04 m/s smaller, better | 0.06 m/s smaller, better | not separated |
| LATERAL | **yaw rate 0.0019 rad/s, curvature 0.0011 1/m worse** | **yaw rate 0.0093, curvature 0.0040 worse** | **cross-track 0.06 m, yaw rate 0.0113, curvature 0.0043 worse** |
| TACTICAL | not separated | not separated | not separated |
| room to the road user ahead (rows whose interval leaves out 0) | more: nearest +0.16 m, time gap +0.03 s, steady following, stopped queue, unlabelled. Less: after 2 s -0.31 s when the other leaves | more: steady following. Less: stopped queue -0.08 m and -0.05 s; after 2 s -0.32 s when the other leaves | more: steady following. Less: after 2 s -0.15 s in all, braking -0.14 s, stopped queue -0.18 s, the other leaves -0.35 s; braking, to collision -0.23 s; cut-in, nearest -0.13 m |

## 3. What it says

1. The tie does what it should for the path: without a planner the end point, cross-track and lateral manoeuvre are no farther from the human than in the adopted form. On D it is even nearer at 4 and 6 s.
2. It costs what the score pays for: progress. The human drives less far than the score's rule driver, HAct 2's goals are the human's, so nearer to them means fewer points. At over 10 m/s and straight on the loss is largest: a metre is the same price at every speed.
3. B reads separated better on D, but it had no mark in the card, so this is a reason to test it, not a result.

## 4. What follows

* The tie stays off. The planner-free form of H-HACT2-18 stands as it is, with its distance from the human's path as its known price.
* B gets a mark of its own in the card for the one navtest reading that H-HACT2-18 owes (`PREREG_HACT2U.md`).
* Every form in this line moves the score by less than half a point. The lever named in the earlier cards, training on such plans, was checked for its promise first: section 5 says it has little. No training is asked for.

## 5. Would training on its own plans help? (diagnosis, no card, nothing chosen)

The earlier cards name it as the lever left, because no plan of this kind was ever in HAct 2's training. If that hurt, HAct 2 would judge them worse than the planner's. MEASURED on the 474 scenes of D that all these tests leave out, every one of the 447 plans scored by the official scorer, Bf0, no ranking (`read/H2_OWN_KNOW.{txt,json}`, `thor/own_know.py`):

| | plans through its own goals (149) | the planner's (149) | fixed shapes (149) |
|---|---|---|---|
| order of plans by no collision / on the road / time to collision (AUC) | 0.968 / 0.981 / 0.957 | 0.956 / 0.993 / 0.949 | 0.955 / 0.990 / 0.949 |
| no collision among the 16 it likes best: said, true | 99.7 %, 99.0 % | 99.5 %, 99.0 % | 94.2 %, 92.6 % |
| on the road: said, true | 99.2 %, 98.8 % | 98.7 %, 98.1 % | 95.2 %, 93.9 % |
| time to collision: said, true | 97.5 %, 95.9 % | 97.1 %, 95.7 % | 87.2 %, 85.2 % |
| score of the pick | 94.7 [93.5, 95.8] | 93.8 [92.3, 95.2] | 92.4 [90.4, 94.2] |
| best plan there is | 99.2 | 99.2 | 98.5 |

It judges its own plans as well as the planner's, and is over-sure of its favourites by the same 0.4 to 1.7 points in both. So training on them has little to repair, and about 3.5 hours of labels and 2.5 hours of the graphics card are not asked for. **What separates the pick (94.6 from all 447) from the best plan (99.8) is what HAct 2 does not know about the scene, not where the plans come from.** The arms already queued work on that: more scenes (Zf0, Sa0), longer horizons and labels (Jf0), a latent space per level.
