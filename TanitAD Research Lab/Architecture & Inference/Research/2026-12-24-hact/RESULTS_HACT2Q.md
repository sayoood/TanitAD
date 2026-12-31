# Results H-HACT2-16: HAct 2 does not need the planner (no training)

Card `PREREG_HACT2Q.md`, sealed 2026-12-27 before these scenes were read. MEASURED on the Thor's processor, 2026-12-27: Bf0 on 7,943 scenes of D that no arm trained on; official NAVSIM v1.1 PDMS terms on recorded traffic; paired bootstrap over recordings, B 2,000; one training seed, one set of shapes. Raw: `read/H2_PLANS_FREE_LARGE.txt`, `read/H2_PLANS_FREE_LARGE.json`, `read/H2_PLANS_FREE_TERMS.json`; scripts `thor/free_plans.py`, `thor/free_terms.py`.

**Verdict as sealed: PLANNER NOT NEEDED: YES (lower end -0.42, bar -0.5). BETTER WITHOUT IT: NO.** Both controls fine: stored picks repeated 99.6 %, driven path 94.43.

| HAct 2 picks from | score | against the planner's plans and ranking |
|---|---|---|
| the planner's 149 plans, with its ranking (as adopted) | 94.16 | |
| **F: 298 plans from its own goals and fixed shapes, no ranking** | **94.23** | **+0.07 [-0.42, +0.59]** |
| own goals only (149) | 94.04 | -0.12 [-0.69, +0.43] |
| fixed shapes only (149) | 92.34 | -1.82 [-2.38, -1.27] SEPARATED |
| the planner's plans, no ranking | 94.25 | +0.09 [-0.32, +0.51] |
| F and the planner's plans, no ranking | 94.54 | +0.38 [-0.14, +0.93] |
| the planner alone | 87.63 | -6.54 [-8.00, -5.28] SEPARATED |
| the path that was driven | 94.43 | +0.27 [-0.41, +1.04] |

The +1.46 of the first 241 scenes did not hold on 7,943.

## What the level total hides (every separated row)

F against the adopted form, in points of each term: no collision -0.56 [-0.83, -0.28], on the road -0.42 [-0.75, -0.16], time to collision -1.45 [-1.86, -1.05], comfort -0.14 [-0.26, -0.05], progress **+2.42 [+1.58, +3.48]**; scenes with 0 points +0.97 % [+0.57, +1.39]. By speed (not planned beforehand): 6 to 10 m/s +1.32 [+0.36, +2.22], over 10 m/s **-3.05 [-6.00, -0.87]** (698 scenes).

It drives further and less carefully. Most of that comes with the ranking, not with the plans: the planner's own plans WITHOUT its ranking show the same picture (no collision -0.48, time to collision -1.27, progress +1.73, all separated). HYPOTHESIS: HAct 2 learned to lean on the ranking as a brake, because half of its training scenes showed it.

## What follows

1. The camera limit of card H-HACT2-15 falls: plans no longer need the planner's fixed 120 degree picture. 104 M of 293 M weights can go.
2. Adoption waits, as the card says, for the four families on R1 and one reading of navtest with Tf0.
3. The next lever is the lost care: a price on HAct 2's own doubt about collisions, chosen on R1, not on D; then training on such plans (needs the PI's go), because no plan of this kind was ever in its training.
