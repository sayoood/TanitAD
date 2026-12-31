# Card H-HACT2-27: the run trained on its own plans, on navtest, once (no training)

Sealed 2026-12-29, before any navtest scene was judged with this run. It starts only on the PI's go (about 14 minutes of the Thor's graphics card for the picture numbers, 7.8 GB for some hours; the rest on the processor, about 3 hours).

## The forms

Model **Tp0** (card H-HACT2-25, `RESULTS_HACT2O.md`: all five marks passed on D). The forms are those of card H-HACT2-20; the price on doubt is the one R1 gave this run on 2026-12-29, before D was read. No number is chosen on navtest.

| | plans | price on doubt | price a metre from its own goals | reference: Tf0 in the same form, stored official rows of 2026-12-28 |
|---|---|---|---|---|
| **P, alone** | 298 of its own | 1.6 | 0 | 93.10 (price 1.2) |
| **B, all plans** | those and the planner's 149 | 1.6 | 0.006 | 93.32 (price 1.2) |

## The read

12,146 scenes, 136 logs, official NAVSIM v1.1 devkit on the picked paths. P has no inference seed; B is the mean over the planner's two. Paired bootstrap over logs, B 2,000, 95 %: another draw of drives, not another training run; one training seed of each recipe. On D two seeds of the older recipe lay 0.09 (P) and 0.23 (B) apart; a gain below that is reported as not told apart from another training run. Tier: open loop, other traffic does not react.

| mark | passes if |
|---|---|
| **ALONE BETTER** | P minus Tf0's P: PDMS lower end above 0; no collision, on the road, time to collision not separated worse |
| **ALONE HOLDS** | the same, PDMS lower end at least -0.3 |
| **ALL PLANS BETTER** | B minus Tf0's B: PDMS lower end above 0; the same three terms not separated worse |

## Controls

1. The program judges 48 scenes of R1 (every 43rd, 21 drives) again, with picture numbers made anew on the processor, and picks the same path as the run's own reading in at least 46 (nowhere more than 0.5 m apart). **Read before sealing: 48 of 48 in both forms.** My first wording asked for the same plan number in 46 and read 43 (P) and 44 (B): the 298 plans hold exact copies and near copies, the five other picks lie at most 0.33 m apart and differ by at most 0.0011 in the score (spread 1.9). So the path is compared, not the number.
2. Reference and planner come out as stored: Tf0 as adopted 92.118, planner 85.115, Tf0's P 93.10, Tf0's B 93.32. Read in a rehearsal without this run: yes, and the difference of the reference to itself is exactly 0 in every row.
3. Every scene has an official row in each of the three sets.

## Reported whatever comes out

Every term, traffic direction and turn command, against Tf0 in the same form, Tf0 as adopted and the planner; by city, command and speed; distance from the human after 2, 4 and 6 s; B against P; the four families (P once, B for both seeds) with every separated-worse row and every row on room to the road user ahead whose interval leaves out 0. Not computed: heading at the goal and the route or map rows of the strategic family (the stored plans hold x and y only, the set has no label of the human's route).

## Expectation, written now

P between -0.1 and +0.6, B between 0 and +0.5 (D: +0.27 and +0.23). My odds: ALONE BETTER 40 %, ALONE HOLDS 85 %, ALL PLANS BETTER 35 %. Why it may fail: the gain on R1 was +0.09 and not separated, time to collision was close to worse on D (-0.26 [-0.51, +0.02]), and the run keeps less room to the road user ahead.

## What follows

ALONE BETTER: Tp0's P is the number quoted for HAct 2 without a planner. ALONE HOLDS only: the recipe stays in use for the next training, the gain is quoted for D alone. ALONE HOLDS missed: the adoption of Tp0 on D is put back and Tf0's P stays the form to quote. In every case the next training is the one on more recorded moments (H-HACT2-21), which needs the PI's go. This is the fourth reading of navtest by a HAct scorer.
