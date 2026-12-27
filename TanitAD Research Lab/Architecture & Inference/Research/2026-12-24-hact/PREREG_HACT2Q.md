# Card H-HACT2-16: does HAct 2 need the planner? (no training)

Sealed 2026-12-27 before the scenes below were read. The planner (103.8 M weights, one fixed 120 degree picture) offers 149 plans and ranks them; HAct 2 picks. Here HAct 2 picks from plans made without any planner and without a ranking.

## What was seen before this card (MEASURED, 241 scenes of D, every 35th; official scores, NAVSIM v1.1 PDMS terms; T1 open loop simulation of the plan)

Tf0 as it is: with the planner's plans and ranking 93.56; the same plans without the ranking 92.82; plans through its own goals 94.01; fixed shapes 93.66; both together 95.02, that is +1.46 [-0.59, +3.61] against 93.56. Too few scenes to decide, and the choice of "both together" was made on them. These 241 scenes and the 240 of `fixed_plans.py` are left out below.

## The set F: 298 plans, no picture and no training in it

* **H2, 149:** the smooth way through HAct 2's own goals (places at 2, 4, 6 s), with 10 paces (0, 0.3, 0.6, 1, 1.5, 2, -0.3, -0.7, -1.3, -2.5 m/s2 on top), 5 places across (0, +-0.6, +-1.2 m at 25 m), 3 bends (0.85, 1, 1.15).
* **E, 149:** 25 shapes people drove at this speed in the training recordings, far from each other, with 6 paces (0, +-0.3, +-0.7, 1.2 m/s2). The same for all scenes of a speed group of 2 m/s.

The goals come from the picture, the turn command and the measured own motion. No situation class goes in.

## The test

Model: Bf0, the twin of Tf0 with the published encoder (94.14 against 94.17 on D), because its numbers per patch are stored. All scenes of D that are not among the 481 above. Paired, 95 %, B 2,000, over recordings. One training seed, one set of shapes.

| | passes if |
|---|---|
| **PLANNER NOT NEEDED** | F without ranking minus the planner's plans with ranking (same model): lower end at least -0.5 |
| **BETTER WITHOUT IT** | lower end above 0 |

Control: Bf0 on the planner's plans must repeat its stored picks (at least 99 %), and the driven path itself must score between 90 and 97.

Reported beside it, not decided here: H2 alone, E alone, the planner's plans without ranking, F with the planner's plans added, the 596 shapes; each term of the score; by command and speed.

## What follows

PLANNER NOT NEEDED: the picture-free source replaces the planner in the next form, the camera limit of card H-HACT2-15 falls, and 104 M weights go. The four families on R1 and one reading of navtest with Tf0 decide its adoption. BETTER WITHOUT IT: the same, and training HAct 2 on such plans is put to the PI. Neither: training on such plans is the next lever, because no plan of this kind was ever in its training.
