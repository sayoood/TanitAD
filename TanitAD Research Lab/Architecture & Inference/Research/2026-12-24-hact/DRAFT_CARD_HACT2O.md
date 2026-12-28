# DRAFT card H-HACT2-25: HAct 2 trained on its own plans (not sealed; training needs the PI's go)

## Why

On navtest HAct 2 without the outside planner reaches 93.10, with all plans 93.32 (`RESULTS_HACT2U.md`, MEASURED, open loop, one training seed). It has only ever learned to judge the planner's 149 plans; its own 298 it judges untrained. Three signs that this costs points:

* the price on its own doubt stands at the end of the list that was tried (1.2);
* traffic direction is 0.57 points worse than with the planner's plans;
* progress is 89.4 against 91.4 to 92.5 in the best published systems.

Missing to the goal of 95: 1.7 points.

## What changes

The recipe of the adopted run Tf0, one change: per scene the model also learns the official score of its own plans (goals x paces and the fixed driven shapes, as in card H-HACT2-20). The number of plans per step stays, so a step costs about the same: half from the planner, half its own.

## What it costs

| | |
|---|---|
| labels of 298 plans for each of the 82,977 training scenes | **10.5 h** on the processor with 4 workers, beside a training (MEASURED on 80 scenes: 0.46 s per scene, `thor/own_cost.py`); every scene still has its stored map and traffic; the program repeats the stored checks of the planner's plans for 100 % |
| disk | about 1.5 GB (ESTIMATED) |
| training | about 8 h, as Tf0 (ESTIMATED) |
| build | one new option of the trainer with its check in the launch gate and its planted fault |

## Must be settled before sealing

1. **Goals on scenes it has learned from are too good.** The plans go through the model's own goals. Measure the 4 s goal error on training scenes against D first. If it is more than a tenth smaller, the training plans are made from goals disturbed to the size of D's error.
2. **Which form:** if the PI lets HAct 2 drive alone, only its own plans are judged by the marks (form P); else all plans (form B).
3. If the six-camera arm Vf0 is adopted, the change is made on Vf0's recipe, not on Tf0's.

## Marks (to be sealed with numbers before the start)

* **BETTER:** on D, own plans, against Tf0 on the same plans with the same rule: lower end above 0; no collision, on the road, time to collision not separated worse.
* **DOUBT:** the best price on R1 lies inside the list, not at its end.
* **DIRECTION:** traffic direction not separated worse than with the planner's plans.
* A navtest read only after BETTER, once.

## Expectation, written now

+0.3 to +1.0 on D (HYPOTHESIS). It would not reach 95 alone; the second lever is more recorded moments (card draft `DRAFT_CARD_HACT2V.md`, +0.55 measured in the small test).
