# Card H-HACT2-18: without the planner, does a price on HAct 2's own doubt bring the care back? (no training)

Sealed 2026-12-27, before R1 was scored with plans of its own and before D was read with any price.

## Why

H-HACT2-16 (`RESULTS_HACT2Q.md`, MEASURED, 7,943 scenes of D): without the planner and its ranking HAct 2 scores the same (+0.07 [-0.42, +0.59]) but drives further and less carefully: progress +2.42, no collision -0.56, time to collision -1.45, on the road -0.42, over 10 m/s -3.05, all separated. HAct 2 says itself how likely a plan is to collide, to come too close and to leave the road. The pick weighs that doubt as the score formula does; a careful driver weighs it more.

## The rule

pick = the plan with the highest score - 4.5 x c x doubt, where doubt = 1 - (chance of no collision x chance to keep the time to collision x chance to stay on the road), all three said by HAct 2 itself (4.5 is the scale of the model's score, `SAY_SCALE`, so c counts in full scores: c = 0.1 is 10 points). Plans: the set F of card H-HACT2-16, unchanged. Model: Bf0, as there. Nothing is trained; the inputs at inference stay picture, command and measured own motion.

**c is chosen on R1** (2,089 scenes of 30 recordings, none of them in D) from 0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2: the one with the best mean score there. If that is 0, the price does not help and D is not read. The largest value on the list being chosen is reported as an open end.

## The test on D

Same 7,943 scenes, paired against the adopted form (the planner's plans with its ranking), 95 %, B 2,000, over recordings. One training seed, one set of shapes.

| | passes if |
|---|---|
| **CARE IS BACK** | neither "no collision" nor "time to collision" is separated worse than the adopted form, and the score's lower end is at least -0.5 |
| **BETTER THAN WITH THE PLANNER** | the score's lower end is above 0 |

Reported beside it: every term, by speed and command, the planner's plans without ranking at the c chosen for them on R1. The four families are read on R1.

## What follows

CARE IS BACK: this form (without the planner) goes to navtest once, with Tf0. Else: training on plans of this kind is the lever left, and it needs the PI's go.
