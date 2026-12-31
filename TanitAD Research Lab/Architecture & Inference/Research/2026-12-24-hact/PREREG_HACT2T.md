# Card H-HACT2-19: does a price on the distance from HAct 2's own goals bring the pick back to the human's path, at no loss? (no training)

Sealed 2026-12-28, after the choice on R1 and before D was read with it.

## Why

H-HACT2-18 (`RESULTS_HACT2S.md`): without the planner and with a price on its own doubt HAct 2 scores as before (+0.35 [-0.12, +0.82]) and as carefully, but its picks lie farther from the human's path. The levels themselves know better: on R1 the goals that operative, tactical and strategic hand down (places at 2, 4, 6 s) lie 0.45, 1.35 and 2.74 m from where the human was, the adopted pick 0.47, 1.67 and 3.51 m (MEASURED, 2,089 scenes). So the pick is tied to them.

## The rule

pick = the plan with the highest score - 4.5 x (c x doubt + e x d). doubt as in card H-HACT2-18. d = the mean distance in metres between the plan and HAct 2's own three goals at 2, 4 and 6 s. e = 0.012 means: 1 m off costs 1.2 points. Goals come from picture, turn command and measured own motion; no situation class goes in.

Two sets of plans, both without the planner's ranking: **F** = the 298 plans without a planner of card H-HACT2-16, **U** = F and the planner's 149 plans. Model Bf0, nothing is trained.

## The choice (R1, 2,089 scenes, 30 recordings, none in D; seen before sealing)

Tried: c 0, 0.5, 1.2, 2, 3.5, 6; e 0, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1; and a mean of the score over near plans (0.3, 0.6, 1 m), which made every setting worse, because a plan without neighbours keeps its raw score and wins. Rule, the same for both sets: the best mean score among the settings that are not separated farther from the human at 4 s than the adopted form.

| R1, against the adopted form (95.56; 1.67 m off the human at 4 s) | c | e | score | off the human at 4 s |
|---|---|---|---|---|
| **N: set F, no planner** | 1.2 | 0.012 | -0.16 [-0.50, +0.23] | -0.02 m [-0.08, +0.03] |
| **M: set U, with the planner's plans** | 1.2 | 0.012 | +0.16 [-0.19, +0.55] | -0.05 m [-0.10, +0.00] |
| beside, B: set U, highest score of all | 1.2 | 0.006 | +0.38 [-0.01, +0.81] | +0.15 m [+0.07, +0.21] |

My first count of the distance held the plan at 4 s against the human at 3 s; it was found and put right before the choice.

## The test on D

The 7,943 scenes of cards H-HACT2-16 and -18, paired against the adopted form, 95 %, B 2,000, over recordings. One training seed, one set of shapes.

| | passes if |
|---|---|
| **N HOLDS** (the planner can go) | score: lower end at least -0.5; no collision, time to collision not separated worse; distance from the human at 4 s not separated farther |
| **M IS BETTER** | score: lower end above 0; no collision, on the road, time to collision not separated worse; distance from the human at 4 s not separated farther |

Controls: the adopted picks and those of H-HACT2-18 are repeated (at least 99.9 %), their scores too. Reported beside: every term, by speed and command, distance at 2, 4, 6 s, B, the four families on R1 for N, M and B (R1 is the set of the choice, so its rows flatter the rule a little).

D has been read many times for choices of design; its level is no claim about navtest.

## What follows

N HOLDS or M IS BETTER: the passing form is read on navtest with Tf0 in the same single reading that H-HACT2-18 owes, each named beforehand. If both pass, N is the form for cars with other cameras and M the one for the front camera; adoption is a change of the architecture and is put to the PI. Neither: the tie stays off, and training on such plans is the lever left, which needs the PI's go.
