# Card H-HACT2-15: levels that meet the PI's definition, two data sets, any set of cameras (arm Jf0)

PI, 2026-12-27: "Yes combine navtrain and our aigmented av data set on hf which includes tactical labels. [...] If necessary optimize tge architecture to agnostically consume different cameras, camera setups from 1 to many without retrain". Go for one training run on the Thor after the night's runs. Sealed before the run starts; the draft was `DRAFT_CARD_HACT2P.md`.

## The arm

**Jf0 = the recipe of the adopted run Tf0, unchanged, plus three things.** Same parent (`8c01f5a718fb17e8`), same 82,977 recorded navtrain scenes in the same order, 2 passes, seed 0, same learning rate. Its twin is Tf0 itself, so the difference between both is what the three things do together. They are not told apart by this run.

| new | what | option |
|---|---|---|
| levels | strategic, 6 to 30 s: place, speed and own doubt at 10, 15, 20, 30 s; what comes next (follow, turn left, turn right, stop), in how many seconds and metres; the light ahead. Tactical, 2 to 6 s: named manoeuvre across (5 names) and along (7 names), place, speed and stop at 6 s. All read off the goals the levels already hand down | `w_far` 0.05, `w_man` 0.05 |
| our augmented set | 16 of its 31,738 scenes beside every 32 of navtrain. They hold no plans and no scores: they teach the three goals, the new words, road users now and later, the later pictures, own motion | `own` 16 |
| cameras | the pictures come as a set of tiles, each with its own camera; every ground cell and every point of a plan asks all cameras that see it. In half of the steps the 120 degree picture is cut into one to five cameras (narrow, overlapping, lower, or with one missing), each looked at by the encoder on its own | `cams` 0.5 |

The pick: `p_goal`, a price per metre by which a plan ends farther from the tactical goal than 1 m + 10 % of the way. It is 0 in training (no loss reads it) and set after training by the rule below.

Labels, offline only, the same rules for both sets (`hact2_levels.py`, `hact2_own.py`; MEASURED): navtrain knows 97 % of the places at 10 s and 88 % at 30 s; lane changes (1.1 %) from the map; red 17 %, green 8 %. The augmented set knows 96 % and 73 %, names no lane change and no light, and its boxes no cones. 38 training clips were left out because a held-out clip shows the same speed curve over 20 s: 11 of the 139 held-out clips match one within 0.02 m/s, 8 more within 0.1 m/s.

## How it is judged

Sets: **D** = 8,424 navtrain scenes of recordings no arm trained on; **E** = 973 scenes of the 139 held-out clips of our own set. Intervals: paired, 95 %, B 2,000, over recordings (clips). One training seed: an interval says nothing about another training run.

"Blind table" = the best guess without a picture: for places the mean over training scenes with the same turn command and speed (steps of 2 m/s), for names the most frequent one there. The levels get command and speed as inputs, so only what beats this table was seen.

| | question | passes if |
|---|---|---|
| A | does the score hold? | D: Jf0 minus Tf0, price 0, at least -0.2, lower end at least -0.5 |
| B | strategic places | D: mean distance to the driven place below the blind table's at 10, 20 and 30 s, each interval below 0 |
| C | what comes next | D: share right above the table's, interval above 0 |
| D | named manoeuvres | D: mean of the shares right per name (names with 30 scenes or more) above the table's, across and along, both intervals above 0 |
| E | does the pick follow the tactical goal? | price = the largest of 0.005, 0.01, 0.02, 0.04, 0.08 that costs at most 0.1 points on R1 (not on D). Then on D: with the goal put at 0.7 of its distance the pick's distance after 4 s follows by at least 0.4 of the move (lower end of the interval; today 0), and with the scene's own goal the price costs at most 0.2 points |
| F | cameras | every fifth scene of D, same weights: two, three and five cameras that together show the 120 degrees lose at most 0.5 points against one; one camera of 60 degrees and two of three cameras stay above the planner's own pick. The plans stay the planner's, which has its own fixed 120 degree picture: this tests HAct 2, not the planner |
| G | the other world | E: B, C and D there against its own blind table: reported, no pass mark |

**LEVELS MEET THE DEFINITION** if B, C, D and E pass. **CAMERAS ARE FREE** if F passes. **ADOPT** (Jf0 replaces Tf0 as the model to go on from) if A passes and the levels meet the definition; navtest is then read once. Whatever fails is reported as failed.

Why 0.4 (MEASURED on R1 with today's scores and the driven place as goal, before this card was sealed): price 0.04 gives 0.55, 0.08 gives 0.62, 0.32 gives 0.67; more is not there in the plans.

Reported beside it: the pick under another recording's goal, as on 2026-12-27; the four metric families on R1, the set with the lead vehicle's data; light by colour with its counts; how far the stated doubt fits the real error; the real pinhole pictures of the front camera alone, if scenes of D are among those stored on the Thor.

## Expectation, written before the run

A: between -0.3 and +0.3 (the new parts look past the 4 s the score sees). B, C: pass. D: along passes, across passes on turns and is weak on lane changes. E: passes at price 0.04 to 0.08, if the goals stay as good as today (1.5 m off at 4 s). F: two and three cameras pass; five may not.

## If it fails

A fails: the same arm without the augmented set, then without the cuts, to find what costs. E fails: the plans offered do not reach the goal; the price is then not the lever, the set of plans is. F fails at five cameras: more cuts per step, not more weights.

## What this run cannot show

A camera set that is free from end to end: the planner that offers the 149 plans still reads one fixed 120 degree picture. Plans from a source without a picture (a fixed set of drives, or the goals themselves) are the next step for that.

No picture of a side or rear camera trains it: none is stored. The model takes such cameras (calibrated, same tile format), but the ground map covers 2 to 94 m ahead and 23 m to each side, and what a side camera adds is untrained. That needs pictures we do not have.
