# Card H-HACT2-25: HAct 2 trained on plans of its own making (arm Tp0)

Sealed 2026-12-28, before the arm is trained and before any plan made for it was read against a trained arm. PI, 2026-12-28: "Yes, build and run", to one training of HAct 2 on its own plans on the Thor. Follows `DRAFT_CARD_HACT2O.md`.

## Why, and what speaks against it

For: on navtest HAct 2 without the planner reaches 93.10, with all plans 93.32 (`RESULTS_HACT2U.md`). It was only ever taught how the planner's plans end. Its price on its own doubt stands at the end of the list that was tried; traffic direction is 0.57 points worse on its own plans.

**Against, and not said when the go was asked for:** on 474 scenes of D it already judged its own plans as well as the planner's (`RESULTS_HACT2T.md`, section 5, MEASURED: order of plans by collision 0.968 against 0.956, by road 0.981 against 0.993, by time to collision 0.957 against 0.949), and I wrote there that such a training "has little to repair". What is new since: that count was made with the arm whose encoder did not learn, over all plans of a scene; and the plans it likes best are over-rated by 0.4 to 1.7 points in both sets, which this training aims at directly (below). The expectation is lower than in the draft for this reason.

## What changes against Tf0: one thing

Per scene and step 48 plans of its own making stand beside the planner's 48 (option `--k-free 48`). Everything else is Tf0's recipe: parent `8c01f5a718fb17e8`, 82,977 scenes, 2 passes, seed 0. The planner's plans, their draw and all other terms stay the same; the losses on plans are a mean over the 96.

| the plans | |
|---|---|
| made by | the run's own parent (`young_Mf0_7779.pt`), whose goals come from the stored numbers of the pictures |
| 298 per scene | 149 through its goals at 2, 4, 6 s (three bends, ten paces, five places across) and 149 fixed shapes driven at this speed: exactly those of card H-HACT2-20 (repeated to 0.0 m on 312 scenes) |
| **goals pushed** | on scenes it has learned from its goals are better than on new ones: 1.15 m against 1.58 m from the human at 4 s, ratio 0.725 [0.648, 0.821] (1,200 scenes each, `thor/goal_gap.py`). They are moved away from the human's place by the missing factor: ahead 1.23, 1.42, 1.38 at 2, 4, 6 s, across 1.25, 1.27, 1.28 |
| 149 kept | the 32 the parent likes best (score with price 1.2 on doubt, without the price of the turn command) and 117 drawn by the scene's name |
| 48 per step | the 16 it likes best and 32 drawn, the rule of the planner's plans |
| labels | NAVSIM v1.1's own scorer: score, when and how a plan fails, progress, traffic direction |
| ranking | none (0), as when it drives without the planner |

## How it is read

D (8,424 scenes, 75 recordings) and R1 (2,089, 30), none of them trained on. Tier: open loop, NAVSIM v1.1 PDMS, other traffic does not react. Paired bootstrap over recordings, B 2,000, seed 0, 95 %: another draw of drives, not another training run.

pick = highest score - 4.5 x (c x doubt + e x distance from its own goals), as in card H-HACT2-20. **P** = own 298 plans, e = 0. **B** = own and the planner's 149, e = 0.006. c is chosen on R1 by score, **for Tp0 and for Tf0 alike**, from 0, 0.3, 0.6, 0.9, 1.2, 1.6, 2.0, 2.6, 3.4, 4.5. **A** = the planner's plans with its ranking, the adopted form.

| mark | passes if |
|---|---|
| **1 BETTER ALONE** | P of Tp0 against P of Tf0 on D: lower end above 0; no collision, on the road, time to collision not separated worse |
| **2 BETTER WITH ALL PLANS** | the same for B |
| **3 KNOWS ITS DOUBT** | the price chosen for P of Tp0 is not the last of the list |
| **4 DIRECTION** | traffic direction of P of Tp0 against A of Tf0 not separated worse |
| **5 NOTHING LOST** | A of Tp0 against A of Tf0: at least -0.2 and lower end at least -0.5 |

**ADOPT for driving alone** if 1 and 5; **ADOPT with all plans** if 2 and 5. Which of the two forms drives is the PI's open decision; neither answers it.

**One training seed.** The second seed of the twin (Tf1) finishes in the same night. If the gain of mark 1 or 2 is not larger than the distance between Tf0 and Tf1 in the same form, it is reported as "not told apart from another training run", whatever the interval says.

Reported beside, whatever comes out: every term, turn command, city, speed; distance from the human at 2, 4, 6 s; the four families on R1 with every separated-worse row and every row on room to the road user ahead whose interval leaves out 0; what it says of its favourites and what is true (as in section 5); Tf0's P at the price 1.2 it had on navtest; the choice on R1 with all prices.

Controls: the picks of A of Tf0 repeat the stored ones (at least 98 %); P of Tf0 at 1.2 gives a score on D within 0.5 of Bf0's 94.5; every picked plan is scored by the official scorer.

**Launch:** only with a PASS of `hact2_gate.py`, profile `h2-Tp0`. The gate reads the 48 plans off a real step, scores 40 scenes per pack again, and must catch labels of the next scene, plans of the next scene, and labels of the plan beside.

## Expectation, written now

P between -0.2 and +0.5, B between -0.1 and +0.4. Chance that mark 1 passes: about one in four.

## What follows

* 1 or 2 passes: a navtest reading of that form is put to the PI (not covered by this go).
* Neither: training on such plans is closed as a lever for the score at this size of data. The levers left are more recorded moments (`DRAFT_CARD_HACT2V.md`, +0.55 in the small test) and the six cameras (`PREREG_HACT2X.md`); if Vf0 is adopted without this change, nothing is owed.
