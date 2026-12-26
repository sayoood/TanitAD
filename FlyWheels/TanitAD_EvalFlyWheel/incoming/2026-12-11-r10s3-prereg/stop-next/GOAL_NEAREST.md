# The measure that picks S3's next arm if the stop rule fires (R10S3-STOP-NEXT)

Master Mind, 2026-12-14. Written before R10-H exists. Tier: a ceiling diagnostic (the human 4 s point chooses the candidate); never driving performance.

## The rule (pre-data for R10-H)

* **Data:** the navtrain sample (2,089 tokens, 30 logs), R10-H s0's EMA at step 21,837, its own fan of 149 candidates, both inference seeds.
* **Measure:** for each token take the allowed candidate whose 4 s point is nearest to the human's 4 s point. `G_near` = paired mean of its true PDMS minus the planner's own pick (PDMS points,
  `paired_navsim_log_cluster_bootstrap`). Both picks are scored by the same scorer on the same machine. Code: `goal_nearest.py`.
* **Decision:** `fan_has_goal_consistent_candidates` = (`G_near` >= 1.0 at BOTH inference seeds), the same 1.0 bar as O-TGP4. True: the next arm is **attached hierarchy features**. False (one seed below is enough):
  the next arm is the **goal-allocated candidate group**. This is the `stop_next` input of `r10_s3_outcome.py`.
* **Controls, else no decision:** the human points shuffled across tokens must read below -10; the planner's own pick against itself must read exactly 0.
* **Disclosed:** A1's reading below was seen before this rule was written, and it says "has". R10-H starts from A1, so "has" is the expected answer. The rule can still say "lacks" if training narrows the fan.

## Reference: A1 (EMA 12,478, the dev-box re-dump of its fan)

| | inference seed 0 | inference seed 1 |
|---|---|---|
| planner's own pick, PDMS | 89.77 | 89.46 |
| nearest to the human 4 s point, minus own | **+2.52 [+1.30, +3.71]** | **+2.85 [+1.24, +4.59]** |
| control: shuffled human points, minus own | -51.0 | -50.6 |
| control: own minus own | 0 | 0 |
| best candidate of the fan, minus own (known headroom) | +9.88 | +10.20 |
| distance of the nearest candidate to the human point, median / 90 % | 0.24 / 0.65 m | 0.24 / 0.64 m |
| distance of the planner's own pick, median / 90 % | 1.19 / 3.31 m | 1.20 / 3.32 m |

The own score at seed 0 is 89.77 here and 89.67 in `E-NS-HEAD` (pod): the dev-box GPU re-dump picks another candidate on 9 of 2,089 tokens (device rounding, L7-NS-2 control K5). Both sides of every row use the same dump.

## What it costs if the goal is wrong (A1, same data; `goal_error_curve.py`, `own_check_lon.py`)

Synthetic Gaussian error on the goal, 5 draws per size; gain over the planner's own pick, seed 0 / seed 1:

| error SD | both directions | along the path only | sideways only | human distance + the planner's OWN sideways position |
|---|---|---|---|---|
| 0 | +2.52 / +2.85 | +2.52 / +2.85 | +2.52 / +2.85 | +1.62 / +2.13 |
| 0.25 m | +0.09 / +0.61 | +2.47 / +2.67 | +0.09 / +0.57 | +1.75 / +1.77 |
| 0.5 m | -4.97 / -4.25 | +2.04 / +2.53 | -4.61 / -4.10 | +1.44 / +1.40 |
| 1.0 m | -14.4 / -14.1 | +0.85 / +1.09 | -13.6 / -13.0 | +0.09 / +0.26 |
| 1.5 m | -22.2 / -22.1 | -1.30 / -1.02 | -20.2 / -19.9 | -1.64 / -1.67 |

The planner's own pick misses the human 4 s point by 1.45 m along the path and 0.31 m sideways (mean absolute).

## What follows for the goal-allocated group, if it is ever built

1. It should take only the DISTANCE travelled from the goal and keep the planner's sideways position. A sideways goal error of 0.5 m already costs 4 to 5 PDMS points.
2. The distance must be predicted to about 0.5 m SD at 4 s (about 0.4 m mean absolute error) to gain about 1.4 points; at 1.0 m SD the gain is gone. The planner itself is at 1.45 m.
3. Even a perfect distance is worth only about +1.6 to +2.1 points under this selection rule, against about +10 for the best candidate. The 4 s goal is not where most of the headroom sits.

## Limits

One training seed (A1), hard nearest-candidate selection, independent Gaussian errors (a real predictor's errors are correlated with the scene and can be better or worse placed), navtrain sample, two inference seeds.
It says nothing about a goal used as a FEATURE, which is what S3's R10-H does. The intervals answer "another draw of logs", not "another training run".
