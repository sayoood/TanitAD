# PREREG: the state part of the age cost on T1-kin (H-ST-STATEPART-1, MM, 2026-12-05 ~05:45Z)

Written after the recov_v1 read and before any statistic of this card exists. Already seen (aggregates only, `read7/NAMES.json`,
`BESIDE_CELLS.json`): aged tactical error 16.6-17.3 m per seed, age cost +13.3 m, pose-only ADE 8.25 m (T6) / 8.30 m (T7). No
per-window relative error has been computed by anyone.

## Question
The age cost (aged - fresh tactical ADE) has two possible parts. The POSE part is the offset the model carries at t0 and cannot sense
on T1-kin (the frames are logged). The STATE part is the model planning worse even relative to its own pose after 30 steps of
driving on its own actions. Only the state part is a training target that would transfer to T2 and to a car.

## Quantity (per aged window w, grid_p30, seeds 0 and 1)
* `ref_w`: the pose-only reference, i.e. the human 30-knot future carried to the model's own pose at t0, built exactly as
  `BESIDE_CELLS.json` `pose_only_ade_m` builds it ("a perfect relative planner started from the carried pose").
* `plan_w`: the trajectory the read scores for `TACTICAL:ade_tac_m`, the same array and frame as `r7_read.py` uses.
* `REL_w = ADE(plan_w, ref_w)`: the model's distance from a perfect relative planner.
* Fresh comparator: the scored fresh `ade_tac_m` of the same (episode, window start), paired as the read's age-cost cell pairs
  aged with fresh windows.

## Primary
`S = mean_w (REL_w(aged) - ADE_w(fresh))` on **T6** (the arm of record; T7 beside, which names nothing). Seeds pooled. Interval:
episode-cluster bootstrap over episodes, B 2000, rng seed 0, 95 % percentile.

## Names (fixed now; the bar 1.0 m is above the aged tactical seed floor F 0.72 m)
| name | condition | meaning |
|---|---|---|
| POSE-DOMINATED | upper CI of S < 1.0 m | the age cost is the unobservable pose part; no T1-kin training lever is left on it; options B / C of `PI_CARD_AFTER_RECOV.md` decide |
| STATE-PART | lower CI of S >= 1.0 m | the model plans >= 1 m worse from its own pose after ageing: a reachable, transferable lever; its own card |
| UNRESOLVED | otherwise | report S, its interval and n; no lever is named from it |
| BLOCKED | any control fails | report the failing control |

## Controls (each must pass)
* C1: the recomputed aged `ade_tac_m` equals the read's per-seed levels (`RESULT_AGED.json`, T6) within 1e-6 m.
* C2: the recomputed pose-only ADE equals `BESIDE_CELLS.json` (T6 8.2513 m, T7 8.2968 m mean) within 1e-6 m.
* C3: `REL` of `ref` against itself is exactly 0; against `ref` shifted 1.0 m laterally it is 1.0 m (within 1e-9).
* C4: at least 90 % of aged windows find their fresh partner; n matched is reported.

## Scope
T1-kin replays the logged frames. A STATE-PART result is a T1-kin result about planning from the model's own pose; no T2 claim.
