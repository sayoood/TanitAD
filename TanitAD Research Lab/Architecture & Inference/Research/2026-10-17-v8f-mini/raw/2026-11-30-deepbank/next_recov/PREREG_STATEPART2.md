# PREREG: which component carries the state part? (H-ST-STATEPART-2, MM, 2026-12-05 ~06:40Z)

Written after H-ST-STATEPART-1 (STATE-PART, T6 S +6.56 m [5.62, 7.58], `statepart/RESULT_STATEPART.json`) and before any
along / cross-track or speed statistic of these windows exists. Same data, same windows, same pairing, same band (steps 10-29)
and same estimator as H-ST-STATEPART-1 (`statepart/statepart.py`, reused, not edited).

## Quantities (per aged window w; T6 primary, T7 beside naming nothing)
* `e_k = cl_k - ref_k` for k in 10..29 (the arrays and frames of `statepart.py`). Tangent `t_k` = unit direction of `ref` at k
  (central difference; one-sided at the ends; a step where the reference moves < 1e-3 m uses the last valid tangent, and a window
  with no valid tangent is excluded and counted).
* Along `a_k = e_k . t_k`, cross `c_k = e_k x t_k` (signed). `REL_along_w = mean_k |a_k|`, `REL_cross_w = mean_k |c_k|`.
* Fresh partner, the same with `e_k = cl_k - g_k` and the tangent of `g`: `F_along_w`, `F_cross_w`.
* `S_along = mean_w (REL_along_w - F_along_w)`, `S_cross = mean_w (REL_cross_w - F_cross_w)`. Episode-cluster bootstrap over
  episodes, B 2000, rng seed 0, 95 % percentile, seeds pooled.
* Beside (names nothing): `dv_w = v_own(t0) - v_logged(t0)` from the replay records' own and logged tracks; R2 of a linear fit of
  `(REL_along_w - F_along_w)` on `|dv_w|`, and the mean of `dv_w` (sign: own faster > 0).

## Names (fixed now)
| name | condition | meaning |
|---|---|---|
| ALONG-DOMINATED | lower CI of S_along >= 1.0 m AND lower CI of S_along > upper CI of S_cross | the state part is longitudinal: the next lever is speed and progress after ageing (LONGITUDINAL family), its own card |
| CROSS-DOMINATED | lower CI of S_cross >= 1.0 m AND lower CI of S_cross > upper CI of S_along | the state part is lateral: the next lever is the lateral plan from the own pose, its own card |
| BOTH | both lower CIs >= 1.0 m, intervals overlapping | both components; the lever card covers both, longitudinal first (larger share of the programme's oracle gap) |
| UNRESOLVED | otherwise | report both with n; no lever named |
| BLOCKED | a control fails | report it |

## Controls (each must pass)
* C1 (decomposition): `a_k^2 + c_k^2 = |e_k|^2` for every step, within 1e-9 m^2.
* C2 (reuse): the same code reproduces H-ST-STATEPART-1's T6 S (+6.560164 m) within 1e-9 m.
* C3 (synthetic): a straight reference with `cl` shifted 2.0 m along it reads along 2.0 / cross 0.0; shifted 2.0 m sideways reads
  along 0.0 / cross 2.0 (each within 1e-9).
* C4: excluded windows (no valid tangent) are at most 2 % of the 2,542.

## Scope
T1-kin, logged frames; no T2 claim. Names nothing about the pose part.
