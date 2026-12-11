# PREREG: how much of the aged along-track state part could any planner recover from the model's own speed? (H-ST-STATEPART-4, MM, 2026-12-06)

Written after H-ST-STATEPART-3 read SPEEDLABEL-NO-EFFECT (speed_v1, RL - RH, aged along state part D -0.04 m [-0.12, +0.03]) and before any
statistic below exists. H-ST-STATEPART-2 found the aged along state part of T6 at +5.90 m [5.01, 6.86], following the own-vs-logged speed
gap at t0 (R2 0.51, slope 3.22 m per m/s, intercept ~0, mean absolute gap 1.84 m/s). The reference track of the own-pose cell is the
human future carried to the model's own pose, so it starts at the LOGGED speed while the model starts at its OWN speed. Part of the along
error is therefore forced by the carried speed on any planner with bounded acceleration. This card sizes that forced part (the floor) and
what is left above it (the reachable part), so that the longitudinal PI card asks the right question.

## Data (existing, no rollout)
T6 seeds 0 and 1: aged `RR50E1P30` and fresh `RR50E1` dumps (`deepbank/read/out/t1`), replay records `next_recov/replay/REC_T6_s{0,1}.npz`
(`own`, `logged` [n,31,4] = x, y, yaw, speed; index 30 = t0; `gt` [n,30,2], knot k at t = 0.2 (k+1) s). RH seeds 0 and 1 from
`next_recov/statepart3` beside. Windows, pairing, tangents and exclusions exactly as `statepart2.py` (imported, not edited).

## The floor planner (per aged window, fixed now)
1-D along the reference path. Reference progress `s_ref(t_k)` = cumulative arc length of the reference track (own pose = 0). Plan progress
`s(t)`: s(0) = 0, ds/dt(0) = own speed at t0 (`own[:, 30, 3]`), piecewise-constant acceleration per 0.2 s step within [a_min, a_max],
speed >= 0. Objective: minimise the mean over knots 10..29 of |s(t_k) - s_ref(t_k)| (a linear programme, `scipy.optimize.linprog`, HiGHS).
The floor plan's positions are the reference track evaluated at arc length s(t_k) (extrapolated along the last tangent beyond its end),
and its along error is read with `statepart2.decompose` against the same reference: the identical instrument.
* `a_min`, `a_max` (PRIMARY) = the 0.5th and 99.5th percentiles of the human's longitudinal acceleration over knots 0..29 of the same T6
  windows' `gt` (second difference of cumulative arc length, knot 0 measured from the logged pose at the logged speed), computed by the
  script before the floor and recorded. A planner driving no harder than the humans of these windows.
* Beside (names nothing): the 5th / 95th percentiles; and no bound at all (must read ~0, see C2).

## Primary
Per window `floor_w` = along error of the floor plan (knots 10..29). `REACH_w = (REL_along_aged_w - F_along_fresh_w) - floor_w`, i.e.
the window's along excess (statepart2's S_along summand) minus its floor. `REACH = mean_w REACH_w`, seeds pooled. Interval: episode-cluster
bootstrap over episodes, B 2000, rng seed 0, 95 % percentile. Also reported: `FLOOR = mean_w floor_w` with its interval.

## Names (fixed now)
| name | condition | meaning |
|---|---|---|
| ALONG-REACHABLE | lower CI of REACH >= 1.0 m | a planner starting from the model's own speed, no harder than the humans, could remove REACH metres of along error: the along state part is a speed-recovery capability gap, and the longitudinal PI card is sized by REACH |
| ALONG-FORCED | upper CI of REACH < 1.0 m | the along state part is what the carried speed forces on any such planner: under decision B it is carried state like the pose, and the aged lever target that remains is the cross part |
| UNRESOLVED | otherwise | report REACH, FLOOR, CI and n; no lever named |
| BLOCKED | a control fails | report it |

## Controls (each must pass)
* C1, instrument: the script reproduces H-ST-STATEPART-2's T6 S_along exactly (`statepart2/RESULT_STATEPART2.json`, |diff| <= 1e-9).
* C2, floor identity: with the start speed set to the reference's own initial speed and no acceleration bound, the floor reads <= 0.05 m
  mean (the reference itself is then feasible).
* C3, deliberate regression: with a_min = a_max = 0 the floor plan is constant own speed; its mean along error must equal a closed-form
  constant-speed extrapolation computed separately (|diff| <= 1e-6 m).
* C4, every LP solved (status 0) and every floor plan feasible (start speed, bounds, speed >= 0 within 1e-6); failures count as exclusions,
  at most 2 % of windows.

## Beside (names nothing)
REACH and FLOOR on RH (statepart3 dumps); the signed speed-carry coefficient beta (pooled least squares of the model's signed along error at
knot k on dv * t_k, knots 10..29: 1 = the model keeps its own speed gap, 0 = it recovers at once), T6 and RH; and, if RL's training bank
records own and human speed, the distribution of the own-vs-human speed gap in the states speed_v1 was trained on, against the aged t0
gap distribution (else: reported absent, with the path probed).

## Scope
T1-kin/hb0.2, logged frames, CPU, zero training, minutes. No T2 claim. The floor is the best plan found by the LP under acceleration bounds
only (no jerk bound), so REACH is an upper bound with respect to jerk.
