# PREREG: the speed-recovery label on the deep bank (H-ST-SPEEDDB-1, arms T8_s0 / T8_s1, MM, 2026-12-06)

Written before any T8 training, rollout or statistic. It needs a PI GPU go (`PI_CARD_LONGITUDINAL.md`); until then only the CPU build check runs.

## Why this arm (MEASURED)
* H-ST-STATEPART-4 = **ALONG-REACHABLE**: of T6's aged along state part (+5.90 m), a planner that starts from the model's own speed and
  accelerates no harder than the humans (p0.5/p99.5, -2.64 / +2.74 m/s^2) could remove **+5.10 m [4.40, 5.86]**; its floor is 0.80 m
  [0.45, 1.26]. The model keeps **95 %** of its own speed gap through knots 10-29 (beta 0.946, R2 0.65): it plans at its own speed.
* H-ST-STATEPART-3 = SPEEDLABEL-NO-EFFECT, but speed_v1 (RL) was trained on the ROLLHIST bank, own states at ticks 1 and 2 (2.0 s and
  4.0 s), and read at 6.0 s. T6's bank adds tick 3 (6.0 s) and carries the human label. speed_v1 at the read's own age is untested.

## Arms
`T8_sK` = `T6_sK`'s argv of record with exactly: `--out` -> `runs/T8_sK/train`, and `--dagger-label speed_v1` appended (plus a label-cache
flag only if the build check shows the trainer needs one for this label). Same bank (T6's, ticks 1, 2, 3), dose p 0.1, 3,000 steps, seed,
init, union, gate, readout. Trainer tree: T7's `tree_recov`, ONLY if the build check shows its speed_v1 is RL's label byte for byte;
otherwise BLOCKED until a tree that is. Control: `T6_sK` (banked dumps and replay records).

## Data and instrument
CPU rollouts fresh `RR50E1` and aged `RR50E1P30` for T8_s0/s1 (reader TK16, qmap q50, grid_p30, readout causal_g, replan 10, deadreckon
nav, T6's executor of record), and a CPU replay record per aged run (`next_recov/offset_replay.py`). Own-pose cells by `statepart2.py`,
floor by `statepart4.py`, both unchanged.

## Primary
`D_T8 = mean_w (along_excess_w(T8) - along_excess_w(T6))`, paired by (seed, window), seeds pooled, episode-cluster bootstrap over
episodes, B 2000, rng seed 0, 95 % percentile. Floor `F = |S_along(T6_s0) - S_along(T6_s1)|` = 0.248 m (H-ST-STATEPART-2 per seed).

## Names (fixed now)
| name | condition | meaning |
|---|---|---|
| SPEEDDB-LOWERS | upper CI of D_T8 < -1.0 m, AND D_T8 < -F, AND both per-seed D below 0 | the speed label at the read's age reaches the along part; the route read below says whether the gain can transfer |
| SPEEDDB-NO-EFFECT | the whole CI inside (-1.0, +1.0) m | the label route does not reach the along part even at the read's age; next: a longitudinal target design (card option L2) |
| SPEEDDB-RAISES | lower CI of D_T8 > +1.0 m | the label makes the along part worse |
| UNRESOLVED | otherwise | report D_T8, CI, F and n |
| BLOCKED | a control fails | report it |

## Route read (reported with every name; names nothing)
Per arm, aged windows: pooled least squares of the plan's mean speed over knots 10-29 on v_own (own speed at t0), v_cam (logged speed at
t0, the motion the logged frames show) and v_scene (the human's mean speed over knots 10-29), with episode-cluster bootstrap CIs and the
regressors' correlations; fresh windows beside (there v_own = v_cam). A gain carried by v_cam uses the frame/odometry mismatch, a T1-kin-only
signal (option A of `PI_CARD_AFTER_RECOV.md`), and is not read as transferable driving; a gain carried by v_scene is the scene route.

## Controls (each must pass)
* C1: the read reproduces H-ST-STATEPART-2's T6 S_along exactly.
* C2: both T8 checkpoints load strict into the reader build (0 missing, 0 unexpected).
* C3: replay fidelity per aged run, Pearson >= 0.99, median |d| <= 0.01 m.
* C4: at most 2 % of windows excluded per arm.
* C5, reachability (from the training run's own records): speed_v1 labels replaced > 0 rows at each of ticks 1, 2 and 3; the launch gate's
  G-LIVE PASS; and the build check's zero control (human label: exactly 0 replacements, 0.0 gradient difference).

## Beside (names nothing)
The four families T8 - T6, aged and fresh (s3_engine form, paired, floor = T6 seed spread; STRATEGIC in full); REACH and FLOOR of T8
(statepart4); the cross-track delta; beta per arm.

## Stated guess before data
D_T8 between -1.0 and -2.5 m (HYPOTHESIS).

## Scope and cost (ESTIMATED from T6/T7)
T1-kin/hb0.2, logged frames, no T2 claim. Training 2 x ~17-24 min dev-box GPU under the shared lock; a label cache on CPU if needed; 4 CPU
rollouts (~8-13 min each), 2 CPU replays (~15 min each), the read (~1 min).
