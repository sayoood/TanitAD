# PREREG: can the model sense its carried offset on T1-kin? (H-ST-OFFSETOBS-1, MM, 2026-12-03)

Written after the DEEPBANK read and before any replay or probe statistic exists.

## Why

DEEPBANK named `DEEPBANK-NO-GAIN` on 2026-12-03 00:23Z (`read/NAMES.json`): aged T6 minus D3K `TACTICAL:ade_tac_m` was
D -0.031 m, interval [-0.187, +0.135], F 0.701, with both seeds below 0. The card's next lever is the recovery label
`H-ST-RECOVERYLABEL-1`. `NEXT_LEVER_NOTE.md` found, in source, that the offset this label would correct (own pose minus
logged pose when scoring starts) reaches no model input, except as a mismatch between the model's own motion and the motion
the logged frames show inside its history window. This probe decides, with zero training, whether a recovery label can work
on this tier at all.

## Facts that fix the design (source, MM read 2026-12-03)

* History: T6 builds `hmax = 16` frames (`C:/Users/Admin/lever3/runs/T6_s0/train/summary.json`). The pre-roll is 30 steps
  (6 s). So the model's inputs cover the last 15 steps of the 30 in which the offset builds up.
* Nav: a 3-way token, `d_next / 100` and a valid flag (`stack/tanitad/data/v8f_mini_data.py:222-223`). On T1-kin the
  progress channel is dead-reckoned from own motion (`stack/scripts/v8f_t1_eval.py:216-220`). It carries no lateral geometry.
* Camera features stay logged (`v8f_t1_eval.py:5-14`). Own kinematics come from the own track (`v8f_t1_eval.py:203-215`).
* Already seen before this was written: the summary statistics of the banked offsets (`preroll_log_*.json`,
  `offsets_at_t0`: model dpos mean 6.57 m, median 4.87 m on T6_s0). These are statistics of the target only, with no
  feature, fit or R² attached.

## Data

The banked aged runs `I10T6_RR50E1P30_s0` and `_s1` are re-run on CPU with their argv of record
(`read/work/stage/<run>/argv.txt`). Only `--out-dir` and the dump and log paths change, and they point into scratch. The
wrapper `next_recov/offset_replay.py` imports the reader build unchanged and adds one recording after the final
pre-roll re-base of the model kind. For each window it records:
* the own track and the logged track at steps t0-30 ... t0 (x, y, psi, v);
* the logged 30-step future in the logged t0 frame (`gt[t0]`);
* the runner's own `pre_offsets` values.

The windows are the 1,271 of `grid_p30` per seed, 2,542 in all, over 141 episodes.

## Targets

Own pose minus logged pose at t0, in the logged ego frame at t0:
* along `e_x` (m);
* lateral `e_y` (m);
* heading `e_psi` (deg, wrapped).

## Features (an oracle: a perceiver with perfect odometry, so a generous upper bound)

* `F_win` (primary). Over the 15 steps of the history window (knots t0-15 ... t0):
  * own per-step increments in the own body frame (dx, dy, dpsi) and own speed;
  * logged per-step increments in the logged body frame (dx, dy, dpsi) and logged speed;
  * the own and the logged pose at t0 relative to their own pose at t0-15, each integrated over the window;
  * `D_15`, the offset accrued inside the window: own minus logged at t0, as if the two had been aligned at t0-15. This is
    what perfect odometry of both motions over the window gives;
  * the logged 30-knot future in the logged t0 frame, standing in for the road ahead that the frames show.
* `F_scene` (beside): the logged parts of `F_win` only.
* `F_all30` (positive control): the same construction over all 30 pre-roll steps, plus the logged future. Own and logged
  start aligned at t0-30, so `D_30` equals the target. This control checks the plumbing, the folds and the regressor end
  to end, with the information known to be present.
* Beside, which names nothing: `R2(D_15)`, the share of target variance that `D_15` explains with no fit.

## Estimator

* Regressor: `sklearn` `HistGradientBoostingRegressor`, one fit per target, with fixed hyperparameters: `max_iter 300`,
  `learning_rate 0.05`, `max_leaf_nodes 31`, `min_samples_leaf 20`, `random_state 0`.
* Validation: 5-fold `GroupKFold` grouped by clip (episode), seeds pooled. `R2 = 1 - SSE/SST` on the out-of-fold
  predictions.
* Beside: `Ridge(alpha=1.0)` on standardised features, which names nothing.
* Interval: an episode-cluster bootstrap of the out-of-fold R², B 2000, rng seed 0, 95 % percentile.

## Controls (each must pass, else the name is BLOCKED and the failing control is reported)

* **C1, alignment identity.** The position norm and the absolute heading offset recomputed from the recorded tracks equal
  the runner's own `pre_offsets` values: max |d dpos| <= 1e-6 m and max |d dpsi| <= 1e-6 deg.
* **C2, replay fidelity.** Replay `dpos` against banked `dpos` (`preroll_offsets_<run>.npz`, model kind, same ci and t0):
  Pearson >= 0.99 and median |d| <= 0.01 m. The banked runs were also CPU runs, but thread drift is allowed.
* **C3, positive control (the information is present).** `F_all30` gives R² >= 0.90 for `e_y` and for `e_psi`.
* **C4, shuffled control.** Each target is permuted across windows (rng seed 0), with the same folds. `F_win` must then
  give an R² upper CI <= 0.05.
* **C5, planted control.** A target built from the window alone, the sum over the 15 window steps of own dpsi minus logged
  dpsi, gives R² >= 0.90 with `F_win`.

## Name

The name is read on `e_y` and `e_psi`, the parts a recovery label steers. `e_x` is reported beside. Let M be the larger
of the two out-of-fold R² values with `F_win`.

| name | condition | next |
|---|---|---|
| **OFFSET-RECOVERABLE** | M >= 0.50, and its lower CI is above C4's upper CI | port the label route (`agent/v8f-rollhist-cdb-20261120`, cf27dbb7..4097a89e) and pre-register `recov_v1`. Training needs a PI go (about 2 x 0.45 GPU-h, dev box). |
| **OFFSET-PARTIAL** | 0.20 <= M < 0.50, or M >= 0.50 with the CI condition unmet | to the PI with the ceiling: a label can explain at most M of the offset variance even with perfect perception. The next lever goes to the part of the age cost that is not the offset. |
| **OFFSET-TIER-LIMIT** | M < 0.20 | the pose part is a limit of T1-kin with logged frames. The recovery label is not run. The levers go to the part of the age cost that is not the offset, or to T2 (not provisioned). |
| **BLOCKED** | any control fails | report the failing control. |

⚠ An OFFSET-RECOVERABLE result is necessary and not sufficient: the model sees frames, not oracle odometry.
⚠ An OFFSET-TIER-LIMIT result is a statement about the information in a 16-frame window on this tier. It is not a
statement about the model.

Evidence class of the result: MEASURED (replay records plus this script). Tier: T1-kin/hb0.2, aged P30 grid.
Estimator: out-of-fold R² with an episode-cluster bootstrap.

## Amendment 1 (2026-12-03 ~00:58Z, MM). Written before any probe statistic; the replay records exist and none has been read.

1. **A self-test of the probe script.** `offset_probe.py --selftest visible|hidden` uses synthetic records: 141 clips, 2,538
   windows. In both, own motion is logged motion plus a yaw-rate bias plus small per-step jitter.
   * `visible`: the bias acts over the whole pre-roll, so the window shows it. This must name OFFSET-RECOVERABLE.
   * `hidden`: the bias acts only in the first 15 steps, before the window. This must name OFFSET-TIER-LIMIT.
   * Deliberate regression: `--mutant prewindow` reads rows 0-15 instead of the window. It must turn `hidden` into
     OFFSET-RECOVERABLE.
   * C2 has no banked run in a self-test and is not judged there.
   * Why the jitter: the first self-test, run without it, scored R² 0.23 on a target that was independent by construction.
     Own and logged features then differed only by rounding (6e-14), and that noise depends on the absolute heading, so
     the quantile bins of the boosted trees could read it. Real runs never match exactly, and the jitter reproduces that.
2. **Beside, which names nothing: POSE-ONLY ADE.** For each window, the 30-knot ADE of a planner that perfectly executes
   the human's relative future, started from the carried pose: `mean_k |e_xy + R(e_psi) H_k - H_k|`, with H = `gt[t0]`
   in the logged t0 frame. It is reported as a mean over windows with an episode-cluster bootstrap CI (B 2000), next to
   the aged and fresh T6 tactical levels. It measures how much error the offset alone forces on a perfect relative
   planner.
