# PREREG: does the model's own state carry the carried offset? (H-ST-OFFSETREPR-1; MM, 2026-12-03 ~20:05Z)

Status: FROZEN before any feature is extracted from any model. Zero training, CPU only. It runs now on T6_s0 and T6_s1. The same
instrument with the same bars runs on T7_s0 and T7_s1 once they exist; that run is the step the recov_v1 card
(`PREREG_RECOV_V1.md`) names under RECOV-NO-GAIN.

## Why
* `H-ST-OFFSETOBS-1` (OFFSET-RECOVERABLE, `RESULT_OFFSET_PROBE.json`) showed that ORACLE odometry over T6's 16-frame window
  recovers the carried offset at t0: heading R2 0.767, lateral 0.480, along 0.890. It said nothing about the model.
* recov_v1 teaches the model to plan back from its own pose. That helps only if the model's state at t0 carries the offset,
  or training makes it carry it. This probe measures that directly, so a recov_v1 NO-GAIN can be split into "the state is
  blind to the offset" and "the state carries it, and the policy does not use it".

## Object
* Aged T1-kin runs of T6_s0 and T6_s1 (later T7_sK): their argv of record, grid_p30 (2,542 windows over 141 clips across
  the two seeds, as in `H-ST-OFFSETOBS-1`), tier T1-kin/hb0.2, readout K, CPU.
* **Features:** the tensor the planner / readout head consumes at the first scored step t0 of each window, i.e. at the
  final pre-roll re-base of the model kind. The build names it by file:line in the model source and records its shape.
  * If the head reads several tensors, the build records each, and the primary is their concatenation.
  * Reduction: PCA to 64 components, fit inside each training fold only, never on the held-out fold.
* **Targets:** `e_x`, `e_y` and `e_psi`, the carried offset at t0, defined exactly as in `PREREG_OFFSET_PROBE.md` (own minus
  logged, in the logged t0 frame). They come from the same replay that extracts the features.

## Estimator
* Out-of-fold R2 with HistGradientBoostingRegressor, the hyperparameters of `H-ST-OFFSETOBS-1` (max_iter 300, lr 0.05,
  max_leaf_nodes 31, min_samples_leaf 20, random_state 0).
* Folds: 5-fold GroupKFold by clip.
* Interval: episode-cluster bootstrap over clips, B 2000, seed 0.
* Beside, which names nothing: Ridge on the same PCA-64 features.
* **Primary M** = heading `e_psi` R2, the same primary as `H-ST-OFFSETOBS-1`.

## Controls (all must pass, else BLOCKED)
* **C1, shuffled:** targets permuted across clips within each fold. The upper CI of R2 must be at most 0.05.
* **C2, planted:** `e_psi` z-scored and added to one feature column before the PCA. R2 must be at least 0.90.
* **C3, identity:** the replay's targets must agree with the banked `REC_T6_sK.npz` of `H-ST-OFFSETOBS-1`: the same window
  keys, Pearson at least 0.999 per target.
* **C4, constant features:** all features set to 0. R2 must be at most 0.01 on each target.

## Names (on M; a name needs M's lower CI above C1's upper CI)
| name | condition | meaning for recov_v1 |
|---|---|---|
| **REPR-CARRIES** | M >= 0.50 | the state carries the heading offset; a recov_v1 NO-GAIN would then be a policy or label problem, not perception |
| **REPR-PARTIAL** | 0.20 <= M < 0.50 | partly carried; read with T7's value |
| **REPR-BLIND** | M < 0.20 | the state does not carry it; recov_v1 must also induce it, and T7's value tells whether it did |
| **BLOCKED** | a control fails | report the failing control |

Beside: `e_y` and `e_x` R2, and M as a fraction of the oracle's 0.767.

## What each outcome points to (committed now)
* **T6 CARRIES, and T7 reads RECOV-NO-GAIN:** the label did not teach the policy to act on a signal the state already holds.
  The next levers are the label dose or the label horizon. Each is a new arm, so each needs a PI go.
* **T6 BLIND, and T7 BLIND with RECOV-NO-GAIN:** the network does not form the offset from frames plus odometry. The next
  lever is an input that exposes the mismatch, for example the residual between own odometry and frame-estimated motion.
  That is an architecture change, so it is a PI card.
* **T6 BLIND, and T7 CARRIES:** the label induced the representation. Read it with T7's primary.

## Scope (stated now, carried into every report)
T1-kin replays the LOGGED frames, so after the pre-roll the frames do not show the own pose. The offset can be sensed only
as a mismatch between own odometry and the motion the frames show. Neither this probe nor recov_v1 measures recovery under
re-perception (T2, not provisioned). A positive result in either is a T1-kin result.

## Compute
Two CPU replays now (T6_s0 and T6_s1, about 10 min each, memory-gated as in `H-ST-OFFSETOBS-1`), and two more after T7 is
trained. The fits take minutes.
