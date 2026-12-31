# PREREG: does the model's own state carry the carried offset? Linear probe (H-ST-OFFSETREPR-2; MM, 2026-12-04 ~01:35Z)

Status: FROZEN before this card's estimator has seen any real feature. Zero training, CPU only.

## Seen before writing (disclosed)
This card was written AFTER the T6 read of `PREREG_REPR_PROBE.md` (H-ST-OFFSETREPR-1, with AM1). That card's T6 result stands as written: **BLOCKED**, because its
control C2 (planted) read 0.821 against a bar of 0.90 (`repr/RESULT_REPR_PROBE_T6.json`).
* Seen, from that card's T6 read: its beside values. HGB `e_psi` R2 -0.096 [-0.280, +0.002], `e_y` -0.058, `e_x` -0.033. Ridge with a fixed alpha 1.0 on PCA-64:
  `e_psi` -0.257, `e_y` -0.214, `e_x` -0.012. Both seeds on the BLIND side.
* Seen, from the post-hoc C2 diagnosis (`repr/diag_c2.py`, `diag_c2.json`; it names nothing):
  * PCA-64 keeps 99.8 % of the feature variance, and all of the planted column's variance.
  * HGB recovers the planted signal at only 0.889 pooled (0.930 / 0.847), even when the planted column is REPLACED by z and no PCA is applied.
  * Reading: the shortfall is the tree regressor, not the reduction. Trees cannot extrapolate, and on held-out clips the heavy tails of this target carry much
    of R2.
* NOT seen: any value of this card's primary estimator (Ridge with alpha chosen by inner CV) or of its control C5 on real features, and any T7 feature.
  * The T7 read under this card is therefore the clean test.
  * The T6 read under this card is a read on data whose other values were seen. Every report states that.

## Object (unchanged from H-ST-OFFSETREPR-1)
* The aged T1-kin runs of T6_s0/s1 (later T7_s0/s1), each run with its argv of record.
* grid_p30, 2,542 windows over 141 clips. Tier T1-kin/hb0.2, readout K, CPU.
* Features: the input of `V8FMini.head_o` at t0, `read_o(cond, sc, pad).flatten(1)`, 1,024 dims (`v8f_mini.py:990-992`). They come from the same replays,
  `repr/REPR_<arm>_sK.npz`, with no new replay for T6.
* Targets: `e_x`, `e_y` and `e_psi` at t0, as in `PREREG_OFFSET_PROBE.md`.

## Primary estimator: a linear probe
* Fit per network, then scored pooled (as AM1 of the first card).
* Per network, inside a 5-fold GroupKFold by clip:
  * PCA-64, fit on the training fold only;
  * StandardScaler;
  * Ridge, with alpha chosen on the training fold alone by an inner 5-fold GroupKFold by clip. The grid is {1e-2, 1e-1, 1, 10, 100, 1e3, 1e4}, and the
    alpha with the least inner mean squared error is kept.
* Scoring: the out-of-fold predictions of both networks are concatenated, and R2 is computed on the pooled set.
* Interval: episode-cluster bootstrap over clips, B 2000, seed 0.
* **M_L** = pooled `e_psi` R2 of this probe.

## Second probe (it cannot name CARRIES; it can only stop a BLIND)
* **M_N** = the first card's HGB, per network on PCA-64, its hyperparameters unchanged.
* It is read with its own shuffled control C1_N.
* Reason: a negative from a linear probe is not a negative about what the state holds (`TRAPS.md`). A BLIND name therefore needs the nonlinear probe to be
  blind too.

## Controls (each must pass, else BLOCKED)
* **C1, shuffled:** targets permuted within each fold, per network, scored pooled. Linear probe: upper CI at most 0.05 on each target. C1_N is the same for
  HGB.
* **C2, planted:** z-scored `e_psi` added to the largest-sd column of each network, before that network's PCA (the first card's form). Linear probe: R2 at
  least 0.90.
* **C3, identity:** as in the first card. T6: targets against the banked `REC_T6_sK.npz`, Pearson at least 0.999. T7: window keys equal to T6's.
* **C4, constant features:** linear probe, R2 at most 0.01 on each target.
* **C5, boundary sensitivity (new):**
  * Plant w = z + n in the same column, where n ~ N(0, 1) is drawn independently (seed 0); the target stays z. The best attainable R2 is then 0.50.
  * Linear probe: the read must fall in [0.40, 0.60].
  * Below the range, the probe would under-read a CARRIES-boundary signal. Above it, the probe reads more than the planted information holds.

## Names (on M_L; a name needs M_L's lower CI above C1's upper CI)
| name | condition | outcome-map meaning |
|---|---|---|
| **REPR-CARRIES** | M_L >= 0.50 | as in the first card |
| **REPR-PARTIAL** | 0.20 <= M_L < 0.50 | as in the first card |
| **REPR-NONLINEAR** | M_L < 0.20, while M_N >= 0.20 with M_N's lower CI above C1_N's upper CI | counts as PARTIAL; the state carries the offset in a form a linear read misses |
| **REPR-BLIND** | M_L < 0.20, and M_N does not meet the NONLINEAR condition | as in the first card |
| **REPR-UNRESOLVED** | M_L >= 0.20, but M_L's lower CI is not above C1's upper CI | counts as BLIND, and every report says unresolved |
| **BLOCKED** | a control fails | report the failing control |

Beside, naming nothing:
* `e_y` and `e_x` for both probes;
* the per-seed values;
* M_L as a fraction of the oracle's 0.767;
* the alpha chosen per fold.

## Outcome map (unchanged from the first card)
* **T6 CARRIES, and T7 reads RECOV-NO-GAIN:** the next lever is the label dose or horizon (PI go).
* **T6 BLIND, and T7 BLIND with RECOV-NO-GAIN:** the next lever is an input that exposes the odometry/frame mismatch. That is an architecture change, so it is a
  PI card.
* **T6 BLIND, and T7 CARRIES:** the label induced the representation.

## Self-tests (before any real read; the code must pass all four)
| synthetic set | must name |
|---|---|
| linear-carries (the offset linear in the latent) | CARRIES |
| the first card's synthetic carries (the offset a nonlinear function of the latent) | anything except BLIND, UNRESOLVED and BLOCKED |
| products only (the offset = a product of two latents, zero linear part) | NONLINEAR |
| blind (targets permuted) | BLIND |

## Runs
* T6 now: the same records, CPU, minutes.
* T7 once trained, from its replays.
* The first card also runs on T7 as written, and its result is reported beside this card's.

## Scope (carried into every report)
T1-kin replays the logged frames. The offset can be sensed only as a mismatch between own odometry and the motion the frames show. There is no T2
(re-perception) claim. A positive result is a T1-kin result.
