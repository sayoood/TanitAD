# PREREG_L2_PROBE: does the O head's input already carry the coming speed change?

MM, 2026-12-08, frozen before any probe statistic. Before freezing, the MM read only the banked arrays' keys, shapes and units (means of the logged speed at t0, 11.18 m/s; the logged future x at 6 s, 65.6 m; 141 episodes). No fit, correlation or R² was computed.

## Why
D1 read DOSE-NO-EFFECT (H-ST-DOSE-1, 6c5e21eb), so the committed next lever is L2, a vision-predicted target speed. The source check (`l2/MM_NOTE.md`) shows that the prior's speed carry sits in the kd_x `base` built from logged kin3 outside the model. The candidate build is option B: a vision-only head whose output dv_hat adds dv_hat * t along x after the prior.

B helps only if vision carries the coming speed change. This probe asks the cheapest form of that question on features already banked. No rollout, no GPU, no architecture change.

## Data
`next_recov/repr/REPR_T6_s0.npz` and `REPR_T6_s1.npz`:
- 1271 aged P30 windows each, T6 = the deep-bank base arm, written by `repr_run.py` (H-OFFSETREPR-2).
- `feat` [n, 1024] = h, the input of `V8FMini.head_o` (read_o output, flattened), hooked in the aged replay.
- h includes O's conditioning tokens, so it carries the own state.

## Target and baseline
- Target (primary): `y6 = gt[:, 29, 0] / 6.0 - logged[:, -1, 3]` (m/s). This is the logged driver's mean speed over the next 6 s minus the logged speed now: the speed change a constant-speed carry misses. `gt` is the logged future in the logged ego frame at t0.
- Target (beside, names nothing): `y3 = gt[:, 14, 0] / 3.0 - logged[:, -1, 3]`.
- Kinematic baseline `kin`, built from the OWN track (what the prior sees):
  - own speed now, `own[:, -1, 3]`;
  - own acceleration, `(own[:, -1, 3] - own[:, -2, 3]) / 0.2`;
  - own yaw rate, `wrap(own[:, -1, 2] - own[:, -2, 2]) / 0.2`.

## Estimator
- Per seed:
  - ridge regression with 5-fold GroupKFold by episode (`ci`);
  - inside each training fold, features standardised and alpha chosen by an inner 4-fold GroupKFold over `logspace(-2, 4, 13)`;
  - the test fold is never used to tune.
- Out-of-fold predictions come from two models:
  - (a) `kin` only;
  - (b) `[h, kin]`.
- Statistic: ΔR² = R²_oof(b) − R²_oof(a), per seed. The primary is the mean over the two seeds.
- Interval: paired episode-cluster bootstrap over the 141 episodes, B 2000, rng 0, 95 % percentile. The same resample of episodes is used for both seeds and both models; the OOF predictions are fixed and models are not refit.
- This answers the episode question only (H-ESTIM-SEED-1). Each seed is a separate network; seeds are averaged, never pooled in one regressor.

## Names (fixed now)
| name | condition |
|---|---|
| **VISION-CARRIES** | mean ΔR² lower CI ≥ 0.05, R²_oof(b) ≥ 0.20 (seed mean), and each seed's ΔR² ≥ 0.05 |
| **VISION-BLIND** | mean ΔR² upper CI < 0.02 |
| **UNRESOLVED** | otherwise |
| **BLOCKED** | any control fails |

## Controls (each must pass, else BLOCKED)
- **C1 permuted target.**
  - Procedure: y6 shuffled across episodes, by permuting the episode-to-target-block map with rng 1; same pipeline, model (b).
  - Pass condition: R²_oof ≤ 0.02 for both seeds.
- **C2 positive.**
  - Procedure: model (b) without `kin`, h only, predicting own speed now.
  - Pass condition: R²_oof ≥ 0.90 for both seeds. This works because h carries the ego token, so the probe must read a quantity the network is given.
- **C3 planted.**
  - Procedure: add one column `y6 + N(0, sd(y6))` (rng 2) to h.
  - Pass condition: the planted run must name VISION-CARRIES. This shows the pipeline detects a carried signal at this n.
- **C4 integrity.**
  - All arrays finite.
  - 1271 windows per seed; 141 episodes.
  - The window keys `(ci, t0)` are equal across seeds.

## Meaning (committed)
- **VISION-CARRIES** → the coming speed change is readable at O's input and the plan does not use it. The L2 card builds option B, a separate zero-init head on the same scene read with along supervision. The card says the probe saw O's input, while B's head reads the adapter tokens.
- **VISION-BLIND** → it is not readable at O's input. B as surveyed reads the adapter tokens, which this probe did not see. The next step is the same probe on adapter-token means, which needs a new CPU dump, and the card waits for it.
- **UNRESOLVED** → the card goes with option B and states the probe was inconclusive.
- In every case this names nothing about driving. Tier: T1-kin aged replay features, T6 only.

## Stated guess (HYPOTHESIS)
ΔR² between 0.05 and 0.25, i.e. VISION-CARRIES or UNRESOLVED. The route read found a scene-speed coefficient of 0.30 to 0.43 in the planned speed.
