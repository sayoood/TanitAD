# PREREG: oracle ceiling of the B-s lever on the aged along excess (H-ST-CEIL-BS-1, post-hoc, banked dumps only)

Written after reading code only (no oracle number exists yet). Question: if the along head were perfect at each aged window, would the primary D clear the 1.0 m bar?

## Code facts read first (file:line, tree_bs = F:/TanitAD-scratch/rollhist/deepbank/tree_bs/stack)
* How BS applies dv_hat: `tanitad/models/v8f_mini.py:988-993` `_along_shift`: shift = (dv_hat * t60, 0), t60 = 0.1..6.0 s on the 60-grid, along axis = x of the ego frame at NOW; added at `v8f_mini.py:1018-1020` (`plan = plan + self._along_shift(h)`) after the prior and O's residual. Linear in t through the origin.
* Label: `scripts/v8f_mini_train.py:1849-1853` dv_tgt = LOGGED speed at NOW minus the window's OWN speed = -dv of the read.
* Dumps: per window `cl` (plan, 30 knots, knot k at t = 0.2 (k+1) s), `g` (human future), `ws`, `clip_index`; replay record `REC_<arm>_s<k>.npz` (`own`, `logged` [n,31,4] x,y,yaw,speed, index 30 = NOW). dv = own[:,30,3] - logged[:,30,3] (`statepart2.seed_block2`). Per-window dv_hat is NOT stored (diag/DVHAT_BS_s*.json hold summary statistics over 1080 values only).
* Read statistic: `bs_read.py` (sha256 4f803c0d...7611), blocks `bs_read.blk` -> `statepart2.seed_block2` (sha256 fb6b5290...a8ad; along coordinate a = (cl - ref) . tangent(ref), ref = human future carried to the own pose, `statepart.ref_track`), ex_a = mean_{k 10..29} |a_k| (aged) - same on the fresh window; D = `bs_read.delta` (paired by (seed, window), valid in both, episode-cluster bootstrap `statepart.boot_mean`, B 2000, rng 0, 141 episodes, seeds pooled). `statepart.py` sha256 61c036dc...81db. The new code IMPORTS these functions unchanged.

## Oracle (the form)
For each aged window w and knot k (10..29, t_k = 0.2 (k+1) s): a'_k = a_k + g * dv_tgt_w * t_k, dv_tgt_w = -(own speed - logged speed at NOW). The cross coordinate and the fresh partner are unchanged. This is BS's own form (dv_hat * t) with dv_hat replaced by g * dv_tgt, with ONE stated difference: BS's shift lies along the ego-frame x at NOW, the read's along axis is the tangent of the reference track; the oracle is applied in the read's own along coordinate (so a perfect head moves the read's a_k by exactly g dv_tgt t_k). The ego-frame form is NOT computed (UNVERIFIED how much it differs; both axes agree at the window start and drift apart with the path curvature).
* g in {0.25, 0.5, 1.0}, applied to T9r's banked plans (T9r has no head). Beside: the same oracle applied to BS's banked plans WITHOUT removing BS's own dv_hat (it is not in the dumps, so removal is UNVERIFIED / not possible on banked data); its error is bounded by BS's own head size (median |dv_hat| 0.193 / 0.049 m/s, read from RESULT_BS.json).

## Primary
D_ceil = mean_w (excess(T9r + oracle g 1.0) - excess(T9r)), same pairing, estimator and resamples as the read (141 episodes, B 2000, rng 0, seeds pooled).
Names (CI = 95 % percentile): CEIL-CLEARS if the upper CI < -1.0 m; CEIL-SHORT if the lower CI > -1.0 m; CEIL-STRADDLES otherwise; BLOCKED if a control fails.
Meaning committed: CEIL-CLEARS: a perfect head could clear the bar, the head's quality (r 0.143 / 0.036) is the gap and W 4.0 / all windows are worth a card; CEIL-SHORT: even a perfect head cannot clear the bar, a larger W cannot and the card says so; CEIL-STRADDLES: the ceiling is not separated from the bar, W 4.0 is not supported by this read.

## Beside (names nothing)
g 0.25 / 0.5 / 1.0 curve (D, CI, per seed); the share of the T9r mean excess the oracle removes (-D_ceil / mean T9r excess); the regression of the signed along error on dv * t_k after the oracle (beta, intercept, R2 via `statepart2.r2`) to read what the intercept (about -2 m) means for the remainder; the BS-plan oracle (D vs BS and vs T9r); the head-needed fraction: g at which D crosses -1.0 m by interpolation of the three points (information only).

## Tier stamp
T1-kin aged P30 dumps, post-hoc per-window plan edit, pre-roll held fixed: NOT a rollout; an upper bound for a head that is perfect at the window, with no effect of the head on the pre-roll. Evidence class: MEASURED, this script (CPU). The interval answers the EPISODE question only (H-ESTIM-SEED-1); it says nothing about training or inference variance.

## Controls (any failure = BLOCKED)
* C0: g = 0 reproduces the read's T9r per-seed mean along excess 5.4774 / 5.2405 m (`RESULT_BS.json` beside_names_nothing.T9r_seed_spread) and D_T9r - T6 per seed -0.5472 / -0.5363 m (RESULT_BS.json controls.C1) to 4 dp, plus exact (< 1e-9) identity of the edited excess to the read's excess.
* C1: a sign-flipped oracle (g = -1.0) must RAISE the excess: D > 0 with lower CI > 0.
* C2: a mutant that drops t_k (adds g dv_tgt, constant in k) must move D_ceil by more than 0.05 m.
* C3: the window set equals the read's: 1254 valid paired windows per seed, 141 episodes, and the window keys / valid masks of the oracle blocks equal T9r's.

## Stated guess before data (HYPOTHESIS)
D_ceil(g 1.0) between -3.5 and -1.5 m, so CEIL-CLEARS; the oracle removes about 35-60 % of the T9r excess, and a remainder of at least 2 m stays (the intercept), because the oracle cannot touch the constant part of the offset. The g 0.5 point lands near -1.2 m; the g 0.25 point near -0.6 m.
