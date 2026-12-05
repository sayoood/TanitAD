# AMENDMENT 1 to PREREG_REPR_PROBE.md (MM, 2026-12-03 ~20:50Z)

Card: `next_recov/PREREG_REPR_PROBE.md`, sha256 400b16da3a3e5b35..., landed in 285d8a03.
Written before any real replay ran. Only a 27-window smoke of T6_s0 exists, and its features have met no target in a fit.
Synthetic self-tests are instrument checks and do not count as data.

## 1. Fit per network, score pooled (changes the primary's estimator, not its target or bars)
The card pooled T6_s0's and T6_s1's features in one regressor. They are two separately trained networks with unrelated
latent bases, so one regressor across them mixes two coordinate systems. The build agent flagged this.

The primary M is now computed as follows:
* **Per network:** for each seed separately, PCA-64 and the GBM are fit inside a 5-fold GroupKFold by clip over that seed's
  windows, giving out-of-fold predictions for every window of that seed.
* **Pooled scoring:** the out-of-fold predictions of both seeds are concatenated, and R2 is computed on the pooled set.
* **Interval:** the episode-cluster bootstrap resamples CLIPS (B 2000, seed 0). A drawn clip brings all of its windows from
  both seeds.
* Controls C1, C2 and C4 are computed the same way: per network, then scored pooled. C3 is unchanged.
* Beside, which names nothing:
  * the per-seed R2 of each target, with intervals;
  * the old single-regressor pooled fit.

If the two seeds' R2 point values fall on different sides of a name boundary, the read says so beside the name.

## 2. One case the card left open
When M >= 0.20 but M's lower CI is not above C1's upper CI, the name is **REPR-UNRESOLVED**: not separated from the
shuffled control. For the outcome map it counts as REPR-BLIND, and every report states that it is unresolved.

## 3. C2 placement (made explicit, unchanged in intent)
The planted `e_psi` (z-scored) goes into the single feature column with the largest standard deviation, per network,
before that network's PCA.
