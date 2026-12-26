# AMENDMENT 1 to PREREG_REPR_PROBE_V2.md (MM, 2026-12-04 ~02:05Z)

Card: `next_recov/PREREG_REPR_PROBE_V2.md`, sha256 c851005995c0b388... It is amended before this card's estimator has seen any real feature: only the four
synthetic self-tests have run (`repr/selftest_v2/SELFTEST_V2_*.json`). The self-tests exist to catch instrument defects, and they caught two.

## 1. C5's target is made independent of the features (the bar is unchanged)
* **Self-test finding.** On the synthetic sets where the features carry the offset, C5 read 0.923 (linear set) and 0.797 (the first card's carrying set),
  far above its 0.50 ceiling, so both sets were BLOCKED. Cause: C5's target was z (the z-scored `e_psi`). The probe then reads z from the features' own
  carriage as well as from the planted column. The 0.50 ceiling holds only when the features do not carry the target.
* **Change.** u = z permuted across windows within each network (seed 0), so u is independent of the features by construction. Plant w = u + n, with n ~ N(0, 1)
  drawn as before, in the same column; the target is u. The best attainable R2 is 0.50. The bar stays at [0.40, 0.60].
* C2 keeps the first card's form (target z, lower bar only). A signal the features already carry can only raise C2, never make it pass falsely low.

## 2. The NONLINEAR self-test set
* **Self-test finding.** The products set (e_psi = 4 Z1 Z2, where the latents enter the features through a random basis with 24 equal-variance directions)
  named REPR-BLIND: M_N 0.052. The second probe (HGB on PCA-64, about 1,271 rows per network) cannot learn a product of two latents spread over 24
  rotated components.
  * This is a real insensitivity of the second probe and is recorded as one. A state that held the offset only in such a form would read BLIND here.
  * The set therefore tests the probe's capacity, not the naming route.
* **Change.** The NONLINEAR route is tested on a new set, `even`: latent 0 has sd 3, so the first principal component follows it, and
  e_psi = 6 (|Z0| - E|Z0|) + N(0, 2). The linear part is zero and a tree can learn it. It must name REPR-NONLINEAR.
* The products set is kept and reported beside. It names nothing and carries no requirement.

## Self-test table after this amendment
| set | must name |
|---|---|
| linear | CARRIES |
| carries (the first card's) | anything except BLIND, UNRESOLVED and BLOCKED |
| even | NONLINEAR |
| blind | BLIND |
| products | beside only (recorded: the second probe's known insensitivity) |
