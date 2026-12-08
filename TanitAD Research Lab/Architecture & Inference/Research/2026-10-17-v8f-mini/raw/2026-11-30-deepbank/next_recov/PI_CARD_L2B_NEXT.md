# PI card: the arm after the L2B read, decided before the read (MM, 2026-12-08)

## Where L2B stands (MEASURED, dev box)
* PREREG_L2_B (sha 6244b05c) + AM1 (0563778e) + AM2 (83e8ddc2) frozen before any data; landed a0bdd399.
* G-SUITE on tree_l2b vs tree_recov: 0 regressions (15,994 vs 15,981 tests; the 13 new ones are the head's). G-EVAL and G-CKPT pass.
* GPU smoke L2B_s0 PASS: head zero at step 0 (plan identical, max |diff| 0.0); a 1 m/s offset moves the 6 s point by 6.0 m; y and the
  prior untouched (0.0); last-layer gradient 2.35 with its controls at exactly 0.0; 4 new tensors, none dead; 7,477,152 trainable.
* Training of L2B_s0/s1 (3,000 steps each, from T6's argv) follows the mint. The read starts by itself after both arms finish.

## Why ask now
Each of the four names already has a committed next arm (PREREG_L2_B, committed meaning). None of them is inside the L2 go. Asking now
means the next arm can start when the read ends, instead of waiting for a reply.

| name the read gives | committed next arm | arms, cost (ESTIMATED from T9 and L2B: ~20-22 min per 3,000-step arm) |
|---|---|---|
| B-LOWERS | B-v: the same head reading only the scene tokens (vision only), as the admissibility check against the band | 2 arms, ~0.75 dev-box GPU-h + CPU read |
| B-NO-EFFECT | B-a: a constant-acceleration form, plan x += dv_hat t + 0.5 a_hat t^2 (one extra output) | 2 arms, ~0.75 GPU-h + CPU read |
| B-RAISES | B-a, as above | same |
| UNRESOLVED | a third seed: T6_s2 (control) + L2B_s2 | 2 arms, ~0.75 GPU-h + CPU read |

Disclosure for B-a: unlike B-h's linear term, 0.5 a t^2 has a non-zero second difference, so the existing acceleration term (w_acc 49.7)
sees and penalises it. Its prereg states this and reads acc beside the primary.

Each arm gets its own prereg (frozen before data), a launch-gate PASS and the same four-family read. Nothing new is bought: dev box only.

## The question
Pre-approve the committed next arm for whichever name the L2B read gives (2 arms, ~0.75 dev-box GPU-h)?

## PI answer, 2026-12-08T21:35:43Z (MM stamp)

"Yes, pre-approve." The committed next arm for whichever name the L2B read gives is pre-approved: B-LOWERS -> fresh guard + B-v; B-NO-EFFECT or B-RAISES -> B-a (constant-accel form); UNRESOLVED -> third seed. Each 2 arms, ~0.75 dev-box GPU-h, after its own frozen prereg and a launch-gate PASS.
