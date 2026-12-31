# PREREG: L2 B-s at W 4.0, a stronger push on the along head's own loss (H-ST-BS4-1, MM, frozen 2026-12-12)

Frozen before any W 4.0 training, smoke, rollout, replay or statistic. PI go 2026-12-12 ("B-s at W 4.0") on
`next_recov/PI_CARD_BS_AFTER.md`, option 1. Base design: `PREREG_L2_BS.md` (sha256 da9f8c0d...) with `PREREG_L2_BS_AM1.md`
(sha256 22fa0c27...). Everything not listed under "Changes" is theirs, word for word: mechanism, tree, control side, estimator,
along excess, controls, blind reads, beside reads.

## Why (MEASURED; register row H-ST-BS-1)
* B-s at W 1.0: D_S -0.363 m [-0.521, -0.194], seeds -0.467 / -0.260 => S-NO-EFFECT; r 0.143 / 0.036 => HEAD-PARTIAL.
* Ceiling (`next_recov/ceil/RESULT_CEIL_BS.json`, post-hoc plan edit, not a rollout): a speed shift right at every window lowers the
  excess by 4.356 m at g 1.0 and by 1.506 m at g 0.25. The lever has room; the head does not say the gap.
* Training side at W 1.0: `along_sup`, mean of the first 15 against the last 15 log lines, 1.067 -> 0.899 (s0) and 0.951 -> 0.959
  (s1). The head hardly fits its target even on training rows. Single log lines are noisy (0.26 to 2.50), so two end points say
  nothing. The gradient is clipped at norm 1.0 while the logged norms are 12 to 15, so a larger W raises the term's share of a
  clipped step; it does not lengthen the step.
Question: does four times the weight make the head say the gap, and does the aged along excess then fall past 1.0 m?

## Arms
`BS4_sK` (K = 0, 1) = `BS_sK`'s argv of record with exactly two changes: `--out` -> `C:/Users/Admin/lever3/runs/BS4_sK/train` and
`--w-along-sup 1.0` -> `--w-along-sup 4.0`. Same init, 3,000 steps, dose 0.5, bank, seed, swap windows. Tree `tree_bs`, unchanged,
manifest `b9ea204628c3ad57...`. Control T9r, reused, block sha256 `8d1ea6586afa851e...` (EQUAL on 2026-12-12 after the restart).

## Primary
`D_S4 = mean_w (along_excess_w(BS4) - along_excess_w(T9r))`, same statistic, pairing, bootstrap (141 episodes, B 2000, rng 0), tier
(T1-kin/hb0.2, aged P30, readout K), bar 1.0 m and floor F 0.248 m as PREREG_L2_BS.
| name | condition |
|---|---|
| S-LOWERS | upper CI < -1.0 m, AND D_S4 < -F, AND both per-seed D below 0 |
| S-NO-EFFECT | the whole CI inside (-1.0, +1.0) m |
| S-RAISES | lower CI > +1.0 m |
| UNRESOLVED | otherwise |
| BLOCKED | a control fails |

## Secondary
r and the head names HEAD-SPEAKS (>= 0.25 both) / HEAD-SILENT (< 0.05 both) / HEAD-PARTIAL, exactly as PREREG_L2_BS.

## Controls
P0, C1-C5 of PREREG_L2_BS with BS4 in place of BS and W 4.0 in C3 and C5. A failure makes the name BLOCKED.

## Beside (reported with every name, never decisive)
All of PREREG_L2_BS's beside reads for BS4 - T9r (four families aged and fresh, STRATEGIC in full, the fresh guard, beta, BS4 - T6,
BS4 - BHD, sign of mean dv_hat, trunk cost), plus:
* **BS4 - BS** on the along excess and the four families, the weight's own effect; BS files frozen in
  `next_recov/l2/BS_BLOCK_MANIFEST.json`.
* **Head fit on training rows**, one script for BS and BS4 alike, CPU, no optimiser step: at least 1,000 rows per seed from the
  arm's own loader with every row swapped (p 1.0), the checkpoint's dv_hat against dv_tgt: slope through the origin `g_fit`, Pearson,
  and skill = 1 - mean smooth_l1(dv_hat, dv_tgt) / mean smooth_l1(0, dv_tgt). It separates "the head cannot fit" from "it fits but
  does not carry over to the aged windows". Control: dv_hat replaced by 0 must read skill exactly 0.0; by dv_tgt exactly 1.0.
* The same three numbers on the aged evaluation windows, if a window's dv_hat can be paired with its own dv; if not, it is
  reported as not computed, with the reason.

## Meaning (committed)
| primary | head | next |
|---|---|---|
| S-LOWERS | SPEAKS or PARTIAL | the lever is found: blind reads, fresh guard; then a third seed and the head-only (`h.detach`) arm (PI go) |
| S-LOWERS | HEAD-SILENT | the trunk change carries it: the head-only arm (PI go) |
| S-NO-EFFECT | HEAD-SPEAKS | the head says a gap of the right size but not the right one per window: no larger W; next, what the head reads (PI card) |
| S-NO-EFFECT | SILENT or PARTIAL | the weight is not the limit: no larger W; next, give the head an input that carries the gap, checked first by a held-out probe on CPU (PI card) |
| S-RAISES | any | report with the fresh guard; W 1.0 stays the best B-s |
| UNRESOLVED | any | a third seed for BS4 and T9 (PI go) |
| BLOCKED | - | fix the failed control and re-read; no new training |
A fresh-guard cell separated worse is reported beside any name and bars a proposal to adopt BS4 until it is explained.

## Stated guess (HYPOTHESIS, written now)
HEAD-PARTIAL (r 0.1 to 0.3 on s0, below 0.25 on s1), D_S4 between -0.9 and -0.3 m, so S-NO-EFFECT is the most likely name; the
training fit stays weak (skill below 0.3). Reason: at W 1.0 the loss hardly fell on training rows.

## Cost (ESTIMATED from B-s)
Dev-box GPU about 0.7 h (2 smokes, 2 arms). CPU read about 1.5 h of work plus memory waits.

## Changes from PREREG_L2_BS
1. `--w-along-sup` 4.0 instead of 1.0; arm names BS4_sK. 2. Two beside reads added (BS4 - BS, head fit). 3. The meaning table closes
the weight route on S-NO-EFFECT. 4. G-SUITE's record is carried over, because it is bound to the tree manifest and the tree is
unchanged; G-EVAL and G-CKPT are run again on the BS4 argv, and both smokes, both dry mints and both real mints are new.
