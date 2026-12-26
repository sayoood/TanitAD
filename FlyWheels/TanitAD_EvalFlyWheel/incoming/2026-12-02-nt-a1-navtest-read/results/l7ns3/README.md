# L7-NS-3 READ — PARTIAL (all controls PASS): the train-bank re-ranker re-ranks across pool logs a little, below the bar on one seed

Prereg: `../../l7ns3/PREREG_L7NS3_BANKCV.md`, sealed sha256 653adb11 at 2026-12-04 10:54:24Z, before any cross-validated fit existed.
Code: `../../l7ns3/code/l7ns3_bankcv.py` (L7-NS-2's loader, 407 features, HGB fit and L7-NS-0's pick rule, unchanged). Run: dev box CPU, 782 s.
Question: does L7-NS-2's 407-feature HGB scorer re-rank A1's fan on bank LOGS it was not fitted on, inside A1's own pool? It separates
"the scorer family cannot re-rank across logs at all" (R-A) from "it can, and only the transfer to the selection sample fails" (R-B).

Tier: T1-family NAVSIM v1.1 PDMS, non-reactive open loop, on navtrain TRAIN tokens (A1's pool). A diagnostic of the scorer that decides
the next lever, not a driving number. Estimator: log-cluster bootstrap over the 200 bank logs (B 2000, seed 0): it answers "would another
draw of bank LOGS say this" and is blind to training, inference and bank-draw variance (H-ESTIM-SEED-1). One inference seed (s0): the bank
holds s0 fans only.

## Outcome — PARTIAL (`L7NS3_VERDICT.json`)

5 folds by log (40 logs, 1,000 tokens each); G_cv = mean(PDMS(out-of-fold pick) - PDMS(A1's own pick)) x 100 over all 5,000 tokens.

| training seed | G_cv (PDMS x100) | 95 % CI | captured share G / H | picks changed |
|---|---|---|---|---|
| 0 | +1.193 | [+0.634, +1.728] | 0.092 | 0.768 |
| 1 | +0.803 | [+0.164, +1.399] | 0.062 | 0.784 |

H on the bank 13.02, A1's own PDMS 85.98. F_train 0.391. IN-POOL TRANSFER needs both seeds >= 1.0, both lower bounds > 0 and
min G_cv > 2 x F_train: the bounds and the floor hold, but seed 1 is 0.803 < 1.0. NO TRANSFER needs both < 0.5 or any <= 0: neither.
So PARTIAL.

Controls (all PASS): F1 fold disjointness (200 logs, each in one fold, 40 per fold), C1 identity (pick = own gives G 0.0 exactly),
MUT deliberate regression (target permuted across rows: G -45.55 [-47.58, -43.57], picks changed 0.992), INPUT identity (5,000 tokens,
200 logs; bank fan md5 0009390a, q md5 9879458e).

Four families: UNAVAILABLE here (n 5,000), by the prereg (sec. 5): the out-of-fold picks are on A1's training tokens and decide only
the next lever. No family number is claimed.

## Reading and next lever (committed consequence, prereg sec. 3)

The scorer does re-rank across pool logs: both seeds' intervals are above 0, about 6-9 % of H, the same size as L7-NS-1's sample-CV
scorer (7-14 % of H). It does not reach 1.0 on both seeds, and L7-NS-2 showed the same scorer does not transfer to the selection sample.
Neither R-A nor R-B is established. **Per the sealed consequence: no navtest read; the next lever is TRAINING the selection head with the
PDMS target (an A1 fine-tune), which needs a PI go for architecture and compute.** The zero-training re-ranker line (L7-NS-0 FAIL, L7-NS-1
WEAK, L7-NS-2 FAIL, L7-NS-3 PARTIAL) gives at most ~1 PDMS in-distribution.
