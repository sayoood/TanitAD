# L7-NS-2 READ — FAIL (deciding: dev-box evaluation set; all controls PASS)

Prereg: `../../l7ns2/PREREG_L7NS2_TRAINBANK.md`, sealed e8fad612 (sha256 5196a88f), before any train fan existed.
Question: does a scorer fitted on A1's own fans over a navtrain-TRAIN bank (5,000 tokens, 200 logs x 25, seed 0) recover part of
E-NS-HEAD's headroom H on the held-out 2,089-token navtrain selection sample, beating the sample-CV L7-NS-1?

Tier: T1-family NAVSIM v1.1 PDMS, non-reactive open loop, Stage A (selection sample, 30 logs; not navtest).
Estimator: log-cluster bootstrap, B 2000, over the 30 sample logs — it answers "would another draw of logs say this"; it is blind to
A1-training, inference and bank-draw variance (H-ESTIM-SEED-1). One A1 training seed; A1 was chosen on this sample (winner's curse).

## Why the dev-box set decides (K5)

K5 failed as a cross-device identity: the 4060's sample fans vs the pod A5000's differ by median 0.010 m / p99 0.089 m per candidate
endpoint, 0.074 % of candidates > 1 m, 9 / 2,089 picks (`controls/DIAG_K5_distribution.json`); per-token seeds are equal. The sealed rule
then makes the dev-box fans of BOTH seeds, re-scored with a dev-box sample metric cache, the deciding set, and reports both
(`pod_reported/`, REPORTED_NOT_DECIDING_K5_DEVBOX). K6 shows that the dev-box cache + scorer reproduce the pod's per-candidate scores
exactly (max |diff| 0.0). Coverage of the dev-box set: `controls/DEVSAMPLE_coverage.json` (2,089 x 149 x 2 seeds, finite, all cached).

## Outcome — FAIL (`devbox/L7NS2_VERDICT.json`, status DRAWN)

| cell (train, inf) | G (PDMS x100) | 95 % CI | H | picks changed | G2 - G1 vs L7-NS-1 | q-only G |
|---|---|---|---|---|---|---|
| train0_s0 | -0.462 | [-2.001, +0.968] | 9.882 | 0.775 | -1.092 [-2.402, +0.212] | +0.361 |
| train0_s1 | +0.995 | [-0.308, +2.234] | 10.199 | 0.780 | -0.413 [-1.419, +0.480] | +0.687 |
| train1_s0 | -0.187 | [-1.501, +1.066] | 9.882 | 0.775 | -1.052 [-2.444, +0.309] | -0.027 |
| train1_s1 | +0.500 | [-0.561, +1.684] | 10.199 | 0.786 | -0.150 [-1.234, +1.049] | +0.709 |

Floors: F_train 0.275 (s0) / 0.495 (s1); F_inf 1.457 (train 0) / 0.687 (train 1). PASS needs all G >= 1.0, every lower bound > 0 and
G > 2 x floor: none holds; a G <= 0 exists => FAIL. The pod set (reported) agrees: -0.170 / +0.844 / -0.095 / +0.553.

In-sample check: **SHIFT** — bank check subset minus dev-box sample s0: own PDMS -2.82, H +2.37, Spearman +0.02 (bank 86.94 / 12.25 /
0.521 vs sample 89.77 / 9.88 / 0.499).
Learning curve (training seed 0): G(100 %) - G(50 %) = -0.52 (s0) / +0.43 (s1), mean -0.05 < 0.5 => more bank is NOT the lever.

Controls (all PASS): K1 (5,000 / 5,000 bank rows bit-exact vs Thor v2ep), K2 (+ re-check disjoint), K3 (fan + q bit-identical),
K4 (q identity + mutation arm), K5 (routing: this read is the deciding one), K6 (0.0), K7 (5,000 x 149 scored, cache verify ok),
DEVSAMPLE identity (fan md5 per seed), C1 (one_hot(sel_idx) -> G 0 exactly), C1-MUT, C4 names + leak arm (9.88 of H 9.88), C5, Q3.

## The four families (`families/`, training-seed-0 pick minus A1's own, against the human log, dev-box set)

Every computable row is separated WORSE on both inference seeds (paired episode-cluster bootstrap, 30 logs):

| family | metric | s0 | s1 |
|---|---|---|---|
| ADE | ADE / FDE (m) | +0.223 / +0.520 | +0.211 / +0.492 |
| LONGITUDINAL | speed MAE (m/s), along-track (m), accel MAE (m/s2) | +0.142, +0.213, +0.096 | +0.133, +0.205, +0.092 |
| LONGITUDINAL | distance keeping | UNAVAILABLE: no lead-agent track on the NavSim bridge (n 2,089) | same |
| LATERAL | cross-track (m), heading (deg), yaw rate (rad/s), curvature (1/m) | +0.035, +0.446, +0.0082, +0.0039 | +0.030, +0.423, +0.0075, +0.0037 |
| TACTICAL | lateral / longitudinal decision correct (pp) | -1.4 / -6.6 | -1.2 / -7.0 |
| STRATEGIC | — | UNAVAILABLE: no strategic output on the NavSim bridge (n 2,089) | same |

## Reading and next lever

The scorer fitted on the 5,000-token train bank does not transfer to the held-out sample, and doubling the bank does not help
(learning curve -0.05). This eliminates the train-bank re-ranker at this scale on this sample (after L7-NS-0 FAIL and L7-NS-1 WEAK).

**CORRECTED 2026-12-04 (`RETRACTION_LOG.md` R-L7NS2-SHIFTDIR-1).** The first version of this section read the SHIFT as in-sample
overfitting and named only the learning-curve clause of sealed sec. 8. Both were wrong:
* The SHIFT does not point the way memorization would. On its own training tokens A1's own pick scores 2.82 points LOWER (unpaired
  log-cluster bootstrap [-5.44, -0.21]); its within-token ranking is only +0.022 better ([-0.0005, +0.044]); H +2.37 is not separated
  ([-0.18, +4.89]). Winner's curse on the sample (A1 was chosen on it, which inflates its own PDMS there) and log difficulty over 30
  logs explain it at least as well. So out-of-sample training tokens for a trained head are a precaution, not a measured requirement.
* With SHIFT and FAIL, sealed sec. 8 names a zero-training lever as well: a bank from held-out logs or from a less-trained snapshot.
  A1 snapshots exist at steps 1,560 / 3,120 / 6,239 / 9,359 / 12,478 (pod `nt/runs/nt-a1-s0`; one epoch is ~6,208 steps, ESTIMATED
  from 12,478 steps = 2.01 epochs). A bank from held-out logs needs sensor data we do not hold.

**Next levers, in order:** (1) a pre-registered zero-training test that separates "the train-bank scorer does not transfer at all"
from "the sample is the wrong evaluation set", or the sealed SHIFT clause's less-trained-snapshot bank (A1 untouched, dev-box
compute); (2) TRAIN the selection head with the PDMS target (an A1 fine-tune), which needs a PI go for architecture and compute.
