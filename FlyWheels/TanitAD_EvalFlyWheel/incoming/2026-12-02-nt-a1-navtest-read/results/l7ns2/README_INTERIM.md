# L7-NS-2 (PREREG_L7NS2_TRAINBANK.md, sealed e8fad612, sha256 5196a88f) — INTERIM: controls + the REPORTED pod read

**No outcome is drawn here.** K5 (cross-device fan identity) failed, so per the sealed K5 rule the **dev-box** sample evaluation
set decides and both evaluations are reported. The dev-box read is pending: it needs the seed-1 sample dump on the 4060
(`l7ns2/chain/s7_devsample.py`), which was waiting on the shared GPU lock when this was banked.

Tier: T1-family NAVSIM v1.1 PDMS, non-reactive open loop, Stage A (scorer trained on the navtrain-TRAIN fan bank, scored on the
navtrain selection sample on which A1 was chosen). Not a navtest number. Estimator: log-cluster bootstrap over 30 sample logs
(answers "would another draw of LOGS say this"; blind to training, inference and bank-draw variance).

## Controls (MEASURED, `controls/`)

| control | result |
|---|---|
| K1 bank rows vs Thor v2ep | 5,000 / 5,000 bit-exact |
| K2 bank / sample disjoint | PASS |
| K3 determinism (50 bank tokens dumped twice) | fan + q bit-identical |
| K4 q identity (pre-graft) + mutation arm | PASS |
| **K5 cross-device sample fan identity** | **FAIL**: sel_idx agreement 0.99569 (bar 0.995), max candidate-endpoint diff 32.3 m (bar 0.01 m); distribution `DIAG_K5_distribution.json`: anchor endpoint diff median 0.0100 m, p99 0.089 m, 0.074 % of candidates > 1 m, 9 / 2,089 picks differ; per-token seeds equal across devices |
| K6 scorer identity (dev-box cache + scorer vs pod scores, 50 tokens) | max abs diff 0.0 |
| K7 coverage (5,000 x 149 scored, finite, all cached) | PASS; S4 metric cache verify ok (5,000 rows, one metadata CSV) |

## The REPORTED (not deciding) pod read — `pod_reported/`

Status `REPORTED_NOT_DECIDING_K5_DEVBOX`; the outcome it would draw if it decided: **FAIL**. All controls except the K5 routing
pass (C1 exact, C1-MUT, C4 leak arm 9.97 vs H 9.97, C5, Q3, K2 re-check).

| cell | G (PDMS x100) | 95 % CI | H | picks changed | G2 - G1 vs L7-NS-1 | q-only G |
|---|---|---|---|---|---|---|
| train0_s0 | -0.1701 | [-1.636, +1.232] | 9.974 | 0.775 | -0.942 | +0.464 |
| train0_s1 | +0.8444 | [-0.431, +2.065] | 10.200 | 0.779 | -0.563 | +0.683 |
| train1_s0 | -0.0951 | [-1.350, +1.081] | 9.974 | 0.776 | -1.097 | -0.024 |
| train1_s1 | +0.5527 | [-0.467, +1.772] | 10.200 | 0.786 | -0.121 | +0.623 |

Floors: F_train 0.075 (s0) / 0.292 (s1); F_inf 1.015 (train 0) / 0.648 (train 1).
In-sample check: **SHIFT** — bank check subset minus sample s0: own PDMS -2.73, H +2.27, Spearman +0.022.
Learning curve (training seed 0): G(100 %) - G(50 %) = -0.324 (s0) / +0.112 (s1), mean -0.106 < 0.5 => per the sealed sec. 8 rule
more bank is NOT the lever; the named next lever is a TRAINED selection head with the PDMS target (A1 fine-tune; architecture +
compute = PI go).

These numbers are REPORTED only; the deciding evaluation is the dev-box one.
