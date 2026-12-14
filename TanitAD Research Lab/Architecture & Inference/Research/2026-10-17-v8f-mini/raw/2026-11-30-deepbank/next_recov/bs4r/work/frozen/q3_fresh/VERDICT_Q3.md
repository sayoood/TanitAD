# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 6}
* q1_window_counts: PASS  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "I10BS4_RR50E1"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.0924937199879794, "D_read": 0.0924937199879794, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: True

## Run-to-run spread of the baseline

Arm I10T9r_RR50E1, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## I10BS4 RR50E1 minus I10T9r RR50E1

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (COST-LONGITUDINAL COST-TACTICAL GAIN-LATERAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0256 / +0.0228 | +0.0242 | [+0.0093, +0.0405] | 0.0308 (0.0308) | INSIDE-SPREAD |
| LONGITUDINAL:along_mae_m | +0.0931 / +0.0869 | +0.0900 | [+0.0468, +0.1404] | 0.0667 (0.0667) | WORSE |
| LATERAL:cross_mae_m | +0.0272 / +0.0241 | +0.0256 | [+0.0118, +0.0398] | 0.0288 (0.0288) | INSIDE-SPREAD |
| LATERAL:heading_mae_deg | +0.0125 / -0.0692 | -0.0283 | [-0.1388, +0.0533] | 0.0451 (0.0451) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0184 / -0.0251 | -0.0217 | [-0.0353, -0.0123] | 0.0067 (0.0067) | BETTER |
| LATERAL:yaw_rate_mae_degps | -0.7943 / -0.8667 | -0.8305 | [-1.1921, -0.5279] | 0.2279 (0.2279) | BETTER |
| TACTICAL:lon_err_rate | -0.0092 / -0.0008 | -0.0050 | [-0.0167, +0.0067] | 0.0142 (0.0142) | OPEN |
| TACTICAL:lat_err_rate | +0.0104 / +0.0154 | +0.0129 | [+0.0052, +0.0219] | 0.0092 (0.0092) | WORSE |
| TACTICAL:joint_err_rate | +0.0029 / +0.0046 | +0.0038 | [-0.0069, +0.0146] | 0.0075 (0.0075) | OPEN |
| TACTICAL:ade_tac_m | +0.0996 / +0.1062 | +0.1029 | [+0.0429, +0.1686] | 0.1210 (0.1210) | INSIDE-SPREAD |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +0.0398 / +0.0836 | +0.0617 | [+0.0036, +0.1315] | 0.1981 | INSIDE-SPREAD |
| ade6_m|bulk | +0.1707 / +0.1203 | +0.1455 | [+0.0804, +0.2205] | 0.0355 | WORSE |
| ade6_m|all | +0.0995 / +0.1003 | +0.0999 | [+0.0575, +0.1471] | 0.0915 | WORSE |
| ade_tac_m|all | +0.0996 / +0.1062 | +0.1029 | [+0.0429, +0.1686] | 0.1210 | INSIDE-SPREAD |

## I10BS4 RR50E1 minus I10BS RR50E1

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (COST-LONGITUDINAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0339 / +0.0157 | +0.0248 | [+0.0094, +0.0402] | 0.0308 (0.0308) | INSIDE-SPREAD |
| LONGITUDINAL:along_mae_m | +0.0776 / +0.0653 | +0.0715 | [+0.0456, +0.0980] | 0.0667 (0.0667) | WORSE |
| LATERAL:cross_mae_m | +0.0160 / +0.0064 | +0.0112 | [-0.0023, +0.0249] | 0.0288 (0.0288) | OPEN |
| LATERAL:heading_mae_deg | +0.0524 / -0.0026 | +0.0249 | [-0.0324, +0.0859] | 0.0451 (0.0451) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0007 / -0.0141 | -0.0074 | [-0.0190, +0.0021] | 0.0067 (0.0067) | OPEN |
| LATERAL:yaw_rate_mae_degps | +0.1024 / -0.4166 | -0.1571 | [-0.5606, +0.1827] | 0.2279 (0.2279) | OPEN |
| TACTICAL:lon_err_rate | -0.0013 / +0.0008 | -0.0002 | [-0.0079, +0.0079] | 0.0142 (0.0142) | OPEN |
| TACTICAL:lat_err_rate | +0.0046 / +0.0125 | +0.0085 | [+0.0006, +0.0171] | 0.0092 (0.0092) | INSIDE-SPREAD |
| TACTICAL:joint_err_rate | +0.0075 / +0.0050 | +0.0063 | [-0.0008, +0.0140] | 0.0075 (0.0075) | OPEN |
| TACTICAL:ade_tac_m | +0.0927 / +0.0706 | +0.0816 | [+0.0439, +0.1182] | 0.1210 (0.1210) | INSIDE-SPREAD |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +0.0611 / +0.0615 | +0.0613 | [+0.0281, +0.0964] | 0.1981 | INSIDE-SPREAD |
| ade6_m|bulk | +0.0970 / +0.0692 | +0.0831 | [+0.0465, +0.1204] | 0.0355 | WORSE |
| ade6_m|all | +0.0775 / +0.0650 | +0.0712 | [+0.0454, +0.0972] | 0.0915 | INSIDE-SPREAD |
| ade_tac_m|all | +0.0927 / +0.0706 | +0.0816 | [+0.0439, +0.1182] | 0.1210 | INSIDE-SPREAD |

## Arm levels (mean over windows)

| arm | ADE6 all (m) | ADE6 critical (m) | speed MAE (m/s) | cross-track MAE (m) | joint class error rate |
|---|---|---|---|---|---|
| I10BS4_RR50E1_s0 | 2.7381 | 3.4733 | 1.1132 | 0.8673 | 0.4377 |
| I10BS4_RR50E1_s1 | 2.6474 | 3.3190 | 1.0795 | 0.8355 | 0.4318 |
| I10BS_RR50E1_s0 | 2.6606 | 3.4122 | 1.0793 | 0.8513 | 0.4302 |
| I10BS_RR50E1_s1 | 2.5824 | 3.2575 | 1.0638 | 0.8291 | 0.4268 |
| I10T9r_RR50E1_s0 | 2.6386 | 3.4334 | 1.0876 | 0.8402 | 0.4348 |
| I10T9r_RR50E1_s1 | 2.5471 | 3.2354 | 1.0567 | 0.8114 | 0.4273 |

## Not measured by this read

* LONGITUDINAL headway and time gap: GAP (R14a) no per-window lead block in the T1-kin dumps and none on the pod
* TACTICAL goal-setting (stop-goal decision): GAP (R14b) no per-arm goal label file
* STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: one training run per arm per seed; the two-level interval resamples the seeds present, and with two seeds it is wide by construction;
a separated interval is necessary and not sufficient, which is why the rule also asks for the spread of the baseline seeds.
