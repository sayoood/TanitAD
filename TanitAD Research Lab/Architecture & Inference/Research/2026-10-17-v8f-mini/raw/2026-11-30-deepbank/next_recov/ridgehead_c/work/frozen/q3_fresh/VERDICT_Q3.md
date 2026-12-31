# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 8}
* q1_window_counts: PASS  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "I10RGC_RR50E1"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.0924937199879794, "D_read": 0.09249371998797938, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: True

## Run-to-run spread of the baseline

Arm I10T9r_RR50E1, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## I10RGC RR50E1 minus I10BS RR50E1

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (COST-LATERAL COST-LONGITUDINAL COST-TACTICAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0500 / +0.0146 | +0.0323 | [+0.0005, +0.0707] | 0.0308 (0.0308) | WORSE |
| LONGITUDINAL:along_mae_m | +0.1497 / +0.0222 | +0.0860 | [-0.0159, +0.2079] | 0.0667 (0.0667) | OPEN |
| LATERAL:cross_mae_m | -0.0046 / -0.0007 | -0.0026 | [-0.0091, +0.0039] | 0.0288 (0.0288) | OPEN |
| LATERAL:heading_mae_deg | +0.1401 / +0.0486 | +0.0943 | [+0.0081, +0.1969] | 0.0451 (0.0451) | WORSE |
| LATERAL:curvature_mae_1pm | +0.0204 / +0.0168 | +0.0186 | [+0.0107, +0.0283] | 0.0067 (0.0067) | WORSE |
| LATERAL:yaw_rate_mae_degps | +1.3213 / +1.0300 | +1.1756 | [+0.7408, +1.7120] | 0.2279 (0.2279) | WORSE |
| TACTICAL:lon_err_rate | +0.0100 / +0.0129 | +0.0115 | [-0.0010, +0.0246] | 0.0142 (0.0142) | OPEN |
| TACTICAL:lat_err_rate | +0.0250 / +0.0283 | +0.0267 | [+0.0156, +0.0392] | 0.0092 (0.0092) | WORSE |
| TACTICAL:joint_err_rate | +0.0171 / +0.0150 | +0.0160 | [+0.0048, +0.0279] | 0.0075 (0.0075) | WORSE |
| TACTICAL:ade_tac_m | +0.1428 / +0.0024 | +0.0726 | [-0.0484, +0.2166] | 0.1210 (0.1210) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +0.0356 / -0.0166 | +0.0095 | [-0.0657, +0.0994] | 0.1981 | OPEN |
| ade6_m|bulk | +0.2120 / +0.0344 | +0.1232 | [-0.0242, +0.2927] | 0.0355 | OPEN |
| ade6_m|all | +0.1160 / +0.0067 | +0.0614 | [-0.0284, +0.1694] | 0.0915 | OPEN |
| ade_tac_m|all | +0.1428 / +0.0024 | +0.0726 | [-0.0484, +0.2166] | 0.1210 | OPEN |

## I10RGW RR50E1 minus I10RGC RR50E1

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST GAIN-LATERAL GAIN-TACTICAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0164 / -0.0264 | -0.0214 | [-0.0568, +0.0142] | 0.0308 (0.0308) | OPEN |
| LONGITUDINAL:along_mae_m | -0.0646 / -0.0264 | -0.0455 | [-0.1375, +0.0547] | 0.0667 (0.0667) | OPEN |
| LATERAL:cross_mae_m | +0.0013 / +0.0005 | +0.0009 | [-0.0096, +0.0125] | 0.0288 (0.0288) | OPEN |
| LATERAL:heading_mae_deg | -0.1543 / -0.2564 | -0.2054 | [-0.3727, +0.0338] | 0.0451 (0.0451) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0543 / -0.0831 | -0.0687 | [-0.1056, -0.0375] | 0.0067 (0.0067) | BETTER |
| LATERAL:yaw_rate_mae_degps | -2.0532 / -3.0997 | -2.5764 | [-3.8448, -1.5049] | 0.2279 (0.2279) | BETTER |
| TACTICAL:lon_err_rate | -0.0075 / -0.0375 | -0.0225 | [-0.0462, +0.0004] | 0.0142 (0.0142) | OPEN |
| TACTICAL:lat_err_rate | -0.0271 / -0.0308 | -0.0290 | [-0.0413, -0.0177] | 0.0092 (0.0092) | BETTER |
| TACTICAL:joint_err_rate | -0.0175 / -0.0371 | -0.0273 | [-0.0471, -0.0094] | 0.0075 (0.0075) | BETTER |
| TACTICAL:ade_tac_m | -0.0948 / -0.0653 | -0.0800 | [-0.2003, +0.0522] | 0.1210 (0.1210) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -0.0722 / -0.1386 | -0.1054 | [-0.2233, +0.0065] | 0.1981 | OPEN |
| ade6_m|bulk | -0.0110 / +0.1298 | +0.0594 | [-0.0920, +0.2232] | 0.0355 | OPEN |
| ade6_m|all | -0.0443 / -0.0162 | -0.0303 | [-0.1145, +0.0636] | 0.0915 | OPEN |
| ade_tac_m|all | -0.0948 / -0.0653 | -0.0800 | [-0.2003, +0.0522] | 0.1210 | OPEN |

## Arm levels (mean over windows)

| arm | ADE6 all (m) | ADE6 critical (m) | speed MAE (m/s) | cross-track MAE (m) | joint class error rate |
|---|---|---|---|---|---|
| I10BS_RR50E1_s0 | 2.6606 | 3.4122 | 1.0793 | 0.8513 | 0.4302 |
| I10BS_RR50E1_s1 | 2.5824 | 3.2575 | 1.0638 | 0.8291 | 0.4268 |
| I10RGC_RR50E1_s0 | 2.7767 | 3.4478 | 1.1294 | 0.8467 | 0.4473 |
| I10RGC_RR50E1_s1 | 2.5891 | 3.2409 | 1.0784 | 0.8284 | 0.4419 |
| I10RGW_RR50E1_s0 | 2.7323 | 3.3755 | 1.1130 | 0.8480 | 0.4298 |
| I10RGW_RR50E1_s1 | 2.5729 | 3.1023 | 1.0521 | 0.8289 | 0.4048 |
| I10T9r_RR50E1_s0 | 2.6386 | 3.4334 | 1.0876 | 0.8402 | 0.4348 |
| I10T9r_RR50E1_s1 | 2.5471 | 3.2354 | 1.0567 | 0.8114 | 0.4273 |

## Not measured by this read

* LONGITUDINAL headway and time gap: GAP (R14a) no per-window lead block in the T1-kin dumps and none on the pod
* TACTICAL goal-setting (stop-goal decision): GAP (R14b) no per-arm goal label file
* STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: one training run per arm per seed; the two-level interval resamples the seeds present, and with two seeds it is wide by construction;
a separated interval is necessary and not sufficient, which is why the rule also asks for the spread of the baseline seeds.
