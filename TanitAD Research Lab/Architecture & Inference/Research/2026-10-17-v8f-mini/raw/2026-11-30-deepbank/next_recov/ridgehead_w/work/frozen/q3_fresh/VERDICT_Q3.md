# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 6}
* q1_window_counts: PASS  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "I10RGW_RR50E1"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.0924937199879794, "D_read": 0.0924937199879794, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: True

## Run-to-run spread of the baseline

Arm I10T9r_RR50E1, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## I10RGW RR50E1 minus I10BS RR50E1

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST GAIN-LATERAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0337 / -0.0118 | +0.0110 | [-0.0356, +0.0547] | 0.0308 (0.0308) | OPEN |
| LONGITUDINAL:along_mae_m | +0.0852 / -0.0042 | +0.0405 | [-0.0721, +0.1491] | 0.0667 (0.0667) | OPEN |
| LATERAL:cross_mae_m | -0.0033 / -0.0002 | -0.0017 | [-0.0119, +0.0088] | 0.0288 (0.0288) | OPEN |
| LATERAL:heading_mae_deg | +0.0084 / -0.1184 | -0.0550 | [-0.1898, +0.1208] | 0.0451 (0.0451) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0174 / -0.0287 | -0.0231 | [-0.0406, -0.0029] | 0.0067 (0.0067) | BETTER |
| LATERAL:yaw_rate_mae_degps | -0.3861 / -1.1583 | -0.7722 | [-1.5268, +0.0195] | 0.2279 (0.2279) | OPEN |
| TACTICAL:lon_err_rate | +0.0025 / -0.0246 | -0.0110 | [-0.0363, +0.0117] | 0.0142 (0.0142) | OPEN |
| TACTICAL:lat_err_rate | -0.0021 / -0.0025 | -0.0023 | [-0.0119, +0.0079] | 0.0092 (0.0092) | OPEN |
| TACTICAL:joint_err_rate | -0.0004 / -0.0221 | -0.0113 | [-0.0336, +0.0077] | 0.0075 (0.0075) | OPEN |
| TACTICAL:ade_tac_m | +0.0480 / -0.0628 | -0.0074 | [-0.1516, +0.1331] | 0.1210 (0.1210) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -0.0366 / -0.1552 | -0.0959 | [-0.2418, +0.0412] | 0.1981 | OPEN |
| ade6_m|bulk | +0.2009 / +0.1642 | +0.1826 | [+0.0842, +0.2841] | 0.0355 | WORSE |
| ade6_m|all | +0.0717 / -0.0095 | +0.0311 | [-0.0714, +0.1304] | 0.0915 | OPEN |
| ade_tac_m|all | +0.0480 / -0.0628 | -0.0074 | [-0.1516, +0.1331] | 0.1210 | OPEN |

## Arm levels (mean over windows)

| arm | ADE6 all (m) | ADE6 critical (m) | speed MAE (m/s) | cross-track MAE (m) | joint class error rate |
|---|---|---|---|---|---|
| I10BS_RR50E1_s0 | 2.6606 | 3.4122 | 1.0793 | 0.8513 | 0.4302 |
| I10BS_RR50E1_s1 | 2.5824 | 3.2575 | 1.0638 | 0.8291 | 0.4268 |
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
