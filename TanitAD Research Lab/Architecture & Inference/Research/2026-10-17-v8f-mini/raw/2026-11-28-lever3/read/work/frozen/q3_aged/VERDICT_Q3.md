# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 6}
* q1_window_counts: FAIL  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 1271, "n_episodes": 141, "n_crit": 727, "n_bulk": 544}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "I10D9K_RR50E1P30"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.4374494873089718, "D_read": 0.43744948730897165, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: False

## Run-to-run spread of the baseline

Arm I10D3K_RR50E1P30, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## I10D9K RR50E1P30 minus I10D3K RR50E1P30

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.2352 / +0.0171 | -0.1091 | [-0.2818, +0.0650] | 0.1458 (0.1458) | OPEN |
| LONGITUDINAL:along_mae_m | -0.9270 / -0.0613 | -0.4942 | [-1.1206, +0.1318] | 0.4887 (0.4887) | OPEN |
| LATERAL:cross_mae_m | -0.3692 / -0.0946 | -0.2319 | [-0.5229, +0.0008] | 0.1868 (0.1868) | OPEN |
| LATERAL:heading_mae_deg | -0.0953 / -2.4142 | -1.2548 | [-2.9594, +0.8011] | 3.6852 (3.6852) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0685 / -0.0364 | -0.0525 | [-0.0884, -0.0238] | 0.1451 (0.1451) | INSIDE-SPREAD |
| LATERAL:yaw_rate_mae_degps | -4.7517 / -2.8380 | -3.7948 | [-5.5787, -2.3042] | 5.5581 (5.5581) | INSIDE-SPREAD |
| TACTICAL:lon_err_rate | -0.0071 / +0.0000 | -0.0035 | [-0.0201, +0.0102] | 0.0039 (0.0039) | OPEN |
| TACTICAL:lat_err_rate | -0.0244 / -0.0244 | -0.0244 | [-0.0425, -0.0055] | 0.0590 (0.0590) | INSIDE-SPREAD |
| TACTICAL:joint_err_rate | -0.0055 / +0.0031 | -0.0012 | [-0.0138, +0.0118] | 0.0126 (0.0126) | OPEN |
| TACTICAL:ade_tac_m | -1.4199 / -0.1190 | -0.7695 | [-1.7068, +0.0875] | 0.7013 (0.7013) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -1.2705 / +0.0394 | -0.6156 | [-1.5692, +0.2804] | 0.5407 | OPEN |
| ade6_m|bulk | -1.0088 / -0.1849 | -0.5968 | [-1.2513, -0.0202] | 0.6694 | INSIDE-SPREAD |
| ade6_m|all | -1.1585 / -0.0566 | -0.6075 | [-1.3819, +0.1219] | 0.5958 | OPEN |
| ade_tac_m|all | -1.4199 / -0.1190 | -0.7695 | [-1.7068, +0.0875] | 0.7013 | OPEN |

## I10D3K RR50E1P30 minus I10RH RR50E1P30

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0353 / -0.0044 | +0.0155 | [-0.0202, +0.0487] | 0.1458 (0.1458) | OPEN |
| LONGITUDINAL:along_mae_m | +0.2062 / +0.0255 | +0.1158 | [-0.0333, +0.2611] | 0.4887 (0.4887) | OPEN |
| LATERAL:cross_mae_m | -0.1970 / -0.0876 | -0.1423 | [-0.2707, -0.0457] | 0.1868 (0.1868) | INSIDE-SPREAD |
| LATERAL:heading_mae_deg | -0.2475 / -0.0809 | -0.1642 | [-0.6391, +0.3008] | 3.6852 (3.6852) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0077 / +0.0208 | +0.0065 | [-0.0129, +0.0291] | 0.1451 (0.1451) | OPEN |
| LATERAL:yaw_rate_mae_degps | +0.1707 / +0.8259 | +0.4983 | [-0.1547, +1.0788] | 5.5581 (5.5581) | OPEN |
| TACTICAL:lon_err_rate | +0.0000 / -0.0016 | -0.0008 | [-0.0094, +0.0083] | 0.0039 (0.0039) | OPEN |
| TACTICAL:lat_err_rate | +0.0087 / +0.0126 | +0.0106 | [-0.0004, +0.0220] | 0.0590 (0.0590) | OPEN |
| TACTICAL:joint_err_rate | +0.0000 / +0.0055 | +0.0028 | [-0.0047, +0.0106] | 0.0126 (0.0126) | OPEN |
| TACTICAL:ade_tac_m | +0.0387 / -0.0300 | +0.0044 | [-0.1374, +0.1402] | 0.7013 (0.7013) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -0.0831 / -0.0937 | -0.0884 | [-0.2411, +0.0613] | 0.5407 | OPEN |
| ade6_m|bulk | +0.2166 / +0.0676 | +0.1421 | [+0.0016, +0.2882] | 0.6694 | INSIDE-SPREAD |
| ade6_m|all | +0.0452 / -0.0247 | +0.0102 | [-0.1078, +0.1228] | 0.5958 | OPEN |
| ade_tac_m|all | +0.0387 / -0.0300 | +0.0044 | [-0.1374, +0.1402] | 0.7013 | OPEN |

## Arm levels (mean over windows)

| arm | ADE6 all (m) | ADE6 critical (m) | speed MAE (m/s) | cross-track MAE (m) | joint class error rate |
|---|---|---|---|---|---|
| I10D3K_RR50E1P30_s0 | 14.5672 | 17.2112 | 3.2664 | 5.2139 | 0.9347 |
| I10D3K_RR50E1P30_s1 | 13.9714 | 16.6705 | 3.1206 | 5.0272 | 0.9221 |
| I10D9K_RR50E1P30_s0 | 13.4087 | 15.9407 | 3.0311 | 4.8447 | 0.9292 |
| I10D9K_RR50E1P30_s1 | 13.9148 | 16.7099 | 3.1377 | 4.9326 | 0.9253 |
| I10RH_RR50E1P30_s0 | 14.5220 | 17.2942 | 3.2311 | 5.4109 | 0.9347 |
| I10RH_RR50E1P30_s1 | 13.9961 | 16.7642 | 3.1249 | 5.1147 | 0.9166 |

## Not measured by this read

* LONGITUDINAL headway and time gap: GAP (R14a) no per-window lead block in the T1-kin dumps and none on the pod
* TACTICAL goal-setting (stop-goal decision): GAP (R14b) no per-arm goal label file
* STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: one training run per arm per seed; the two-level interval resamples the seeds present, and with two seeds it is wide by construction;
a separated interval is necessary and not sufficient, which is why the rule also asks for the spread of the baseline seeds.
