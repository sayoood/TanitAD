# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 8}
* q1_window_counts: FAIL  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 1271, "n_episodes": 141, "n_crit": 727, "n_bulk": 544}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "I10RGC_RR50E1P30"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.23131538508568195, "D_read": 0.231315385085682, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: False

## Run-to-run spread of the baseline

Arm I10T9r_RR50E1P30, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## I10RGC RR50E1P30 minus I10BS RR50E1P30

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (COST-LATERAL COST-LONGITUDINAL COST-TACTICAL GAIN-TACTICAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.3991 / +0.1708 | +0.2850 | [+0.1211, +0.4871] | 0.0771 (0.0771) | WORSE |
| LONGITUDINAL:along_mae_m | +1.0989 / +0.4876 | +0.7932 | [+0.2271, +1.4960] | 0.3016 (0.3016) | WORSE |
| LATERAL:cross_mae_m | +0.4804 / +0.1734 | +0.3269 | [+0.1193, +0.5607] | 0.0097 (0.0097) | WORSE |
| LATERAL:heading_mae_deg | -0.3737 / -2.6701 | -1.5219 | [-3.8740, -0.0092] | 3.6108 (3.6108) | INSIDE-SPREAD |
| LATERAL:curvature_mae_1pm | +0.0590 / +0.0509 | +0.0550 | [+0.0252, +0.0904] | 0.1182 (0.1182) | INSIDE-SPREAD |
| LATERAL:yaw_rate_mae_degps | +0.9531 / +1.8017 | +1.3774 | [-0.2954, +2.9317] | 4.3900 (4.3900) | OPEN |
| TACTICAL:lon_err_rate | +0.0519 / +0.0134 | +0.0327 | [+0.0039, +0.0672] | 0.0157 (0.0157) | WORSE |
| TACTICAL:lat_err_rate | -0.0913 / -0.0275 | -0.0594 | [-0.1083, -0.0137] | 0.0386 (0.0386) | BETTER |
| TACTICAL:joint_err_rate | +0.0071 / +0.0047 | +0.0059 | [-0.0047, +0.0169] | 0.0000 (0.0000) | OPEN |
| TACTICAL:ade_tac_m | +1.8246 / +0.7106 | +1.2676 | [+0.4817, +2.2132] | 0.3188 (0.3188) | WORSE |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +1.7603 / +0.7603 | +1.2603 | [+0.5477, +2.1246] | 0.2177 | WORSE |
| ade6_m|bulk | +1.0622 / +0.3196 | +0.6909 | [-0.0763, +1.6630] | 0.3636 | OPEN |
| ade6_m|all | +1.4615 / +0.5717 | +1.0166 | [+0.3818, +1.7894] | 0.2801 | WORSE |
| ade_tac_m|all | +1.8246 / +0.7106 | +1.2676 | [+0.4817, +2.2132] | 0.3188 | WORSE |

## I10RGW RR50E1P30 minus I10RGC RR50E1P30

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST GAIN-LATERAL GAIN-LONGITUDINAL GAIN-TACTICAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.5707 / -0.4788 | -0.5248 | [-0.6824, -0.3671] | 0.0771 (0.0771) | BETTER |
| LONGITUDINAL:along_mae_m | -1.6966 / -1.6693 | -1.6829 | [-2.2654, -1.0375] | 0.3016 (0.3016) | BETTER |
| LATERAL:cross_mae_m | -0.3907 / -0.0621 | -0.2264 | [-0.5087, +0.0364] | 0.0097 (0.0097) | OPEN |
| LATERAL:heading_mae_deg | +0.1485 / -0.9022 | -0.3768 | [-1.2945, +0.8424] | 3.6108 (3.6108) | OPEN |
| LATERAL:curvature_mae_1pm | -0.1319 / -0.1950 | -0.1635 | [-0.2458, -0.0994] | 0.1182 (0.1182) | BETTER |
| LATERAL:yaw_rate_mae_degps | -3.5963 / -9.0259 | -6.3111 | [-11.2900, -1.9768] | 4.3900 (4.3900) | BETTER |
| TACTICAL:lon_err_rate | -0.0338 / -0.0039 | -0.0189 | [-0.0445, +0.0059] | 0.0157 (0.0157) | OPEN |
| TACTICAL:lat_err_rate | +0.0606 / -0.0149 | +0.0228 | [-0.0311, +0.0794] | 0.0386 (0.0386) | OPEN |
| TACTICAL:joint_err_rate | +0.0000 / -0.0008 | -0.0004 | [-0.0087, +0.0090] | 0.0000 (0.0000) | OPEN |
| TACTICAL:ade_tac_m | -2.5187 / -1.9997 | -2.2592 | [-3.0294, -1.4864] | 0.3188 (0.3188) | BETTER |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -2.5355 / -2.0255 | -2.2805 | [-3.1159, -1.4650] | 0.2177 | BETTER |
| ade6_m|bulk | -1.3086 / -1.0977 | -1.2031 | [-1.9425, -0.4190] | 0.3636 | BETTER |
| ade6_m|all | -2.0104 / -1.6284 | -1.8194 | [-2.4389, -1.1803] | 0.2801 | BETTER |
| ade_tac_m|all | -2.5187 / -1.9997 | -2.2592 | [-3.0294, -1.4864] | 0.3188 | BETTER |

## Arm levels (mean over windows)

| arm | ADE6 all (m) | ADE6 critical (m) | speed MAE (m/s) | cross-track MAE (m) | joint class error rate |
|---|---|---|---|---|---|
| I10BS_RR50E1P30_s0 | 13.7097 | 16.0069 | 3.0808 | 4.8141 | 0.9276 |
| I10BS_RR50E1P30_s1 | 13.8222 | 16.3476 | 3.0993 | 4.9160 | 0.9371 |
| I10RGC_RR50E1P30_s0 | 15.1712 | 17.7672 | 3.4799 | 5.2946 | 0.9347 |
| I10RGC_RR50E1P30_s1 | 14.3939 | 17.1078 | 3.2702 | 5.0894 | 0.9418 |
| I10RGW_RR50E1P30_s0 | 13.1608 | 15.2318 | 2.9092 | 4.9038 | 0.9347 |
| I10RGW_RR50E1P30_s1 | 12.7655 | 15.0823 | 2.7914 | 5.0273 | 0.9410 |
| I10T9r_RR50E1P30_s0 | 14.1939 | 16.5977 | 3.2361 | 4.7803 | 0.9308 |
| I10T9r_RR50E1P30_s1 | 13.9138 | 16.3800 | 3.1590 | 4.7900 | 0.9308 |

## Not measured by this read

* LONGITUDINAL headway and time gap: GAP (R14a) no per-window lead block in the T1-kin dumps and none on the pod
* TACTICAL goal-setting (stop-goal decision): GAP (R14b) no per-arm goal label file
* STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: one training run per arm per seed; the two-level interval resamples the seeds present, and with two seeds it is wide by construction;
a separated interval is necessary and not sufficient, which is why the rule also asks for the spread of the baseline seeds.
