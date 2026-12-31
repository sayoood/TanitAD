# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 15}
* q1_window_counts: PASS  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "H_RQ50KV1"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.1585212049604997, "D_read": 0.15852120496049965, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: True

## Run-to-run spread of the baseline

Arm H_RQ50KE1, seeds present [0, 1, 2] of requested [0, 1, 2]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## H RQ50KV1 minus H RQ50KKH

Seeds read [0, 1, 2] of [0, 1, 2]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0034 / +0.0190 / -0.0001 | +0.0074 | [-0.0072, +0.0284] | 0.0528 (0.0328) | OPEN |
| LONGITUDINAL:along_mae_m | +0.0013 / +0.0401 / -0.0061 | +0.0118 | [-0.0248, +0.0638] | 0.0960 (0.0956) | OPEN |
| LATERAL:cross_mae_m | -0.0000 / -0.0002 / -0.0015 | -0.0006 | [-0.0025, +0.0011] | 0.0496 (0.0293) | OPEN |
| LATERAL:heading_mae_deg | +0.0015 / +0.0002 / -0.0103 | -0.0029 | [-0.0130, +0.0068] | 0.3494 (0.2358) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0010 / -0.0001 / -0.0022 | -0.0011 | [-0.0028, -0.0000] | 0.0087 (0.0085) | INSIDE-SPREAD |
| LATERAL:yaw_rate_mae_degps | -0.0152 / +0.0060 / -0.0819 | -0.0304 | [-0.1010, +0.0207] | 0.1843 (0.1341) | OPEN |
| TACTICAL:lon_err_rate | +0.0067 / +0.0104 / +0.0038 | +0.0069 | [+0.0008, +0.0144] | 0.0321 (0.0196) | INSIDE-SPREAD |
| TACTICAL:lat_err_rate | +0.0017 / +0.0004 / +0.0000 | +0.0007 | [-0.0011, +0.0026] | 0.0129 (0.0108) | OPEN |
| TACTICAL:joint_err_rate | +0.0063 / +0.0079 / +0.0054 | +0.0065 | [+0.0010, +0.0136] | 0.0350 (0.0188) | INSIDE-SPREAD |
| TACTICAL:ade_tac_m | +0.0015 / +0.0585 / -0.0105 | +0.0165 | [-0.0350, +0.0911] | 0.1888 (0.1743) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -0.0355 / -0.0229 / -0.0514 | -0.0366 | [-0.0620, -0.0138] | 0.2170 | INSIDE-SPREAD |
| ade6_m|bulk | +0.0442 / +0.1166 / +0.0457 | +0.0689 | [+0.0045, +0.1685] | 0.0816 | INSIDE-SPREAD |
| ade6_m|all | +0.0009 / +0.0407 / -0.0072 | +0.0115 | [-0.0245, +0.0627] | 0.1252 | OPEN |
| ade_tac_m|all | +0.0015 / +0.0585 / -0.0105 | +0.0165 | [-0.0350, +0.0911] | 0.1888 | OPEN |

## H RQ50KV1 minus H RQ50KM1

Seeds read [0, 1, 2] of [0, 1, 2]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0135 / +0.0051 / -0.0159 | -0.0081 | [-0.0240, +0.0132] | 0.0528 (0.0328) | OPEN |
| LONGITUDINAL:along_mae_m | -0.0435 / +0.0034 / -0.0458 | -0.0286 | [-0.0684, +0.0229] | 0.0960 (0.0956) | OPEN |
| LATERAL:cross_mae_m | -0.0009 / -0.0010 / -0.0013 | -0.0011 | [-0.0036, +0.0011] | 0.0496 (0.0293) | OPEN |
| LATERAL:heading_mae_deg | -0.0034 / +0.0045 / -0.0026 | -0.0005 | [-0.0119, +0.0112] | 0.3494 (0.2358) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0028 / -0.0005 / -0.0031 | -0.0022 | [-0.0047, -0.0002] | 0.0087 (0.0085) | INSIDE-SPREAD |
| LATERAL:yaw_rate_mae_degps | -0.0641 / +0.0005 / -0.0864 | -0.0500 | [-0.1252, +0.0137] | 0.1843 (0.1341) | OPEN |
| TACTICAL:lon_err_rate | +0.0050 / +0.0063 / -0.0008 | +0.0035 | [-0.0031, +0.0110] | 0.0321 (0.0196) | OPEN |
| TACTICAL:lat_err_rate | +0.0017 / +0.0013 / +0.0017 | +0.0015 | [-0.0006, +0.0038] | 0.0129 (0.0108) | OPEN |
| TACTICAL:joint_err_rate | +0.0046 / +0.0050 / +0.0013 | +0.0036 | [-0.0022, +0.0106] | 0.0350 (0.0188) | OPEN |
| TACTICAL:ade_tac_m | -0.0608 / +0.0071 / -0.0655 | -0.0397 | [-0.0956, +0.0353] | 0.1888 (0.1743) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -0.0682 / -0.0525 / -0.0832 | -0.0680 | [-0.1040, -0.0379] | 0.2170 | INSIDE-SPREAD |
| ade6_m|bulk | -0.0132 / +0.0716 / -0.0024 | +0.0187 | [-0.0513, +0.1166] | 0.0816 | OPEN |
| ade6_m|all | -0.0431 / +0.0041 / -0.0464 | -0.0285 | [-0.0678, +0.0233] | 0.1252 | OPEN |
| ade_tac_m|all | -0.0608 / +0.0071 / -0.0655 | -0.0397 | [-0.0956, +0.0353] | 0.1888 | OPEN |

## H RQ50KHB minus H RQ50KE1

Seeds read [0, 1, 2] of [0, 1, 2]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0084 / +0.0230 / +0.0100 | +0.0138 | [+0.0006, +0.0331] | 0.0528 (0.0328) | INSIDE-SPREAD |
| LONGITUDINAL:along_mae_m | +0.0141 / +0.0505 / +0.0177 | +0.0275 | [-0.0046, +0.0779] | 0.0960 (0.0956) | OPEN |
| LATERAL:cross_mae_m | +0.0004 / -0.0002 / -0.0016 | -0.0005 | [-0.0023, +0.0012] | 0.0496 (0.0293) | OPEN |
| LATERAL:heading_mae_deg | +0.0054 / -0.0023 / +0.0078 | +0.0036 | [-0.0043, +0.0129] | 0.3494 (0.2358) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0002 / -0.0004 / -0.0009 | -0.0005 | [-0.0013, +0.0001] | 0.0087 (0.0085) | OPEN |
| LATERAL:yaw_rate_mae_degps | +0.0084 / -0.0067 / -0.0334 | -0.0106 | [-0.0573, +0.0295] | 0.1843 (0.1341) | OPEN |
| TACTICAL:lon_err_rate | +0.0067 / +0.0088 / +0.0050 | +0.0068 | [+0.0007, +0.0139] | 0.0321 (0.0196) | INSIDE-SPREAD |
| TACTICAL:lat_err_rate | +0.0013 / +0.0004 / +0.0004 | +0.0007 | [-0.0010, +0.0025] | 0.0129 (0.0108) | OPEN |
| TACTICAL:joint_err_rate | +0.0067 / +0.0063 / +0.0042 | +0.0057 | [-0.0004, +0.0125] | 0.0350 (0.0188) | OPEN |
| TACTICAL:ade_tac_m | +0.0199 / +0.0718 / +0.0237 | +0.0385 | [-0.0063, +0.1082] | 0.1888 (0.1743) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -0.0237 / -0.0170 / -0.0299 | -0.0235 | [-0.0410, -0.0077] | 0.2170 | INSIDE-SPREAD |
| ade6_m|bulk | +0.0580 / +0.1292 / +0.0704 | +0.0859 | [+0.0234, +0.1828] | 0.0816 | WORSE |
| ade6_m|all | +0.0135 / +0.0497 / +0.0159 | +0.0264 | [-0.0047, +0.0753] | 0.1252 | OPEN |
| ade_tac_m|all | +0.0199 / +0.0718 / +0.0237 | +0.0385 | [-0.0063, +0.1082] | 0.1888 | OPEN |

## H RQ50KHB minus H RQ50KV1

Seeds read [0, 1, 2] of [0, 1, 2]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0052 / -0.0105 / -0.0034 | -0.0064 | [-0.0133, +0.0006] | 0.0528 (0.0328) | OPEN |
| LONGITUDINAL:along_mae_m | -0.0164 / -0.0256 / -0.0153 | -0.0191 | [-0.0331, -0.0050] | 0.0960 (0.0956) | INSIDE-SPREAD |
| LATERAL:cross_mae_m | +0.0000 / -0.0001 / -0.0007 | -0.0002 | [-0.0009, +0.0004] | 0.0496 (0.0293) | OPEN |
| LATERAL:heading_mae_deg | +0.0049 / +0.0011 / +0.0037 | +0.0032 | [+0.0003, +0.0079] | 0.3494 (0.2358) | INSIDE-SPREAD |
| LATERAL:curvature_mae_1pm | -0.0004 / -0.0004 / -0.0005 | -0.0004 | [-0.0010, -0.0001] | 0.0087 (0.0085) | INSIDE-SPREAD |
| LATERAL:yaw_rate_mae_degps | -0.0192 / -0.0019 / -0.0199 | -0.0137 | [-0.0430, +0.0072] | 0.1843 (0.1341) | OPEN |
| TACTICAL:lon_err_rate | -0.0013 / -0.0004 / +0.0058 | +0.0014 | [-0.0028, +0.0062] | 0.0321 (0.0196) | OPEN |
| TACTICAL:lat_err_rate | +0.0000 / -0.0004 / +0.0004 | +0.0000 | [-0.0013, +0.0017] | 0.0129 (0.0108) | OPEN |
| TACTICAL:joint_err_rate | -0.0004 / +0.0000 / +0.0033 | +0.0010 | [-0.0024, +0.0047] | 0.0350 (0.0188) | OPEN |
| TACTICAL:ade_tac_m | -0.0209 / -0.0356 / -0.0203 | -0.0256 | [-0.0462, -0.0046] | 0.1888 (0.1743) | INSIDE-SPREAD |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -0.0140 / -0.0165 / -0.0118 | -0.0141 | [-0.0302, +0.0020] | 0.2170 | OPEN |
| ade6_m|bulk | -0.0176 / -0.0359 / -0.0194 | -0.0243 | [-0.0453, -0.0060] | 0.0816 | INSIDE-SPREAD |
| ade6_m|all | -0.0156 / -0.0254 / -0.0153 | -0.0188 | [-0.0325, -0.0048] | 0.1252 | INSIDE-SPREAD |
| ade_tac_m|all | -0.0209 / -0.0356 / -0.0203 | -0.0256 | [-0.0462, -0.0046] | 0.1888 | INSIDE-SPREAD |

## Arm levels (mean over windows)

| arm | ADE6 all (m) | ADE6 critical (m) | speed MAE (m/s) | cross-track MAE (m) | joint class error rate |
|---|---|---|---|---|---|
| H_RQ50KE1_s0 | 2.4542 | 3.1655 | 1.0209 | 0.8264 | 0.4531 |
| H_RQ50KE1_s1 | 2.3296 | 2.9485 | 0.9881 | 0.7970 | 0.4368 |
| H_RQ50KE1_s2 | 2.3290 | 3.0037 | 0.9681 | 0.7768 | 0.4181 |
| H_RQ50KHB_s0 | 2.4678 | 3.1417 | 1.0294 | 0.8268 | 0.4598 |
| H_RQ50KHB_s1 | 2.3793 | 2.9315 | 1.0111 | 0.7968 | 0.4431 |
| H_RQ50KHB_s2 | 2.3449 | 2.9738 | 0.9781 | 0.7751 | 0.4223 |
| H_RQ50KKH_s0 | 2.4825 | 3.1912 | 1.0312 | 0.8268 | 0.4539 |
| H_RQ50KKH_s1 | 2.3639 | 2.9710 | 1.0026 | 0.7971 | 0.4352 |
| H_RQ50KKH_s2 | 2.3673 | 3.0371 | 0.9816 | 0.7774 | 0.4135 |
| H_RQ50KM1_s0 | 2.5265 | 3.2239 | 1.0480 | 0.8277 | 0.4556 |
| H_RQ50KM1_s1 | 2.4005 | 3.0006 | 1.0165 | 0.7979 | 0.4381 |
| H_RQ50KM1_s2 | 2.4066 | 3.0689 | 0.9974 | 0.7772 | 0.4177 |
| H_RQ50KV1_s0 | 2.4834 | 3.1557 | 1.0346 | 0.8268 | 0.4602 |
| H_RQ50KV1_s1 | 2.4046 | 2.9481 | 1.0216 | 0.7969 | 0.4431 |
| H_RQ50KV1_s2 | 2.3602 | 2.9857 | 0.9815 | 0.7758 | 0.4189 |

## Not measured by this read

* LONGITUDINAL headway and time gap: GAP (R14a) no per-window lead block in the T1-kin dumps and none on the pod
* TACTICAL goal-setting (stop-goal decision): GAP (R14b) no per-arm goal label file
* STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: one training run per arm per seed; the two-level interval resamples the seeds present, and with two seeds it is wide by construction;
a separated interval is necessary and not sufficient, which is why the rule also asks for the spread of the baseline seeds.
