# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 15}
* q1_window_counts: PASS  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "H_RQ50KHBX"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.1585212049604997, "D_read": 0.15852120496049965, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: True

## Run-to-run spread of the baseline

Arm H_RQ50KE1, seeds present [0, 1, 2] of requested [0, 1, 2]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## H RQ50KHBX minus H RQ50KV1X

Seeds read [0, 1, 2] of [0, 1, 2]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0053 / -0.0066 / -0.0090 | -0.0070 | [-0.0132, -0.0014] | 0.0528 (0.0328) | INSIDE-SPREAD |
| LONGITUDINAL:along_mae_m | -0.0171 / -0.0192 / -0.0228 | -0.0197 | [-0.0336, -0.0075] | 0.0960 (0.0956) | INSIDE-SPREAD |
| LATERAL:cross_mae_m | +0.0006 / -0.0005 / -0.0007 | -0.0002 | [-0.0012, +0.0007] | 0.0496 (0.0293) | OPEN |
| LATERAL:heading_mae_deg | -0.0007 / +0.0031 / -0.0018 | +0.0002 | [-0.0032, +0.0041] | 0.3494 (0.2358) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0002 / -0.0005 / -0.0007 | -0.0005 | [-0.0011, -0.0001] | 0.0087 (0.0085) | INSIDE-SPREAD |
| LATERAL:yaw_rate_mae_degps | -0.0133 / -0.0257 / -0.0270 | -0.0220 | [-0.0563, +0.0010] | 0.1843 (0.1341) | OPEN |
| TACTICAL:lon_err_rate | -0.0033 / -0.0004 / +0.0004 | -0.0011 | [-0.0043, +0.0024] | 0.0321 (0.0196) | OPEN |
| TACTICAL:lat_err_rate | -0.0008 / -0.0008 / +0.0004 | -0.0004 | [-0.0018, +0.0010] | 0.0129 (0.0108) | OPEN |
| TACTICAL:joint_err_rate | -0.0033 / -0.0013 / +0.0017 | -0.0010 | [-0.0044, +0.0028] | 0.0350 (0.0188) | OPEN |
| TACTICAL:ade_tac_m | -0.0228 / -0.0251 / -0.0319 | -0.0266 | [-0.0469, -0.0086] | 0.1888 (0.1743) | INSIDE-SPREAD |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -0.0111 / -0.0142 / -0.0135 | -0.0129 | [-0.0274, -0.0000] | 0.2170 | INSIDE-SPREAD |
| ade6_m|bulk | -0.0233 / -0.0242 / -0.0337 | -0.0270 | [-0.0452, -0.0112] | 0.0816 | INSIDE-SPREAD |
| ade6_m|all | -0.0166 / -0.0188 / -0.0227 | -0.0194 | [-0.0329, -0.0075] | 0.1252 | INSIDE-SPREAD |
| ade_tac_m|all | -0.0228 / -0.0251 / -0.0319 | -0.0266 | [-0.0469, -0.0086] | 0.1888 | INSIDE-SPREAD |

## H RQ50KV1X minus H RQ50KV1

Seeds read [0, 1, 2] of [0, 1, 2]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0111 / -0.0117 / +0.0123 | +0.0039 | [-0.0287, +0.0373] | 0.0528 (0.0328) | OPEN |
| LONGITUDINAL:along_mae_m | -0.0036 / +0.0031 / -0.0040 | -0.0015 | [-0.0935, +0.0899] | 0.0960 (0.0956) | OPEN |
| LATERAL:cross_mae_m | +0.0020 / -0.0027 / +0.0052 | +0.0015 | [-0.0031, +0.0057] | 0.0496 (0.0293) | OPEN |
| LATERAL:heading_mae_deg | +0.0187 / -0.0190 / +0.0103 | +0.0033 | [-0.0190, +0.0255] | 0.3494 (0.2358) | OPEN |
| LATERAL:curvature_mae_1pm | +0.0004 / -0.0017 / +0.0001 | -0.0004 | [-0.0021, +0.0014] | 0.0087 (0.0085) | OPEN |
| LATERAL:yaw_rate_mae_degps | +0.0145 / -0.0454 / +0.0043 | -0.0089 | [-0.0744, +0.0595] | 0.1843 (0.1341) | OPEN |
| TACTICAL:lon_err_rate | +0.0100 / -0.0113 / +0.0100 | +0.0029 | [-0.0126, +0.0154] | 0.0321 (0.0196) | OPEN |
| TACTICAL:lat_err_rate | +0.0000 / -0.0025 / +0.0000 | -0.0008 | [-0.0036, +0.0021] | 0.0129 (0.0108) | OPEN |
| TACTICAL:joint_err_rate | +0.0096 / -0.0108 / +0.0083 | +0.0024 | [-0.0125, +0.0147] | 0.0350 (0.0188) | OPEN |
| TACTICAL:ade_tac_m | +0.0073 / -0.0101 / +0.0082 | +0.0018 | [-0.1200, +0.1255] | 0.1888 (0.1743) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -0.1078 / +0.1068 / -0.1037 | -0.0349 | [-0.1636, +0.1082] | 0.2170 | OPEN |
| ade6_m|bulk | +0.1223 / -0.1249 / +0.1189 | +0.0388 | [-0.1621, +0.2321] | 0.0816 | OPEN |
| ade6_m|all | -0.0029 / +0.0011 / -0.0022 | -0.0013 | [-0.0910, +0.0887] | 0.1252 | OPEN |
| ade_tac_m|all | +0.0073 / -0.0101 / +0.0082 | +0.0018 | [-0.1200, +0.1255] | 0.1888 | OPEN |

## H RQ50KHBX minus H RQ50KHB

Seeds read [0, 1, 2] of [0, 1, 2]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0110 / -0.0078 / +0.0067 | +0.0033 | [-0.0295, +0.0375] | 0.0528 (0.0328) | OPEN |
| LONGITUDINAL:along_mae_m | -0.0043 / +0.0095 / -0.0115 | -0.0021 | [-0.0949, +0.0916] | 0.0960 (0.0956) | OPEN |
| LATERAL:cross_mae_m | +0.0026 / -0.0032 / +0.0053 | +0.0016 | [-0.0034, +0.0060] | 0.0496 (0.0293) | OPEN |
| LATERAL:heading_mae_deg | +0.0131 / -0.0169 / +0.0048 | +0.0003 | [-0.0183, +0.0193] | 0.3494 (0.2358) | OPEN |
| LATERAL:curvature_mae_1pm | +0.0007 / -0.0019 / -0.0004 | -0.0005 | [-0.0023, +0.0015] | 0.0087 (0.0085) | OPEN |
| LATERAL:yaw_rate_mae_degps | +0.0285 / -0.0747 / -0.0028 | -0.0163 | [-0.1021, +0.0754] | 0.1843 (0.1341) | OPEN |
| TACTICAL:lon_err_rate | +0.0079 / -0.0113 / +0.0046 | +0.0004 | [-0.0129, +0.0129] | 0.0321 (0.0196) | OPEN |
| TACTICAL:lat_err_rate | -0.0008 / -0.0029 / +0.0000 | -0.0013 | [-0.0042, +0.0017] | 0.0129 (0.0108) | OPEN |
| TACTICAL:joint_err_rate | +0.0067 / -0.0121 / +0.0067 | +0.0004 | [-0.0135, +0.0135] | 0.0350 (0.0188) | OPEN |
| TACTICAL:ade_tac_m | +0.0054 / +0.0003 / -0.0034 | +0.0008 | [-0.1217, +0.1279] | 0.1888 (0.1743) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -0.1049 / +0.1091 / -0.1054 | -0.0337 | [-0.1583, +0.1082] | 0.2170 | OPEN |
| ade6_m|bulk | +0.1165 / -0.1131 / +0.1046 | +0.0360 | [-0.1628, +0.2342] | 0.0816 | OPEN |
| ade6_m|all | -0.0039 / +0.0078 / -0.0096 | -0.0019 | [-0.0928, +0.0886] | 0.1252 | OPEN |
| ade_tac_m|all | +0.0054 / +0.0003 / -0.0034 | +0.0008 | [-0.1217, +0.1279] | 0.1888 | OPEN |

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
| H_RQ50KHBX_s0 | 2.4639 | 3.0368 | 1.0403 | 0.8294 | 0.4664 |
| H_RQ50KHBX_s1 | 2.3870 | 3.0406 | 1.0033 | 0.7936 | 0.4310 |
| H_RQ50KHBX_s2 | 2.3353 | 2.8685 | 0.9848 | 0.7804 | 0.4289 |
| H_RQ50KV1_s0 | 2.4834 | 3.1557 | 1.0346 | 0.8268 | 0.4602 |
| H_RQ50KV1_s1 | 2.4046 | 2.9481 | 1.0216 | 0.7969 | 0.4431 |
| H_RQ50KV1_s2 | 2.3602 | 2.9857 | 0.9815 | 0.7758 | 0.4189 |
| H_RQ50KV1X_s0 | 2.4805 | 3.0479 | 1.0457 | 0.8288 | 0.4698 |
| H_RQ50KV1X_s1 | 2.4058 | 3.0548 | 1.0100 | 0.7941 | 0.4323 |
| H_RQ50KV1X_s2 | 2.3580 | 2.8820 | 0.9938 | 0.7811 | 0.4273 |

## Not measured by this read

* LONGITUDINAL headway and time gap: GAP (R14a) no per-window lead block in the T1-kin dumps and none on the pod
* TACTICAL goal-setting (stop-goal decision): GAP (R14b) no per-arm goal label file
* STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: one training run per arm per seed; the two-level interval resamples the seeds present, and with two seeds it is wide by construction;
a separated interval is necessary and not sufficient, which is why the rule also asks for the spread of the baseline seeds.
