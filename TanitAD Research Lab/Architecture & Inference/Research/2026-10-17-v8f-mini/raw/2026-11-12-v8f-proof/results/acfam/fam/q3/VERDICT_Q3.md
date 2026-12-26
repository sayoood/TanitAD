# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 10}
* q1_window_counts: PASS  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "AC_RKHI"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.054109090136465254, "D_read": 0.054109090136465254, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: True

## Run-to-run spread of the baseline

Arm AC_CTL, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## AC RKHI minus AC CTL

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0016 / +0.0018 | +0.0001 | [-0.0034, +0.0042] | 0.0180 (0.0180) | OPEN |
| LONGITUDINAL:along_mae_m | -0.0055 / +0.0039 | -0.0008 | [-0.0104, +0.0095] | 0.0285 (0.0285) | OPEN |
| LATERAL:cross_mae_m | +0.0047 / -0.0012 | +0.0017 | [-0.0099, +0.0132] | 0.0251 (0.0251) | OPEN |
| LATERAL:heading_mae_deg | +0.0252 / -0.0158 | +0.0047 | [-0.0468, +0.0533] | 0.1717 (0.1717) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0001 / -0.0004 | -0.0002 | [-0.0033, +0.0025] | 0.0050 (0.0050) | OPEN |
| LATERAL:yaw_rate_mae_degps | +0.0812 / -0.0514 | +0.0149 | [-0.1278, +0.1340] | 0.0679 (0.0679) | OPEN |
| TACTICAL:lon_err_rate | +0.0000 / -0.0017 | -0.0008 | [-0.0050, +0.0033] | 0.0029 (0.0029) | OPEN |
| TACTICAL:lat_err_rate | -0.0025 / +0.0000 | -0.0013 | [-0.0060, +0.0029] | 0.0125 (0.0125) | OPEN |
| TACTICAL:joint_err_rate | -0.0046 / +0.0000 | -0.0023 | [-0.0077, +0.0031] | 0.0088 (0.0088) | OPEN |
| TACTICAL:ade_tac_m | -0.0005 / +0.0063 | +0.0029 | [-0.0123, +0.0199] | 0.0814 (0.0814) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +0.0049 / -0.0001 | +0.0024 | [-0.0150, +0.0200] | 0.0506 | OPEN |
| ade6_m|bulk | -0.0067 / +0.0091 | +0.0012 | [-0.0111, +0.0151] | 0.0578 | OPEN |
| ade6_m|all | -0.0004 / +0.0041 | +0.0019 | [-0.0084, +0.0133] | 0.0539 | OPEN |
| ade_tac_m|all | -0.0005 / +0.0063 | +0.0029 | [-0.0123, +0.0199] | 0.0814 | OPEN |

## AC RKLO minus AC CTL

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST GAIN-LATERAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0016 / +0.0048 | +0.0032 | [-0.0004, +0.0068] | 0.0180 (0.0180) | OPEN |
| LONGITUDINAL:along_mae_m | +0.0044 / +0.0021 | +0.0033 | [-0.0036, +0.0101] | 0.0285 (0.0285) | OPEN |
| LATERAL:cross_mae_m | +0.0116 / -0.0020 | +0.0048 | [-0.0086, +0.0173] | 0.0251 (0.0251) | OPEN |
| LATERAL:heading_mae_deg | +0.0286 / -0.0336 | -0.0025 | [-0.0572, +0.0575] | 0.1717 (0.1717) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0022 / -0.0009 | -0.0015 | [-0.0042, +0.0008] | 0.0050 (0.0050) | OPEN |
| LATERAL:yaw_rate_mae_degps | -0.0702 / -0.1067 | -0.0885 | [-0.1880, -0.0166] | 0.0679 (0.0679) | BETTER |
| TACTICAL:lon_err_rate | +0.0004 / -0.0013 | -0.0004 | [-0.0042, +0.0038] | 0.0029 (0.0029) | OPEN |
| TACTICAL:lat_err_rate | -0.0042 / +0.0000 | -0.0021 | [-0.0067, +0.0027] | 0.0125 (0.0125) | OPEN |
| TACTICAL:joint_err_rate | -0.0029 / -0.0017 | -0.0023 | [-0.0067, +0.0019] | 0.0088 (0.0088) | OPEN |
| TACTICAL:ade_tac_m | +0.0189 / -0.0001 | +0.0094 | [-0.0097, +0.0278] | 0.0814 (0.0814) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +0.0250 / -0.0073 | +0.0089 | [-0.0178, +0.0344] | 0.0506 | OPEN |
| ade6_m|bulk | -0.0011 / +0.0084 | +0.0037 | [-0.0055, +0.0124] | 0.0578 | OPEN |
| ade6_m|all | +0.0131 / -0.0001 | +0.0065 | [-0.0066, +0.0192] | 0.0539 | OPEN |
| ade_tac_m|all | +0.0189 / -0.0001 | +0.0094 | [-0.0097, +0.0278] | 0.0814 | OPEN |

## AC AXRK minus AC CTL

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0009 / +0.0055 | +0.0032 | [-0.0017, +0.0081] | 0.0180 (0.0180) | OPEN |
| LONGITUDINAL:along_mae_m | +0.0051 / +0.0032 | +0.0042 | [-0.0040, +0.0123] | 0.0285 (0.0285) | OPEN |
| LATERAL:cross_mae_m | +0.0159 / +0.0030 | +0.0094 | [-0.0034, +0.0229] | 0.0251 (0.0251) | OPEN |
| LATERAL:heading_mae_deg | +0.0429 / -0.0354 | +0.0038 | [-0.0556, +0.0686] | 0.1717 (0.1717) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0029 / -0.0006 | -0.0017 | [-0.0056, +0.0017] | 0.0050 (0.0050) | OPEN |
| LATERAL:yaw_rate_mae_degps | -0.0539 / -0.1007 | -0.0773 | [-0.2039, +0.0340] | 0.0679 (0.0679) | OPEN |
| TACTICAL:lon_err_rate | -0.0038 / +0.0013 | -0.0013 | [-0.0075, +0.0046] | 0.0029 (0.0029) | OPEN |
| TACTICAL:lat_err_rate | -0.0004 / +0.0017 | +0.0006 | [-0.0038, +0.0050] | 0.0125 (0.0125) | OPEN |
| TACTICAL:joint_err_rate | -0.0054 / -0.0029 | -0.0042 | [-0.0094, +0.0008] | 0.0088 (0.0088) | OPEN |
| TACTICAL:ade_tac_m | +0.0222 / +0.0073 | +0.0148 | [-0.0021, +0.0345] | 0.0814 (0.0814) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +0.0283 / +0.0035 | +0.0159 | [-0.0056, +0.0398] | 0.0506 | OPEN |
| ade6_m|bulk | +0.0005 / +0.0069 | +0.0037 | [-0.0077, +0.0146] | 0.0578 | OPEN |
| ade6_m|all | +0.0156 / +0.0050 | +0.0103 | [-0.0013, +0.0240] | 0.0539 | OPEN |
| ade_tac_m|all | +0.0222 / +0.0073 | +0.0148 | [-0.0021, +0.0345] | 0.0814 | OPEN |

## AC AX1 minus AC CTL

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0013 / +0.0065 | +0.0039 | [-0.0015, +0.0094] | 0.0180 (0.0180) | OPEN |
| LONGITUDINAL:along_mae_m | +0.0054 / +0.0079 | +0.0066 | [-0.0025, +0.0158] | 0.0285 (0.0285) | OPEN |
| LATERAL:cross_mae_m | +0.0076 / -0.0010 | +0.0033 | [-0.0074, +0.0145] | 0.0251 (0.0251) | OPEN |
| LATERAL:heading_mae_deg | -0.0027 / -0.0386 | -0.0206 | [-0.0754, +0.0276] | 0.1717 (0.1717) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0027 / +0.0027 | +0.0000 | [-0.0045, +0.0043] | 0.0050 (0.0050) | OPEN |
| LATERAL:yaw_rate_mae_degps | -0.0254 / +0.0619 | +0.0183 | [-0.0822, +0.1199] | 0.0679 (0.0679) | OPEN |
| TACTICAL:lon_err_rate | +0.0008 / -0.0004 | +0.0002 | [-0.0046, +0.0046] | 0.0029 (0.0029) | OPEN |
| TACTICAL:lat_err_rate | -0.0008 / -0.0038 | -0.0023 | [-0.0069, +0.0021] | 0.0125 (0.0125) | OPEN |
| TACTICAL:joint_err_rate | -0.0017 / -0.0029 | -0.0023 | [-0.0067, +0.0021] | 0.0088 (0.0088) | OPEN |
| TACTICAL:ade_tac_m | +0.0098 / +0.0126 | +0.0112 | [-0.0039, +0.0268] | 0.0814 (0.0814) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +0.0210 / +0.0007 | +0.0109 | [-0.0100, +0.0306] | 0.0506 | OPEN |
| ade6_m|bulk | -0.0095 / +0.0168 | +0.0036 | [-0.0171, +0.0235] | 0.0578 | OPEN |
| ade6_m|all | +0.0071 / +0.0080 | +0.0076 | [-0.0028, +0.0182] | 0.0539 | OPEN |
| ade_tac_m|all | +0.0098 / +0.0126 | +0.0112 | [-0.0039, +0.0268] | 0.0814 | OPEN |

## AC AXRK minus AC RKHI

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0025 / +0.0037 | +0.0031 | [-0.0005, +0.0071] | 0.0180 (0.0180) | OPEN |
| LONGITUDINAL:along_mae_m | +0.0107 / -0.0007 | +0.0050 | [-0.0066, +0.0152] | 0.0285 (0.0285) | OPEN |
| LATERAL:cross_mae_m | +0.0112 / +0.0042 | +0.0077 | [-0.0011, +0.0163] | 0.0251 (0.0251) | OPEN |
| LATERAL:heading_mae_deg | +0.0132 / -0.0251 | -0.0059 | [-0.0485, +0.0376] | 0.1717 (0.1717) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0026 / -0.0006 | -0.0016 | [-0.0052, +0.0021] | 0.0050 (0.0050) | OPEN |
| LATERAL:yaw_rate_mae_degps | -0.1368 / -0.0543 | -0.0955 | [-0.2246, +0.0272] | 0.0679 (0.0679) | OPEN |
| TACTICAL:lon_err_rate | -0.0038 / +0.0029 | -0.0004 | [-0.0071, +0.0058] | 0.0029 (0.0029) | OPEN |
| TACTICAL:lat_err_rate | +0.0021 / +0.0017 | +0.0019 | [-0.0025, +0.0062] | 0.0125 (0.0125) | OPEN |
| TACTICAL:joint_err_rate | -0.0008 / -0.0029 | -0.0019 | [-0.0067, +0.0029] | 0.0088 (0.0088) | OPEN |
| TACTICAL:ade_tac_m | +0.0228 / +0.0010 | +0.0119 | [-0.0087, +0.0311] | 0.0814 (0.0814) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +0.0233 / +0.0036 | +0.0134 | [-0.0063, +0.0323] | 0.0506 | OPEN |
| ade6_m|bulk | +0.0072 / -0.0022 | +0.0025 | [-0.0100, +0.0146] | 0.0578 | OPEN |
| ade6_m|all | +0.0160 / +0.0009 | +0.0085 | [-0.0055, +0.0217] | 0.0539 | OPEN |
| ade_tac_m|all | +0.0228 / +0.0010 | +0.0119 | [-0.0087, +0.0311] | 0.0814 | OPEN |

## Arm levels (mean over windows)

| arm | ADE6 all (m) | ADE6 critical (m) | speed MAE (m/s) | cross-track MAE (m) | joint class error rate |
|---|---|---|---|---|---|
| AC_AX1_s0 | 2.1692 | 2.9653 | 0.9570 | 0.8125 | 0.4464 |
| AC_AX1_s1 | 2.1162 | 2.8944 | 0.9442 | 0.7788 | 0.4364 |
| AC_AXRK_s0 | 2.1777 | 2.9726 | 0.9567 | 0.8208 | 0.4427 |
| AC_AXRK_s1 | 2.1132 | 2.8972 | 0.9432 | 0.7828 | 0.4364 |
| AC_CTL_s0 | 2.1621 | 2.9443 | 0.9558 | 0.8049 | 0.4481 |
| AC_CTL_s1 | 2.1082 | 2.8937 | 0.9377 | 0.7798 | 0.4393 |
| AC_RKHI_s0 | 2.1617 | 2.9493 | 0.9542 | 0.8096 | 0.4435 |
| AC_RKHI_s1 | 2.1123 | 2.8936 | 0.9395 | 0.7786 | 0.4393 |
| AC_RKLO_s0 | 2.1752 | 2.9694 | 0.9573 | 0.8165 | 0.4452 |
| AC_RKLO_s1 | 2.1081 | 2.8864 | 0.9425 | 0.7778 | 0.4377 |

## Not measured by this read

* LONGITUDINAL headway and time gap: GAP (R14a) no per-window lead block in the T1-kin dumps and none on the pod
* TACTICAL goal-setting (stop-goal decision): GAP (R14b) no per-arm goal label file
* STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: one training run per arm per seed; the two-level interval resamples the seeds present, and with two seeds it is wide by construction;
a separated interval is necessary and not sufficient, which is why the rule also asks for the spread of the baseline seeds.
