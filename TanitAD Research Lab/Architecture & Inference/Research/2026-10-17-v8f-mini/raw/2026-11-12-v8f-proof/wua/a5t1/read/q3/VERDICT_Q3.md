# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 9}
* q1_window_counts: PASS  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "A5T_ML"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.16651000197376487, "D_read": 0.16651000197376492, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: True

## Run-to-run spread of the baseline

Arm A5T_M0, seeds present [0, 1, 2] of requested [0, 1, 2]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## A5T ML minus A5T MC

Seeds read [0, 1, 2] of [0, 1, 2]. **Q3: PRELIMINARY (COST-LATERAL GAIN-LATERAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0102 / -0.0018 / -0.0004 | -0.0042 | [-0.0167, +0.0086] | 0.0555 (0.0366) | OPEN |
| LONGITUDINAL:along_mae_m | -0.0063 / +0.0206 / +0.0279 | +0.0141 | [-0.0161, +0.0470] | 0.1024 (0.0740) | OPEN |
| LATERAL:cross_mae_m | +0.0414 / +0.0537 / +0.0509 | +0.0487 | [+0.0249, +0.0801] | 0.0443 (0.0332) | WORSE |
| LATERAL:heading_mae_deg | +0.0920 / +0.1102 / +0.1462 | +0.1161 | [+0.0487, +0.1998] | 0.3651 (0.2763) | INSIDE-SPREAD |
| LATERAL:curvature_mae_1pm | -0.0070 / -0.0138 / -0.0053 | -0.0087 | [-0.0149, -0.0038] | 0.0071 (0.0049) | BETTER |
| LATERAL:yaw_rate_mae_degps | -0.3582 / -0.6943 / -0.3436 | -0.4654 | [-0.7484, -0.2383] | 0.2955 (0.2005) | BETTER |
| TACTICAL:lon_err_rate | -0.0050 / -0.0038 / -0.0092 | -0.0060 | [-0.0139, +0.0008] | 0.0375 (0.0300) | OPEN |
| TACTICAL:lat_err_rate | +0.0042 / -0.0021 / -0.0042 | -0.0007 | [-0.0074, +0.0065] | 0.0142 (0.0125) | OPEN |
| TACTICAL:joint_err_rate | -0.0017 / -0.0029 / -0.0092 | -0.0046 | [-0.0129, +0.0024] | 0.0404 (0.0283) | OPEN |
| TACTICAL:ade_tac_m | +0.0274 / +0.0794 / +0.0827 | +0.0632 | [+0.0082, +0.1288] | 0.1944 (0.1534) | INSIDE-SPREAD |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +0.0393 / +0.1071 / +0.1001 | +0.0822 | [+0.0170, +0.1586] | 0.1683 | INSIDE-SPREAD |
| ade6_m|bulk | -0.0035 / -0.0038 / +0.0062 | -0.0004 | [-0.0270, +0.0235] | 0.0825 | OPEN |
| ade6_m|all | +0.0198 / +0.0566 / +0.0573 | +0.0445 | [+0.0065, +0.0900] | 0.1292 | INSIDE-SPREAD |
| ade_tac_m|all | +0.0274 / +0.0794 / +0.0827 | +0.0632 | [+0.0082, +0.1288] | 0.1944 | INSIDE-SPREAD |

## A5T ML minus A5T M0

Seeds read [0, 1, 2] of [0, 1, 2]. **Q3: PRELIMINARY (COST-LATERAL GAIN-LATERAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0082 / +0.0007 / +0.0006 | -0.0023 | [-0.0150, +0.0110] | 0.0555 (0.0366) | OPEN |
| LONGITUDINAL:along_mae_m | +0.0093 / +0.0332 / +0.0331 | +0.0252 | [-0.0064, +0.0611] | 0.1024 (0.0740) | OPEN |
| LATERAL:cross_mae_m | +0.0704 / +0.0809 / +0.0685 | +0.0733 | [+0.0409, +0.1135] | 0.0443 (0.0332) | WORSE |
| LATERAL:heading_mae_deg | +0.1872 / +0.1907 / +0.2091 | +0.1957 | [+0.1058, +0.3008] | 0.3651 (0.2763) | INSIDE-SPREAD |
| LATERAL:curvature_mae_1pm | -0.0078 / -0.0159 / -0.0067 | -0.0101 | [-0.0170, -0.0050] | 0.0071 (0.0049) | BETTER |
| LATERAL:yaw_rate_mae_degps | -0.3821 / -0.7458 / -0.3316 | -0.4865 | [-0.7936, -0.2404] | 0.2955 (0.2005) | BETTER |
| TACTICAL:lon_err_rate | -0.0046 / -0.0021 / -0.0075 | -0.0047 | [-0.0126, +0.0022] | 0.0375 (0.0300) | OPEN |
| TACTICAL:lat_err_rate | +0.0075 / +0.0004 / +0.0013 | +0.0031 | [-0.0049, +0.0110] | 0.0142 (0.0125) | OPEN |
| TACTICAL:joint_err_rate | +0.0013 / +0.0008 / -0.0050 | -0.0010 | [-0.0100, +0.0071] | 0.0404 (0.0283) | OPEN |
| TACTICAL:ade_tac_m | +0.0809 / +0.1279 / +0.1137 | +0.1075 | [+0.0407, +0.1823] | 0.1944 (0.1534) | INSIDE-SPREAD |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +0.1059 / +0.1654 / +0.1354 | +0.1356 | [+0.0583, +0.2275] | 0.1683 | INSIDE-SPREAD |
| ade6_m|bulk | -0.0032 / -0.0004 / +0.0101 | +0.0021 | [-0.0253, +0.0265] | 0.0825 | OPEN |
| ade6_m|all | +0.0561 / +0.0898 / +0.0782 | +0.0747 | [+0.0290, +0.1264] | 0.1292 | INSIDE-SPREAD |
| ade_tac_m|all | +0.0809 / +0.1279 / +0.1137 | +0.1075 | [+0.0407, +0.1823] | 0.1944 | INSIDE-SPREAD |

## A5T MC minus A5T M0

Seeds read [0, 1, 2] of [0, 1, 2]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0020 / +0.0025 / +0.0011 | +0.0019 | [+0.0000, +0.0037] | 0.0555 (0.0366) | INSIDE-SPREAD |
| LONGITUDINAL:along_mae_m | +0.0157 / +0.0126 / +0.0051 | +0.0111 | [+0.0031, +0.0209] | 0.1024 (0.0740) | INSIDE-SPREAD |
| LATERAL:cross_mae_m | +0.0290 / +0.0272 / +0.0175 | +0.0246 | [+0.0075, +0.0462] | 0.0443 (0.0332) | INSIDE-SPREAD |
| LATERAL:heading_mae_deg | +0.0952 / +0.0838 / +0.0629 | +0.0806 | [+0.0320, +0.1414] | 0.3651 (0.2763) | INSIDE-SPREAD |
| LATERAL:curvature_mae_1pm | -0.0009 / -0.0021 / -0.0019 | -0.0016 | [-0.0036, -0.0003] | 0.0071 (0.0049) | INSIDE-SPREAD |
| LATERAL:yaw_rate_mae_degps | -0.0239 / -0.0516 / -0.0023 | -0.0259 | [-0.0808, +0.0231] | 0.2955 (0.2005) | OPEN |
| TACTICAL:lon_err_rate | +0.0004 / +0.0017 / +0.0017 | +0.0013 | [-0.0003, +0.0033] | 0.0375 (0.0300) | OPEN |
| TACTICAL:lat_err_rate | +0.0033 / +0.0025 / +0.0054 | +0.0038 | [-0.0008, +0.0090] | 0.0142 (0.0125) | OPEN |
| TACTICAL:joint_err_rate | +0.0029 / +0.0038 / +0.0042 | +0.0036 | [-0.0003, +0.0083] | 0.0404 (0.0283) | OPEN |
| TACTICAL:ade_tac_m | +0.0535 / +0.0485 / +0.0310 | +0.0444 | [+0.0177, +0.0765] | 0.1944 (0.1534) | INSIDE-SPREAD |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +0.0666 / +0.0583 / +0.0353 | +0.0534 | [+0.0198, +0.0936] | 0.1683 | INSIDE-SPREAD |
| ade6_m|bulk | +0.0003 / +0.0033 / +0.0039 | +0.0025 | [-0.0013, +0.0068] | 0.0825 | OPEN |
| ade6_m|all | +0.0364 / +0.0332 / +0.0210 | +0.0302 | [+0.0121, +0.0520] | 0.1292 | INSIDE-SPREAD |
| ade_tac_m|all | +0.0535 / +0.0485 / +0.0310 | +0.0444 | [+0.0177, +0.0765] | 0.1944 | INSIDE-SPREAD |

## Arm levels (mean over windows)

| arm | ADE6 all (m) | ADE6 critical (m) | speed MAE (m/s) | cross-track MAE (m) | joint class error rate |
|---|---|---|---|---|---|
| A5T_M0_s0 | 2.2395 | 3.0629 | 0.9774 | 0.8314 | 0.4639 |
| A5T_M0_s1 | 2.1375 | 2.9394 | 0.9408 | 0.7982 | 0.4356 |
| A5T_M0_s2 | 2.1103 | 2.8946 | 0.9219 | 0.7872 | 0.4235 |
| A5T_MC_s0 | 2.2759 | 3.1296 | 0.9793 | 0.8604 | 0.4669 |
| A5T_MC_s1 | 2.1708 | 2.9977 | 0.9433 | 0.8254 | 0.4393 |
| A5T_MC_s2 | 2.1313 | 2.9299 | 0.9229 | 0.8047 | 0.4277 |
| A5T_ML_s0 | 2.2957 | 3.1689 | 0.9691 | 0.9018 | 0.4652 |
| A5T_ML_s1 | 2.2273 | 3.1048 | 0.9415 | 0.8791 | 0.4364 |
| A5T_ML_s2 | 2.1885 | 3.0300 | 0.9225 | 0.8556 | 0.4185 |

## Not measured by this read

* LONGITUDINAL headway and time gap: GAP (R14a) no per-window lead block in the T1-kin dumps and none on the pod
* TACTICAL goal-setting (stop-goal decision): GAP (R14b) no per-arm goal label file
* STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: one training run per arm per seed; the two-level interval resamples the seeds present, and with two seeds it is wide by construction;
a separated interval is necessary and not sufficient, which is why the rule also asks for the spread of the baseline seeds.
