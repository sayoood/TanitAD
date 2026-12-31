# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 6}
* q1_window_counts: PASS  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "I10D9K_RR50E1"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.11888777529853978, "D_read": 0.11888777529853979, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: True

## Run-to-run spread of the baseline

Arm I10D3K_RR50E1, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## I10D9K RR50E1 minus I10D3K RR50E1

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST GAIN-LATERAL GAIN-TACTICAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0682 / -0.0058 | -0.0370 | [-0.0804, +0.0041] | 0.0396 (0.0396) | OPEN |
| LONGITUDINAL:along_mae_m | -0.1326 / +0.0140 | -0.0593 | [-0.1564, +0.0331] | 0.1081 (0.1081) | OPEN |
| LATERAL:cross_mae_m | -0.0354 / -0.0049 | -0.0201 | [-0.0461, +0.0055] | 0.0165 (0.0165) | OPEN |
| LATERAL:heading_mae_deg | -0.2043 / -0.0592 | -0.1318 | [-0.3045, +0.0550] | 0.1981 (0.1981) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0173 / -0.0039 | -0.0106 | [-0.0218, +0.0010] | 0.0054 (0.0054) | OPEN |
| LATERAL:yaw_rate_mae_degps | -1.0928 / -0.3342 | -0.7135 | [-1.3325, -0.1567] | 0.1640 (0.1640) | BETTER |
| TACTICAL:lon_err_rate | -0.0333 / -0.0092 | -0.0213 | [-0.0444, -0.0029] | 0.0150 (0.0150) | BETTER |
| TACTICAL:lat_err_rate | -0.0188 / -0.0167 | -0.0177 | [-0.0267, -0.0090] | 0.0088 (0.0088) | BETTER |
| TACTICAL:joint_err_rate | -0.0392 / -0.0204 | -0.0298 | [-0.0492, -0.0131] | 0.0121 (0.0121) | BETTER |
| TACTICAL:ade_tac_m | -0.2310 / +0.0144 | -0.1083 | [-0.2678, +0.0427] | 0.1803 (0.1803) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -0.1722 / +0.0406 | -0.0658 | [-0.2022, +0.0718] | 0.2139 | OPEN |
| ade6_m|bulk | -0.1275 / -0.0189 | -0.0732 | [-0.1598, -0.0030] | 0.0286 | BETTER |
| ade6_m|all | -0.1518 / +0.0135 | -0.0692 | [-0.1768, +0.0326] | 0.1294 | OPEN |
| ade_tac_m|all | -0.2310 / +0.0144 | -0.1083 | [-0.2678, +0.0427] | 0.1803 | OPEN |

## I10D3K RR50E1 minus I10RH RR50E1

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (COST-LATERAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0130 / +0.0062 | +0.0096 | [+0.0023, +0.0174] | 0.0396 (0.0396) | INSIDE-SPREAD |
| LONGITUDINAL:along_mae_m | +0.0162 / +0.0040 | +0.0101 | [-0.0057, +0.0269] | 0.1081 (0.1081) | OPEN |
| LATERAL:cross_mae_m | -0.0179 / -0.0051 | -0.0115 | [-0.0226, +0.0003] | 0.0165 (0.0165) | OPEN |
| LATERAL:heading_mae_deg | -0.0501 / +0.0125 | -0.0188 | [-0.0884, +0.0505] | 0.1981 (0.1981) | OPEN |
| LATERAL:curvature_mae_1pm | +0.0042 / +0.0057 | +0.0049 | [+0.0011, +0.0092] | 0.0054 (0.0054) | INSIDE-SPREAD |
| LATERAL:yaw_rate_mae_degps | +0.2321 / +0.1719 | +0.2020 | [+0.0401, +0.3853] | 0.1640 (0.1640) | WORSE |
| TACTICAL:lon_err_rate | +0.0042 / +0.0088 | +0.0065 | [-0.0017, +0.0146] | 0.0150 (0.0150) | OPEN |
| TACTICAL:lat_err_rate | -0.0017 / +0.0004 | -0.0006 | [-0.0058, +0.0050] | 0.0088 (0.0088) | OPEN |
| TACTICAL:joint_err_rate | +0.0042 / +0.0083 | +0.0063 | [-0.0021, +0.0140] | 0.0121 (0.0121) | OPEN |
| TACTICAL:ade_tac_m | +0.0067 / +0.0008 | +0.0038 | [-0.0173, +0.0230] | 0.1803 (0.1803) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -0.0170 / -0.0139 | -0.0155 | [-0.0352, +0.0028] | 0.2139 | OPEN |
| ade6_m|bulk | +0.0308 / +0.0168 | +0.0238 | [+0.0081, +0.0418] | 0.0286 | INSIDE-SPREAD |
| ade6_m|all | +0.0048 / +0.0001 | +0.0024 | [-0.0121, +0.0157] | 0.1294 | OPEN |
| ade_tac_m|all | +0.0067 / +0.0008 | +0.0038 | [-0.0173, +0.0230] | 0.1803 | OPEN |

## Arm levels (mean over windows)

| arm | ADE6 all (m) | ADE6 critical (m) | speed MAE (m/s) | cross-track MAE (m) | joint class error rate |
|---|---|---|---|---|---|
| I10D3K_RR50E1_s0 | 2.4590 | 3.1484 | 1.0340 | 0.8085 | 0.4573 |
| I10D3K_RR50E1_s1 | 2.3296 | 2.9345 | 0.9943 | 0.7920 | 0.4452 |
| I10D9K_RR50E1_s0 | 2.3072 | 2.9762 | 0.9658 | 0.7732 | 0.4181 |
| I10D9K_RR50E1_s1 | 2.3431 | 2.9751 | 0.9885 | 0.7871 | 0.4248 |
| I10RH_RR50E1_s0 | 2.4542 | 3.1655 | 1.0209 | 0.8264 | 0.4531 |
| I10RH_RR50E1_s1 | 2.3296 | 2.9485 | 0.9881 | 0.7970 | 0.4368 |

## Not measured by this read

* LONGITUDINAL headway and time gap: GAP (R14a) no per-window lead block in the T1-kin dumps and none on the pod
* TACTICAL goal-setting (stop-goal decision): GAP (R14b) no per-arm goal label file
* STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: one training run per arm per seed; the two-level interval resamples the seeds present, and with two seeds it is wide by construction;
a separated interval is necessary and not sufficient, which is why the rule also asks for the spread of the baseline seeds.
