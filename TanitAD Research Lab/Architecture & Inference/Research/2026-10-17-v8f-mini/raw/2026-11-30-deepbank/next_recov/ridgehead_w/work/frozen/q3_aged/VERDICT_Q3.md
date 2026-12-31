# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 6}
* q1_window_counts: FAIL  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 1271, "n_episodes": 141, "n_crit": 727, "n_bulk": 544}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "I10RGW_RR50E1P30"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.23131538508568195, "D_read": 0.231315385085682, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: False

## Run-to-run spread of the baseline

Arm I10T9r_RR50E1P30, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## I10RGW RR50E1P30 minus I10BS RR50E1P30

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST GAIN-LONGITUDINAL GAIN-TACTICAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.1717 / -0.3079 | -0.2398 | [-0.3974, -0.0998] | 0.0771 (0.0771) | BETTER |
| LONGITUDINAL:along_mae_m | -0.5978 / -1.1817 | -0.8897 | [-1.5449, -0.2634] | 0.3016 (0.3016) | BETTER |
| LATERAL:cross_mae_m | +0.0897 / +0.1114 | +0.1005 | [-0.0242, +0.2348] | 0.0097 (0.0097) | OPEN |
| LATERAL:heading_mae_deg | -0.2988 / -3.5047 | -1.9017 | [-4.9026, +0.2504] | 3.6108 (3.6108) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0685 / -0.0669 | -0.0677 | [-0.1082, -0.0336] | 0.1182 (0.1182) | INSIDE-SPREAD |
| LATERAL:yaw_rate_mae_degps | -2.5612 / -4.4688 | -3.5150 | [-5.7992, -1.5336] | 4.3900 (4.3900) | INSIDE-SPREAD |
| TACTICAL:lon_err_rate | +0.0181 / +0.0094 | +0.0138 | [-0.0055, +0.0346] | 0.0157 (0.0157) | OPEN |
| TACTICAL:lat_err_rate | -0.0307 / -0.0425 | -0.0366 | [-0.0622, -0.0122] | 0.0386 (0.0386) | INSIDE-SPREAD |
| TACTICAL:joint_err_rate | +0.0071 / +0.0039 | +0.0055 | [-0.0051, +0.0162] | 0.0000 (0.0000) | OPEN |
| TACTICAL:ade_tac_m | -0.6941 / -1.2891 | -0.9916 | [-1.7001, -0.3065] | 0.3188 (0.3188) | BETTER |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -0.7752 / -1.2652 | -1.0202 | [-1.7421, -0.3145] | 0.2177 | BETTER |
| ade6_m|bulk | -0.2464 / -0.7781 | -0.5122 | [-1.2850, +0.1987] | 0.3636 | OPEN |
| ade6_m|all | -0.5489 / -1.0567 | -0.8028 | [-1.3970, -0.2203] | 0.2801 | BETTER |
| ade_tac_m|all | -0.6941 / -1.2891 | -0.9916 | [-1.7001, -0.3065] | 0.3188 | BETTER |

## Arm levels (mean over windows)

| arm | ADE6 all (m) | ADE6 critical (m) | speed MAE (m/s) | cross-track MAE (m) | joint class error rate |
|---|---|---|---|---|---|
| I10BS_RR50E1P30_s0 | 13.7097 | 16.0069 | 3.0808 | 4.8141 | 0.9276 |
| I10BS_RR50E1P30_s1 | 13.8222 | 16.3476 | 3.0993 | 4.9160 | 0.9371 |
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
