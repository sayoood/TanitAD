# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 6}
* q1_window_counts: FAIL  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 1271, "n_episodes": 141, "n_crit": 727, "n_bulk": 544}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "I10BS4_RR50E1P30"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.23131538508568195, "D_read": 0.231315385085682, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: False

## Run-to-run spread of the baseline

Arm I10T9r_RR50E1P30, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## I10BS4 RR50E1P30 minus I10T9r RR50E1P30

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (COST-LATERAL GAIN-LONGITUDINAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.1032 / -0.0961 | -0.0996 | [-0.1648, -0.0349] | 0.0771 (0.0771) | BETTER |
| LONGITUDINAL:along_mae_m | -0.2440 / -0.2672 | -0.2556 | [-0.5335, +0.0235] | 0.3016 (0.3016) | OPEN |
| LATERAL:cross_mae_m | +0.1950 / +0.1788 | +0.1869 | [+0.0624, +0.3112] | 0.0097 (0.0097) | WORSE |
| LATERAL:heading_mae_deg | -1.2063 / -5.3986 | -3.3025 | [-6.9816, -0.6960] | 3.6108 (3.6108) | INSIDE-SPREAD |
| LATERAL:curvature_mae_1pm | -0.0957 / -0.0285 | -0.0621 | [-0.1260, -0.0201] | 0.1182 (0.1182) | INSIDE-SPREAD |
| LATERAL:yaw_rate_mae_degps | -2.1417 / -2.3524 | -2.2471 | [-3.2035, -1.4098] | 4.3900 (4.3900) | INSIDE-SPREAD |
| TACTICAL:lon_err_rate | +0.0134 / +0.0000 | +0.0067 | [-0.0118, +0.0252] | 0.0157 (0.0157) | OPEN |
| TACTICAL:lat_err_rate | -0.0008 / +0.0197 | +0.0094 | [-0.0126, +0.0358] | 0.0386 (0.0386) | OPEN |
| TACTICAL:joint_err_rate | -0.0024 / +0.0047 | +0.0012 | [-0.0094, +0.0122] | 0.0000 (0.0000) | OPEN |
| TACTICAL:ade_tac_m | -0.3490 / -0.1953 | -0.2721 | [-0.5946, +0.0552] | 0.3188 (0.3188) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -0.3560 / -0.1603 | -0.2581 | [-0.6527, +0.1320] | 0.2177 | OPEN |
| ade6_m|bulk | -0.0866 / -0.0889 | -0.0877 | [-0.3963, +0.2125] | 0.3636 | OPEN |
| ade6_m|all | -0.2407 / -0.1297 | -0.1852 | [-0.4572, +0.0912] | 0.2801 | OPEN |
| ade_tac_m|all | -0.3490 / -0.1953 | -0.2721 | [-0.5946, +0.0552] | 0.3188 | OPEN |

## I10BS4 RR50E1P30 minus I10BS RR50E1P30

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0521 / -0.0364 | +0.0079 | [-0.0618, +0.0712] | 0.0771 (0.0771) | OPEN |
| LONGITUDINAL:along_mae_m | +0.2168 / -0.0986 | +0.0591 | [-0.2000, +0.3179] | 0.3016 (0.3016) | OPEN |
| LATERAL:cross_mae_m | +0.1612 / +0.0529 | +0.1070 | [-0.0310, +0.2362] | 0.0097 (0.0097) | OPEN |
| LATERAL:heading_mae_deg | +0.5075 / -2.4537 | -0.9731 | [-3.4908, +0.7969] | 3.6108 (3.6108) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0016 / -0.0458 | -0.0237 | [-0.0637, +0.0026] | 0.1182 (0.1182) | OPEN |
| LATERAL:yaw_rate_mae_degps | +0.0476 / -1.8981 | -0.9252 | [-2.3401, +0.2544] | 4.3900 (4.3900) | OPEN |
| TACTICAL:lon_err_rate | +0.0126 / -0.0016 | +0.0055 | [-0.0106, +0.0220] | 0.0157 (0.0157) | OPEN |
| TACTICAL:lat_err_rate | -0.0079 / +0.0087 | +0.0004 | [-0.0193, +0.0228] | 0.0386 (0.0386) | OPEN |
| TACTICAL:joint_err_rate | +0.0008 / -0.0016 | -0.0004 | [-0.0098, +0.0091] | 0.0000 (0.0000) | OPEN |
| TACTICAL:ade_tac_m | +0.2674 / -0.0859 | +0.0907 | [-0.2187, +0.3789] | 0.3188 (0.3188) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +0.2347 / -0.1278 | +0.0535 | [-0.2886, +0.3787] | 0.2177 | OPEN |
| ade6_m|bulk | +0.2553 / +0.0818 | +0.1685 | [-0.0631, +0.3734] | 0.3636 | OPEN |
| ade6_m|all | +0.2435 / -0.0381 | +0.1027 | [-0.1485, +0.3380] | 0.2801 | OPEN |
| ade_tac_m|all | +0.2674 / -0.0859 | +0.0907 | [-0.2187, +0.3789] | 0.3188 | OPEN |

## Arm levels (mean over windows)

| arm | ADE6 all (m) | ADE6 critical (m) | speed MAE (m/s) | cross-track MAE (m) | joint class error rate |
|---|---|---|---|---|---|
| I10BS4_RR50E1P30_s0 | 13.9532 | 16.2416 | 3.1329 | 4.9753 | 0.9284 |
| I10BS4_RR50E1P30_s1 | 13.7841 | 16.2198 | 3.0629 | 4.9688 | 0.9355 |
| I10BS_RR50E1P30_s0 | 13.7097 | 16.0069 | 3.0808 | 4.8141 | 0.9276 |
| I10BS_RR50E1P30_s1 | 13.8222 | 16.3476 | 3.0993 | 4.9160 | 0.9371 |
| I10T9r_RR50E1P30_s0 | 14.1939 | 16.5977 | 3.2361 | 4.7803 | 0.9308 |
| I10T9r_RR50E1P30_s1 | 13.9138 | 16.3800 | 3.1590 | 4.7900 | 0.9308 |

## Not measured by this read

* LONGITUDINAL headway and time gap: GAP (R14a) no per-window lead block in the T1-kin dumps and none on the pod
* TACTICAL goal-setting (stop-goal decision): GAP (R14b) no per-arm goal label file
* STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: one training run per arm per seed; the two-level interval resamples the seeds present, and with two seeds it is wide by construction;
a separated interval is necessary and not sufficient, which is why the rule also asks for the spread of the baseline seeds.
