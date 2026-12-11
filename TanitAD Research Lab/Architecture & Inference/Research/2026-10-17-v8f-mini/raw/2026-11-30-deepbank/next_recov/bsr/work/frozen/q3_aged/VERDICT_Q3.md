# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 4}
* q1_window_counts: FAIL  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 1271, "n_episodes": 141, "n_crit": 727, "n_bulk": 544}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "I10BS_RR50E1P30"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.23131538508568195, "D_read": 0.231315385085682, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: False

## Run-to-run spread of the baseline

Arm I10T9r_RR50E1P30, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## I10BS RR50E1P30 minus I10T9r RR50E1P30

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST GAIN-LONGITUDINAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.1553 / -0.0597 | -0.1075 | [-0.1922, -0.0380] | 0.0771 (0.0771) | BETTER |
| LONGITUDINAL:along_mae_m | -0.4608 / -0.1685 | -0.3147 | [-0.6029, -0.0722] | 0.3016 (0.3016) | BETTER |
| LATERAL:cross_mae_m | +0.0338 / +0.1259 | +0.0799 | [-0.0330, +0.2029] | 0.0097 (0.0097) | OPEN |
| LATERAL:heading_mae_deg | -1.7183 / -2.9367 | -2.3275 | [-4.0669, -0.9665] | 3.6108 (3.6108) | INSIDE-SPREAD |
| LATERAL:curvature_mae_1pm | -0.0938 / -0.0220 | -0.0579 | [-0.1237, -0.0155] | 0.1182 (0.1182) | INSIDE-SPREAD |
| LATERAL:yaw_rate_mae_degps | -2.0781 / -1.2897 | -1.6839 | [-2.6995, -0.9569] | 4.3900 (4.3900) | INSIDE-SPREAD |
| TACTICAL:lon_err_rate | +0.0008 / +0.0016 | +0.0012 | [-0.0122, +0.0142] | 0.0157 (0.0157) | OPEN |
| TACTICAL:lat_err_rate | +0.0071 / +0.0110 | +0.0090 | [-0.0071, +0.0248] | 0.0386 (0.0386) | OPEN |
| TACTICAL:joint_err_rate | -0.0031 / +0.0063 | +0.0016 | [-0.0079, +0.0110] | 0.0000 (0.0000) | OPEN |
| TACTICAL:ade_tac_m | -0.6164 / -0.1094 | -0.3629 | [-0.7782, +0.0049] | 0.3188 (0.3188) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -0.5908 / -0.0324 | -0.3116 | [-0.7505, +0.1127] | 0.2177 | OPEN |
| ade6_m|bulk | -0.3419 / -0.1707 | -0.2563 | [-0.5326, -0.0260] | 0.3636 | INSIDE-SPREAD |
| ade6_m|all | -0.4843 / -0.0916 | -0.2879 | [-0.6238, +0.0087] | 0.2801 | OPEN |
| ade_tac_m|all | -0.6164 / -0.1094 | -0.3629 | [-0.7782, +0.0049] | 0.3188 | OPEN |

## Arm levels (mean over windows)

| arm | ADE6 all (m) | ADE6 critical (m) | speed MAE (m/s) | cross-track MAE (m) | joint class error rate |
|---|---|---|---|---|---|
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
