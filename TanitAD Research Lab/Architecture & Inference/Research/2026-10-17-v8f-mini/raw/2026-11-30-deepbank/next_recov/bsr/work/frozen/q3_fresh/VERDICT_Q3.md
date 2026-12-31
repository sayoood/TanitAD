# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 4}
* q1_window_counts: PASS  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "I10BS_RR50E1"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.0924937199879794, "D_read": 0.0924937199879794, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: True

## Run-to-run spread of the baseline

Arm I10T9r_RR50E1, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## I10BS RR50E1 minus I10T9r RR50E1

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST GAIN-LATERAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0082 / +0.0071 | -0.0006 | [-0.0161, +0.0127] | 0.0308 (0.0308) | OPEN |
| LONGITUDINAL:along_mae_m | +0.0154 / +0.0216 | +0.0185 | [-0.0131, +0.0513] | 0.0667 (0.0667) | OPEN |
| LATERAL:cross_mae_m | +0.0111 / +0.0177 | +0.0144 | [+0.0023, +0.0277] | 0.0288 (0.0288) | INSIDE-SPREAD |
| LATERAL:heading_mae_deg | -0.0628 / -0.0721 | -0.0675 | [-0.1563, +0.0072] | 0.0451 (0.0451) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0164 / -0.0140 | -0.0152 | [-0.0230, -0.0081] | 0.0067 (0.0067) | BETTER |
| LATERAL:yaw_rate_mae_degps | -0.8902 / -0.5073 | -0.6987 | [-1.0658, -0.3566] | 0.2279 (0.2279) | BETTER |
| TACTICAL:lon_err_rate | -0.0079 / -0.0017 | -0.0048 | [-0.0146, +0.0037] | 0.0142 (0.0142) | OPEN |
| TACTICAL:lat_err_rate | +0.0058 / +0.0029 | +0.0044 | [-0.0023, +0.0111] | 0.0092 (0.0092) | OPEN |
| TACTICAL:joint_err_rate | -0.0046 / -0.0004 | -0.0025 | [-0.0121, +0.0056] | 0.0075 (0.0075) | OPEN |
| TACTICAL:ade_tac_m | +0.0069 / +0.0356 | +0.0212 | [-0.0278, +0.0681] | 0.1210 (0.1210) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | -0.0213 / +0.0221 | +0.0004 | [-0.0490, +0.0480] | 0.1981 | OPEN |
| ade6_m|bulk | +0.0737 / +0.0511 | +0.0624 | [+0.0214, +0.1159] | 0.0355 | WORSE |
| ade6_m|all | +0.0220 / +0.0354 | +0.0287 | [-0.0043, +0.0614] | 0.0915 | OPEN |
| ade_tac_m|all | +0.0069 / +0.0356 | +0.0212 | [-0.0278, +0.0681] | 0.1210 | OPEN |

## Arm levels (mean over windows)

| arm | ADE6 all (m) | ADE6 critical (m) | speed MAE (m/s) | cross-track MAE (m) | joint class error rate |
|---|---|---|---|---|---|
| I10BS_RR50E1_s0 | 2.6606 | 3.4122 | 1.0793 | 0.8513 | 0.4302 |
| I10BS_RR50E1_s1 | 2.5824 | 3.2575 | 1.0638 | 0.8291 | 0.4268 |
| I10T9r_RR50E1_s0 | 2.6386 | 3.4334 | 1.0876 | 0.8402 | 0.4348 |
| I10T9r_RR50E1_s1 | 2.5471 | 3.2354 | 1.0567 | 0.8114 | 0.4273 |

## Not measured by this read

* LONGITUDINAL headway and time gap: GAP (R14a) no per-window lead block in the T1-kin dumps and none on the pod
* TACTICAL goal-setting (stop-goal decision): GAP (R14b) no per-arm goal label file
* STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: one training run per arm per seed; the two-level interval resamples the seeds present, and with two seeds it is wide by construction;
a separated interval is necessary and not sufficient, which is why the rule also asks for the spread of the baseline seeds.
