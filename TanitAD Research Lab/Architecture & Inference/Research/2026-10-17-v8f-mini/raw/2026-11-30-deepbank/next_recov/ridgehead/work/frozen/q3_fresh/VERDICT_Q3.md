# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 6}
* q1_window_counts: PASS  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "I10RGH_RR50E1"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.0924937199879794, "D_read": 0.0924937199879794, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: True

## Run-to-run spread of the baseline

Arm I10T9r_RR50E1, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## I10RGH RR50E1 minus I10BS RR50E1

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (COST-LONGITUDINAL COST-TACTICAL GAIN-LATERAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.7874 / +0.3360 | +0.5617 | [+0.2877, +0.8414] | 0.0308 (0.0308) | WORSE |
| LONGITUDINAL:along_mae_m | +2.4499 / +1.0878 | +1.7689 | [+0.9641, +2.5958] | 0.0667 (0.0667) | WORSE |
| LATERAL:cross_mae_m | +0.0614 / +0.0062 | +0.0338 | [-0.0061, +0.0881] | 0.0288 (0.0288) | OPEN |
| LATERAL:heading_mae_deg | +0.3941 / -0.2356 | +0.0792 | [-0.3184, +0.6114] | 0.0451 (0.0451) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0221 / -0.0522 | -0.0372 | [-0.0648, -0.0121] | 0.0067 (0.0067) | BETTER |
| LATERAL:yaw_rate_mae_degps | -0.3639 / -2.8408 | -1.6024 | [-3.4071, +0.1606] | 0.2279 (0.2279) | OPEN |
| TACTICAL:lon_err_rate | +0.1255 / -0.0292 | +0.0481 | [-0.0448, +0.1430] | 0.0142 (0.0142) | OPEN |
| TACTICAL:lat_err_rate | -0.0008 / -0.0150 | -0.0079 | [-0.0229, +0.0060] | 0.0092 (0.0092) | OPEN |
| TACTICAL:joint_err_rate | +0.1113 / -0.0292 | +0.0411 | [-0.0438, +0.1286] | 0.0075 (0.0075) | OPEN |
| TACTICAL:ade_tac_m | +2.9129 / +1.2813 | +2.0971 | [+1.1097, +3.1083] | 0.1210 (0.1210) | WORSE |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +2.2334 / +0.7160 | +1.4747 | [+0.5433, +2.4055] | 0.1981 | WORSE |
| ade6_m|bulk | +2.5508 / +1.4303 | +1.9906 | [+1.2872, +2.7601] | 0.0355 | WORSE |
| ade6_m|all | +2.3781 / +1.0418 | +1.7100 | [+0.9196, +2.5160] | 0.0915 | WORSE |
| ade_tac_m|all | +2.9129 / +1.2813 | +2.0971 | [+1.1097, +3.1083] | 0.1210 | WORSE |

## Arm levels (mean over windows)

| arm | ADE6 all (m) | ADE6 critical (m) | speed MAE (m/s) | cross-track MAE (m) | joint class error rate |
|---|---|---|---|---|---|
| I10BS_RR50E1_s0 | 2.6606 | 3.4122 | 1.0793 | 0.8513 | 0.4302 |
| I10BS_RR50E1_s1 | 2.5824 | 3.2575 | 1.0638 | 0.8291 | 0.4268 |
| I10RGH_RR50E1_s0 | 5.0388 | 5.6456 | 1.8668 | 0.9127 | 0.5415 |
| I10RGH_RR50E1_s1 | 3.6242 | 3.9735 | 1.3999 | 0.8352 | 0.3977 |
| I10T9r_RR50E1_s0 | 2.6386 | 3.4334 | 1.0876 | 0.8402 | 0.4348 |
| I10T9r_RR50E1_s1 | 2.5471 | 3.2354 | 1.0567 | 0.8114 | 0.4273 |

## Not measured by this read

* LONGITUDINAL headway and time gap: GAP (R14a) no per-window lead block in the T1-kin dumps and none on the pod
* TACTICAL goal-setting (stop-goal decision): GAP (R14b) no per-arm goal label file
* STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: one training run per arm per seed; the two-level interval resamples the seeds present, and with two seeds it is wide by construction;
a separated interval is necessary and not sufficient, which is why the rule also asks for the spread of the baseline seeds.
