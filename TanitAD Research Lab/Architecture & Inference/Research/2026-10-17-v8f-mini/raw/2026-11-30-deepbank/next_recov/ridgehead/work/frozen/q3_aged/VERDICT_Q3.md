# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 6}
* q1_window_counts: FAIL  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 1271, "n_episodes": 141, "n_crit": 727, "n_bulk": 544}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "I10RGH_RR50E1P30"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.23131538508568195, "D_read": 0.231315385085682, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: False

## Run-to-run spread of the baseline

Arm I10T9r_RR50E1P30, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## I10RGH RR50E1P30 minus I10BS RR50E1P30

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (COST-LONGITUDINAL COST-TACTICAL GAIN-TACTICAL)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.7626 / +0.2964 | +0.5295 | [+0.1355, +0.9762] | 0.0771 (0.0771) | WORSE |
| LONGITUDINAL:along_mae_m | +3.4576 / +0.7451 | +2.1014 | [+0.0848, +4.3058] | 0.3016 (0.3016) | WORSE |
| LATERAL:cross_mae_m | +0.0241 / +0.4088 | +0.2164 | [-0.1684, +0.5653] | 0.0097 (0.0097) | OPEN |
| LATERAL:heading_mae_deg | +0.9213 / -4.1624 | -1.6206 | [-5.5464, +1.6424] | 3.6108 (3.6108) | OPEN |
| LATERAL:curvature_mae_1pm | -0.0551 / -0.0827 | -0.0689 | [-0.1175, -0.0300] | 0.1182 (0.1182) | INSIDE-SPREAD |
| LATERAL:yaw_rate_mae_degps | +0.7959 / -7.5810 | -3.3925 | [-9.2730, +2.2902] | 4.3900 (4.3900) | OPEN |
| TACTICAL:lon_err_rate | +0.0354 / +0.0370 | +0.0362 | [+0.0150, +0.0574] | 0.0157 (0.0157) | WORSE |
| TACTICAL:lat_err_rate | -0.0480 / -0.1330 | -0.0905 | [-0.1569, -0.0256] | 0.0386 (0.0386) | BETTER |
| TACTICAL:joint_err_rate | -0.0016 / -0.0031 | -0.0024 | [-0.0165, +0.0110] | 0.0000 (0.0000) | OPEN |
| TACTICAL:ade_tac_m | +3.2454 / +0.7562 | +2.0008 | [+0.0086, +4.1651] | 0.3188 (0.3188) | WORSE |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +2.2092 / -0.3110 | +0.9491 | [-1.1035, +3.0046] | 0.2177 | OPEN |
| ade6_m|bulk | +4.7106 / +2.5893 | +3.6499 | [+1.5515, +6.1901] | 0.3636 | WORSE |
| ade6_m|all | +3.2798 / +0.9304 | +2.1051 | [+0.3121, +4.0437] | 0.2801 | WORSE |
| ade_tac_m|all | +3.2454 / +0.7562 | +2.0008 | [+0.0086, +4.1651] | 0.3188 | WORSE |

## Arm levels (mean over windows)

| arm | ADE6 all (m) | ADE6 critical (m) | speed MAE (m/s) | cross-track MAE (m) | joint class error rate |
|---|---|---|---|---|---|
| I10BS_RR50E1P30_s0 | 13.7097 | 16.0069 | 3.0808 | 4.8141 | 0.9276 |
| I10BS_RR50E1P30_s1 | 13.8222 | 16.3476 | 3.0993 | 4.9160 | 0.9371 |
| I10RGH_RR50E1P30_s0 | 16.9895 | 18.2162 | 3.8435 | 4.8382 | 0.9260 |
| I10RGH_RR50E1P30_s1 | 14.7526 | 16.0366 | 3.3957 | 5.3247 | 0.9339 |
| I10T9r_RR50E1P30_s0 | 14.1939 | 16.5977 | 3.2361 | 4.7803 | 0.9308 |
| I10T9r_RR50E1P30_s1 | 13.9138 | 16.3800 | 3.1590 | 4.7900 | 0.9308 |

## Not measured by this read

* LONGITUDINAL headway and time gap: GAP (R14a) no per-window lead block in the T1-kin dumps and none on the pod
* TACTICAL goal-setting (stop-goal decision): GAP (R14b) no per-arm goal label file
* STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: one training run per arm per seed; the two-level interval resamples the seeds present, and with two seeds it is wide by construction;
a separated interval is necessary and not sufficient, which is why the rule also asks for the spread of the baseline seeds.
