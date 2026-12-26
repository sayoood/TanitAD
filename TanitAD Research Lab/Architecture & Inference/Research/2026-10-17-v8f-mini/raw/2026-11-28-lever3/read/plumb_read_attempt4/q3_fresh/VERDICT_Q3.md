# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 6}
* q1_window_counts: PASS  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "I10D9K_RR50E1"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.0984357038067929, "D_read": 0.0984357038067929, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: True

## Run-to-run spread of the baseline

Arm I10D3K_RR50E1, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## I10D9K RR50E1 minus I10D3K RR50E1

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0328 (0.0328) | OPEN |
| LONGITUDINAL:along_mae_m | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0960 (0.0960) | OPEN |
| LATERAL:cross_mae_m | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0293 (0.0293) | OPEN |
| LATERAL:heading_mae_deg | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.2358 (0.2358) | OPEN |
| LATERAL:curvature_mae_1pm | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0087 (0.0087) | OPEN |
| LATERAL:yaw_rate_mae_degps | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0502 (0.0502) | OPEN |
| TACTICAL:lon_err_rate | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0196 (0.0196) | OPEN |
| TACTICAL:lat_err_rate | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0108 (0.0108) | OPEN |
| TACTICAL:joint_err_rate | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0163 (0.0163) | OPEN |
| TACTICAL:ade_tac_m | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.1743 (0.1743) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.2170 | OPEN |
| ade6_m|bulk | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0146 | OPEN |
| ade6_m|all | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.1247 | OPEN |
| ade_tac_m|all | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.1743 | OPEN |

## I10D3K RR50E1 minus I10RH RR50E1

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0328 (0.0328) | OPEN |
| LONGITUDINAL:along_mae_m | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0960 (0.0960) | OPEN |
| LATERAL:cross_mae_m | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0293 (0.0293) | OPEN |
| LATERAL:heading_mae_deg | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.2358 (0.2358) | OPEN |
| LATERAL:curvature_mae_1pm | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0087 (0.0087) | OPEN |
| LATERAL:yaw_rate_mae_degps | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0502 (0.0502) | OPEN |
| TACTICAL:lon_err_rate | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0196 (0.0196) | OPEN |
| TACTICAL:lat_err_rate | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0108 (0.0108) | OPEN |
| TACTICAL:joint_err_rate | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0163 (0.0163) | OPEN |
| TACTICAL:ade_tac_m | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.1743 (0.1743) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.2170 | OPEN |
| ade6_m|bulk | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0146 | OPEN |
| ade6_m|all | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.1247 | OPEN |
| ade_tac_m|all | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.1743 | OPEN |

## Arm levels (mean over windows)

| arm | ADE6 all (m) | ADE6 critical (m) | speed MAE (m/s) | cross-track MAE (m) | joint class error rate |
|---|---|---|---|---|---|
| I10D3K_RR50E1_s0 | 2.4542 | 3.1655 | 1.0209 | 0.8264 | 0.4531 |
| I10D3K_RR50E1_s1 | 2.3296 | 2.9485 | 0.9881 | 0.7970 | 0.4368 |
| I10D9K_RR50E1_s0 | 2.4542 | 3.1655 | 1.0209 | 0.8264 | 0.4531 |
| I10D9K_RR50E1_s1 | 2.3296 | 2.9485 | 0.9881 | 0.7970 | 0.4368 |
| I10RH_RR50E1_s0 | 2.4542 | 3.1655 | 1.0209 | 0.8264 | 0.4531 |
| I10RH_RR50E1_s1 | 2.3296 | 2.9485 | 0.9881 | 0.7970 | 0.4368 |

## Not measured by this read

* LONGITUDINAL headway and time gap: GAP (R14a) no per-window lead block in the T1-kin dumps and none on the pod
* TACTICAL goal-setting (stop-goal decision): GAP (R14b) no per-arm goal label file
* STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: one training run per arm per seed; the two-level interval resamples the seeds present, and with two seeds it is wide by construction;
a separated interval is necessary and not sufficient, which is why the rule also asks for the spread of the baseline seeds.
