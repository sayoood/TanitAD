# VERDICT Q3: the four metric families at T1-kin, SPATIAL stage 1

Card: PREREG_V8F_PROOF_ADD12.md, section 4, Q3. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps).
Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0), paired window differences A minus B; engine of hierrep_read.py unchanged.
STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16).

## Controls (first)

* q5_same_windows: PASS  {"n_dumps": 6}
* q1_window_counts: FAIL  {"card": {"n_windows": 2399, "n_episodes": 141, "n_crit": 1305, "n_bulk": 1094}, "read": {"n_windows": 1271, "n_episodes": 141, "n_crit": 727, "n_bulk": 544}}
* q2_self_is_zero: PASS  {"max_abs_D": 0.0, "arm": "I10D9K_RR50E1P30"}
* q3_swap_is_minus: PASS  {"max_abs_dev": 0.0}
* q4_planted_regression: PASS  {"planted_mps": 0.31847320674651236, "D_read": 0.31847320674651236, "verdict": "WORSE", "name": "COST-LONGITUDINAL"}
* ALL_PASS: False

## Run-to-run spread of the baseline

Arm I10D3K_RR50E1P30, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False. A difference inside the spread is not an effect.

## I10D9K RR50E1P30 minus I10D3K RR50E1P30

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.1062 (0.1062) | OPEN |
| LONGITUDINAL:along_mae_m | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.3079 (0.3079) | OPEN |
| LATERAL:cross_mae_m | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.2962 (0.2962) | OPEN |
| LATERAL:heading_mae_deg | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 3.5041 (3.5041) | OPEN |
| LATERAL:curvature_mae_1pm | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.1601 (0.1601) | OPEN |
| LATERAL:yaw_rate_mae_degps | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 5.7141 (5.7141) | OPEN |
| TACTICAL:lon_err_rate | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0024 (0.0024) | OPEN |
| TACTICAL:lat_err_rate | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0629 (0.0629) | OPEN |
| TACTICAL:joint_err_rate | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0181 (0.0181) | OPEN |
| TACTICAL:ade_tac_m | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.6327 (0.6327) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.5300 | OPEN |
| ade6_m|bulk | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.5205 | OPEN |
| ade6_m|all | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.5259 | OPEN |
| ade_tac_m|all | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.6327 | OPEN |

## I10D3K RR50E1P30 minus I10RH RR50E1P30

Seeds read [0, 1] of [0, 1]. **Q3: PRELIMINARY (NO-COST)** (decides nothing: the name needs both seeds of the pair and six baseline seeds)

| cell (all windows; every row is an error, below 0 is better) | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.1062 (0.1062) | OPEN |
| LONGITUDINAL:along_mae_m | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.3079 (0.3079) | OPEN |
| LATERAL:cross_mae_m | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.2962 (0.2962) | OPEN |
| LATERAL:heading_mae_deg | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 3.5041 (3.5041) | OPEN |
| LATERAL:curvature_mae_1pm | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.1601 (0.1601) | OPEN |
| LATERAL:yaw_rate_mae_degps | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 5.7141 (5.7141) | OPEN |
| TACTICAL:lon_err_rate | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0024 (0.0024) | OPEN |
| TACTICAL:lat_err_rate | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0629 (0.0629) | OPEN |
| TACTICAL:joint_err_rate | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0181 (0.0181) | OPEN |
| TACTICAL:ade_tac_m | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.6327 (0.6327) | OPEN |

Beside (not in the name):

| cell | per seed | D | two-level interval | spread max | rule |
|---|---|---|---|---|---|
| ade6_m|critical | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.5300 | OPEN |
| ade6_m|bulk | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.5205 | OPEN |
| ade6_m|all | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.5259 | OPEN |
| ade_tac_m|all | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.6327 | OPEN |

## Arm levels (mean over windows)

| arm | ADE6 all (m) | ADE6 critical (m) | speed MAE (m/s) | cross-track MAE (m) | joint class error rate |
|---|---|---|---|---|---|
| I10D3K_RR50E1P30_s0 | 14.5220 | 17.2942 | 3.2311 | 5.4109 | 0.9347 |
| I10D3K_RR50E1P30_s1 | 13.9961 | 16.7642 | 3.1249 | 5.1147 | 0.9166 |
| I10D9K_RR50E1P30_s0 | 14.5220 | 17.2942 | 3.2311 | 5.4109 | 0.9347 |
| I10D9K_RR50E1P30_s1 | 13.9961 | 16.7642 | 3.1249 | 5.1147 | 0.9166 |
| I10RH_RR50E1P30_s0 | 14.5220 | 17.2942 | 3.2311 | 5.4109 | 0.9347 |
| I10RH_RR50E1P30_s1 | 13.9961 | 16.7642 | 3.1249 | 5.1147 | 0.9166 |

## Not measured by this read

* LONGITUDINAL headway and time gap: GAP (R14a) no per-window lead block in the T1-kin dumps and none on the pod
* TACTICAL goal-setting (stop-goal decision): GAP (R14b) no per-arm goal label file
* STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: one training run per arm per seed; the two-level interval resamples the seeds present, and with two seeds it is wide by construction;
a separated interval is necessary and not sufficient, which is why the rule also asks for the spread of the baseline seeds.
