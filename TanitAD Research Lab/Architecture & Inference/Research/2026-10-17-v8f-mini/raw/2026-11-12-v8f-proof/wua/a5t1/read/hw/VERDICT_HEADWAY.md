# VERDICT HEADWAY: distance keeping in the T1-kin rollout (card PREREG_V8F_PROOF_ADD25)

Card: PREREG_V8F_PROOF_ADD25.md. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps + label join; files in 'dumps' and 'label_join').
Estimator: paired window differences A minus B, two-level bootstrap seeds then episodes (B 2000, rng 0), engine of q3_read.py / hierrep_read.py; rule of ADD11 with same sign in every seed.
Label source: F:/TanitAD-scratch/v8proof/rhacc10k/pins/join_eval141.npz. Alignment reference (ego speed): F:/TanitAD-scratch/v8proof/res/cache/frames.npz.

## Controls (first)

* h5_counts: PASS  {"n_lead_windows": 642, "n_episodes_with_lead": 56, "enough": true, "min_windows": 200, "min_episodes": 20}
* h4_alignment: PASS  {"n_checked": 642, "n_unchecked": 0, "n_over_tol": 0, "max_abs_diff_mps": 0.0, "tol_mps": 0.05, "shift5_check": {"PASS_expected": false, "n_over_tol": 470, "max_abs_diff_mps": 2.872589588165283, "n_unchecked": 72, "check_fails_as_required": true}}
* h6_same_windows: PASS  {"n_dumps": 9, "n_differing": 0, "regression_form_fails": true}
* h1_identity: PASS  {"max_abs_gap_diff_m": 2.2737367544323206e-13, "n_defined_U": 562, "U_mean": 0.0, "max_abs_bias_m": [1.1368683772161603e-13, 1.1368683772161603e-13, 2.842170943040401e-14], "regression_form_advance_0.1mps_max_abs_gap_diff_m": 0.6000000000000227, "regression_form_fails": true}
* h2_planted_regression: PASS  {"mps": 0.5, "max_dev_bias_2s_from_-1.0": 7.105427357601002e-15, "max_dev_bias_6s_from_-3.0": 2.842170943040401e-14, "mean_bias_2s": -1.0, "mean_bias_6s": -3.0, "n_2s": 642, "n_6s": 446, "planted_vs_logged_U": {"D": 0.1298932384341637, "A_lo": 0.09891171799189782, "A_hi": 0.16379738797148666, "spread_max": 0.00889679715302491, "verdict": "WORSE"}, "named_worse_on_U": true, "regression_form_zero_advance_dev_from_-1.0": 1.0000000000001137, "regression_form_fails": true}
* h3_swap_self: PASS  {"pairs": [{"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "A5T_ML:A5T_MC", "seeds": [0, 1, 2]}, {"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "A5T_ML:A5T_M0", "seeds": [0, 1, 2]}, {"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "A5T_MC:A5T_M0", "seeds": [0, 1, 2]}]}
* ALL_PASS: True

## Counts (h5, before any comparison)

Lead windows: 642 of 2399 windows; episodes with at least one lead window: 56 of 141. Bars of the card: at least 200 windows and 20 episodes; enough: True.
Join against the bank on their common rows (decides nothing): {"bank_rows": 9460, "presence_mismatch_rows": 1164, "rows_finite_in_both": 2489, "max_abs_gap_diff_m": 1.8367528915405273}.

## Spread of the baseline

Arm A5T_M0, seeds present [0, 1, 2] of requested [0, 1, 2]; complete for the card (six seeds): False.

## Names of section 3 of the card

* None, cell U, A5T_ML minus A5T_MC over seeds [0, 1, 2] of [0, 1, 2]: **NOT NAMED (no question of the card for this pair)** (decides nothing)
* None, cell U, A5T_ML minus A5T_M0 over seeds [0, 1, 2] of [0, 1, 2]: **NOT NAMED (no question of the card for this pair)** (decides nothing)
* None, cell U, A5T_MC minus A5T_M0 over seeds [0, 1, 2] of [0, 1, 2]: **NOT NAMED (no question of the card for this pair)** (decides nothing)

## A5T ML minus A5T MC

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0018 / +0.0071 / +0.0071 | +0.0053 | [-0.0001, +0.0129] | 0.0089 (0.0053) | OPEN |
| C contact rate | +0.0171 / +0.0156 / +0.0125 | +0.0151 | [+0.0061, +0.0273] | 0.0078 (0.0047) | WORSE |
| F falls behind by more than 10 m at the last scored step | -0.0358 / -0.0374 / -0.0265 | -0.0332 | [-0.0494, -0.0189] | 0.0265 (0.0156) | BETTER |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0647 / -0.1115 / -0.0577 | -0.0780 | [-0.1208, -0.0443] | 0.0185 (0.0095) | BETTER |
| gap bias 4.0 s (m) | -0.3472 / -0.4946 / -0.2773 | -0.3730 | [-0.5560, -0.2196] | 0.2671 (0.2208) | BETTER |
| gap bias 6.0 s (m) | -0.8348 / -1.2395 / -0.7081 | -0.9275 | [-1.3740, -0.5501] | 0.6866 (0.4967) | BETTER |
| gap error 2.0 s (m) | -0.0058 / +0.0207 / +0.0019 | +0.0056 | [-0.0127, +0.0300] | 0.0230 (0.0163) | OPEN |
| gap error 4.0 s (m) | -0.1648 / -0.0446 / -0.0664 | -0.0919 | [-0.2142, +0.0413] | 0.1916 (0.1897) | OPEN |
| gap error 6.0 s (m) | -0.5460 / -0.3698 / -0.3507 | -0.4221 | [-0.7429, -0.0841] | 0.3833 (0.2375) | BETTER |
| time-gap error 2.0 s (s) | -0.0849 / -0.0873 / -0.0537 | -0.0753 | [-0.1100, -0.0431] | 0.0488 (0.0308) | BETTER |
| time-gap error over the scored steps (s) | -0.1938 / -0.2408 / -0.0900 | -0.1749 | [-0.2945, -0.0765] | 0.1935 (0.1555) | INSIDE-SPREAD |

## A5T ML minus A5T M0

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0018 / +0.0089 / +0.0071 | +0.0059 | [+0.0004, +0.0138] | 0.0089 (0.0053) | INSIDE-SPREAD |
| C contact rate | +0.0171 / +0.0171 / +0.0125 | +0.0156 | [+0.0062, +0.0281] | 0.0078 (0.0047) | WORSE |
| F falls behind by more than 10 m at the last scored step | -0.0358 / -0.0374 / -0.0327 | -0.0353 | [-0.0508, -0.0212] | 0.0265 (0.0156) | BETTER |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0668 / -0.1165 / -0.0574 | -0.0802 | [-0.1246, -0.0451] | 0.0185 (0.0095) | BETTER |
| gap bias 4.0 s (m) | -0.3391 / -0.4912 / -0.2690 | -0.3664 | [-0.5520, -0.2052] | 0.2671 (0.2208) | BETTER |
| gap bias 6.0 s (m) | -0.8042 / -1.1900 / -0.6511 | -0.8817 | [-1.3514, -0.4868] | 0.6866 (0.4967) | BETTER |
| gap error 2.0 s (m) | -0.0058 / +0.0217 / -0.0015 | +0.0048 | [-0.0142, +0.0303] | 0.0230 (0.0163) | OPEN |
| gap error 4.0 s (m) | -0.1502 / -0.0298 / -0.0783 | -0.0861 | [-0.2073, +0.0512] | 0.1916 (0.1897) | OPEN |
| gap error 6.0 s (m) | -0.4961 / -0.3047 / -0.3350 | -0.3786 | [-0.7122, -0.0382] | 0.3833 (0.2375) | INSIDE-SPREAD |
| time-gap error 2.0 s (s) | -0.0845 / -0.0884 / -0.0584 | -0.0771 | [-0.1106, -0.0463] | 0.0488 (0.0308) | BETTER |
| time-gap error over the scored steps (s) | -0.1912 / -0.2407 / -0.1077 | -0.1799 | [-0.2946, -0.0857] | 0.1935 (0.1555) | INSIDE-SPREAD |

## A5T MC minus A5T M0

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0000 / +0.0018 / +0.0000 | +0.0006 | [+0.0000, +0.0026] | 0.0089 (0.0053) | OPEN |
| C contact rate | +0.0000 / +0.0016 / +0.0000 | +0.0005 | [+0.0000, +0.0022] | 0.0078 (0.0047) | OPEN |
| F falls behind by more than 10 m at the last scored step | +0.0000 / +0.0000 / -0.0062 | -0.0021 | [-0.0078, +0.0007] | 0.0265 (0.0156) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0021 / -0.0050 / +0.0003 | -0.0023 | [-0.0060, +0.0016] | 0.0185 (0.0095) | OPEN |
| gap bias 4.0 s (m) | +0.0081 / +0.0034 / +0.0083 | +0.0066 | [-0.0152, +0.0319] | 0.2671 (0.2208) | OPEN |
| gap bias 6.0 s (m) | +0.0307 / +0.0495 / +0.0570 | +0.0457 | [-0.0385, +0.1553] | 0.6866 (0.4967) | OPEN |
| gap error 2.0 s (m) | -0.0001 / +0.0010 / -0.0034 | -0.0008 | [-0.0038, +0.0016] | 0.0230 (0.0163) | OPEN |
| gap error 4.0 s (m) | +0.0146 / +0.0148 / -0.0119 | +0.0058 | [-0.0154, +0.0277] | 0.1916 (0.1897) | OPEN |
| gap error 6.0 s (m) | +0.0499 / +0.0650 / +0.0157 | +0.0435 | [-0.0233, +0.1249] | 0.3833 (0.2375) | OPEN |
| time-gap error 2.0 s (s) | +0.0004 / -0.0011 / -0.0047 | -0.0018 | [-0.0056, +0.0011] | 0.0488 (0.0308) | OPEN |
| time-gap error over the scored steps (s) | +0.0026 / +0.0002 / -0.0178 | -0.0050 | [-0.0191, +0.0034] | 0.1935 (0.1555) | OPEN |

## Level table: every arm beside the logged driver (mean over seeds, two-level interval, T1-kin)

| arm (seeds) | U | C | F | bias_2.0 | bias_4.0 | bias_6.0 | abs_2.0 | abs_4.0 | abs_6.0 | tg_2.0 | tg_all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A5T_M0 (0,1,2) | 0.0949 [0.0634, 0.1309] | 0.0628 [0.0358, 0.0911] | 0.0997 [0.0720, 0.1324] | 0.0496 [0.0035, 0.0975] | 0.5355 [0.1917, 0.8968] | 1.3252 [0.2944, 2.4492] | 0.4600 [0.4209, 0.5043] | 2.4063 [2.1616, 2.6819] | 6.0073 [5.3872, 6.7301] | 0.9233 [0.6837, 1.2096] | 2.1157 [1.5754, 2.7452] |
| A5T_MC (0,1,2) | 0.0955 [0.0641, 0.1313] | 0.0633 [0.0362, 0.0918] | 0.0976 [0.0692, 0.1320] | 0.0473 [0.0016, 0.0947] | 0.5421 [0.1925, 0.8956] | 1.3709 [0.3242, 2.4838] | 0.4592 [0.4201, 0.5032] | 2.4121 [2.1734, 2.6881] | 6.0509 [5.4269, 6.7592] | 0.9215 [0.6825, 1.2072] | 2.1107 [1.5746, 2.7420] |
| A5T_ML (0,1,2) | 0.1008 [0.0684, 0.1371] | 0.0784 [0.0479, 0.1100] | 0.0644 [0.0417, 0.0908] | -0.0307 [-0.0871, 0.0197] | 0.1691 [-0.1669, 0.4892] | 0.4435 [-0.5252, 1.3828] | 0.4648 [0.4237, 0.5095] | 2.3202 [2.0823, 2.5894] | 5.6287 [4.9838, 6.3466] | 0.8462 [0.6190, 1.1192] | 1.9358 [1.4121, 2.5464] |
| logged driver | U 0 by construction (windows where it has no unsafe step) | contact 0.0000 | F 0 | bias 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Logged driver, unrestricted over the 642 lead windows (same rule): unsafe-step share 0.1246, contact share 0.0000.

Four-family line: LONGITUDINAL: this read (distance keeping, T1-kin); LATERAL: not measured by this read; TACTICAL: not measured by this read; STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: The lead does not react to the rolled ego (log replay): a gap below the bound is a statement about the plan against the logged lead, not about a collision in traffic. The lead labels come from offline obstacle tracks through the label join; windows without a labelled lead say nothing about distance keeping. One corpus, one evaluation set; a deterministic planner, so inference variance is not sampled. A separated interval is necessary and not sufficient, which is why the rule also asks for the six-seed spread of the baseline.
