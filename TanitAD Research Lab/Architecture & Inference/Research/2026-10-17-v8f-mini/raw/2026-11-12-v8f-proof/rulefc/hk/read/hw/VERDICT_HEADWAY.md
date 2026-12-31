# VERDICT HEADWAY: distance keeping in the T1-kin rollout (card PREREG_V8F_PROOF_ADD25)

Card: PREREG_V8F_PROOF_ADD25.md. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps + label join; files in 'dumps' and 'label_join').
Estimator: paired window differences A minus B, two-level bootstrap seeds then episodes (B 2000, rng 0), engine of q3_read.py / hierrep_read.py; rule of ADD11 with same sign in every seed.
Label source: F:\TanitAD-scratch\v8proof\rhacc10k/pins/join_eval141.npz. Alignment reference (ego speed): F:\TanitAD-scratch\v8proof/res/cache/frames.npz.

## Controls (first)

* h5_counts: PASS  {"n_lead_windows": 642, "n_episodes_with_lead": 56, "enough": true, "min_windows": 200, "min_episodes": 20}
* h4_alignment: PASS  {"n_checked": 642, "n_unchecked": 0, "n_over_tol": 0, "max_abs_diff_mps": 0.0, "tol_mps": 0.05, "shift5_check": {"PASS_expected": false, "n_over_tol": 470, "max_abs_diff_mps": 2.872589588165283, "n_unchecked": 72, "check_fails_as_required": true}}
* h6_same_windows: PASS  {"n_dumps": 15, "n_differing": 0, "regression_form_fails": true}
* h1_identity: PASS  {"max_abs_gap_diff_m": 2.2737367544323206e-13, "n_defined_U": 562, "U_mean": 0.0, "max_abs_bias_m": [1.1368683772161603e-13, 1.1368683772161603e-13, 2.842170943040401e-14], "regression_form_advance_0.1mps_max_abs_gap_diff_m": 0.6000000000000227, "regression_form_fails": true}
* h2_planted_regression: PASS  {"mps": 0.5, "max_dev_bias_2s_from_-1.0": 7.105427357601002e-15, "max_dev_bias_6s_from_-3.0": 2.842170943040401e-14, "mean_bias_2s": -1.0, "mean_bias_6s": -3.0, "n_2s": 642, "n_6s": 446, "planted_vs_logged_U": {"D": 0.1298932384341637, "A_lo": 0.09891171799189782, "A_hi": 0.16379738797148666, "spread_max": 0.012455516014234877, "verdict": "WORSE"}, "named_worse_on_U": true, "regression_form_zero_advance_dev_from_-1.0": 1.0000000000001137, "regression_form_fails": true}
* h3_swap_self: PASS  {"pairs": [{"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "H_RQ50KV1:H_RQ50KKH", "seeds": [0, 1, 2]}, {"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "H_RQ50KV1:H_RQ50KM1", "seeds": [0, 1, 2]}, {"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "H_RQ50KHB:H_RQ50KE1", "seeds": [0, 1, 2]}, {"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "H_RQ50KHB:H_RQ50KV1", "seeds": [0, 1, 2]}]}
* ALL_PASS: True

## Counts (h5, before any comparison)

Lead windows: 642 of 2399 windows; episodes with at least one lead window: 56 of 141. Bars of the card: at least 200 windows and 20 episodes; enough: True.
Join against the bank on their common rows (decides nothing): {"bank_rows": 9460, "presence_mismatch_rows": 1164, "rows_finite_in_both": 2489, "max_abs_gap_diff_m": 1.8367528915405273}.

## Spread of the baseline

Arm H_RQ50KE1, seeds present [0, 1, 2] of requested [0, 1, 2]; complete for the card (six seeds): False.

## Names of section 3 of the card

* None, cell U, H_RQ50KV1 minus H_RQ50KKH over seeds [0, 1, 2] of [0, 1, 2]: **NOT NAMED (no question of the card for this pair)** (decides nothing)
* None, cell U, H_RQ50KV1 minus H_RQ50KM1 over seeds [0, 1, 2] of [0, 1, 2]: **NOT NAMED (no question of the card for this pair)** (decides nothing)
* None, cell U, H_RQ50KHB minus H_RQ50KE1 over seeds [0, 1, 2] of [0, 1, 2]: **NOT NAMED (no question of the card for this pair)** (decides nothing)
* None, cell U, H_RQ50KHB minus H_RQ50KV1 over seeds [0, 1, 2] of [0, 1, 2]: **NOT NAMED (no question of the card for this pair)** (decides nothing)

## H RQ50KV1 minus H RQ50KKH

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | -0.0071 / -0.0036 / -0.0142 | -0.0083 | [-0.0177, -0.0015] | 0.0125 (0.0089) | INSIDE-SPREAD |
| C contact rate | -0.0078 / -0.0016 / -0.0093 | -0.0062 | [-0.0169, +0.0000] | 0.0062 (0.0047) | OPEN |
| F falls behind by more than 10 m at the last scored step | +0.0078 / -0.0109 / +0.0047 | +0.0005 | [-0.0159, +0.0190] | 0.0530 (0.0296) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | +0.0045 / -0.0172 / +0.0040 | -0.0029 | [-0.0404, +0.0357] | 0.3252 (0.2961) | OPEN |
| gap bias 4.0 s (m) | +0.0815 / +0.0172 / +0.0863 | +0.0617 | [-0.0633, +0.1876] | 0.7166 (0.4437) | OPEN |
| gap bias 6.0 s (m) | +0.2403 / +0.1383 / +0.1732 | +0.1840 | [-0.0599, +0.4187] | 1.2920 (0.6610) | OPEN |
| gap error 2.0 s (m) | -0.0102 / -0.0241 / -0.0122 | -0.0155 | [-0.0488, +0.0175] | 0.2778 (0.2768) | OPEN |
| gap error 4.0 s (m) | -0.0120 / -0.0832 / -0.0431 | -0.0461 | [-0.1595, +0.0679] | 0.5736 (0.3924) | OPEN |
| gap error 6.0 s (m) | +0.0223 / -0.0977 / -0.0725 | -0.0493 | [-0.2878, +0.1902] | 0.8647 (0.5119) | OPEN |
| time-gap error 2.0 s (s) | -0.1500 / -0.1520 / -0.1749 | -0.1589 | [-0.2808, -0.0537] | 0.1248 (0.0698) | BETTER |
| time-gap error over the scored steps (s) | -0.2710 / -0.1914 / -0.3078 | -0.2567 | [-0.4521, -0.1059] | 0.3233 (0.1640) | INSIDE-SPREAD |

## H RQ50KV1 minus H RQ50KM1

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | -0.0053 / +0.0000 / -0.0142 | -0.0065 | [-0.0148, +0.0005] | 0.0125 (0.0089) | OPEN |
| C contact rate | -0.0062 / -0.0031 / -0.0093 | -0.0062 | [-0.0162, +0.0000] | 0.0062 (0.0047) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0125 / -0.0202 / -0.0109 | -0.0145 | [-0.0272, -0.0027] | 0.0530 (0.0296) | INSIDE-SPREAD |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0640 / -0.0791 / -0.0630 | -0.0687 | [-0.1136, -0.0209] | 0.3252 (0.2961) | INSIDE-SPREAD |
| gap bias 4.0 s (m) | -0.1677 / -0.1895 / -0.1194 | -0.1588 | [-0.3026, -0.0159] | 0.7166 (0.4437) | INSIDE-SPREAD |
| gap bias 6.0 s (m) | -0.1965 / -0.2095 / -0.1804 | -0.1954 | [-0.4616, +0.0527] | 1.2920 (0.6610) | OPEN |
| gap error 2.0 s (m) | -0.0700 / -0.0771 / -0.0706 | -0.0726 | [-0.1158, -0.0287] | 0.2778 (0.2768) | INSIDE-SPREAD |
| gap error 4.0 s (m) | -0.2378 / -0.2552 / -0.2201 | -0.2377 | [-0.3720, -0.1127] | 0.5736 (0.3924) | INSIDE-SPREAD |
| gap error 6.0 s (m) | -0.3966 / -0.4036 / -0.3792 | -0.3931 | [-0.6499, -0.1599] | 0.8647 (0.5119) | INSIDE-SPREAD |
| time-gap error 2.0 s (s) | -0.2987 / -0.2321 / -0.3185 | -0.2831 | [-0.4677, -0.1334] | 0.1248 (0.0698) | BETTER |
| time-gap error over the scored steps (s) | -0.4565 / -0.2817 / -0.5054 | -0.4145 | [-0.6853, -0.2023] | 0.3233 (0.1640) | BETTER |

## H RQ50KHB minus H RQ50KE1

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | -0.0089 / -0.0125 / -0.0107 | -0.0107 | [-0.0183, -0.0039] | 0.0125 (0.0089) | INSIDE-SPREAD |
| C contact rate | -0.0078 / -0.0016 / -0.0109 | -0.0067 | [-0.0189, +0.0000] | 0.0062 (0.0047) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0016 / -0.0047 / -0.0031 | -0.0031 | [-0.0148, +0.0096] | 0.0530 (0.0296) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | +0.0190 / -0.0024 / +0.0212 | +0.0126 | [-0.0197, +0.0471] | 0.3252 (0.2961) | OPEN |
| gap bias 4.0 s (m) | +0.1366 / +0.0406 / +0.1481 | +0.1084 | [-0.0100, +0.2334] | 0.7166 (0.4437) | OPEN |
| gap bias 6.0 s (m) | +0.3490 / +0.1538 / +0.3248 | +0.2758 | [+0.0415, +0.5247] | 1.2920 (0.6610) | INSIDE-SPREAD |
| gap error 2.0 s (m) | +0.0055 / -0.0094 / -0.0013 | -0.0017 | [-0.0290, +0.0263] | 0.2778 (0.2768) | OPEN |
| gap error 4.0 s (m) | +0.0360 / -0.0570 / +0.0202 | -0.0002 | [-0.1016, +0.1145] | 0.5736 (0.3924) | OPEN |
| gap error 6.0 s (m) | +0.1263 / -0.0760 / +0.0621 | +0.0375 | [-0.1780, +0.2847] | 0.8647 (0.5119) | OPEN |
| time-gap error 2.0 s (s) | -0.0722 / -0.0528 / -0.0827 | -0.0692 | [-0.1428, -0.0092] | 0.1248 (0.0698) | INSIDE-SPREAD |
| time-gap error over the scored steps (s) | -0.1497 / -0.1081 / -0.1832 | -0.1470 | [-0.2628, -0.0528] | 0.3233 (0.1640) | INSIDE-SPREAD |

## H RQ50KHB minus H RQ50KV1

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0071 / -0.0089 / +0.0071 | +0.0018 | [-0.0092, +0.0114] | 0.0125 (0.0089) | OPEN |
| C contact rate | +0.0000 / +0.0016 / +0.0000 | +0.0005 | [+0.0000, +0.0022] | 0.0062 (0.0047) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0156 / -0.0062 / -0.0171 | -0.0130 | [-0.0251, -0.0031] | 0.0530 (0.0296) | INSIDE-SPREAD |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0320 / -0.0294 / -0.0365 | -0.0326 | [-0.0420, -0.0242] | 0.3252 (0.2961) | INSIDE-SPREAD |
| gap bias 4.0 s (m) | -0.0554 / -0.1236 / -0.1126 | -0.0972 | [-0.1585, -0.0342] | 0.7166 (0.4437) | INSIDE-SPREAD |
| gap bias 6.0 s (m) | -0.1038 / -0.2194 / -0.1684 | -0.1638 | [-0.3071, -0.0240] | 1.2920 (0.6610) | INSIDE-SPREAD |
| gap error 2.0 s (m) | -0.0270 / -0.0228 / -0.0342 | -0.0280 | [-0.0378, -0.0189] | 0.2778 (0.2768) | INSIDE-SPREAD |
| gap error 4.0 s (m) | -0.0397 / -0.0989 / -0.0855 | -0.0747 | [-0.1340, -0.0151] | 0.5736 (0.3924) | INSIDE-SPREAD |
| gap error 6.0 s (m) | -0.0432 / -0.1655 / -0.1265 | -0.1118 | [-0.2559, +0.0327] | 0.8647 (0.5119) | OPEN |
| time-gap error 2.0 s (s) | -0.0253 / -0.0065 / -0.0360 | -0.0226 | [-0.0478, -0.0050] | 0.1248 (0.0698) | INSIDE-SPREAD |
| time-gap error over the scored steps (s) | -0.0467 / -0.0327 / -0.0600 | -0.0465 | [-0.0866, -0.0178] | 0.3233 (0.1640) | INSIDE-SPREAD |

## Level table: every arm beside the logged driver (mean over seeds, two-level interval, T1-kin)

| arm (seeds) | U | C | F | bias_2.0 | bias_4.0 | bias_6.0 | abs_2.0 | abs_4.0 | abs_6.0 | tg_2.0 | tg_all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H_RQ50KE1 (0,1,2) | 0.0605 [0.0355, 0.0863] | 0.0119 [0.0025, 0.0251] | 0.1739 [0.1300, 0.2174] | 0.7493 [0.4586, 1.0556] | 2.1461 [1.5141, 2.7781] | 4.2684 [3.1364, 5.4539] | 1.0187 [0.7554, 1.2984] | 3.1737 [2.6895, 3.6906] | 6.3251 [5.5607, 7.1888] | 1.1113 [0.8347, 1.4190] | 2.3811 [1.7742, 3.0801] |
| H_RQ50KHB (0,1,2) | 0.0498 [0.0296, 0.0724] | 0.0052 [0.0000, 0.0169] | 0.1708 [0.1275, 0.2156] | 0.7619 [0.4642, 1.0765] | 2.2545 [1.6121, 2.9110] | 4.5442 [3.3816, 5.7179] | 1.0169 [0.7510, 1.3063] | 3.1734 [2.6676, 3.7040] | 6.3626 [5.5373, 7.2418] | 1.0420 [0.7899, 1.3379] | 2.2341 [1.6689, 2.8954] |
| H_RQ50KKH (0,1,2) | 0.0563 [0.0333, 0.0821] | 0.0109 [0.0025, 0.0227] | 0.1833 [0.1410, 0.2268] | 0.7975 [0.5012, 1.1066] | 2.2900 [1.6441, 2.9289] | 4.5241 [3.3451, 5.7259] | 1.0604 [0.7932, 1.3434] | 3.2943 [2.8046, 3.8210] | 6.5237 [5.7469, 7.4070] | 1.2236 [0.9095, 1.5658] | 2.5373 [1.8891, 3.2971] |
| H_RQ50KM1 (0,1,2) | 0.0546 [0.0322, 0.0798] | 0.0109 [0.0022, 0.0236] | 0.1983 [0.1519, 0.2468] | 0.8632 [0.5567, 1.1869] | 2.5105 [1.8332, 3.1898] | 4.9035 [3.6743, 6.1729] | 1.1175 [0.8378, 1.4142] | 3.4858 [2.9523, 4.0468] | 6.8675 [6.0171, 7.8197] | 1.3478 [0.9937, 1.7517] | 2.6951 [1.9926, 3.4930] |
| H_RQ50KV1 (0,1,2) | 0.0480 [0.0256, 0.0743] | 0.0047 [0.0000, 0.0154] | 0.1838 [0.1351, 0.2326] | 0.7946 [0.4925, 1.1137] | 2.3517 [1.7134, 3.0038] | 4.7080 [3.5610, 5.8945] | 1.0449 [0.7759, 1.3402] | 3.2481 [2.7457, 3.7936] | 6.4744 [5.6468, 7.3517] | 1.0646 [0.8058, 1.3652] | 2.2806 [1.7028, 2.9491] |
| logged driver | U 0 by construction (windows where it has no unsafe step) | contact 0.0000 | F 0 | bias 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Logged driver, unrestricted over the 642 lead windows (same rule): unsafe-step share 0.1246, contact share 0.0000.

Four-family line: LONGITUDINAL: this read (distance keeping, T1-kin); LATERAL: not measured by this read; TACTICAL: not measured by this read; STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: The lead does not react to the rolled ego (log replay): a gap below the bound is a statement about the plan against the logged lead, not about a collision in traffic. The lead labels come from offline obstacle tracks through the label join; windows without a labelled lead say nothing about distance keeping. One corpus, one evaluation set; a deterministic planner, so inference variance is not sampled. A separated interval is necessary and not sufficient, which is why the rule also asks for the six-seed spread of the baseline.
