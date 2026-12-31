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
* h3_swap_self: PASS  {"pairs": [{"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "H_RQ50KHBX:H_RQ50KV1X", "seeds": [0, 1, 2]}, {"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "H_RQ50KV1X:H_RQ50KV1", "seeds": [0, 1, 2]}, {"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "H_RQ50KHBX:H_RQ50KHB", "seeds": [0, 1, 2]}, {"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "H_RQ50KHB:H_RQ50KV1", "seeds": [0, 1, 2]}]}
* ALL_PASS: True

## Counts (h5, before any comparison)

Lead windows: 642 of 2399 windows; episodes with at least one lead window: 56 of 141. Bars of the card: at least 200 windows and 20 episodes; enough: True.
Join against the bank on their common rows (decides nothing): {"bank_rows": 9460, "presence_mismatch_rows": 1164, "rows_finite_in_both": 2489, "max_abs_gap_diff_m": 1.8367528915405273}.

## Spread of the baseline

Arm H_RQ50KE1, seeds present [0, 1, 2] of requested [0, 1, 2]; complete for the card (six seeds): False.

## Names of section 3 of the card

* None, cell U, H_RQ50KHBX minus H_RQ50KV1X over seeds [0, 1, 2] of [0, 1, 2]: **NOT NAMED (no question of the card for this pair)** (decides nothing)
* None, cell U, H_RQ50KV1X minus H_RQ50KV1 over seeds [0, 1, 2] of [0, 1, 2]: **NOT NAMED (no question of the card for this pair)** (decides nothing)
* None, cell U, H_RQ50KHBX minus H_RQ50KHB over seeds [0, 1, 2] of [0, 1, 2]: **NOT NAMED (no question of the card for this pair)** (decides nothing)
* None, cell U, H_RQ50KHB minus H_RQ50KV1 over seeds [0, 1, 2] of [0, 1, 2]: **NOT NAMED (no question of the card for this pair)** (decides nothing)

## H RQ50KHBX minus H RQ50KV1X

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0018 / -0.0018 / +0.0000 | +0.0000 | [-0.0053, +0.0041] | 0.0125 (0.0089) | OPEN |
| C contact rate | +0.0016 / +0.0000 / +0.0016 | +0.0010 | [+0.0000, +0.0030] | 0.0062 (0.0047) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0062 / -0.0125 / -0.0156 | -0.0114 | [-0.0209, -0.0041] | 0.0530 (0.0296) | INSIDE-SPREAD |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0247 / -0.0370 / -0.0266 | -0.0294 | [-0.0405, -0.0200] | 0.3252 (0.2961) | INSIDE-SPREAD |
| gap bias 4.0 s (m) | -0.1009 / -0.1025 / -0.1333 | -0.1123 | [-0.1676, -0.0626] | 0.7166 (0.4437) | INSIDE-SPREAD |
| gap bias 6.0 s (m) | -0.1544 / -0.1480 / -0.2390 | -0.1805 | [-0.3014, -0.0680] | 1.2920 (0.6610) | INSIDE-SPREAD |
| gap error 2.0 s (m) | -0.0190 / -0.0338 / -0.0215 | -0.0248 | [-0.0362, -0.0147] | 0.2778 (0.2768) | INSIDE-SPREAD |
| gap error 4.0 s (m) | -0.0761 / -0.0748 / -0.1078 | -0.0862 | [-0.1446, -0.0340] | 0.5736 (0.3924) | INSIDE-SPREAD |
| gap error 6.0 s (m) | -0.0713 / -0.0886 / -0.1591 | -0.1063 | [-0.2262, +0.0007] | 0.8647 (0.5119) | OPEN |
| time-gap error 2.0 s (s) | -0.0086 / -0.0327 / -0.0114 | -0.0175 | [-0.0464, -0.0054] | 0.1248 (0.0698) | INSIDE-SPREAD |
| time-gap error over the scored steps (s) | -0.0084 / -0.0585 / -0.0260 | -0.0309 | [-0.0749, -0.0072] | 0.3233 (0.1640) | INSIDE-SPREAD |

## H RQ50KV1X minus H RQ50KV1

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0231 / -0.0214 / +0.0231 | +0.0083 | [-0.0196, +0.0306] | 0.0125 (0.0089) | OPEN |
| C contact rate | +0.0140 / -0.0125 / +0.0140 | +0.0052 | [-0.0133, +0.0220] | 0.0062 (0.0047) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0514 / +0.0498 / -0.0483 | -0.0166 | [-0.0690, +0.0483] | 0.0530 (0.0296) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.3262 / +0.3222 / -0.3260 | -0.1100 | [-0.4358, +0.3163] | 0.3252 (0.2961) | OPEN |
| gap bias 4.0 s (m) | -0.6417 / +0.6610 / -0.6792 | -0.2199 | [-0.8894, +0.6507] | 0.7166 (0.4437) | OPEN |
| gap bias 6.0 s (m) | -1.1092 / +1.0708 / -1.1146 | -0.3843 | [-1.4546, +1.0257] | 1.2920 (0.6610) | OPEN |
| gap error 2.0 s (m) | -0.2867 / +0.2892 / -0.2886 | -0.0954 | [-0.3907, +0.2784] | 0.2778 (0.2768) | OPEN |
| gap error 4.0 s (m) | -0.4985 / +0.5219 / -0.5281 | -0.1683 | [-0.7279, +0.5031] | 0.5736 (0.3924) | OPEN |
| gap error 6.0 s (m) | -0.8770 / +0.8827 / -0.8944 | -0.2963 | [-1.2494, +0.8565] | 0.8647 (0.5119) | OPEN |
| time-gap error 2.0 s (s) | -0.1184 / +0.1211 / -0.1120 | -0.0364 | [-0.1740, +0.1266] | 0.1248 (0.0698) | OPEN |
| time-gap error over the scored steps (s) | -0.1687 / +0.1596 / -0.1632 | -0.0574 | [-0.2712, +0.1866] | 0.3233 (0.1640) | OPEN |

## H RQ50KHBX minus H RQ50KHB

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0178 / -0.0142 / +0.0160 | +0.0065 | [-0.0135, +0.0227] | 0.0125 (0.0089) | OPEN |
| C contact rate | +0.0156 / -0.0140 / +0.0156 | +0.0057 | [-0.0150, +0.0241] | 0.0062 (0.0047) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0421 / +0.0436 / -0.0467 | -0.0151 | [-0.0636, +0.0433] | 0.0530 (0.0296) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.3190 / +0.3146 / -0.3161 | -0.1068 | [-0.4260, +0.3039] | 0.3252 (0.2961) | OPEN |
| gap bias 4.0 s (m) | -0.6872 / +0.6821 / -0.6999 | -0.2350 | [-0.9295, +0.6641] | 0.7166 (0.4437) | OPEN |
| gap bias 6.0 s (m) | -1.1599 / +1.1422 / -1.1852 | -0.4010 | [-1.5414, +1.1072] | 1.2920 (0.6610) | OPEN |
| gap error 2.0 s (m) | -0.2787 / +0.2781 / -0.2760 | -0.0922 | [-0.3821, +0.2672] | 0.2778 (0.2768) | OPEN |
| gap error 4.0 s (m) | -0.5348 / +0.5459 / -0.5504 | -0.1798 | [-0.7560, +0.5214] | 0.5736 (0.3924) | OPEN |
| gap error 6.0 s (m) | -0.9051 / +0.9597 / -0.9271 | -0.2908 | [-1.2905, +0.9533] | 0.8647 (0.5119) | OPEN |
| time-gap error 2.0 s (s) | -0.1017 / +0.0949 / -0.0873 | -0.0314 | [-0.1391, +0.0938] | 0.1248 (0.0698) | OPEN |
| time-gap error over the scored steps (s) | -0.1304 / +0.1338 / -0.1292 | -0.0419 | [-0.2081, +0.1451] | 0.3233 (0.1640) | OPEN |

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
| H_RQ50KHBX (0,1,2) | 0.0563 [0.0328, 0.0855] | 0.0109 [0.0000, 0.0258] | 0.1558 [0.1129, 0.1997] | 0.6551 [0.4058, 0.9426] | 2.0195 [1.4393, 2.6573] | 4.1432 [3.0179, 5.3305] | 0.9248 [0.7021, 1.1938] | 2.9937 [2.5591, 3.4930] | 6.0718 [5.2826, 6.9737] | 1.0107 [0.7596, 1.2958] | 2.1922 [1.6396, 2.8220] |
| H_RQ50KV1 (0,1,2) | 0.0480 [0.0256, 0.0743] | 0.0047 [0.0000, 0.0154] | 0.1838 [0.1351, 0.2326] | 0.7946 [0.4925, 1.1137] | 2.3517 [1.7134, 3.0038] | 4.7080 [3.5610, 5.8945] | 1.0449 [0.7759, 1.3402] | 3.2481 [2.7457, 3.7936] | 6.4744 [5.6468, 7.3517] | 1.0646 [0.8058, 1.3652] | 2.2806 [1.7028, 2.9491] |
| H_RQ50KV1X (0,1,2) | 0.0563 [0.0329, 0.0849] | 0.0099 [0.0000, 0.0235] | 0.1672 [0.1234, 0.2126] | 0.6845 [0.4324, 0.9768] | 2.1317 [1.5336, 2.7744] | 4.3237 [3.2046, 5.4695] | 0.9495 [0.7213, 1.2231] | 3.0799 [2.6415, 3.6040] | 6.1781 [5.3882, 7.1035] | 1.0282 [0.7704, 1.3156] | 2.2231 [1.6662, 2.8664] |
| logged driver | U 0 by construction (windows where it has no unsafe step) | contact 0.0000 | F 0 | bias 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Logged driver, unrestricted over the 642 lead windows (same rule): unsafe-step share 0.1246, contact share 0.0000.

Four-family line: LONGITUDINAL: this read (distance keeping, T1-kin); LATERAL: not measured by this read; TACTICAL: not measured by this read; STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: The lead does not react to the rolled ego (log replay): a gap below the bound is a statement about the plan against the logged lead, not about a collision in traffic. The lead labels come from offline obstacle tracks through the label join; windows without a labelled lead say nothing about distance keeping. One corpus, one evaluation set; a deterministic planner, so inference variance is not sampled. A separated interval is necessary and not sufficient, which is why the rule also asks for the six-seed spread of the baseline.
