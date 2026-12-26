# VERDICT HEADWAY: distance keeping in the T1-kin rollout (card PREREG_V8F_PROOF_ADD25)

Card: PREREG_V8F_PROOF_ADD25.md. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps + label join; files in 'dumps' and 'label_join').
Estimator: paired window differences A minus B, two-level bootstrap seeds then episodes (B 2000, rng 0), engine of q3_read.py / hierrep_read.py; rule of ADD11 with same sign in every seed.
Label source: F:/TanitAD-scratch/v8proof/rhacc10k/pins/join_eval141.npz. Alignment reference (ego speed): F:/TanitAD-scratch/v8proof/res/cache/frames.npz.

## Controls (first)

* h5_counts: PASS  {"n_lead_windows": 642, "n_episodes_with_lead": 56, "enough": true, "min_windows": 200, "min_episodes": 20}
* h4_alignment: PASS  {"n_checked": 642, "n_unchecked": 0, "n_over_tol": 0, "max_abs_diff_mps": 0.0, "tol_mps": 0.05, "shift5_check": {"PASS_expected": false, "n_over_tol": 470, "max_abs_diff_mps": 2.872589588165283, "n_unchecked": 72, "check_fails_as_required": true}}
* h6_same_windows: PASS  {"n_dumps": 8, "n_differing": 0, "regression_form_fails": true}
* h1_identity: PASS  {"max_abs_gap_diff_m": 2.2737367544323206e-13, "n_defined_U": 562, "U_mean": 0.0, "max_abs_bias_m": [1.1368683772161603e-13, 1.1368683772161603e-13, 2.842170943040401e-14], "regression_form_advance_0.1mps_max_abs_gap_diff_m": 0.6000000000000227, "regression_form_fails": true}
* h2_planted_regression: PASS  {"mps": 0.5, "max_dev_bias_2s_from_-1.0": 7.105427357601002e-15, "max_dev_bias_6s_from_-3.0": 2.842170943040401e-14, "mean_bias_2s": -1.0, "mean_bias_6s": -3.0, "n_2s": 642, "n_6s": 446, "planted_vs_logged_U": {"D": 0.1298932384341637, "A_lo": 0.09283080641493707, "A_hi": 0.1654724818442084, "spread_max": 0.0, "verdict": "WORSE"}, "named_worse_on_U": true, "regression_form_zero_advance_dev_from_-1.0": 1.0000000000001137, "regression_form_fails": true}
* h3_swap_self: PASS  {"pairs": [{"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "AC_C1R1:AC_C0R1", "seeds": [0, 1]}, {"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "AC_C1R0:AC_C0R0", "seeds": [0, 1]}, {"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "AC_C0R1:AC_C0R0", "seeds": [0, 1]}]}
* ALL_PASS: True

## Counts (h5, before any comparison)

Lead windows: 642 of 2399 windows; episodes with at least one lead window: 56 of 141. Bars of the card: at least 200 windows and 20 episodes; enough: True.
Join against the bank on their common rows (decides nothing): {"bank_rows": 9460, "presence_mismatch_rows": 1164, "rows_finite_in_both": 2489, "max_abs_gap_diff_m": 1.8367528915405273}.

## Spread of the baseline

Arm AC_C0R0, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False.

## Names of section 3 of the card

* None, cell U, AC_C1R1 minus AC_C0R1 over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)
* None, cell U, AC_C1R0 minus AC_C0R0 over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)
* None, cell U, AC_C0R1 minus AC_C0R0 over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)

## AC C1R1 minus AC C0R1

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0000 / -0.0036 | -0.0018 | [-0.0060, +0.0000] | 0.0000 (0.0000) | OPEN |
| C contact rate | +0.0016 / +0.0016 | +0.0016 | [-0.0016, +0.0048] | 0.0078 (0.0078) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0016 / +0.0016 | +0.0000 | [-0.0065, +0.0059] | 0.0171 (0.0171) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0022 / +0.0033 | +0.0006 | [-0.0061, +0.0068] | 0.0065 (0.0065) | OPEN |
| gap bias 4.0 s (m) | -0.0159 / -0.0013 | -0.0086 | [-0.0366, +0.0159] | 0.0137 (0.0137) | OPEN |
| gap bias 6.0 s (m) | -0.0490 / -0.0306 | -0.0398 | [-0.1024, +0.0151] | 0.0423 (0.0423) | OPEN |
| gap error 2.0 s (m) | -0.0011 / +0.0005 | -0.0003 | [-0.0037, +0.0035] | 0.0141 (0.0141) | OPEN |
| gap error 4.0 s (m) | -0.0003 / -0.0092 | -0.0047 | [-0.0240, +0.0146] | 0.1312 (0.1312) | OPEN |
| gap error 6.0 s (m) | +0.0028 / -0.0264 | -0.0118 | [-0.0596, +0.0380] | 0.1475 (0.1475) | OPEN |
| time-gap error 2.0 s (s) | -0.0243 / -0.0097 | -0.0170 | [-0.0395, +0.0038] | 0.0692 (0.0692) | OPEN |
| time-gap error over the scored steps (s) | -0.0082 / -0.0542 | -0.0312 | [-0.0957, +0.0146] | 0.0488 (0.0488) | OPEN |

## AC C1R0 minus AC C0R0

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0071 / +0.0000 | +0.0036 | [+0.0000, +0.0107] | 0.0000 (0.0000) | OPEN |
| C contact rate | +0.0000 / +0.0016 | +0.0008 | [-0.0022, +0.0037] | 0.0078 (0.0078) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0031 / -0.0031 | -0.0031 | [-0.0096, +0.0030] | 0.0171 (0.0171) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0035 / -0.0136 | -0.0086 | [-0.0167, -0.0000] | 0.0065 (0.0065) | BETTER |
| gap bias 4.0 s (m) | -0.0171 / -0.0664 | -0.0417 | [-0.0831, +0.0009] | 0.0137 (0.0137) | OPEN |
| gap bias 6.0 s (m) | -0.1248 / -0.1582 | -0.1415 | [-0.2068, -0.0714] | 0.0423 (0.0423) | BETTER |
| gap error 2.0 s (m) | +0.0036 / -0.0025 | +0.0006 | [-0.0047, +0.0062] | 0.0141 (0.0141) | OPEN |
| gap error 4.0 s (m) | +0.0109 / -0.0141 | -0.0016 | [-0.0267, +0.0229] | 0.1312 (0.1312) | OPEN |
| gap error 6.0 s (m) | -0.0249 / +0.0112 | -0.0068 | [-0.0600, +0.0484] | 0.1475 (0.1475) | OPEN |
| time-gap error 2.0 s (s) | +0.0032 / -0.0081 | -0.0025 | [-0.0202, +0.0150] | 0.0692 (0.0692) | OPEN |
| time-gap error over the scored steps (s) | -0.0538 / +0.0158 | -0.0190 | [-0.0782, +0.0395] | 0.0488 (0.0488) | OPEN |

## AC C0R1 minus AC C0R0

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0036 / +0.0018 | +0.0027 | [-0.0016, +0.0080] | 0.0000 (0.0000) | OPEN |
| C contact rate | +0.0016 / +0.0016 | +0.0016 | [+0.0000, +0.0042] | 0.0078 (0.0078) | OPEN |
| F falls behind by more than 10 m at the last scored step | +0.0016 / -0.0031 | -0.0008 | [-0.0059, +0.0042] | 0.0171 (0.0171) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0001 / -0.0103 | -0.0052 | [-0.0132, +0.0023] | 0.0065 (0.0065) | OPEN |
| gap bias 4.0 s (m) | -0.0100 / -0.0457 | -0.0278 | [-0.0616, +0.0012] | 0.0137 (0.0137) | OPEN |
| gap bias 6.0 s (m) | -0.0530 / -0.1168 | -0.0849 | [-0.1516, -0.0224] | 0.0423 (0.0423) | BETTER |
| gap error 2.0 s (m) | +0.0003 / -0.0031 | -0.0014 | [-0.0056, +0.0026] | 0.0141 (0.0141) | OPEN |
| gap error 4.0 s (m) | +0.0017 / -0.0193 | -0.0088 | [-0.0328, +0.0118] | 0.1312 (0.1312) | OPEN |
| gap error 6.0 s (m) | -0.0257 / -0.0345 | -0.0301 | [-0.0796, +0.0150] | 0.1475 (0.1475) | OPEN |
| time-gap error 2.0 s (s) | -0.0032 / +0.0116 | +0.0042 | [-0.0160, +0.0269] | 0.0692 (0.0692) | OPEN |
| time-gap error over the scored steps (s) | -0.0083 / +0.0181 | +0.0049 | [-0.0295, +0.0558] | 0.0488 (0.0488) | OPEN |

## Level table: every arm beside the logged driver (mean over seeds, two-level interval, T1-kin)

| arm (seeds) | U | C | F | bias_2.0 | bias_4.0 | bias_6.0 | abs_2.0 | abs_4.0 | abs_6.0 | tg_2.0 | tg_all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AC_C0R0 (0,1) | 0.0907 [0.0538, 0.1303] | 0.0569 [0.0280, 0.0890] | 0.1098 [0.0741, 0.1509] | 0.0951 [0.0512, 0.1435] | 0.7338 [0.3543, 1.1404] | 1.7736 [0.5432, 3.0869] | 0.4361 [0.3915, 0.4843] | 2.3876 [2.0943, 2.7161] | 6.0952 [5.3173, 6.9723] | 0.9216 [0.6316, 1.2429] | 2.2100 [1.5249, 2.9574] |
| AC_C0R1 (0,1) | 0.0934 [0.0560, 0.1336] | 0.0584 [0.0294, 0.0911] | 0.1090 [0.0729, 0.1498] | 0.0899 [0.0434, 0.1419] | 0.7060 [0.3295, 1.1130] | 1.6887 [0.4785, 2.9906] | 0.4347 [0.3900, 0.4836] | 2.3789 [2.0838, 2.7081] | 6.0651 [5.2714, 6.9355] | 0.9258 [0.6380, 1.2509] | 2.2148 [1.5189, 2.9614] |
| AC_C1R0 (0,1) | 0.0943 [0.0566, 0.1362] | 0.0576 [0.0289, 0.0902] | 0.1067 [0.0719, 0.1467] | 0.0865 [0.0404, 0.1385] | 0.6921 [0.3130, 1.1089] | 1.6321 [0.4138, 2.9509] | 0.4367 [0.3917, 0.4859] | 2.3860 [2.0928, 2.7155] | 6.0884 [5.3058, 6.9622] | 0.9191 [0.6314, 1.2469] | 2.1910 [1.5149, 2.9170] |
| AC_C1R1 (0,1) | 0.0916 [0.0544, 0.1320] | 0.0600 [0.0298, 0.0940] | 0.1090 [0.0742, 0.1494] | 0.0905 [0.0459, 0.1413] | 0.6974 [0.3198, 1.0978] | 1.6489 [0.4319, 2.9360] | 0.4344 [0.3905, 0.4833] | 2.3741 [2.0811, 2.7042] | 6.0533 [5.2701, 6.9118] | 0.9088 [0.6291, 1.2287] | 2.1837 [1.5070, 2.9291] |
| logged driver | U 0 by construction (windows where it has no unsafe step) | contact 0.0000 | F 0 | bias 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Logged driver, unrestricted over the 642 lead windows (same rule): unsafe-step share 0.1246, contact share 0.0000.

Four-family line: LONGITUDINAL: this read (distance keeping, T1-kin); LATERAL: not measured by this read; TACTICAL: not measured by this read; STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: The lead does not react to the rolled ego (log replay): a gap below the bound is a statement about the plan against the logged lead, not about a collision in traffic. The lead labels come from offline obstacle tracks through the label join; windows without a labelled lead say nothing about distance keeping. One corpus, one evaluation set; a deterministic planner, so inference variance is not sampled. A separated interval is necessary and not sufficient, which is why the rule also asks for the six-seed spread of the baseline.
