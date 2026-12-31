# VERDICT HEADWAY: distance keeping in the T1-kin rollout (card PREREG_V8F_PROOF_ADD25)

Card: PREREG_V8F_PROOF_ADD25.md. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps + label join; files in 'dumps' and 'label_join').
Estimator: paired window differences A minus B, two-level bootstrap seeds then episodes (B 2000, rng 0), engine of q3_read.py / hierrep_read.py; rule of ADD11 with same sign in every seed.
Label source: F:/TanitAD-scratch/v8proof/rhacc10k/pins/join_eval141.npz. Alignment reference (ego speed): F:/TanitAD-scratch/v8proof/res/cache/frames.npz.

## Controls (first)

* h5_counts: PASS  {"n_lead_windows": 642, "n_episodes_with_lead": 56, "enough": true, "min_windows": 200, "min_episodes": 20}
* h4_alignment: PASS  {"n_checked": 642, "n_unchecked": 0, "n_over_tol": 0, "max_abs_diff_mps": 0.0, "tol_mps": 0.05, "shift5_check": {"PASS_expected": false, "n_over_tol": 470, "max_abs_diff_mps": 2.872589588165283, "n_unchecked": 72, "check_fails_as_required": true}}
* h6_same_windows: PASS  {"n_dumps": 6, "n_differing": 0, "regression_form_fails": true}
* h1_identity: PASS  {"max_abs_gap_diff_m": 2.2737367544323206e-13, "n_defined_U": 562, "U_mean": 0.0, "max_abs_bias_m": [1.1368683772161603e-13, 1.1368683772161603e-13, 2.842170943040401e-14], "regression_form_advance_0.1mps_max_abs_gap_diff_m": 0.6000000000000227, "regression_form_fails": true}
* h2_planted_regression: PASS  {"mps": 0.5, "max_dev_bias_2s_from_-1.0": 7.105427357601002e-15, "max_dev_bias_6s_from_-3.0": 2.842170943040401e-14, "mean_bias_2s": -1.0, "mean_bias_6s": -3.0, "n_2s": 642, "n_6s": 446, "planted_vs_logged_U": {"D": 0.1298932384341637, "A_lo": 0.09283080641493707, "A_hi": 0.1654724818442084, "spread_max": 0.0017793594306049904, "verdict": "WORSE"}, "named_worse_on_U": true, "regression_form_zero_advance_dev_from_-1.0": 1.0000000000001137, "regression_form_fails": true}
* h3_swap_self: PASS  {"pairs": [{"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "AC_V2EX:AC_CTRB", "seeds": [0, 1]}, {"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "AC_V2FX:AC_CTRB", "seeds": [0, 1]}]}
* ALL_PASS: True

## Counts (h5, before any comparison)

Lead windows: 642 of 2399 windows; episodes with at least one lead window: 56 of 141. Bars of the card: at least 200 windows and 20 episodes; enough: True.
Join against the bank on their common rows (decides nothing): {"bank_rows": 9460, "presence_mismatch_rows": 1164, "rows_finite_in_both": 2489, "max_abs_gap_diff_m": 1.8367528915405273}.

## Spread of the baseline

Arm AC_CTRB, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False.

## Names of section 3 of the card

* None, cell U, AC_V2EX minus AC_CTRB over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)
* None, cell U, AC_V2FX minus AC_CTRB over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)

## AC V2EX minus AC CTRB

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0000 / -0.0036 | -0.0018 | [-0.0069, +0.0011] | 0.0018 (0.0018) | OPEN |
| C contact rate | +0.0000 / +0.0000 | +0.0000 | [-0.0024, +0.0024] | 0.0016 (0.0016) | OPEN |
| F falls behind by more than 10 m at the last scored step | +0.0047 / -0.0078 | -0.0016 | [-0.0119, +0.0069] | 0.0031 (0.0031) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0060 / +0.0040 | -0.0010 | [-0.0082, +0.0078] | 0.0138 (0.0138) | OPEN |
| gap bias 4.0 s (m) | -0.0329 / +0.0016 | -0.0156 | [-0.0447, +0.0205] | 0.1128 (0.1128) | OPEN |
| gap bias 6.0 s (m) | -0.0913 / -0.0017 | -0.0465 | [-0.1137, +0.0401] | 0.2376 (0.2376) | OPEN |
| gap error 2.0 s (m) | -0.0062 / -0.0056 | -0.0059 | [-0.0094, -0.0024] | 0.0186 (0.0186) | INSIDE-SPREAD |
| gap error 4.0 s (m) | -0.0350 / -0.0326 | -0.0338 | [-0.0554, -0.0119] | 0.1219 (0.1219) | INSIDE-SPREAD |
| gap error 6.0 s (m) | -0.0571 / -0.0500 | -0.0535 | [-0.1045, -0.0031] | 0.1395 (0.1395) | INSIDE-SPREAD |
| time-gap error 2.0 s (s) | -0.0301 / -0.0034 | -0.0168 | [-0.0624, +0.0569] | 0.1038 (0.1038) | OPEN |
| time-gap error over the scored steps (s) | -0.0269 / -0.0759 | -0.0514 | [-0.1177, -0.0089] | 0.0569 (0.0569) | INSIDE-SPREAD |

## AC V2FX minus AC CTRB

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0000 / -0.0053 | -0.0027 | [-0.0092, +0.0007] | 0.0018 (0.0018) | OPEN |
| C contact rate | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0016 (0.0016) | OPEN |
| F falls behind by more than 10 m at the last scored step | +0.0062 / -0.0016 | +0.0023 | [-0.0070, +0.0111] | 0.0031 (0.0031) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0022 / +0.0089 | +0.0033 | [-0.0049, +0.0130] | 0.0138 (0.0138) | OPEN |
| gap bias 4.0 s (m) | -0.0296 / +0.0392 | +0.0048 | [-0.0432, +0.0600] | 0.1128 (0.1128) | OPEN |
| gap bias 6.0 s (m) | -0.0762 / +0.0665 | -0.0048 | [-0.1049, +0.1121] | 0.2376 (0.2376) | OPEN |
| gap error 2.0 s (m) | -0.0034 / +0.0001 | -0.0016 | [-0.0057, +0.0027] | 0.0186 (0.0186) | OPEN |
| gap error 4.0 s (m) | -0.0153 / +0.0022 | -0.0065 | [-0.0294, +0.0176] | 0.1219 (0.1219) | OPEN |
| gap error 6.0 s (m) | -0.0061 / -0.0053 | -0.0057 | [-0.0560, +0.0390] | 0.1395 (0.1395) | OPEN |
| time-gap error 2.0 s (s) | -0.0464 / +0.0236 | -0.0114 | [-0.0717, +0.0639] | 0.1038 (0.1038) | OPEN |
| time-gap error over the scored steps (s) | -0.0086 / -0.0074 | -0.0080 | [-0.0539, +0.0442] | 0.0569 (0.0569) | OPEN |

## Level table: every arm beside the logged driver (mean over seeds, two-level interval, T1-kin)

| arm (seeds) | U | C | F | bias_2.0 | bias_4.0 | bias_6.0 | abs_2.0 | abs_4.0 | abs_6.0 | tg_2.0 | tg_all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AC_CTRB (0,1) | 0.0934 [0.0557, 0.1351] | 0.0615 [0.0315, 0.0947] | 0.1090 [0.0760, 0.1465] | 0.0953 [0.0476, 0.1468] | 0.6939 [0.2998, 1.1111] | 1.6775 [0.4420, 2.9932] | 0.4375 [0.3923, 0.4860] | 2.4041 [2.1159, 2.7293] | 6.0815 [5.3001, 6.9368] | 1.0223 [0.6924, 1.4049] | 2.2451 [1.5337, 2.9963] |
| AC_V2EX (0,1) | 0.0916 [0.0545, 0.1328] | 0.0615 [0.0314, 0.0947] | 0.1075 [0.0734, 0.1476] | 0.0944 [0.0489, 0.1422] | 0.6782 [0.2940, 1.0834] | 1.6310 [0.4193, 2.9177] | 0.4316 [0.3867, 0.4799] | 2.3703 [2.0901, 2.6894] | 6.0279 [5.2718, 6.8755] | 1.0055 [0.6719, 1.3941] | 2.1937 [1.5161, 2.9241] |
| AC_V2FX (0,1) | 0.0907 [0.0532, 0.1325] | 0.0615 [0.0315, 0.0947] | 0.1114 [0.0769, 0.1509] | 0.0987 [0.0530, 0.1480] | 0.6986 [0.3089, 1.1042] | 1.6727 [0.4376, 2.9788] | 0.4359 [0.3917, 0.4839] | 2.3976 [2.1123, 2.7184] | 6.0758 [5.3087, 6.9275] | 1.0109 [0.6663, 1.4228] | 2.2371 [1.5354, 2.9924] |
| logged driver | U 0 by construction (windows where it has no unsafe step) | contact 0.0000 | F 0 | bias 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Logged driver, unrestricted over the 642 lead windows (same rule): unsafe-step share 0.1246, contact share 0.0000.

Four-family line: LONGITUDINAL: this read (distance keeping, T1-kin); LATERAL: not measured by this read; TACTICAL: not measured by this read; STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: The lead does not react to the rolled ego (log replay): a gap below the bound is a statement about the plan against the logged lead, not about a collision in traffic. The lead labels come from offline obstacle tracks through the label join; windows without a labelled lead say nothing about distance keeping. One corpus, one evaluation set; a deterministic planner, so inference variance is not sampled. A separated interval is necessary and not sufficient, which is why the rule also asks for the six-seed spread of the baseline.
