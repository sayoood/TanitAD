# VERDICT HEADWAY: distance keeping in the T1-kin rollout (card PREREG_V8F_PROOF_ADD25)

Card: PREREG_V8F_PROOF_ADD25.md. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps + label join; files in 'dumps' and 'label_join').
Estimator: paired window differences A minus B, two-level bootstrap seeds then episodes (B 2000, rng 0), engine of q3_read.py / hierrep_read.py; rule of ADD11 with same sign in every seed.
Label source: F:/TanitAD-scratch/v8proof/rhacc10k/pins/join_eval141.npz. Alignment reference (ego speed): F:/TanitAD-scratch/v8proof/res/cache/frames.npz.

## Controls (first)

* h5_counts: PASS  {"n_lead_windows": 642, "n_episodes_with_lead": 56, "enough": true, "min_windows": 200, "min_episodes": 20}
* h4_alignment: PASS  {"n_checked": 642, "n_unchecked": 0, "n_over_tol": 0, "max_abs_diff_mps": 0.0, "tol_mps": 0.05, "shift5_check": {"PASS_expected": false, "n_over_tol": 470, "max_abs_diff_mps": 2.872589588165283, "n_unchecked": 72, "check_fails_as_required": true}}
* h6_same_windows: PASS  {"n_dumps": 4, "n_differing": 0, "regression_form_fails": true}
* h1_identity: PASS  {"max_abs_gap_diff_m": 2.2737367544323206e-13, "n_defined_U": 562, "U_mean": 0.0, "max_abs_bias_m": [1.1368683772161603e-13, 1.1368683772161603e-13, 2.842170943040401e-14], "regression_form_advance_0.1mps_max_abs_gap_diff_m": 0.6000000000000227, "regression_form_fails": true}
* h2_planted_regression: PASS  {"mps": 0.5, "max_dev_bias_2s_from_-1.0": 7.105427357601002e-15, "max_dev_bias_6s_from_-3.0": 2.842170943040401e-14, "mean_bias_2s": -1.0, "mean_bias_6s": -3.0, "n_2s": 642, "n_6s": 446, "planted_vs_logged_U": {"D": 0.1298932384341637, "A_lo": 0.09283080641493707, "A_hi": 0.1654724818442084, "spread_max": 0.0017793594306049904, "verdict": "WORSE"}, "named_worse_on_U": true, "regression_form_zero_advance_dev_from_-1.0": 1.0000000000001137, "regression_form_fails": true}
* h3_swap_self: PASS  {"pairs": [{"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "AC_V2DX:AC_CTRB", "seeds": [0, 1]}]}
* ALL_PASS: True

## Counts (h5, before any comparison)

Lead windows: 642 of 2399 windows; episodes with at least one lead window: 56 of 141. Bars of the card: at least 200 windows and 20 episodes; enough: True.
Join against the bank on their common rows (decides nothing): {"bank_rows": 9460, "presence_mismatch_rows": 1164, "rows_finite_in_both": 2489, "max_abs_gap_diff_m": 1.8367528915405273}.

## Spread of the baseline

Arm AC_CTRB, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False.

## Names of section 3 of the card

* None, cell U, AC_V2DX minus AC_CTRB over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)

## AC V2DX minus AC CTRB

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0000 / -0.0018 | -0.0009 | [-0.0050, +0.0020] | 0.0018 (0.0018) | OPEN |
| C contact rate | +0.0000 / +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0016 (0.0016) | OPEN |
| F falls behind by more than 10 m at the last scored step | +0.0062 / -0.0016 | +0.0023 | [-0.0063, +0.0116] | 0.0031 (0.0031) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0068 / +0.0044 | -0.0012 | [-0.0093, +0.0084] | 0.0138 (0.0138) | OPEN |
| gap bias 4.0 s (m) | -0.0446 / +0.0163 | -0.0142 | [-0.0569, +0.0380] | 0.1128 (0.1128) | OPEN |
| gap bias 6.0 s (m) | -0.0968 / +0.0143 | -0.0413 | [-0.1243, +0.0663] | 0.2376 (0.2376) | OPEN |
| gap error 2.0 s (m) | +0.0000 / -0.0051 | -0.0025 | [-0.0075, +0.0018] | 0.0186 (0.0186) | OPEN |
| gap error 4.0 s (m) | -0.0009 / -0.0266 | -0.0137 | [-0.0413, +0.0116] | 0.1219 (0.1219) | OPEN |
| gap error 6.0 s (m) | +0.0069 / -0.0792 | -0.0362 | [-0.1267, +0.0355] | 0.1395 (0.1395) | OPEN |
| time-gap error 2.0 s (s) | -0.0035 / -0.0187 | -0.0111 | [-0.0584, +0.0407] | 0.1038 (0.1038) | OPEN |
| time-gap error over the scored steps (s) | +0.0068 / -0.1390 | -0.0661 | [-0.1953, +0.0199] | 0.0569 (0.0569) | OPEN |

## Level table: every arm beside the logged driver (mean over seeds, two-level interval, T1-kin)

| arm (seeds) | U | C | F | bias_2.0 | bias_4.0 | bias_6.0 | abs_2.0 | abs_4.0 | abs_6.0 | tg_2.0 | tg_all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AC_CTRB (0,1) | 0.0934 [0.0557, 0.1351] | 0.0615 [0.0315, 0.0947] | 0.1090 [0.0760, 0.1465] | 0.0953 [0.0476, 0.1468] | 0.6939 [0.2998, 1.1111] | 1.6775 [0.4420, 2.9932] | 0.4375 [0.3923, 0.4860] | 2.4041 [2.1159, 2.7293] | 6.0815 [5.3001, 6.9368] | 1.0223 [0.6924, 1.4049] | 2.2451 [1.5337, 2.9963] |
| AC_V2DX (0,1) | 0.0925 [0.0552, 0.1335] | 0.0615 [0.0315, 0.0947] | 0.1114 [0.0777, 0.1505] | 0.0941 [0.0482, 0.1435] | 0.6797 [0.2946, 1.0950] | 1.6362 [0.4039, 2.9630] | 0.4350 [0.3878, 0.4849] | 2.3904 [2.1004, 2.7220] | 6.0453 [5.2748, 6.8919] | 1.0112 [0.6802, 1.4041] | 2.1790 [1.5157, 2.9045] |
| logged driver | U 0 by construction (windows where it has no unsafe step) | contact 0.0000 | F 0 | bias 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Logged driver, unrestricted over the 642 lead windows (same rule): unsafe-step share 0.1246, contact share 0.0000.

Four-family line: LONGITUDINAL: this read (distance keeping, T1-kin); LATERAL: not measured by this read; TACTICAL: not measured by this read; STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: The lead does not react to the rolled ego (log replay): a gap below the bound is a statement about the plan against the logged lead, not about a collision in traffic. The lead labels come from offline obstacle tracks through the label join; windows without a labelled lead say nothing about distance keeping. One corpus, one evaluation set; a deterministic planner, so inference variance is not sampled. A separated interval is necessary and not sufficient, which is why the rule also asks for the six-seed spread of the baseline.
