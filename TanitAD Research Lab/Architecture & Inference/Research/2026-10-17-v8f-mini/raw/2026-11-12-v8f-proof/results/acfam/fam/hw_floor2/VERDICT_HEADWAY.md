# VERDICT HEADWAY: distance keeping in the T1-kin rollout (card PREREG_V8F_PROOF_ADD25)

Card: PREREG_V8F_PROOF_ADD25.md. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps + label join; files in 'dumps' and 'label_join').
Estimator: paired window differences A minus B, two-level bootstrap seeds then episodes (B 2000, rng 0), engine of q3_read.py / hierrep_read.py; rule of ADD11 with same sign in every seed.
Label source: F:/TanitAD-scratch/v8proof/rhacc10k/pins/join_eval141.npz. Alignment reference (ego speed): F:/TanitAD-scratch/v8proof/res/cache/frames.npz.

## Controls (first)

* h5_counts: PASS  {"n_lead_windows": 642, "n_episodes_with_lead": 56, "enough": true, "min_windows": 200, "min_episodes": 20}
* h4_alignment: PASS  {"n_checked": 642, "n_unchecked": 0, "n_over_tol": 0, "max_abs_diff_mps": 0.0, "tol_mps": 0.05, "shift5_check": {"PASS_expected": false, "n_over_tol": 470, "max_abs_diff_mps": 2.872589588165283, "n_unchecked": 72, "check_fails_as_required": true}}
* h6_same_windows: PASS  {"n_dumps": 3, "n_differing": 0, "regression_form_fails": true}
* h1_identity: PASS  {"max_abs_gap_diff_m": 2.2737367544323206e-13, "n_defined_U": 562, "U_mean": 0.0, "max_abs_bias_m": [1.1368683772161603e-13, 1.1368683772161603e-13, 2.842170943040401e-14], "regression_form_advance_0.1mps_max_abs_gap_diff_m": 0.6000000000000227, "regression_form_fails": true}
* h2_planted_regression: PASS  {"mps": 0.5, "max_dev_bias_2s_from_-1.0": 7.105427357601002e-15, "max_dev_bias_6s_from_-3.0": 2.842170943040401e-14, "mean_bias_2s": -1.0, "mean_bias_6s": -3.0, "n_2s": 642, "n_6s": 446, "planted_vs_logged_U": {"D": 0.1298932384341637, "A_lo": 0.0752218477307355, "A_hi": 0.19026440814805612, "spread_max": 0.003558718861209967, "verdict": "WORSE"}, "named_worse_on_U": true, "regression_form_zero_advance_dev_from_-1.0": 1.0000000000001137, "regression_form_fails": true}
* h3_swap_self: PASS  {"pairs": [{"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "AC_CTLb:AC_CTL", "seeds": [0]}]}
* ALL_PASS: True

## Counts (h5, before any comparison)

Lead windows: 642 of 2399 windows; episodes with at least one lead window: 56 of 141. Bars of the card: at least 200 windows and 20 episodes; enough: True.
Join against the bank on their common rows (decides nothing): {"bank_rows": 9460, "presence_mismatch_rows": 1164, "rows_finite_in_both": 2489, "max_abs_gap_diff_m": 1.8367528915405273}.

## Spread of the baseline

Arm AC_CTL, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False.

## Names of section 3 of the card

* None, cell U, AC_CTLb minus AC_CTL over seeds [0] of [0]: **NOT NAMED (no question of the card for this pair)** (decides nothing)

## AC CTLb minus AC CTL

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0036 | +0.0036 | [-0.0033, +0.0110] | 0.0036 (0.0036) | OPEN |
| C contact rate | -0.0047 | -0.0047 | [-0.0101, +0.0000] | 0.0078 (0.0078) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0078 | -0.0078 | [-0.0310, +0.0108] | 0.0031 (0.0031) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0038 | -0.0038 | [-0.0475, +0.0356] | 0.0051 (0.0051) | OPEN |
| gap bias 4.0 s (m) | -0.0502 | -0.0502 | [-0.2658, +0.1468] | 0.0351 (0.0351) | OPEN |
| gap bias 6.0 s (m) | -0.1029 | -0.1029 | [-0.6633, +0.4122] | 0.0499 (0.0499) | OPEN |
| gap error 2.0 s (m) | -0.0100 | -0.0100 | [-0.0365, +0.0173] | 0.0167 (0.0167) | OPEN |
| gap error 4.0 s (m) | -0.0766 | -0.0766 | [-0.2336, +0.0618] | 0.0967 (0.0967) | OPEN |
| gap error 6.0 s (m) | -0.0398 | -0.0398 | [-0.4442, +0.3016] | 0.0252 (0.0252) | OPEN |
| time-gap error 2.0 s (s) | +0.1091 | +0.1091 | [-0.0452, +0.3495] | 0.0399 (0.0399) | OPEN |
| time-gap error over the scored steps (s) | -0.1291 | -0.1291 | [-0.3727, +0.0439] | 0.0428 (0.0428) | OPEN |

## Level table: every arm beside the logged driver (mean over seeds, two-level interval, T1-kin)

| arm (seeds) | U | C | F | bias_2.0 | bias_4.0 | bias_6.0 | abs_2.0 | abs_4.0 | abs_6.0 | tg_2.0 | tg_all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AC_CTL (0,1) | 0.0943 [0.0565, 0.1361] | 0.0631 [0.0316, 0.0971] | 0.0966 [0.0648, 0.1328] | 0.0536 [0.0007, 0.1109] | 0.5783 [0.1802, 0.9931] | 1.3371 [0.1233, 2.6618] | 0.4500 [0.4028, 0.5014] | 2.4125 [2.1119, 2.7319] | 6.0010 [5.2327, 6.8525] | 0.9578 [0.6562, 1.3174] | 2.0887 [1.4482, 2.7949] |
| AC_CTLb (0) | 0.0996 [0.0435, 0.1660] | 0.0623 [0.0221, 0.1118] | 0.0903 [0.0486, 0.1353] | 0.0524 [-0.0308, 0.1246] | 0.5106 [-0.0796, 1.0613] | 1.2093 [-0.5466, 2.9350] | 0.4483 [0.3807, 0.5195] | 2.3842 [1.9972, 2.7924] | 5.9486 [4.9014, 7.0827] | 1.0869 [0.5843, 1.7213] | 1.9810 [1.1201, 2.9192] |
| logged driver | U 0 by construction (windows where it has no unsafe step) | contact 0.0000 | F 0 | bias 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Logged driver, unrestricted over the 642 lead windows (same rule): unsafe-step share 0.1246, contact share 0.0000.

Four-family line: LONGITUDINAL: this read (distance keeping, T1-kin); LATERAL: not measured by this read; TACTICAL: not measured by this read; STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: The lead does not react to the rolled ego (log replay): a gap below the bound is a statement about the plan against the logged lead, not about a collision in traffic. The lead labels come from offline obstacle tracks through the label join; windows without a labelled lead say nothing about distance keeping. One corpus, one evaluation set; a deterministic planner, so inference variance is not sampled. A separated interval is necessary and not sufficient, which is why the rule also asks for the six-seed spread of the baseline.
