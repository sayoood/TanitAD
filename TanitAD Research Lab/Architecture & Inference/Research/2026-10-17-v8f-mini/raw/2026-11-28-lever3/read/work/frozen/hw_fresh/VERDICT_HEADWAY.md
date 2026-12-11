# VERDICT HEADWAY: distance keeping in the T1-kin rollout (card PREREG_V8F_PROOF_ADD25)

Card: PREREG_V8F_PROOF_ADD25.md. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps + label join; files in 'dumps' and 'label_join').
Estimator: paired window differences A minus B, two-level bootstrap seeds then episodes (B 2000, rng 0), engine of q3_read.py / hierrep_read.py; rule of ADD11 with same sign in every seed.
Label source: E:/Projects/TanitAD-artifacts/dagt1_tree_b43c7a9a/TanitAD Research Lab/Architecture & Inference/Research/2026-10-17-v8f-mini/raw/join_eval141.npz. Alignment reference (ego speed): F:/TanitAD-scratch/v8proof/res/cache/frames.npz.

## Controls (first)

* h5_counts: PASS  {"n_lead_windows": 642, "n_episodes_with_lead": 56, "enough": true, "min_windows": 200, "min_episodes": 20}
* h4_alignment: PASS  {"n_checked": 642, "n_unchecked": 0, "n_over_tol": 0, "max_abs_diff_mps": 0.0, "tol_mps": 0.05, "shift5_check": {"PASS_expected": false, "n_over_tol": 470, "max_abs_diff_mps": 2.872589588165283, "n_unchecked": 72, "check_fails_as_required": true}}
* h6_same_windows: PASS  {"n_dumps": 6, "n_differing": 0, "regression_form_fails": true}
* h1_identity: PASS  {"max_abs_gap_diff_m": 2.2737367544323206e-13, "n_defined_U": 562, "U_mean": 0.0, "max_abs_bias_m": [1.1368683772161603e-13, 1.1368683772161603e-13, 2.842170943040401e-14], "regression_form_advance_0.1mps_max_abs_gap_diff_m": 0.6000000000000227, "regression_form_fails": true}
* h2_planted_regression: PASS  {"mps": 0.5, "max_dev_bias_2s_from_-1.0": 7.105427357601002e-15, "max_dev_bias_6s_from_-3.0": 2.842170943040401e-14, "mean_bias_2s": -1.0, "mean_bias_6s": -3.0, "n_2s": 642, "n_6s": 446, "planted_vs_logged_U": {"D": 0.1298932384341637, "A_lo": 0.09283080641493707, "A_hi": 0.1654724818442084, "spread_max": 0.01245551601423487, "verdict": "WORSE"}, "named_worse_on_U": true, "regression_form_zero_advance_dev_from_-1.0": 1.0000000000001137, "regression_form_fails": true}
* h3_swap_self: PASS  {"pairs": [{"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "I10D9K_RR50E1:I10D3K_RR50E1", "seeds": [0, 1]}, {"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "I10D3K_RR50E1:I10RH_RR50E1", "seeds": [0, 1]}]}
* ALL_PASS: True

## Counts (h5, before any comparison)

Lead windows: 642 of 2399 windows; episodes with at least one lead window: 56 of 141. Bars of the card: at least 200 windows and 20 episodes; enough: True.
Join against the bank on their common rows (decides nothing): {"bank_rows": 9460, "presence_mismatch_rows": 1164, "rows_finite_in_both": 2489, "max_abs_gap_diff_m": 1.8367528915405273}.

## Spread of the baseline

Arm I10D3K_RR50E1, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False.

## Names of section 3 of the card

* None, cell U, I10D9K_RR50E1 minus I10D3K_RR50E1 over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)
* None, cell U, I10D3K_RR50E1 minus I10RH_RR50E1 over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)

## I10D9K RR50E1 minus I10D3K RR50E1

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | -0.0018 / +0.0053 | +0.0018 | [-0.0058, +0.0084] | 0.0125 (0.0125) | OPEN |
| C contact rate | +0.0000 / +0.0000 | +0.0000 | [-0.0024, +0.0024] | 0.0078 (0.0078) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0514 / -0.0265 | -0.0389 | [-0.0687, -0.0174] | 0.0498 (0.0498) | INSIDE-SPREAD |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0890 / -0.0876 | -0.0883 | [-0.1121, -0.0677] | 0.3195 (0.3195) | INSIDE-SPREAD |
| gap bias 4.0 s (m) | -0.5461 / -0.4322 | -0.4891 | [-0.6509, -0.3745] | 0.6881 (0.6881) | INSIDE-SPREAD |
| gap bias 6.0 s (m) | -1.2185 / -0.9095 | -1.0640 | [-1.4932, -0.7717] | 1.2126 (1.2126) | INSIDE-SPREAD |
| gap error 2.0 s (m) | -0.0303 / -0.0074 | -0.0188 | [-0.0412, +0.0023] | 0.2732 (0.2732) | OPEN |
| gap error 4.0 s (m) | -0.3607 / -0.1300 | -0.2454 | [-0.4480, -0.0760] | 0.5671 (0.5671) | INSIDE-SPREAD |
| gap error 6.0 s (m) | -0.7750 / -0.4048 | -0.5899 | [-1.0277, -0.2702] | 0.8349 (0.8349) | INSIDE-SPREAD |
| time-gap error 2.0 s (s) | -0.1501 / -0.0924 | -0.1213 | [-0.2071, -0.0572] | 0.1499 (0.1499) | INSIDE-SPREAD |
| time-gap error over the scored steps (s) | -0.3578 / -0.1011 | -0.2294 | [-0.4462, -0.0113] | 0.2340 (0.2340) | INSIDE-SPREAD |

## I10D3K RR50E1 minus I10RH RR50E1

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | -0.0053 / -0.0018 | -0.0036 | [-0.0098, +0.0004] | 0.0125 (0.0125) | OPEN |
| C contact rate | +0.0000 / +0.0016 | +0.0008 | [+0.0000, +0.0030] | 0.0078 (0.0078) | OPEN |
| F falls behind by more than 10 m at the last scored step | +0.0125 / +0.0156 | +0.0140 | [+0.0067, +0.0216] | 0.0498 (0.0498) | INSIDE-SPREAD |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | +0.0191 / +0.0248 | +0.0219 | [+0.0145, +0.0293] | 0.3195 (0.3195) | INSIDE-SPREAD |
| gap bias 4.0 s (m) | +0.0936 / +0.1220 | +0.1078 | [+0.0721, +0.1452] | 0.6881 (0.6881) | INSIDE-SPREAD |
| gap bias 6.0 s (m) | +0.1705 / +0.2499 | +0.2102 | [+0.1242, +0.3048] | 1.2126 (1.2126) | INSIDE-SPREAD |
| gap error 2.0 s (m) | +0.0051 / +0.0087 | +0.0069 | [+0.0006, +0.0127] | 0.2732 (0.2732) | INSIDE-SPREAD |
| gap error 4.0 s (m) | +0.0619 / +0.0685 | +0.0652 | [+0.0368, +0.0945] | 0.5671 (0.5671) | INSIDE-SPREAD |
| gap error 6.0 s (m) | +0.1388 / +0.1686 | +0.1537 | [+0.0837, +0.2304] | 0.8349 (0.8349) | INSIDE-SPREAD |
| time-gap error 2.0 s (s) | +0.0519 / +0.0268 | +0.0393 | [-0.0007, +0.0849] | 0.1499 (0.1499) | OPEN |
| time-gap error over the scored steps (s) | +0.0029 / +0.0922 | +0.0476 | [-0.0251, +0.1341] | 0.2340 (0.2340) | OPEN |

## Level table: every arm beside the logged driver (mean over seeds, two-level interval, T1-kin)

| arm (seeds) | U | C | F | bias_2.0 | bias_4.0 | bias_6.0 | abs_2.0 | abs_4.0 | abs_6.0 | tg_2.0 | tg_all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| I10D3K_RR50E1 (0,1) | 0.0596 [0.0314, 0.0929] | 0.0132 [0.0011, 0.0304] | 0.1869 [0.1309, 0.2458] | 0.7267 [0.3927, 1.0999] | 2.2254 [1.4631, 3.0106] | 4.4836 [3.0618, 5.9675] | 0.9791 [0.6679, 1.3259] | 3.2037 [2.5825, 3.8607] | 6.4523 [5.4975, 7.5157] | 1.1481 [0.7998, 1.5219] | 2.4294 [1.6851, 3.2232] |
| I10D9K_RR50E1 (0,1) | 0.0614 [0.0322, 0.0987] | 0.0132 [0.0012, 0.0304] | 0.1480 [0.1058, 0.1931] | 0.6385 [0.3049, 1.0140] | 1.7363 [1.0257, 2.4767] | 3.4196 [2.1364, 4.7680] | 0.9602 [0.6608, 1.3025] | 2.9583 [2.4497, 3.5463] | 5.8624 [5.0638, 6.7846] | 1.0268 [0.6990, 1.4098] | 2.2000 [1.5094, 2.9499] |
| I10RH_RR50E1 (0,1) | 0.0632 [0.0337, 0.0972] | 0.0125 [0.0007, 0.0289] | 0.1729 [0.1174, 0.2318] | 0.7048 [0.3678, 1.0826] | 2.1176 [1.3480, 2.9082] | 4.2734 [2.8270, 5.7599] | 0.9722 [0.6610, 1.3237] | 3.1385 [2.5200, 3.7926] | 6.2986 [5.3444, 7.3476] | 1.1088 [0.7649, 1.4767] | 2.3819 [1.6319, 3.1972] |
| logged driver | U 0 by construction (windows where it has no unsafe step) | contact 0.0000 | F 0 | bias 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Logged driver, unrestricted over the 642 lead windows (same rule): unsafe-step share 0.1246, contact share 0.0000.

Four-family line: LONGITUDINAL: this read (distance keeping, T1-kin); LATERAL: not measured by this read; TACTICAL: not measured by this read; STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: The lead does not react to the rolled ego (log replay): a gap below the bound is a statement about the plan against the logged lead, not about a collision in traffic. The lead labels come from offline obstacle tracks through the label join; windows without a labelled lead say nothing about distance keeping. One corpus, one evaluation set; a deterministic planner, so inference variance is not sampled. A separated interval is necessary and not sufficient, which is why the rule also asks for the six-seed spread of the baseline.
