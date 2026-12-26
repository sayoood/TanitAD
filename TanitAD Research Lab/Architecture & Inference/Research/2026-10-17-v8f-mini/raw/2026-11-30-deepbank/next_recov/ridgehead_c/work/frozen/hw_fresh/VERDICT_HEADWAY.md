# VERDICT HEADWAY: distance keeping in the T1-kin rollout (card PREREG_V8F_PROOF_ADD25)

Card: PREREG_V8F_PROOF_ADD25.md. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps + label join; files in 'dumps' and 'label_join').
Estimator: paired window differences A minus B, two-level bootstrap seeds then episodes (B 2000, rng 0), engine of q3_read.py / hierrep_read.py; rule of ADD11 with same sign in every seed.
Label source: F:/TanitAD-scratch/strat1/read/inputs/join_eval141.npz. Alignment reference (ego speed): F:/TanitAD-scratch/v8proof/res/cache/frames.npz.

## Controls (first)

* h5_counts: PASS  {"n_lead_windows": 642, "n_episodes_with_lead": 56, "enough": true, "min_windows": 200, "min_episodes": 20}
* h4_alignment: PASS  {"n_checked": 642, "n_unchecked": 0, "n_over_tol": 0, "max_abs_diff_mps": 0.0, "tol_mps": 0.05, "shift5_check": {"PASS_expected": false, "n_over_tol": 470, "max_abs_diff_mps": 2.872589588165283, "n_unchecked": 72, "check_fails_as_required": true}}
* h6_same_windows: PASS  {"n_dumps": 8, "n_differing": 0, "regression_form_fails": true}
* h1_identity: PASS  {"max_abs_gap_diff_m": 2.2737367544323206e-13, "n_defined_U": 562, "U_mean": 0.0, "max_abs_bias_m": [1.1368683772161603e-13, 1.1368683772161603e-13, 2.842170943040401e-14], "regression_form_advance_0.1mps_max_abs_gap_diff_m": 0.6000000000000227, "regression_form_fails": true}
* h2_planted_regression: PASS  {"mps": 0.5, "max_dev_bias_2s_from_-1.0": 7.105427357601002e-15, "max_dev_bias_6s_from_-3.0": 2.842170943040401e-14, "mean_bias_2s": -1.0, "mean_bias_6s": -3.0, "n_2s": 642, "n_6s": 446, "planted_vs_logged_U": {"D": 0.1298932384341637, "A_lo": 0.09283080641493707, "A_hi": 0.1654724818442084, "spread_max": 0.00889679715302491, "verdict": "WORSE"}, "named_worse_on_U": true, "regression_form_zero_advance_dev_from_-1.0": 1.0000000000001137, "regression_form_fails": true}
* h3_swap_self: PASS  {"pairs": [{"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "I10RGC_RR50E1:I10BS_RR50E1", "seeds": [0, 1]}, {"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "I10RGW_RR50E1:I10RGC_RR50E1", "seeds": [0, 1]}]}
* ALL_PASS: True

## Counts (h5, before any comparison)

Lead windows: 642 of 2399 windows; episodes with at least one lead window: 56 of 141. Bars of the card: at least 200 windows and 20 episodes; enough: True.
Join against the bank on their common rows (decides nothing): {"bank_rows": 9460, "presence_mismatch_rows": 1164, "rows_finite_in_both": 2489, "max_abs_gap_diff_m": 1.8367528915405273}.

## Spread of the baseline

Arm I10T9r_RR50E1, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False.

## Names of section 3 of the card

* None, cell U, I10RGC_RR50E1 minus I10BS_RR50E1 over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)
* None, cell U, I10RGW_RR50E1 minus I10RGC_RR50E1 over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)

## I10RGC RR50E1 minus I10BS RR50E1

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0142 / +0.0089 | +0.0116 | [-0.0026, +0.0271] | 0.0089 (0.0089) | OPEN |
| C contact rate | +0.0016 / +0.0016 | +0.0016 | [-0.0023, +0.0064] | 0.0047 (0.0047) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0047 / -0.0062 | -0.0055 | [-0.0210, +0.0096] | 0.0296 (0.0296) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.3402 / -0.1395 | -0.2398 | [-0.3806, -0.1106] | 0.2972 (0.2972) | INSIDE-SPREAD |
| gap bias 4.0 s (m) | -0.8547 / -0.4210 | -0.6378 | [-0.9796, -0.3451] | 0.6077 (0.6077) | BETTER |
| gap bias 6.0 s (m) | -1.3493 / -0.6195 | -0.9844 | [-1.6348, -0.4305] | 1.0139 (1.0139) | INSIDE-SPREAD |
| gap error 2.0 s (m) | +0.0605 / -0.0426 | +0.0089 | [-0.0656, +0.0926] | 0.2418 (0.2418) | OPEN |
| gap error 4.0 s (m) | +0.0101 / -0.1637 | -0.0768 | [-0.2381, +0.1315] | 0.4083 (0.4083) | OPEN |
| gap error 6.0 s (m) | +0.0064 / -0.1359 | -0.0647 | [-0.3815, +0.3132] | 0.5467 (0.5467) | OPEN |
| time-gap error 2.0 s (s) | -0.1072 / -0.1127 | -0.1099 | [-0.1742, -0.0485] | 0.0083 (0.0083) | BETTER |
| time-gap error over the scored steps (s) | +0.1633 / -0.0092 | +0.0770 | [-0.0721, +0.3217] | 0.1736 (0.1736) | OPEN |

## I10RGW RR50E1 minus I10RGC RR50E1

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | -0.0053 / +0.0089 | +0.0018 | [-0.0139, +0.0173] | 0.0089 (0.0089) | OPEN |
| C contact rate | -0.0031 / +0.0031 | +0.0000 | [-0.0078, +0.0102] | 0.0047 (0.0047) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0171 / -0.0841 | -0.0506 | [-0.1042, -0.0029] | 0.0296 (0.0296) | BETTER |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | +0.1023 / -0.1278 | -0.0128 | [-0.1851, +0.1609] | 0.2972 (0.2972) | OPEN |
| gap bias 4.0 s (m) | +0.6672 / -0.4416 | +0.1128 | [-0.6155, +0.8607] | 0.6077 (0.6077) | OPEN |
| gap bias 6.0 s (m) | +1.2997 / -1.3164 | -0.0083 | [-1.7673, +1.7677] | 1.0139 (1.0139) | OPEN |
| gap error 2.0 s (m) | +0.0286 / +0.1256 | +0.0771 | [-0.0032, +0.1476] | 0.2418 (0.2418) | OPEN |
| gap error 4.0 s (m) | -0.1060 / -0.1456 | -0.1258 | [-0.2838, +0.0349] | 0.4083 (0.4083) | OPEN |
| gap error 6.0 s (m) | -0.4131 / -0.9447 | -0.6789 | [-1.2951, -0.0956] | 0.5467 (0.5467) | BETTER |
| time-gap error 2.0 s (s) | +0.1371 / -0.0575 | +0.0398 | [-0.1879, +0.3641] | 0.0083 (0.0083) | OPEN |
| time-gap error over the scored steps (s) | -0.3759 / -0.5699 | -0.4729 | [-0.9245, +0.0370] | 0.1736 (0.1736) | OPEN |

## Level table: every arm beside the logged driver (mean over seeds, two-level interval, T1-kin)

| arm (seeds) | U | C | F | bias_2.0 | bias_4.0 | bias_6.0 | abs_2.0 | abs_4.0 | abs_6.0 | tg_2.0 | tg_all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| I10BS_RR50E1 (0,1) | 0.0721 [0.0386, 0.1119] | 0.0179 [0.0029, 0.0372] | 0.1636 [0.1187, 0.2114] | 0.5776 [0.2353, 0.9548] | 1.7913 [1.0600, 2.5362] | 3.5877 [2.2299, 4.9561] | 1.0791 [0.7960, 1.4186] | 3.2651 [2.7766, 3.8244] | 6.2533 [5.4593, 7.1680] | 1.2323 [0.8552, 1.6534] | 2.2233 [1.5509, 2.9586] |
| I10RGC_RR50E1 (0,1) | 0.0836 [0.0524, 0.1186] | 0.0195 [0.0040, 0.0389] | 0.1581 [0.1144, 0.2028] | 0.3378 [0.0442, 0.6762] | 1.1535 [0.4670, 1.8996] | 2.6033 [1.2881, 3.9237] | 1.0881 [0.7623, 1.4432] | 3.1883 [2.6923, 3.7432] | 6.1885 [5.4499, 7.0276] | 1.1224 [0.7626, 1.5403] | 2.3004 [1.5693, 3.0776] |
| I10RGW_RR50E1 (0,1) | 0.0854 [0.0498, 0.1259] | 0.0195 [0.0018, 0.0397] | 0.1075 [0.0515, 0.1677] | 0.3250 [-0.0523, 0.7302] | 1.2663 [0.2776, 2.2259] | 2.5950 [0.6501, 4.4788] | 1.1652 [0.8859, 1.4923] | 3.0625 [2.5401, 3.6770] | 5.5096 [4.6626, 6.4679] | 1.1622 [0.7435, 1.6589] | 1.8275 [1.1350, 2.7464] |
| I10T9r_RR50E1 (0,1) | 0.0685 [0.0370, 0.1063] | 0.0164 [0.0015, 0.0357] | 0.1783 [0.1267, 0.2322] | 0.6467 [0.3091, 1.0184] | 2.0341 [1.2715, 2.8294] | 4.1150 [2.6723, 5.6068] | 1.0483 [0.7568, 1.3872] | 3.3293 [2.7825, 3.9540] | 6.4660 [5.5783, 7.4752] | 1.2100 [0.8473, 1.6262] | 2.3841 [1.6411, 3.1660] |
| logged driver | U 0 by construction (windows where it has no unsafe step) | contact 0.0000 | F 0 | bias 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Logged driver, unrestricted over the 642 lead windows (same rule): unsafe-step share 0.1246, contact share 0.0000.

Four-family line: LONGITUDINAL: this read (distance keeping, T1-kin); LATERAL: not measured by this read; TACTICAL: not measured by this read; STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: The lead does not react to the rolled ego (log replay): a gap below the bound is a statement about the plan against the logged lead, not about a collision in traffic. The lead labels come from offline obstacle tracks through the label join; windows without a labelled lead say nothing about distance keeping. One corpus, one evaluation set; a deterministic planner, so inference variance is not sampled. A separated interval is necessary and not sufficient, which is why the rule also asks for the six-seed spread of the baseline.
