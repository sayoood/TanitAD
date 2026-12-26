# VERDICT HEADWAY: distance keeping in the T1-kin rollout (card PREREG_V8F_PROOF_ADD25)

Card: PREREG_V8F_PROOF_ADD25.md. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps + label join; files in 'dumps' and 'label_join').
Estimator: paired window differences A minus B, two-level bootstrap seeds then episodes (B 2000, rng 0), engine of q3_read.py / hierrep_read.py; rule of ADD11 with same sign in every seed.
Label source: F:/TanitAD-scratch/strat1/read/inputs/join_eval141.npz. Alignment reference (ego speed): F:/TanitAD-scratch/v8proof/res/cache/frames.npz.

## Controls (first)

* h5_counts: PASS  {"n_lead_windows": 642, "n_episodes_with_lead": 56, "enough": true, "min_windows": 200, "min_episodes": 20}
* h4_alignment: PASS  {"n_checked": 642, "n_unchecked": 0, "n_over_tol": 0, "max_abs_diff_mps": 0.0, "tol_mps": 0.05, "shift5_check": {"PASS_expected": false, "n_over_tol": 470, "max_abs_diff_mps": 2.872589588165283, "n_unchecked": 72, "check_fails_as_required": true}}
* h6_same_windows: PASS  {"n_dumps": 6, "n_differing": 0, "regression_form_fails": true}
* h1_identity: PASS  {"max_abs_gap_diff_m": 2.2737367544323206e-13, "n_defined_U": 562, "U_mean": 0.0, "max_abs_bias_m": [1.1368683772161603e-13, 1.1368683772161603e-13, 2.842170943040401e-14], "regression_form_advance_0.1mps_max_abs_gap_diff_m": 0.6000000000000227, "regression_form_fails": true}
* h2_planted_regression: PASS  {"mps": 0.5, "max_dev_bias_2s_from_-1.0": 7.105427357601002e-15, "max_dev_bias_6s_from_-3.0": 2.842170943040401e-14, "mean_bias_2s": -1.0, "mean_bias_6s": -3.0, "n_2s": 642, "n_6s": 446, "planted_vs_logged_U": {"D": 0.1298932384341637, "A_lo": 0.09283080641493707, "A_hi": 0.1654724818442084, "spread_max": 0.00889679715302491, "verdict": "WORSE"}, "named_worse_on_U": true, "regression_form_zero_advance_dev_from_-1.0": 1.0000000000001137, "regression_form_fails": true}
* h3_swap_self: PASS  {"pairs": [{"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "I10RGH_RR50E1:I10BS_RR50E1", "seeds": [0, 1]}]}
* ALL_PASS: True

## Counts (h5, before any comparison)

Lead windows: 642 of 2399 windows; episodes with at least one lead window: 56 of 141. Bars of the card: at least 200 windows and 20 episodes; enough: True.
Join against the bank on their common rows (decides nothing): {"bank_rows": 9460, "presence_mismatch_rows": 1164, "rows_finite_in_both": 2489, "max_abs_gap_diff_m": 1.8367528915405273}.

## Spread of the baseline

Arm I10T9r_RR50E1, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False.

## Names of section 3 of the card

* None, cell U, I10RGH_RR50E1 minus I10BS_RR50E1 over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)

## I10RGH RR50E1 minus I10BS RR50E1

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0125 / +0.0979 | +0.0552 | [-0.0041, +0.1229] | 0.0089 (0.0089) | OPEN |
| C contact rate | +0.0016 / +0.0218 | +0.0117 | [-0.0013, +0.0319] | 0.0047 (0.0047) | OPEN |
| F falls behind by more than 10 m at the last scored step | +0.0639 / -0.1028 | -0.0195 | [-0.1297, +0.0932] | 0.0296 (0.0296) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.5840 / -1.0547 | -0.8193 | [-1.2156, -0.3718] | 0.2972 (0.2972) | BETTER |
| gap bias 4.0 s (m) | +0.0106 / -2.6329 | -1.3112 | [-3.0097, +0.4568] | 0.6077 (0.6077) | OPEN |
| gap bias 6.0 s (m) | +0.9201 / -4.8481 | -1.9640 | [-5.5124, +1.7753] | 1.0139 (1.0139) | OPEN |
| gap error 2.0 s (m) | +1.4419 / +0.8099 | +1.1259 | [+0.7022, +1.5816] | 0.2418 (0.2418) | WORSE |
| gap error 4.0 s (m) | +1.4642 / +0.5305 | +0.9974 | [+0.2801, +1.6984] | 0.4083 (0.4083) | WORSE |
| gap error 6.0 s (m) | +1.0429 / -0.7207 | +0.1611 | [-1.3648, +1.5675] | 0.5467 (0.5467) | OPEN |
| time-gap error 2.0 s (s) | +0.8741 / +0.4025 | +0.6383 | [+0.0317, +1.3730] | 0.0083 (0.0083) | WORSE |
| time-gap error over the scored steps (s) | +0.3128 / -0.2102 | +0.0513 | [-0.6814, +0.8154] | 0.1736 (0.1736) | OPEN |

## Level table: every arm beside the logged driver (mean over seeds, two-level interval, T1-kin)

| arm (seeds) | U | C | F | bias_2.0 | bias_4.0 | bias_6.0 | abs_2.0 | abs_4.0 | abs_6.0 | tg_2.0 | tg_all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| I10BS_RR50E1 (0,1) | 0.0721 [0.0386, 0.1119] | 0.0179 [0.0029, 0.0372] | 0.1636 [0.1187, 0.2114] | 0.5776 [0.2353, 0.9548] | 1.7913 [1.0600, 2.5362] | 3.5877 [2.2299, 4.9561] | 1.0791 [0.7960, 1.4186] | 3.2651 [2.7766, 3.8244] | 6.2533 [5.4593, 7.1680] | 1.2323 [0.8552, 1.6534] | 2.2233 [1.5509, 2.9586] |
| I10RGH_RR50E1 (0,1) | 0.1272 [0.0568, 0.2076] | 0.0296 [0.0040, 0.0598] | 0.1441 [0.0384, 0.2547] | -0.2417 [-0.8913, 0.4064] | 0.4802 [-1.5923, 2.5184] | 1.6237 [-2.3806, 5.6429] | 2.2051 [1.6204, 2.8048] | 4.2625 [3.3729, 5.1642] | 6.4144 [4.9288, 7.9794] | 1.8706 [1.1142, 2.8190] | 2.2746 [1.3734, 3.4286] |
| I10T9r_RR50E1 (0,1) | 0.0685 [0.0370, 0.1063] | 0.0164 [0.0015, 0.0357] | 0.1783 [0.1267, 0.2322] | 0.6467 [0.3091, 1.0184] | 2.0341 [1.2715, 2.8294] | 4.1150 [2.6723, 5.6068] | 1.0483 [0.7568, 1.3872] | 3.3293 [2.7825, 3.9540] | 6.4660 [5.5783, 7.4752] | 1.2100 [0.8473, 1.6262] | 2.3841 [1.6411, 3.1660] |
| logged driver | U 0 by construction (windows where it has no unsafe step) | contact 0.0000 | F 0 | bias 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Logged driver, unrestricted over the 642 lead windows (same rule): unsafe-step share 0.1246, contact share 0.0000.

Four-family line: LONGITUDINAL: this read (distance keeping, T1-kin); LATERAL: not measured by this read; TACTICAL: not measured by this read; STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: The lead does not react to the rolled ego (log replay): a gap below the bound is a statement about the plan against the logged lead, not about a collision in traffic. The lead labels come from offline obstacle tracks through the label join; windows without a labelled lead say nothing about distance keeping. One corpus, one evaluation set; a deterministic planner, so inference variance is not sampled. A separated interval is necessary and not sufficient, which is why the rule also asks for the six-seed spread of the baseline.
