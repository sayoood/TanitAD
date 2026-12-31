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
* h3_swap_self: PASS  {"pairs": [{"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "I10BS4_RR50E1:I10T9r_RR50E1", "seeds": [0, 1]}, {"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "I10BS4_RR50E1:I10BS_RR50E1", "seeds": [0, 1]}]}
* ALL_PASS: True

## Counts (h5, before any comparison)

Lead windows: 642 of 2399 windows; episodes with at least one lead window: 56 of 141. Bars of the card: at least 200 windows and 20 episodes; enough: True.
Join against the bank on their common rows (decides nothing): {"bank_rows": 9460, "presence_mismatch_rows": 1164, "rows_finite_in_both": 2489, "max_abs_gap_diff_m": 1.8367528915405273}.

## Spread of the baseline

Arm I10T9r_RR50E1, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False.

## Names of section 3 of the card

* None, cell U, I10BS4_RR50E1 minus I10T9r_RR50E1 over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)
* None, cell U, I10BS4_RR50E1 minus I10BS_RR50E1 over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)

## I10BS4 RR50E1 minus I10T9r RR50E1

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0071 / +0.0071 | +0.0071 | [+0.0014, +0.0139] | 0.0089 (0.0089) | INSIDE-SPREAD |
| C contact rate | +0.0016 / +0.0000 | +0.0008 | [-0.0021, +0.0051] | 0.0047 (0.0047) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0343 / -0.0156 | -0.0249 | [-0.0452, -0.0083] | 0.0296 (0.0296) | INSIDE-SPREAD |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0766 / -0.1613 | -0.1190 | [-0.1934, -0.0426] | 0.2972 (0.2972) | INSIDE-SPREAD |
| gap bias 4.0 s (m) | -0.3632 / -0.4264 | -0.3948 | [-0.5221, -0.2536] | 0.6077 (0.6077) | INSIDE-SPREAD |
| gap bias 6.0 s (m) | -0.7689 / -0.8091 | -0.7890 | [-1.0511, -0.5373] | 1.0139 (1.0139) | INSIDE-SPREAD |
| gap error 2.0 s (m) | +0.0827 / +0.0937 | +0.0882 | [+0.0540, +0.1282] | 0.2418 (0.2418) | INSIDE-SPREAD |
| gap error 4.0 s (m) | -0.1072 / +0.0211 | -0.0431 | [-0.1753, +0.1087] | 0.4083 (0.4083) | OPEN |
| gap error 6.0 s (m) | -0.3943 / -0.1442 | -0.2692 | [-0.5427, +0.0168] | 0.5467 (0.5467) | OPEN |
| time-gap error 2.0 s (s) | +0.0065 / -0.0271 | -0.0103 | [-0.0613, +0.0496] | 0.0083 (0.0083) | OPEN |
| time-gap error over the scored steps (s) | -0.2572 / -0.1676 | -0.2124 | [-0.5118, +0.0593] | 0.1736 (0.1736) | OPEN |

## I10BS4 RR50E1 minus I10BS RR50E1

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0036 / +0.0036 | +0.0036 | [-0.0011, +0.0088] | 0.0089 (0.0089) | OPEN |
| C contact rate | +0.0000 / -0.0016 | -0.0008 | [-0.0036, +0.0021] | 0.0047 (0.0047) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0031 / -0.0171 | -0.0101 | [-0.0250, +0.0015] | 0.0296 (0.0296) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0087 / -0.0910 | -0.0499 | [-0.1096, +0.0079] | 0.2972 (0.2972) | OPEN |
| gap bias 4.0 s (m) | -0.0220 / -0.2820 | -0.1520 | [-0.3217, +0.0289] | 0.6077 (0.6077) | OPEN |
| gap bias 6.0 s (m) | -0.0200 / -0.5033 | -0.2617 | [-0.5761, +0.0683] | 1.0139 (1.0139) | OPEN |
| gap error 2.0 s (m) | +0.0563 / +0.0584 | +0.0573 | [+0.0366, +0.0794] | 0.2418 (0.2418) | INSIDE-SPREAD |
| gap error 4.0 s (m) | +0.0627 / -0.0204 | +0.0211 | [-0.0651, +0.1027] | 0.4083 (0.4083) | OPEN |
| gap error 6.0 s (m) | +0.0408 / -0.1537 | -0.0565 | [-0.2323, +0.1036] | 0.5467 (0.5467) | OPEN |
| time-gap error 2.0 s (s) | -0.0168 / -0.0486 | -0.0327 | [-0.0730, +0.0081] | 0.0083 (0.0083) | OPEN |
| time-gap error over the scored steps (s) | +0.0447 / -0.1480 | -0.0517 | [-0.2086, +0.0848] | 0.1736 (0.1736) | OPEN |

## Level table: every arm beside the logged driver (mean over seeds, two-level interval, T1-kin)

| arm (seeds) | U | C | F | bias_2.0 | bias_4.0 | bias_6.0 | abs_2.0 | abs_4.0 | abs_6.0 | tg_2.0 | tg_all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| I10BS4_RR50E1 (0,1) | 0.0756 [0.0422, 0.1158] | 0.0171 [0.0021, 0.0366] | 0.1534 [0.1106, 0.1972] | 0.5277 [0.1468, 0.9394] | 1.6393 [0.8106, 2.4580] | 3.3260 [1.8310, 4.8009] | 1.1365 [0.8524, 1.4739] | 3.2863 [2.7882, 3.8552] | 6.1968 [5.3895, 7.0936] | 1.1996 [0.8416, 1.5945] | 2.1717 [1.4954, 2.8897] |
| I10BS_RR50E1 (0,1) | 0.0721 [0.0386, 0.1119] | 0.0179 [0.0029, 0.0372] | 0.1636 [0.1187, 0.2114] | 0.5776 [0.2353, 0.9548] | 1.7913 [1.0600, 2.5362] | 3.5877 [2.2299, 4.9561] | 1.0791 [0.7960, 1.4186] | 3.2651 [2.7766, 3.8244] | 6.2533 [5.4593, 7.1680] | 1.2323 [0.8552, 1.6534] | 2.2233 [1.5509, 2.9586] |
| I10T9r_RR50E1 (0,1) | 0.0685 [0.0370, 0.1063] | 0.0164 [0.0015, 0.0357] | 0.1783 [0.1267, 0.2322] | 0.6467 [0.3091, 1.0184] | 2.0341 [1.2715, 2.8294] | 4.1150 [2.6723, 5.6068] | 1.0483 [0.7568, 1.3872] | 3.3293 [2.7825, 3.9540] | 6.4660 [5.5783, 7.4752] | 1.2100 [0.8473, 1.6262] | 2.3841 [1.6411, 3.1660] |
| logged driver | U 0 by construction (windows where it has no unsafe step) | contact 0.0000 | F 0 | bias 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Logged driver, unrestricted over the 642 lead windows (same rule): unsafe-step share 0.1246, contact share 0.0000.

Four-family line: LONGITUDINAL: this read (distance keeping, T1-kin); LATERAL: not measured by this read; TACTICAL: not measured by this read; STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: The lead does not react to the rolled ego (log replay): a gap below the bound is a statement about the plan against the logged lead, not about a collision in traffic. The lead labels come from offline obstacle tracks through the label join; windows without a labelled lead say nothing about distance keeping. One corpus, one evaluation set; a deterministic planner, so inference variance is not sampled. A separated interval is necessary and not sufficient, which is why the rule also asks for the six-seed spread of the baseline.
