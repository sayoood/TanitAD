# VERDICT HEADWAY: distance keeping in the T1-kin rollout (card PREREG_V8F_PROOF_ADD25)

Card: PREREG_V8F_PROOF_ADD25.md. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps + label join; files in 'dumps' and 'label_join').
Estimator: paired window differences A minus B, two-level bootstrap seeds then episodes (B 2000, rng 0), engine of q3_read.py / hierrep_read.py; rule of ADD11 with same sign in every seed.
Label source: F:/TanitAD-scratch/v8proof/rhacc10k/pins/join_eval141.npz. Alignment reference (ego speed): F:/TanitAD-scratch/v8proof/res/cache/frames.npz.

## Controls (first)

* h5_counts: PASS  {"n_lead_windows": 642, "n_episodes_with_lead": 56, "enough": true, "min_windows": 200, "min_episodes": 20}
* h4_alignment: PASS  {"n_checked": 642, "n_unchecked": 0, "n_over_tol": 0, "max_abs_diff_mps": 0.0, "tol_mps": 0.05, "shift5_check": {"PASS_expected": false, "n_over_tol": 470, "max_abs_diff_mps": 2.872589588165283, "n_unchecked": 72, "check_fails_as_required": true}}
* h6_same_windows: PASS  {"n_dumps": 6, "n_differing": 0, "regression_form_fails": true}
* h1_identity: PASS  {"max_abs_gap_diff_m": 2.2737367544323206e-13, "n_defined_U": 562, "U_mean": 0.0, "max_abs_bias_m": [1.1368683772161603e-13, 1.1368683772161603e-13, 2.842170943040401e-14], "regression_form_advance_0.1mps_max_abs_gap_diff_m": 0.6000000000000227, "regression_form_fails": true}
* h2_planted_regression: PASS  {"mps": 0.5, "max_dev_bias_2s_from_-1.0": 7.105427357601002e-15, "max_dev_bias_6s_from_-3.0": 2.842170943040401e-14, "mean_bias_2s": -1.0, "mean_bias_6s": -3.0, "n_2s": 642, "n_6s": 446, "planted_vs_logged_U": {"D": 0.1298932384341637, "A_lo": 0.09891171799189782, "A_hi": 0.16379738797148666, "spread_max": 0.0, "verdict": "WORSE"}, "named_worse_on_U": true, "regression_form_zero_advance_dev_from_-1.0": 1.0000000000001137, "regression_form_fails": true}
* h3_swap_self: PASS  {"pairs": [{"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "AC_C1P:AC_C0R0", "seeds": [0, 1, 2]}]}
* ALL_PASS: True

## Counts (h5, before any comparison)

Lead windows: 642 of 2399 windows; episodes with at least one lead window: 56 of 141. Bars of the card: at least 200 windows and 20 episodes; enough: True.
Join against the bank on their common rows (decides nothing): {"bank_rows": 9460, "presence_mismatch_rows": 1164, "rows_finite_in_both": 2489, "max_abs_gap_diff_m": 1.8367528915405273}.

## Spread of the baseline

Arm AC_C0R0, seeds present [0, 1, 2] of requested [0, 1, 2]; complete for the card (six seeds): False.

## Names of section 3 of the card

* None, cell U, AC_C1P minus AC_C0R0 over seeds [0, 1, 2] of [0, 1, 2]: **NOT NAMED (no question of the card for this pair)** (decides nothing)

## AC C1P minus AC C0R0

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0018 / +0.0000 / -0.0018 | +0.0000 | [-0.0031, +0.0027] | 0.0000 (0.0000) | OPEN |
| C contact rate | +0.0000 / +0.0031 / +0.0016 | +0.0016 | [-0.0010, +0.0044] | 0.0109 (0.0078) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0016 / -0.0047 / -0.0047 | -0.0036 | [-0.0083, +0.0009] | 0.0280 (0.0171) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | +0.0024 / -0.0097 / -0.0001 | -0.0025 | [-0.0104, +0.0039] | 0.0423 (0.0357) | OPEN |
| gap bias 4.0 s (m) | +0.0256 / -0.0487 / -0.0266 | -0.0166 | [-0.0550, +0.0238] | 0.2945 (0.2808) | OPEN |
| gap bias 6.0 s (m) | +0.0099 / -0.1396 / -0.1067 | -0.0788 | [-0.1625, +0.0099] | 0.6315 (0.5892) | OPEN |
| gap error 2.0 s (m) | +0.0035 / +0.0001 / +0.0040 | +0.0025 | [-0.0013, +0.0058] | 0.0141 (0.0123) | OPEN |
| gap error 4.0 s (m) | +0.0220 / -0.0135 / +0.0096 | +0.0060 | [-0.0175, +0.0271] | 0.2317 (0.1312) | OPEN |
| gap error 6.0 s (m) | +0.0223 / -0.0218 / -0.0090 | -0.0029 | [-0.0545, +0.0425] | 0.4599 (0.3125) | OPEN |
| time-gap error 2.0 s (s) | +0.0032 / -0.0106 / +0.0030 | -0.0014 | [-0.0181, +0.0138] | 0.1813 (0.1121) | OPEN |
| time-gap error over the scored steps (s) | +0.0046 / +0.0845 / -0.0157 | +0.0245 | [-0.0197, +0.1057] | 0.2021 (0.1533) | OPEN |

## Level table: every arm beside the logged driver (mean over seeds, two-level interval, T1-kin)

| arm (seeds) | U | C | F | bias_2.0 | bias_4.0 | bias_6.0 | abs_2.0 | abs_4.0 | abs_6.0 | tg_2.0 | tg_all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AC_C0R0 (0,1,2) | 0.0907 [0.0611, 0.1231] | 0.0592 [0.0329, 0.0868] | 0.1033 [0.0743, 0.1367] | 0.0821 [0.0397, 0.1246] | 0.6379 [0.3073, 0.9851] | 1.5701 [0.5879, 2.6600] | 0.4343 [0.4007, 0.4727] | 2.3322 [2.0842, 2.6022] | 5.9665 [5.3313, 6.6926] | 0.8726 [0.6442, 1.1460] | 2.1507 [1.5845, 2.7866] |
| AC_C1P (0,1,2) | 0.0907 [0.0614, 0.1236] | 0.0607 [0.0343, 0.0890] | 0.0997 [0.0705, 0.1340] | 0.0796 [0.0372, 0.1229] | 0.6213 [0.2821, 0.9749] | 1.4913 [0.4891, 2.5953] | 0.4368 [0.4033, 0.4756] | 2.3383 [2.0892, 2.6148] | 5.9636 [5.3206, 6.6986] | 0.8712 [0.6432, 1.1492] | 2.1752 [1.5922, 2.8435] |
| logged driver | U 0 by construction (windows where it has no unsafe step) | contact 0.0000 | F 0 | bias 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Logged driver, unrestricted over the 642 lead windows (same rule): unsafe-step share 0.1246, contact share 0.0000.

Four-family line: LONGITUDINAL: this read (distance keeping, T1-kin); LATERAL: not measured by this read; TACTICAL: not measured by this read; STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: The lead does not react to the rolled ego (log replay): a gap below the bound is a statement about the plan against the logged lead, not about a collision in traffic. The lead labels come from offline obstacle tracks through the label join; windows without a labelled lead say nothing about distance keeping. One corpus, one evaluation set; a deterministic planner, so inference variance is not sampled. A separated interval is necessary and not sufficient, which is why the rule also asks for the six-seed spread of the baseline.
