# VERDICT HEADWAY: distance keeping in the T1-kin rollout (card PREREG_V8F_PROOF_ADD25)

Card: PREREG_V8F_PROOF_ADD25.md. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps + label join; files in 'dumps' and 'label_join').
Estimator: paired window differences A minus B, two-level bootstrap seeds then episodes (B 2000, rng 0), engine of q3_read.py / hierrep_read.py; rule of ADD11 with same sign in every seed.
Label source: F:/TanitAD-scratch/strat1/read/inputs/join_eval141.npz. Alignment reference (ego speed): F:/TanitAD-scratch/v8proof/res/cache/frames.npz.

## Controls (first)

* h5_counts: PASS  {"n_lead_windows": 325, "n_episodes_with_lead": 46, "enough": true, "min_windows": 200, "min_episodes": 20}
* h4_alignment: PASS  {"n_checked": 325, "n_unchecked": 0, "n_over_tol": 0, "max_abs_diff_mps": 0.0, "tol_mps": 0.05, "shift5_check": {"PASS_expected": false, "n_over_tol": 220, "max_abs_diff_mps": 2.872589588165283, "n_unchecked": 72, "check_fails_as_required": true}}
* h6_same_windows: PASS  {"n_dumps": 4, "n_differing": 0, "regression_form_fails": true}
* h1_identity: PASS  {"max_abs_gap_diff_m": 2.842170943040401e-14, "n_defined_U": 280, "U_mean": 0.0, "max_abs_bias_m": [1.4210854715202004e-14, 1.4210854715202004e-14, 2.842170943040401e-14], "regression_form_advance_0.1mps_max_abs_gap_diff_m": 0.6000000000000227, "regression_form_fails": true}
* h2_planted_regression: PASS  {"mps": 0.5, "max_dev_bias_2s_from_-1.0": 7.105427357601002e-15, "max_dev_bias_6s_from_-3.0": 2.842170943040401e-14, "mean_bias_2s": -1.0, "mean_bias_6s": -3.0, "n_2s": 325, "n_6s": 210, "planted_vs_logged_U": {"D": 0.18571428571428572, "A_lo": 0.11981932390767518, "A_hi": 0.2557355282877482, "spread_max": 0.04999999999999993, "verdict": "WORSE"}, "named_worse_on_U": true, "regression_form_zero_advance_dev_from_-1.0": 1.0000000000000142, "regression_form_fails": true}
* h3_swap_self: PASS  {"pairs": [{"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "I10BS_RR50E1P30:I10T9r_RR50E1P30", "seeds": [0, 1]}]}
* ALL_PASS: True

## Counts (h5, before any comparison)

Lead windows: 325 of 1271 windows; episodes with at least one lead window: 46 of 141. Bars of the card: at least 200 windows and 20 episodes; enough: True.
Join against the bank on their common rows (decides nothing): {"bank_rows": 9460, "presence_mismatch_rows": 1164, "rows_finite_in_both": 2489, "max_abs_gap_diff_m": 1.8367528915405273}.

## Spread of the baseline

Arm I10T9r_RR50E1P30, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False.

## Names of section 3 of the card

* None, cell U, I10BS_RR50E1P30 minus I10T9r_RR50E1P30 over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)

## I10BS RR50E1P30 minus I10T9r RR50E1P30

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | -0.0071 / +0.0107 | +0.0018 | [-0.0262, +0.0300] | 0.0500 (0.0500) | OPEN |
| C contact rate | +0.0031 / +0.0031 | +0.0031 | [+0.0000, +0.0075] | 0.0031 (0.0031) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0369 / -0.0031 | -0.0200 | [-0.0555, +0.0083] | 0.0523 (0.0523) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -1.1954 / -0.4653 | -0.8304 | [-1.4265, -0.3548] | 1.6103 (1.6103) | INSIDE-SPREAD |
| gap bias 4.0 s (m) | -2.0235 / -0.6511 | -1.3373 | [-2.4203, -0.4513] | 2.0952 (2.0952) | INSIDE-SPREAD |
| gap bias 6.0 s (m) | -2.6744 / -0.8145 | -1.7444 | [-3.2465, -0.4994] | 2.5650 (2.5650) | INSIDE-SPREAD |
| gap error 2.0 s (m) | -0.8468 / -0.1325 | -0.4896 | [-1.0542, +0.0043] | 0.9220 (0.9220) | OPEN |
| gap error 4.0 s (m) | -1.7738 / -0.2749 | -1.0243 | [-2.1749, -0.0563] | 1.5003 (1.5003) | INSIDE-SPREAD |
| gap error 6.0 s (m) | -2.4992 / -0.5262 | -1.5127 | [-3.0951, -0.1855] | 2.2015 (2.2015) | INSIDE-SPREAD |
| time-gap error 2.0 s (s) | -2.9915 / -1.0618 | -2.0267 | [-4.2052, -0.6272] | 0.3063 (0.3063) | BETTER |
| time-gap error over the scored steps (s) | -4.9502 / -2.4207 | -3.6855 | [-7.0354, -1.2991] | 0.1731 (0.1731) | BETTER |

## Level table: every arm beside the logged driver (mean over seeds, two-level interval, T1-kin)

| arm (seeds) | U | C | F | bias_2.0 | bias_4.0 | bias_6.0 | abs_2.0 | abs_4.0 | abs_6.0 | tg_2.0 | tg_all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| I10BS_RR50E1P30 (0,1) | 0.5482 [0.4502, 0.6404] | 0.0477 [0.0087, 0.0959] | 0.4892 [0.3954, 0.5848] | 5.5966 [3.4289, 7.7538] | 9.8716 [6.9899, 12.9044] | 13.6568 [9.9834, 17.5036] | 9.7520 [8.4573, 11.2315] | 13.9017 [11.9346, 16.1921] | 17.2155 [14.5689, 20.2341] | 9.0225 [5.8565, 13.0622] | 8.6276 [5.2812, 13.0357] |
| I10T9r_RR50E1P30 (0,1) | 0.5464 [0.4552, 0.6339] | 0.0446 [0.0075, 0.0909] | 0.5092 [0.4104, 0.6073] | 6.4270 [4.0674, 8.8121] | 11.2089 [7.8974, 14.5921] | 15.4012 [11.1856, 19.7439] | 10.2416 [8.7297, 11.9097] | 14.9261 [12.5194, 17.5442] | 18.7282 [15.3694, 22.2309] | 11.0491 [7.3519, 15.5581] | 12.3131 [8.0002, 17.5831] |
| logged driver | U 0 by construction (windows where it has no unsafe step) | contact 0.0000 | F 0 | bias 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Logged driver, unrestricted over the 325 lead windows (same rule): unsafe-step share 0.1385, contact share 0.0000.

Four-family line: LONGITUDINAL: this read (distance keeping, T1-kin); LATERAL: not measured by this read; TACTICAL: not measured by this read; STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: The lead does not react to the rolled ego (log replay): a gap below the bound is a statement about the plan against the logged lead, not about a collision in traffic. The lead labels come from offline obstacle tracks through the label join; windows without a labelled lead say nothing about distance keeping. One corpus, one evaluation set; a deterministic planner, so inference variance is not sampled. A separated interval is necessary and not sufficient, which is why the rule also asks for the six-seed spread of the baseline.
