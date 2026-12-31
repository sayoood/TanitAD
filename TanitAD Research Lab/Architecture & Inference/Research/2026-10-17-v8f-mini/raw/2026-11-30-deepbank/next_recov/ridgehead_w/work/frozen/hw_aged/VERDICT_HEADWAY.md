# VERDICT HEADWAY: distance keeping in the T1-kin rollout (card PREREG_V8F_PROOF_ADD25)

Card: PREREG_V8F_PROOF_ADD25.md. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps + label join; files in 'dumps' and 'label_join').
Estimator: paired window differences A minus B, two-level bootstrap seeds then episodes (B 2000, rng 0), engine of q3_read.py / hierrep_read.py; rule of ADD11 with same sign in every seed.
Label source: F:/TanitAD-scratch/strat1/read/inputs/join_eval141.npz. Alignment reference (ego speed): F:/TanitAD-scratch/v8proof/res/cache/frames.npz.

## Controls (first)

* h5_counts: PASS  {"n_lead_windows": 325, "n_episodes_with_lead": 46, "enough": true, "min_windows": 200, "min_episodes": 20}
* h4_alignment: PASS  {"n_checked": 325, "n_unchecked": 0, "n_over_tol": 0, "max_abs_diff_mps": 0.0, "tol_mps": 0.05, "shift5_check": {"PASS_expected": false, "n_over_tol": 220, "max_abs_diff_mps": 2.872589588165283, "n_unchecked": 72, "check_fails_as_required": true}}
* h6_same_windows: PASS  {"n_dumps": 6, "n_differing": 0, "regression_form_fails": true}
* h1_identity: PASS  {"max_abs_gap_diff_m": 2.842170943040401e-14, "n_defined_U": 280, "U_mean": 0.0, "max_abs_bias_m": [1.4210854715202004e-14, 1.4210854715202004e-14, 2.842170943040401e-14], "regression_form_advance_0.1mps_max_abs_gap_diff_m": 0.6000000000000227, "regression_form_fails": true}
* h2_planted_regression: PASS  {"mps": 0.5, "max_dev_bias_2s_from_-1.0": 7.105427357601002e-15, "max_dev_bias_6s_from_-3.0": 2.842170943040401e-14, "mean_bias_2s": -1.0, "mean_bias_6s": -3.0, "n_2s": 325, "n_6s": 210, "planted_vs_logged_U": {"D": 0.18571428571428572, "A_lo": 0.11981932390767518, "A_hi": 0.2557355282877482, "spread_max": 0.04999999999999993, "verdict": "WORSE"}, "named_worse_on_U": true, "regression_form_zero_advance_dev_from_-1.0": 1.0000000000000142, "regression_form_fails": true}
* h3_swap_self: PASS  {"pairs": [{"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "I10RGW_RR50E1P30:I10BS_RR50E1P30", "seeds": [0, 1]}]}
* ALL_PASS: True

## Counts (h5, before any comparison)

Lead windows: 325 of 1271 windows; episodes with at least one lead window: 46 of 141. Bars of the card: at least 200 windows and 20 episodes; enough: True.
Join against the bank on their common rows (decides nothing): {"bank_rows": 9460, "presence_mismatch_rows": 1164, "rows_finite_in_both": 2489, "max_abs_gap_diff_m": 1.8367528915405273}.

## Spread of the baseline

Arm I10T9r_RR50E1P30, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False.

## Names of section 3 of the card

* None, cell U, I10RGW_RR50E1P30 minus I10BS_RR50E1P30 over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)

## I10RGW RR50E1P30 minus I10BS RR50E1P30

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | -0.0107 / -0.0107 | -0.0107 | [-0.0690, +0.0483] | 0.0500 (0.0500) | OPEN |
| C contact rate | -0.0092 / +0.0154 | +0.0031 | [-0.0137, +0.0212] | 0.0031 (0.0031) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0092 / -0.1046 | -0.0569 | [-0.1398, +0.0187] | 0.0523 (0.0523) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.4824 / -2.3363 | -1.4094 | [-2.9690, -0.0087] | 1.6103 (1.6103) | INSIDE-SPREAD |
| gap bias 4.0 s (m) | -0.7046 / -3.5077 | -2.1062 | [-4.4677, +0.0065] | 2.0952 (2.0952) | OPEN |
| gap bias 6.0 s (m) | -1.1426 / -5.3797 | -3.2612 | [-6.7122, -0.1038] | 2.5650 (2.5650) | BETTER |
| gap error 2.0 s (m) | -0.6985 / -1.5527 | -1.1256 | [-2.1728, -0.2502] | 0.9220 (0.9220) | BETTER |
| gap error 4.0 s (m) | -1.2071 / -2.8279 | -2.0175 | [-3.8680, -0.5887] | 1.5003 (1.5003) | BETTER |
| gap error 6.0 s (m) | -1.8377 / -4.3063 | -3.0720 | [-5.9471, -0.8599] | 2.2015 (2.2015) | BETTER |
| time-gap error 2.0 s (s) | -3.6437 / -5.6466 | -4.6452 | [-8.0302, -2.1160] | 0.3063 (0.3063) | BETTER |
| time-gap error over the scored steps (s) | -3.0931 / -6.1928 | -4.6429 | [-8.5964, -1.7020] | 0.1731 (0.1731) | BETTER |

## Level table: every arm beside the logged driver (mean over seeds, two-level interval, T1-kin)

| arm (seeds) | U | C | F | bias_2.0 | bias_4.0 | bias_6.0 | abs_2.0 | abs_4.0 | abs_6.0 | tg_2.0 | tg_all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| I10BS_RR50E1P30 (0,1) | 0.5482 [0.4502, 0.6404] | 0.0477 [0.0087, 0.0959] | 0.4892 [0.3954, 0.5848] | 5.5966 [3.4289, 7.7538] | 9.8716 [6.9899, 12.9044] | 13.6568 [9.9834, 17.5036] | 9.7520 [8.4573, 11.2315] | 13.9017 [11.9346, 16.1921] | 17.2155 [14.5689, 20.2341] | 9.0225 [5.8565, 13.0622] | 8.6276 [5.2812, 13.0357] |
| I10RGW_RR50E1P30 (0,1) | 0.5375 [0.4455, 0.6309] | 0.0508 [0.0103, 0.1001] | 0.4323 [0.3217, 0.5469] | 4.1873 [1.4121, 6.8126] | 7.7654 [4.1850, 11.1643] | 10.3956 [5.9151, 14.7501] | 8.6264 [7.1695, 10.2528] | 11.8842 [9.7557, 14.2598] | 14.1435 [11.2389, 17.3194] | 4.3773 [2.9617, 6.2240] | 3.9847 [2.6640, 5.8316] |
| I10T9r_RR50E1P30 (0,1) | 0.5464 [0.4552, 0.6339] | 0.0446 [0.0075, 0.0909] | 0.5092 [0.4104, 0.6073] | 6.4270 [4.0674, 8.8121] | 11.2089 [7.8974, 14.5921] | 15.4012 [11.1856, 19.7439] | 10.2416 [8.7297, 11.9097] | 14.9261 [12.5194, 17.5442] | 18.7282 [15.3694, 22.2309] | 11.0491 [7.3519, 15.5581] | 12.3131 [8.0002, 17.5831] |
| logged driver | U 0 by construction (windows where it has no unsafe step) | contact 0.0000 | F 0 | bias 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Logged driver, unrestricted over the 325 lead windows (same rule): unsafe-step share 0.1385, contact share 0.0000.

Four-family line: LONGITUDINAL: this read (distance keeping, T1-kin); LATERAL: not measured by this read; TACTICAL: not measured by this read; STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: The lead does not react to the rolled ego (log replay): a gap below the bound is a statement about the plan against the logged lead, not about a collision in traffic. The lead labels come from offline obstacle tracks through the label join; windows without a labelled lead say nothing about distance keeping. One corpus, one evaluation set; a deterministic planner, so inference variance is not sampled. A separated interval is necessary and not sufficient, which is why the rule also asks for the six-seed spread of the baseline.
