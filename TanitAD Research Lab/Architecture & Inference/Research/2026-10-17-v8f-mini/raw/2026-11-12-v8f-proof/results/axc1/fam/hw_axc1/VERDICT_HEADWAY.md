# VERDICT HEADWAY: distance keeping in the T1-kin rollout (card PREREG_V8F_PROOF_ADD25)

Card: PREREG_V8F_PROOF_ADD25.md. Tier: T1-kin (kinematic rollout on the model's own actions, logged frames; a diagnostic, never driving performance). Evidence class: MEASURED (ours, T1-kin dumps + label join; files in 'dumps' and 'label_join').
Estimator: paired window differences A minus B, two-level bootstrap seeds then episodes (B 2000, rng 0), engine of q3_read.py / hierrep_read.py; rule of ADD11 with same sign in every seed.
Label source: F:/TanitAD-scratch/v8proof/rhacc10k/pins/join_eval141.npz. Alignment reference (ego speed): F:/TanitAD-scratch/v8proof/res/cache/frames.npz.

## Controls (first)

* h5_counts: PASS  {"n_lead_windows": 642, "n_episodes_with_lead": 56, "enough": true, "min_windows": 200, "min_episodes": 20}
* h4_alignment: PASS  {"n_checked": 642, "n_unchecked": 0, "n_over_tol": 0, "max_abs_diff_mps": 0.0, "tol_mps": 0.05, "shift5_check": {"PASS_expected": false, "n_over_tol": 470, "max_abs_diff_mps": 2.872589588165283, "n_unchecked": 72, "check_fails_as_required": true}}
* h6_same_windows: PASS  {"n_dumps": 10, "n_differing": 0, "regression_form_fails": true}
* h1_identity: PASS  {"max_abs_gap_diff_m": 2.2737367544323206e-13, "n_defined_U": 562, "U_mean": 0.0, "max_abs_bias_m": [1.1368683772161603e-13, 1.1368683772161603e-13, 2.842170943040401e-14], "regression_form_advance_0.1mps_max_abs_gap_diff_m": 0.6000000000000227, "regression_form_fails": true}
* h2_planted_regression: PASS  {"mps": 0.5, "max_dev_bias_2s_from_-1.0": 7.105427357601002e-15, "max_dev_bias_6s_from_-3.0": 2.842170943040401e-14, "mean_bias_2s": -1.0, "mean_bias_6s": -3.0, "n_2s": 642, "n_6s": 446, "planted_vs_logged_U": {"D": 0.1298932384341637, "A_lo": 0.09283080641493707, "A_hi": 0.1654724818442084, "spread_max": 0.003558718861209967, "verdict": "WORSE"}, "named_worse_on_U": true, "regression_form_zero_advance_dev_from_-1.0": 1.0000000000001137, "regression_form_fails": true}
* h3_swap_self: PASS  {"pairs": [{"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "AC_AXC1:AC_CTL", "seeds": [0, 1]}, {"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "AC_AXC1:AC_RKHI", "seeds": [0, 1]}, {"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "AC_AXC1:AC_AXRK4", "seeds": [0, 1]}, {"PASS": true, "max_abs_self_D": 0.0, "max_abs_swap_dev": 0.0, "regression_form_fails": true, "pair": "AC_AXC1:AC_AXRK", "seeds": [0, 1]}]}
* ALL_PASS: True

## Counts (h5, before any comparison)

Lead windows: 642 of 2399 windows; episodes with at least one lead window: 56 of 141. Bars of the card: at least 200 windows and 20 episodes; enough: True.
Join against the bank on their common rows (decides nothing): {"bank_rows": 9460, "presence_mismatch_rows": 1164, "rows_finite_in_both": 2489, "max_abs_gap_diff_m": 1.8367528915405273}.

## Spread of the baseline

Arm AC_CTL, seeds present [0, 1] of requested [0, 1]; complete for the card (six seeds): False.

## Names of section 3 of the card

* None, cell U, AC_AXC1 minus AC_CTL over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)
* None, cell U, AC_AXC1 minus AC_RKHI over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)
* None, cell U, AC_AXC1 minus AC_AXRK4 over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)
* None, cell U, AC_AXC1 minus AC_AXRK over seeds [0, 1] of [0, 1]: **NOT NAMED (no question of the card for this pair)** (decides nothing)

## AC AXC1 minus AC CTL

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0036 / -0.0018 | +0.0009 | [-0.0036, +0.0059] | 0.0036 (0.0036) | OPEN |
| C contact rate | +0.0047 / +0.0031 | +0.0039 | [-0.0001, +0.0082] | 0.0078 (0.0078) | OPEN |
| F falls behind by more than 10 m at the last scored step | +0.0016 / +0.0000 | +0.0008 | [-0.0041, +0.0065] | 0.0031 (0.0031) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0170 / +0.0172 | +0.0001 | [-0.0211, +0.0231] | 0.0051 (0.0051) | OPEN |
| gap bias 4.0 s (m) | -0.0649 / +0.0426 | -0.0112 | [-0.0845, +0.0698] | 0.0351 (0.0351) | OPEN |
| gap bias 6.0 s (m) | -0.1183 / +0.0949 | -0.0117 | [-0.1703, +0.1555] | 0.0499 (0.0499) | OPEN |
| gap error 2.0 s (m) | +0.0019 / +0.0002 | +0.0011 | [-0.0037, +0.0060] | 0.0167 (0.0167) | OPEN |
| gap error 4.0 s (m) | +0.0201 / -0.0070 | +0.0066 | [-0.0269, +0.0373] | 0.0967 (0.0967) | OPEN |
| gap error 6.0 s (m) | +0.0578 / -0.0446 | +0.0066 | [-0.0862, +0.1019] | 0.0252 (0.0252) | OPEN |
| time-gap error 2.0 s (s) | -0.0235 / +0.0159 | -0.0038 | [-0.0540, +0.0547] | 0.0399 (0.0399) | OPEN |
| time-gap error over the scored steps (s) | +0.0091 / +0.0656 | +0.0374 | [-0.0126, +0.1179] | 0.0428 (0.0428) | OPEN |

## AC AXC1 minus AC RKHI

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0036 / +0.0000 | +0.0018 | [+0.0000, +0.0060] | 0.0036 (0.0036) | OPEN |
| C contact rate | +0.0047 / +0.0031 | +0.0039 | [+0.0008, +0.0076] | 0.0078 (0.0078) | INSIDE-SPREAD |
| F falls behind by more than 10 m at the last scored step | -0.0016 / +0.0000 | -0.0008 | [-0.0072, +0.0055] | 0.0031 (0.0031) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0133 / +0.0075 | -0.0029 | [-0.0163, +0.0140] | 0.0051 (0.0051) | OPEN |
| gap bias 4.0 s (m) | -0.0559 / +0.0167 | -0.0196 | [-0.0704, +0.0499] | 0.0351 (0.0351) | OPEN |
| gap bias 6.0 s (m) | -0.1280 / +0.0255 | -0.0512 | [-0.1689, +0.1046] | 0.0499 (0.0499) | OPEN |
| gap error 2.0 s (m) | +0.0015 / -0.0028 | -0.0006 | [-0.0074, +0.0047] | 0.0167 (0.0167) | OPEN |
| gap error 4.0 s (m) | +0.0064 / -0.0170 | -0.0053 | [-0.0423, +0.0222] | 0.0967 (0.0967) | OPEN |
| gap error 6.0 s (m) | +0.0274 / -0.0625 | -0.0175 | [-0.1304, +0.0672] | 0.0252 (0.0252) | OPEN |
| time-gap error 2.0 s (s) | +0.0051 / -0.0063 | -0.0006 | [-0.0273, +0.0224] | 0.0399 (0.0399) | OPEN |
| time-gap error over the scored steps (s) | -0.0206 / -0.0985 | -0.0596 | [-0.2184, +0.0267] | 0.0428 (0.0428) | OPEN |

## AC AXC1 minus AC AXRK4

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0018 / +0.0000 | +0.0009 | [+0.0000, +0.0035] | 0.0036 (0.0036) | OPEN |
| C contact rate | +0.0031 / +0.0031 | +0.0031 | [+0.0007, +0.0064] | 0.0078 (0.0078) | INSIDE-SPREAD |
| F falls behind by more than 10 m at the last scored step | +0.0000 / +0.0000 | +0.0000 | [-0.0050, +0.0055] | 0.0031 (0.0031) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0078 / +0.0065 | -0.0007 | [-0.0111, +0.0096] | 0.0051 (0.0051) | OPEN |
| gap bias 4.0 s (m) | -0.0480 / +0.0256 | -0.0112 | [-0.0652, +0.0422] | 0.0351 (0.0351) | OPEN |
| gap bias 6.0 s (m) | -0.0684 / +0.0466 | -0.0109 | [-0.1081, +0.0957] | 0.0499 (0.0499) | OPEN |
| gap error 2.0 s (m) | -0.0019 / -0.0023 | -0.0021 | [-0.0058, +0.0012] | 0.0167 (0.0167) | OPEN |
| gap error 4.0 s (m) | -0.0033 / +0.0042 | +0.0005 | [-0.0225, +0.0217] | 0.0967 (0.0967) | OPEN |
| gap error 6.0 s (m) | -0.0055 / -0.0051 | -0.0053 | [-0.0703, +0.0574] | 0.0252 (0.0252) | OPEN |
| time-gap error 2.0 s (s) | -0.0068 / +0.0033 | -0.0018 | [-0.0288, +0.0382] | 0.0399 (0.0399) | OPEN |
| time-gap error over the scored steps (s) | +0.0102 / -0.0578 | -0.0238 | [-0.1225, +0.0295] | 0.0428 (0.0428) | OPEN |

## AC AXC1 minus AC AXRK

Paired difference A minus B, windows with both arms defined. Below 0: the first arm is lower (for U, C, F, gap error, time-gap error lower is better; for the signed gap bias below 0 = the first arm closes in more than the second). Names are only on U.

| cell | per seed | D | two-level interval | spread max (median) | rule |
|---|---|---|---|---|---|
| U model-induced unsafe rate (primary) | +0.0018 / -0.0018 | +0.0000 | [-0.0038, +0.0046] | 0.0036 (0.0036) | OPEN |
| C contact rate | +0.0016 / +0.0000 | +0.0008 | [+0.0000, +0.0030] | 0.0078 (0.0078) | OPEN |
| F falls behind by more than 10 m at the last scored step | -0.0016 / -0.0062 | -0.0039 | [-0.0105, +0.0000] | 0.0031 (0.0031) | OPEN |
| gap bias 2.0 s (m, below 0 = closes in more than the driver) | -0.0096 / +0.0088 | -0.0004 | [-0.0129, +0.0130] | 0.0051 (0.0051) | OPEN |
| gap bias 4.0 s (m) | -0.0554 / +0.0163 | -0.0196 | [-0.0678, +0.0350] | 0.0351 (0.0351) | OPEN |
| gap bias 6.0 s (m) | -0.1353 / +0.0286 | -0.0534 | [-0.1683, +0.0749] | 0.0499 (0.0499) | OPEN |
| gap error 2.0 s (m) | -0.0040 / -0.0064 | -0.0052 | [-0.0098, -0.0010] | 0.0167 (0.0167) | INSIDE-SPREAD |
| gap error 4.0 s (m) | -0.0204 / -0.0251 | -0.0227 | [-0.0444, -0.0031] | 0.0967 (0.0967) | INSIDE-SPREAD |
| gap error 6.0 s (m) | -0.0040 / -0.0814 | -0.0427 | [-0.1199, +0.0317] | 0.0252 (0.0252) | OPEN |
| time-gap error 2.0 s (s) | -0.0133 / -0.0128 | -0.0130 | [-0.0443, +0.0227] | 0.0399 (0.0399) | OPEN |
| time-gap error over the scored steps (s) | -0.0310 / -0.0734 | -0.0522 | [-0.1659, +0.0191] | 0.0428 (0.0428) | OPEN |

## Level table: every arm beside the logged driver (mean over seeds, two-level interval, T1-kin)

| arm (seeds) | U | C | F | bias_2.0 | bias_4.0 | bias_6.0 | abs_2.0 | abs_4.0 | abs_6.0 | tg_2.0 | tg_all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AC_AXC1 (0,1) | 0.0952 [0.0568, 0.1374] | 0.0670 [0.0343, 0.1038] | 0.0974 [0.0656, 0.1324] | 0.0538 [-0.0023, 0.1108] | 0.5671 [0.1536, 0.9924] | 1.3254 [0.0698, 2.6165] | 0.4510 [0.4040, 0.5029] | 2.4190 [2.1266, 2.7416] | 6.0077 [5.2442, 6.8621] | 0.9540 [0.6631, 1.2904] | 2.1260 [1.4703, 2.8414] |
| AC_AXRK (0,1) | 0.0952 [0.0567, 0.1377] | 0.0662 [0.0337, 0.1021] | 0.1012 [0.0688, 0.1371] | 0.0542 [-0.0007, 0.1119] | 0.5867 [0.1727, 1.0177] | 1.3787 [0.1556, 2.7032] | 0.4562 [0.4079, 0.5073] | 2.4417 [2.1399, 2.7691] | 6.0503 [5.2773, 6.9111] | 0.9670 [0.6744, 1.3060] | 2.1782 [1.4953, 2.9332] |
| AC_AXRK4 (0,1) | 0.0943 [0.0558, 0.1365] | 0.0639 [0.0326, 0.0983] | 0.0974 [0.0661, 0.1329] | 0.0544 [0.0008, 0.1101] | 0.5783 [0.1789, 1.0005] | 1.3363 [0.1084, 2.6141] | 0.4532 [0.4055, 0.5052] | 2.4186 [2.1203, 2.7504] | 6.0130 [5.2421, 6.8736] | 0.9558 [0.6620, 1.2958] | 2.1498 [1.4766, 2.8889] |
| AC_CTL (0,1) | 0.0943 [0.0565, 0.1361] | 0.0631 [0.0316, 0.0971] | 0.0966 [0.0648, 0.1328] | 0.0536 [0.0007, 0.1109] | 0.5783 [0.1802, 0.9931] | 1.3371 [0.1233, 2.6618] | 0.4500 [0.4028, 0.5014] | 2.4125 [2.1119, 2.7319] | 6.0010 [5.2327, 6.8525] | 0.9578 [0.6562, 1.3174] | 2.0887 [1.4482, 2.7949] |
| AC_RKHI (0,1) | 0.0934 [0.0556, 0.1352] | 0.0631 [0.0315, 0.0985] | 0.0981 [0.0663, 0.1341] | 0.0567 [0.0035, 0.1120] | 0.5868 [0.1842, 1.0167] | 1.3766 [0.1544, 2.6854] | 0.4517 [0.4045, 0.5023] | 2.4243 [2.1262, 2.7502] | 6.0252 [5.2565, 6.8923] | 0.9547 [0.6669, 1.2913] | 2.1856 [1.5037, 2.9432] |
| logged driver | U 0 by construction (windows where it has no unsafe step) | contact 0.0000 | F 0 | bias 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Logged driver, unrestricted over the 642 lead windows (same rule): unsafe-step share 0.1246, contact share 0.0000.

Four-family line: LONGITUDINAL: this read (distance keeping, T1-kin); LATERAL: not measured by this read; TACTICAL: not measured by this read; STRATEGIC: NOT COMPUTED (n = 0; the arms of this study carry no strategic layer and this reader has no strategic instrument; PI ruling of 2026-11-16)

Limits: The lead does not react to the rolled ego (log replay): a gap below the bound is a statement about the plan against the logged lead, not about a collision in traffic. The lead labels come from offline obstacle tracks through the label join; windows without a labelled lead say nothing about distance keeping. One corpus, one evaluation set; a deterministic planner, so inference variance is not sampled. A separated interval is necessary and not sufficient, which is why the rule also asks for the six-seed spread of the baseline.
