# refcv9 MAP-SELECT -- VERDICT: VOID

tier: T1 self-action OPEN LOOP on logged eval139 frames (not driving performance); GT-* arms = T0-ORACLE BOUND (privileged map)
estimator: paired episode-cluster bootstrap (pair_read_r8.paired_cell -> taniteval.ci, B 2000, seed 0, over EPISODES) = 'another draw of episodes' ONLY; one checkpoint (EMA-48,852), one inference seed (0): NOT another training run, NOT another inference run.
prereg sha256: e9be326e692a6402e70bf79c98097770a5cec24259f27d1d6a01d179c64a3bc9 (seal ok: True)
windows: 2357; lane-change exception active: True

## VOID reasons (the instrument is broken; nothing below is a result)

* K_G_fields
* K_A_roll_equals_L1_BASEos
* K_SENS_blind_lateral_shift

## Controls

| control | pass | detail |
|---|---|---|
| K_G_fields | False | {"n_windows": 2357, "fan_n_seen": [149], "batch_gt1": 0, "rule_seen": ["prior_corrected"], "logit_shapes": [[1, 8, 1000, 600]], "decide_mismatch_cells": 0, "decide_checked": 72, "n_stack": 3} |
| K_B_emitted_equals_fan_at_sel_idx | True | {"max_abs": 0.0} |
| K_C_sel_idx_is_argmax_over_e9_eligible | True | {"share": 1.0, "emitted_eligible_share": 1.0} |
| K_A_roll_equals_L1_BASEos | False | {"n_compared": 2357, "n_bit_equal": 59, "max_abs": 31.621021270751953} |
| K_RAST_all_windows_have_a_raster | True | {"missing": 0, "n": 2357} |
| K_LC_JOIN | True | {"n_checked": 393, "n_agree": 359, "agree": 0.9134860050890585, "clips_checked": 12, "clips_agree_ge_0p99": 11, "ok": true, "n_lc_windows": 0} |
| TAU_CAL | True | {"tau": 0.8196078538894653, "rule": "AMENDMENT 1: tau = quantile_0.99(method=higher) of the HUMAN paths' MAX own-map P^(sidewalk) over the in-range FP5 points (S6-valid human windows with an own raster); a candidate is rejected iff its max P^(sidewalk) > tau; privileged GT trajectories, NO outcome m |
| K_LIVE_own_map_beats_deranged_donor | True | {"acc_own_vs_GT_drivable": 0.888116104329225, "acc_deranged_donor_vs_GT_drivable": 0.787933024653819, "n_gt_windows": 2357, "margin_required": 0.02} |
| K_DERANGED_donor_is_another_episode | True | {"n_no_donor": 0} |
| K_BASE_arm_equals_emitted_pick | True | {"share": 1.0} |
| K_STAGE_BASE_staged_equals_banked_S2_pos | True | {"amended": "A2: battery S2_plan8 staged through the arms' call == S2_pos", "descriptive_BASEos_staged_differs_from_banked_n": 2296} |
| K_S6_alignment | True | {} |
| K_HUMAN_off_drivable_le_2pct | True | {"rate_S6c": 0.019011406844106463, "n": 1578, "max": 0.02} |
| K_SENS_blind_lateral_shift | False | {"note": "result/K_HUMAN.json missing"} |
| K_GTLIVE_GT_T1_lowers_off_drivable | True | {"delta": -0.1369, "hi": -0.0966} |

## MAP-COMPLIANCE vs the GT map, S6-compliant (6 instants, 1-6 s): n compliant 1578, with GT 1578 (EMITTED plan after the shipped stage; paired delta vs BASE)

| arm | off-drivable (sidewalk) rate | delta vs BASE [CI] | edge-contact rate | delta vs BASE [CI] | minus HUMAN | lane-cross rate | delta vs BASE [CI] | minus HUMAN | COVERAGE nocls / not-seen (share of in-range check points) |
|---|---|---|---|---|---|---|---|---|---|
| BASE | 0.1591 | - | 0.2833 | - | +0.1255 | 0.2649 | - | +0.1198 | 0.0162 / 0.0159 |
| GT-T1 | 0.0222 | -0.1369 [-0.1823, -0.0966] | 0.2307 | -0.0526 [-0.0728, -0.0343] | +0.0729 | 0.2446 | -0.0203 [-0.0395, -0.0037] | +0.0995 | 0.0128 / 0.0168 |
| GT-T12 | 0.0190 | -0.1401 [-0.1864, -0.0989] | 0.0665 | -0.2167 [-0.2680, -0.1651] | -0.0913 | 0.2452 | -0.0196 [-0.0453, +0.0058] | +0.1001 | 0.0147 / 0.0190 |
| GT-T123 | 0.0196 | -0.1394 [-0.1864, -0.0979] | 0.0716 | -0.2117 [-0.2628, -0.1608] | -0.0862 | 0.0824 | -0.1825 [-0.2347, -0.1346] | -0.0627 | 0.0145 / 0.0191 |
| OWN-T1 | 0.1597 | +0.0006 [-0.0122, +0.0153] | 0.2776 | -0.0057 [-0.0196, +0.0086] | +0.1198 | 0.2630 | -0.0019 [-0.0164, +0.0128] | +0.1179 | 0.0161 / 0.0199 |
| OWN-T12 | 0.1610 | +0.0019 [-0.0114, +0.0175] | 0.2776 | -0.0057 [-0.0199, +0.0090] | +0.1198 | 0.2643 | -0.0006 [-0.0155, +0.0148] | +0.1191 | 0.0161 / 0.0199 |
| OWN-T123 | 0.1622 | +0.0032 [-0.0101, +0.0183] | 0.2788 | -0.0044 [-0.0189, +0.0101] | +0.1210 | 0.2643 | -0.0006 [-0.0157, +0.0154] | +0.1191 | 0.0164 / 0.0199 |
| DER-T1 | 0.2300 | +0.0710 [+0.0391, +0.1064] | 0.3232 | +0.0399 [+0.0126, +0.0687] | +0.1654 | 0.3105 | +0.0456 [+0.0187, +0.0755] | +0.1654 | 0.0305 / 0.0225 |
| DER-T12 | 0.2307 | +0.0716 [+0.0395, +0.1075] | 0.3219 | +0.0387 [+0.0119, +0.0672] | +0.1641 | 0.3112 | +0.0463 [+0.0194, +0.0756] | +0.1660 | 0.0305 / 0.0225 |
| DER-T123 | 0.2427 | +0.0837 [+0.0464, +0.1235] | 0.3270 | +0.0437 [+0.0146, +0.0745] | +0.1692 | 0.3150 | +0.0501 [+0.0206, +0.0839] | +0.1698 | 0.0332 / 0.0228 |
| OWN-CAL-T1 | 0.1597 | +0.0006 [-0.0018, +0.0038] | 0.2826 | -0.0006 [-0.0019, +0.0000] | +0.1248 | 0.2655 | +0.0006 [-0.0018, +0.0038] | +0.1204 | 0.0163 / 0.0159 |
| DER-CAL-T1 | 0.1984 | +0.0393 [+0.0149, +0.0693] | 0.3118 | +0.0285 [+0.0098, +0.0498] | +0.1540 | 0.2864 | +0.0215 [+0.0027, +0.0429] | +0.1413 | 0.0220 / 0.0174 |
| HUMAN | 0.0190 | - | 0.1578 | - | +0.0000 | 0.1451 | - | +0.0000 | 0.0077 / 0.0150 |

## MAP-COMPLIANCE vs the GT map, S2-compliant (4 instants, 0.5-2 s): n compliant 2008, with GT 2008 (EMITTED plan after the shipped stage; paired delta vs BASE)

| arm | off-drivable (sidewalk) rate | delta vs BASE [CI] | edge-contact rate | delta vs BASE [CI] | minus HUMAN | lane-cross rate | delta vs BASE [CI] | minus HUMAN | COVERAGE nocls / not-seen (share of in-range check points) |
|---|---|---|---|---|---|---|---|---|---|
| BASE | 0.1668 | - | 0.2734 | - | +0.1156 | 0.2510 | - | +0.1059 | 0.0185 / 0.0197 |
| GT-T1 | 0.0209 | -0.1459 [-0.1915, -0.1041] | 0.2176 | -0.0558 [-0.0788, -0.0359] | +0.0598 | 0.2336 | -0.0174 [-0.0331, -0.0032] | +0.0884 | 0.0155 / 0.0204 |
| GT-T12 | 0.0179 | -0.1489 [-0.1946, -0.1067] | 0.0647 | -0.2087 [-0.2574, -0.1611] | -0.0931 | 0.2361 | -0.0149 [-0.0367, +0.0066] | +0.0909 | 0.0170 / 0.0222 |
| GT-T123 | 0.0189 | -0.1479 [-0.1942, -0.1058] | 0.0707 | -0.2027 [-0.2508, -0.1565] | -0.0871 | 0.0777 | -0.1733 [-0.2209, -0.1270] | -0.0674 | 0.0169 / 0.0222 |
| OWN-T1 | 0.1584 | -0.0085 [-0.0230, +0.0062] | 0.2629 | -0.0105 [-0.0252, +0.0039] | +0.1052 | 0.2455 | -0.0055 [-0.0228, +0.0096] | +0.1004 | 0.0171 / 0.0228 |
| OWN-T12 | 0.1594 | -0.0075 [-0.0219, +0.0078] | 0.2629 | -0.0105 [-0.0253, +0.0040] | +0.1052 | 0.2470 | -0.0040 [-0.0219, +0.0114] | +0.1019 | 0.0171 / 0.0228 |
| OWN-T123 | 0.1604 | -0.0065 [-0.0204, +0.0084] | 0.2639 | -0.0095 [-0.0243, +0.0049] | +0.1061 | 0.2470 | -0.0040 [-0.0224, +0.0120] | +0.1019 | 0.0173 / 0.0228 |
| DER-T1 | 0.2231 | +0.0563 [+0.0275, +0.0871] | 0.3073 | +0.0339 [+0.0116, +0.0570] | +0.1495 | 0.2978 | +0.0468 [+0.0222, +0.0756] | +0.1527 | 0.0324 / 0.0248 |
| DER-T12 | 0.2231 | +0.0563 [+0.0271, +0.0880] | 0.3068 | +0.0334 [+0.0108, +0.0567] | +0.1490 | 0.2983 | +0.0473 [+0.0229, +0.0756] | +0.1532 | 0.0324 / 0.0248 |
| DER-T123 | 0.2336 | +0.0667 [+0.0346, +0.1006] | 0.3123 | +0.0388 [+0.0147, +0.0635] | +0.1545 | 0.3023 | +0.0513 [+0.0237, +0.0835] | +0.1572 | 0.0343 / 0.0251 |
| OWN-CAL-T1 | 0.1673 | +0.0005 [-0.0015, +0.0030] | 0.2729 | -0.0005 [-0.0015, +0.0000] | +0.1151 | 0.2515 | +0.0005 [-0.0015, +0.0030] | +0.1064 | 0.0186 / 0.0197 |
| DER-CAL-T1 | 0.1962 | +0.0294 [+0.0108, +0.0514] | 0.2948 | +0.0214 [+0.0074, +0.0370] | +0.1370 | 0.2684 | +0.0174 [+0.0025, +0.0345] | +0.1233 | 0.0233 / 0.0209 |
| HUMAN | 0.0190 | - | 0.1578 | - | +0.0000 | 0.1451 | - | +0.0000 | 0.0077 / 0.0150 |

T2 / T3 are read RELATIVE to the HUMAN floor (the 'minus HUMAN' columns), never as an absolute bar. nocls (code 0) is UNKNOWN, not a violation (AMENDMENT 1); its share is the COVERAGE of the check.

## GT vs OWN gap per tier (S6-compliant; share of the GT-oracle gain the deployable map recovers)

| tier | metric | BASE | GT | OWN | DER | GT gain | OWN gain | OWN share of GT gain |
|---|---|---|---|---|---|---|---|---|
| T1 | off_drivable | 0.1591 | 0.0222 | 0.1597 | 0.2300 | 0.1369 | -0.0006 | -0.0046 |
| T1 | edge_contact | 0.2833 | 0.2307 | 0.2776 | 0.3232 | 0.0526 | 0.0057 | 0.1084 |
| T1 | lane_cross | 0.2649 | 0.2446 | 0.2630 | 0.3105 | 0.0203 | 0.0019 | 0.0938 |
| T12 | off_drivable | 0.1591 | 0.0190 | 0.1610 | 0.2307 | 0.1401 | -0.0019 | -0.0136 |
| T12 | edge_contact | 0.2833 | 0.0665 | 0.2776 | 0.3219 | 0.2167 | 0.0057 | 0.0263 |
| T12 | lane_cross | 0.2649 | 0.2452 | 0.2643 | 0.3112 | 0.0196 | 0.0006 | 0.0323 |
| T123 | off_drivable | 0.1591 | 0.0196 | 0.1622 | 0.2427 | 0.1394 | -0.0032 | -0.0227 |
| T123 | edge_contact | 0.2833 | 0.0716 | 0.2788 | 0.3270 | 0.2117 | 0.0044 | 0.0210 |
| T123 | lane_cross | 0.2649 | 0.0824 | 0.2643 | 0.3150 | 0.1825 | 0.0006 | 0.0035 |
| T1_CAL | off_drivable | 0.1591 | 0.0222 | 0.1597 | 0.1984 | 0.1369 | -0.0006 | -0.0046 |
| T1_CAL | edge_contact | 0.2833 | 0.2307 | 0.2826 | 0.3118 | 0.0526 | 0.0006 | 0.0120 |
| T1_CAL | lane_cross | 0.2649 | 0.2446 | 0.2655 | 0.2864 | 0.0203 | -0.0006 | -0.0312 |

## Verdict clauses (OWN arms)

| arm | C1 off-drivable separated below BASE | C2 no four-family row separated worse | C3 deranged does not beat BASE | C4 STOP guard | PASS |
|---|---|---|---|---|---|
| OWN-T1 | False (+0.0006 [-0.0122, +0.0153]) | False (S6c_stage:ade_m, S6c_stage:fde_m, S6c_stage:LON_speed_mae_mps, S6c_stage:LAT_heading_mae_deg, S6c_stage:LAT_curvature_mae_1pm_valid, S6c_stage:LAT_cross_mae_m) | True | False (path-len -0.7052 [-1.0650, -0.4133] m; stop-share +0.0190 [+0.0075, +0.0334]; guard rows worse: S6c_stage:LON_speed_mae_mps, S6c_stage:false_decel) | **False** |
| OWN-CAL-T1 | False (+0.0006 [-0.0018, +0.0038]) | False (S2c_stage:LAT_curvature_mae_1pm_valid, S2c_stage:LAT_yaw_rate_mae_radps_valid) | True | False (path-len -0.0280 [-0.0621, -0.0026] m; stop-share +0.0000 [+0.0000, +0.0000]; guard rows worse: none) | **False** |
| OWN-T12 | False (+0.0019 [-0.0114, +0.0175]) | False (S6c_stage:ade_m, S6c_stage:fde_m, S6c_stage:LON_speed_mae_mps, S6c_stage:LAT_heading_mae_deg, S6c_stage:LAT_curvature_mae_1pm_valid, S6c_stage:LAT_cross_mae_m) | True | False (path-len -0.7128 [-1.0768, -0.4166] m; stop-share +0.0190 [+0.0075, +0.0334]; guard rows worse: S6c_stage:LON_speed_mae_mps, S6c_stage:false_decel) | **False** |
| OWN-T123 | False (+0.0032 [-0.0101, +0.0183]) | False (S6c_stage:ade_m, S6c_stage:fde_m, S6c_stage:LON_speed_mae_mps, S6c_stage:LON_along_mae_m, S6c_stage:LAT_heading_mae_deg, S6c_stage:LAT_curvature_mae_1pm_valid) | True | False (path-len -0.7544 [-1.1150, -0.4663] m; stop-share +0.0190 [+0.0075, +0.0334]; guard rows worse: S6c_stage:LON_speed_mae_mps, S6c_stage:LON_along_mae_m, S6c_stage:false_decel) | **False** |

## STOP-trap guard (S6-compliant, EMITTED staged plan; delta = arm - BASE)

| arm | mean path length to 6 s (m) | delta vs BASE [CI] | stop share (6 s displacement < 1 m) | delta [CI] |
|---|---|---|---|---|
| BASE | 66.513 | - | 0.0317 | - |
| GT-T1 | 65.925 | -0.5877 [-0.8951, -0.3177] | 0.0323 | +0.0006 [+0.0000, +0.0020] |
| GT-T12 | 65.349 | -1.1635 [-1.6627, -0.7047] | 0.0336 | +0.0019 [+0.0000, +0.0045] |
| GT-T123 | 64.267 | -2.2457 [-2.8999, -1.6640] | 0.0374 | +0.0057 [+0.0013, +0.0112] |
| OWN-T1 | 65.807 | -0.7052 [-1.0650, -0.4133] | 0.0507 | +0.0190 [+0.0075, +0.0334] |
| OWN-T12 | 65.800 | -0.7128 [-1.0768, -0.4166] | 0.0507 | +0.0190 [+0.0075, +0.0334] |
| OWN-T123 | 65.758 | -0.7544 [-1.1150, -0.4663] | 0.0507 | +0.0190 [+0.0075, +0.0334] |
| DER-T1 | 64.882 | -1.6304 [-2.3146, -1.0583] | 0.0450 | +0.0133 [+0.0050, +0.0239] |
| DER-T12 | 64.866 | -1.6467 [-2.3332, -1.0673] | 0.0450 | +0.0133 [+0.0050, +0.0239] |
| DER-T123 | 64.766 | -1.7465 [-2.4797, -1.1256] | 0.0450 | +0.0133 [+0.0050, +0.0239] |
| OWN-CAL-T1 | 66.485 | -0.0280 [-0.0621, -0.0026] | 0.0317 | +0.0000 [+0.0000, +0.0000] |
| DER-CAL-T1 | 66.014 | -0.4982 [-0.8625, -0.1932] | 0.0317 | +0.0000 [+0.0000, +0.0000] |
| HUMAN | 64.949 | - | 0.0241 | - |

## CALIBRATED own-map arm (OWN-CAL-T1): tau = 0.8196078538894653; human paths passing at tau 0.9906593406593407, at the hard rule (P >= 0.502) 0.8362637362637363 (= 1 - the plan-level FALSE-ALARM rate of the hard own-map rule on human paths); n human paths 1820. Calibrated ON the eval human paths (privileged GT trajectories, no outcome metric); a train-side calibration is not available in this roll.

## GT-T1 is the T0-ORACLE BOUND for the learned-selector lever (a DrivableCritic / Hydra-MDP++ / DDv2-style selector with map-derived labels); OWN-* is what the head's own map delivers with NO training.

## Own-map tier increments (PREDICTED before the roll: OWN-T12 ~ OWN-T1, the own edge channel is empty)

{
 "OWN-T12_vs_OWN-T1_changed_pick_share": 0.002969876962240136,
 "OWN-T123_vs_OWN-T12_changed_pick_share": 0.006364022061943148,
 "GT-T12_vs_GT-T1_changed_pick_share": 0.17098005939753924,
 "GT-T123_vs_GT-T12_changed_pick_share": 0.16546457361052186,
 "note": "PREDICTED before the roll (prereg sec. 3.4): the own edge channel is empty (IoU 0.001) and lane IoU is 0.2 -> OWN-T12 ~ OWN-T1 (< 2 % of windows differ)"
}


## Four families -- worst rows per arm (S6c and S2c, +stage, delta = arm - BASE; 'worse' = CI excludes 0 on the bad side)

* S6c_stage GT-T1: worse rows ['false_decel']; separated (other direction or unsigned) ['LON_along_abs_final_m', 'missed_decel', 'along_signed_final_m@GTcruise', 'speed_err_signed_mps@GTcruise']
* S6c_stage GT-T12: worse rows ['LON_speed_mae_mps', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'along_signed_final_m@GTcruise', 'speed_err_signed_mps@GTcruise']
* S6c_stage GT-T123: worse rows ['ade_m', 'LON_speed_mae_mps', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_curvature_mae_1pm_valid', 'LAT_cross_mae_m', 'TAC_traj_lon_correct', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'along_signed_final_m@GTcruise', 'speed_err_signed_mps@GTcruise']
* S6c_stage OWN-T1: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'speed_err_signed_mps@GTcruise']
* S6c_stage OWN-T12: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'TAC_traj_lon_correct', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'speed_err_signed_mps@GTcruise']
* S6c_stage OWN-T123: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'speed_err_signed_mps@GTcruise']
* S6c_stage DER-T1: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'TAC_traj_lat_correct', 'TAC_traj_lon_correct', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'speed_err_signed_mps@GTcruise']
* S6c_stage DER-T12: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'TAC_traj_lat_correct', 'TAC_traj_lon_correct', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'along_signed_final_m@GTcruise', 'speed_err_signed_mps@GTcruise']
* S6c_stage DER-T123: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'TAC_traj_lat_correct', 'TAC_traj_lon_correct', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'speed_err_signed_mps@GTcruise']
* S6c_stage OWN-CAL-T1: worse rows none; separated (other direction or unsigned) ['LON_speed_within_0p5']
* S6c_stage DER-CAL-T1: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'TAC_traj_lat_correct', 'false_decel']; separated (other direction or unsigned) ['missed_decel']
* S2c_stage GT-T1: worse rows none; separated (other direction or unsigned) none
* S2c_stage GT-T12: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m']; separated (other direction or unsigned) none
* S2c_stage GT-T123: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m']; separated (other direction or unsigned) none
* S2c_stage OWN-T1: worse rows ['LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m']; separated (other direction or unsigned) none
* S2c_stage OWN-T12: worse rows ['ade_m', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m']; separated (other direction or unsigned) none
* S2c_stage OWN-T123: worse rows ['ade_m', 'fde_m', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m']; separated (other direction or unsigned) none
* S2c_stage DER-T1: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'TAC_traj_lat_correct', 'TAC_traj_lon_correct']; separated (other direction or unsigned) none
* S2c_stage DER-T12: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'TAC_traj_lat_correct', 'TAC_traj_lon_correct']; separated (other direction or unsigned) none
* S2c_stage DER-T123: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'TAC_traj_lat_correct', 'TAC_traj_lon_correct']; separated (other direction or unsigned) none
* S2c_stage OWN-CAL-T1: worse rows ['LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid']; separated (other direction or unsigned) ['LON_accel_mae_mps2']
* S2c_stage DER-CAL-T1: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'TAC_traj_lat_correct']; separated (other direction or unsigned) none

## Availability of a tier-compliant eligible candidate in the 149-fan (share of windows whose set did not need the fallback)

{
 "gt": {
  "T1_set_nonempty": 0.989817564700891,
  "T12_after_T1": 0.9546033092914722,
  "T123_after_T12": 0.9389053882053457
 },
 "own": {
  "T1_set_nonempty": 0.9490878235044549,
  "T12_after_T1": 0.9983029274501485,
  "T123_after_T12": 0.9991514637250742
 },
 "der": {
  "T1_set_nonempty": 0.9193890538820535,
  "T12_after_T1": 1.0,
  "T123_after_T12": 0.9893932965634281
 },
 "cal": {
  "T1_set_nonempty": 0.9987271955876114
 }
}

## Candidate-level (all windows): share of windows whose pick changed; fallback shares (T1, T2, T3)

* BASE: changed 0.0000; fallbacks [0.0, 0.0, 0.0]; kept-set median 144.0
* GT-T1: changed 0.1629; fallbacks [0.010182435299109036, 0.0, 0.0]; kept-set median 65.0
* GT-T12: changed 0.2732; fallbacks [0.010182435299109036, 0.04539669070852779, 0.0]; kept-set median 56.0
* GT-T123: changed 0.3831; fallbacks [0.010182435299109036, 0.04539669070852779, 0.061094611794654224]; kept-set median 36.0
* OWN-T1: changed 0.1158; fallbacks [0.050912176495545185, 0.0, 0.0]; kept-set median 80.0
* OWN-T12: changed 0.1184; fallbacks [0.050912176495545185, 0.0016970725498515061, 0.0]; kept-set median 80.0
* OWN-T123: changed 0.1235; fallbacks [0.050912176495545185, 0.0016970725498515061, 0.0008485362749257531]; kept-set median 77.0
* DER-T1: changed 0.2770; fallbacks [0.08061094611794654, 0.0, 0.0]; kept-set median 78.0
* DER-T12: changed 0.2804; fallbacks [0.08061094611794654, 0.0, 0.0]; kept-set median 78.0
* DER-T123: changed 0.3084; fallbacks [0.08061094611794654, 0.0, 0.010606703436571913]; kept-set median 70.0
* OWN-CAL-T1: changed 0.0123; fallbacks [0.0012728044123886295, 0.0, 0.0]; kept-set median 119.0
* DER-CAL-T1: changed 0.1141; fallbacks [0.006364022061943148, 0.0, 0.0]; kept-set median 119.0

## NEXT LEVER (mechanical, PREREG sec. 6.3)

VOID: repair the named instrument defect (void_reasons) and re-run; no lever is read.

{
 "gt_T1_clears_C1_C2_C4": false,
 "own_T1_captures_share_of_gt_T1_gain": -0.004629629629629602,
 "own_cal_T1_captures_share": -0.004629629629629602
}


## Evidence class: MEASURED (raw artifacts: MAPSEL_RESULT.json, features_s0.npz). Not computed: distance-keeping and STRATEGIC rows (no lead track in the banked dumps / --no-strategic; n = 0).