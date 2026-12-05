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
| K_A_roll_equals_L1_BASEos | False | {"n_compared": 2357, "n_bit_equal": 58, "max_abs": 34.00398635864258} |
| K_RAST_all_windows_have_a_raster | True | {"missing": 0, "n": 2357} |
| K_LC_JOIN | True | {"n_checked": 393, "n_agree": 359, "agree": 0.9134860050890585, "clips_checked": 12, "clips_agree_ge_0p99": 11, "ok": true, "n_lc_windows": 0} |
| TAU_CAL | True | {"tau": 0.8196078538894653, "rule": "AMENDMENT 1: tau = quantile_0.99(method=higher) of the HUMAN paths' MAX own-map P^(sidewalk) over the in-range FP5 points (S6-valid human windows with an own raster); a candidate is rejected iff its max P^(sidewalk) > tau; privileged GT trajectories, NO outcome m |
| K_LIVE_own_map_beats_deranged_donor | True | {"acc_own_vs_GT_drivable": 0.888116104329225, "acc_deranged_donor_vs_GT_drivable": 0.787933024653819, "n_gt_windows": 2357, "margin_required": 0.02} |
| K_DERANGED_donor_is_another_episode | True | {"n_no_donor": 0} |
| K_BASE_arm_equals_emitted_pick | True | {"share": 1.0} |
| K_STAGE_BASE_staged_equals_banked_S2_pos | True | {"amended": "A2: battery S2_plan8 staged through the arms' call == S2_pos", "descriptive_BASEos_staged_differs_from_banked_n": 2294} |
| K_S6_alignment | True | {} |
| K_HUMAN_off_drivable_le_2pct | True | {"rate_S6c": 0.019011406844106463, "n": 1578, "max": 0.02} |
| K_SENS_blind_lateral_shift | False | {"note": "result/K_HUMAN.json missing"} |
| K_GTLIVE_GT_T1_lowers_off_drivable | True | {"delta": -0.1381, "hi": -0.0938} |

## MAP-COMPLIANCE vs the GT map, S6-compliant (6 instants, 1-6 s): n compliant 1578, with GT 1578 (EMITTED plan after the shipped stage; paired delta vs BASE)

| arm | off-drivable (sidewalk) rate | delta vs BASE [CI] | edge-contact rate | delta vs BASE [CI] | minus HUMAN | lane-cross rate | delta vs BASE [CI] | minus HUMAN | COVERAGE nocls / not-seen (share of in-range check points) |
|---|---|---|---|---|---|---|---|---|---|
| BASE | 0.1629 | - | 0.2871 | - | +0.1293 | 0.2586 | - | +0.1134 | 0.0161 / 0.0158 |
| GT-T1 | 0.0247 | -0.1381 [-0.1865, -0.0938] | 0.2300 | -0.0570 [-0.0812, -0.0364] | +0.0722 | 0.2370 | -0.0215 [-0.0416, -0.0046] | +0.0919 | 0.0139 / 0.0166 |
| GT-T12 | 0.0196 | -0.1432 [-0.1927, -0.0980] | 0.0659 | -0.2212 [-0.2726, -0.1694] | -0.0919 | 0.2414 | -0.0171 [-0.0403, +0.0045] | +0.0963 | 0.0149 / 0.0188 |
| GT-T123 | 0.0196 | -0.1432 [-0.1925, -0.0980] | 0.0691 | -0.2180 [-0.2684, -0.1668] | -0.0887 | 0.0817 | -0.1768 [-0.2291, -0.1288] | -0.0634 | 0.0146 / 0.0188 |
| OWN-T1 | 0.1584 | -0.0044 [-0.0180, +0.0115] | 0.2776 | -0.0095 [-0.0220, +0.0030] | +0.1198 | 0.2535 | -0.0051 [-0.0205, +0.0102] | +0.1084 | 0.0162 / 0.0198 |
| OWN-T12 | 0.1591 | -0.0038 [-0.0175, +0.0120] | 0.2782 | -0.0089 [-0.0216, +0.0033] | +0.1204 | 0.2548 | -0.0038 [-0.0196, +0.0118] | +0.1096 | 0.0162 / 0.0198 |
| OWN-T123 | 0.1597 | -0.0032 [-0.0164, +0.0127] | 0.2782 | -0.0089 [-0.0216, +0.0037] | +0.1204 | 0.2541 | -0.0044 [-0.0204, +0.0110] | +0.1090 | 0.0164 / 0.0198 |
| DER-T1 | 0.2402 | +0.0773 [+0.0426, +0.1158] | 0.3289 | +0.0418 [+0.0168, +0.0684] | +0.1711 | 0.3112 | +0.0526 [+0.0232, +0.0846] | +0.1660 | 0.0306 / 0.0228 |
| DER-T12 | 0.2402 | +0.0773 [+0.0411, +0.1162] | 0.3276 | +0.0406 [+0.0152, +0.0670] | +0.1698 | 0.3112 | +0.0526 [+0.0232, +0.0846] | +0.1660 | 0.0306 / 0.0228 |
| DER-T123 | 0.2503 | +0.0875 [+0.0451, +0.1309] | 0.3333 | +0.0463 [+0.0185, +0.0767] | +0.1755 | 0.3169 | +0.0583 [+0.0273, +0.0944] | +0.1717 | 0.0326 / 0.0231 |
| OWN-CAL-T1 | 0.1622 | -0.0006 [-0.0019, +0.0000] | 0.2864 | -0.0006 [-0.0019, +0.0000] | +0.1286 | 0.2592 | +0.0006 [-0.0018, +0.0038] | +0.1141 | 0.0163 / 0.0158 |
| DER-CAL-T1 | 0.1933 | +0.0304 [+0.0068, +0.0583] | 0.3080 | +0.0209 [+0.0038, +0.0394] | +0.1502 | 0.2776 | +0.0190 [+0.0013, +0.0390] | +0.1324 | 0.0212 / 0.0174 |
| HUMAN | 0.0190 | - | 0.1578 | - | +0.0000 | 0.1451 | - | +0.0000 | 0.0077 / 0.0150 |

## MAP-COMPLIANCE vs the GT map, S2-compliant (4 instants, 0.5-2 s): n compliant 2008, with GT 2008 (EMITTED plan after the shipped stage; paired delta vs BASE)

| arm | off-drivable (sidewalk) rate | delta vs BASE [CI] | edge-contact rate | delta vs BASE [CI] | minus HUMAN | lane-cross rate | delta vs BASE [CI] | minus HUMAN | COVERAGE nocls / not-seen (share of in-range check points) |
|---|---|---|---|---|---|---|---|---|---|
| BASE | 0.1658 | - | 0.2764 | - | +0.1186 | 0.2495 | - | +0.1044 | 0.0182 / 0.0197 |
| GT-T1 | 0.0229 | -0.1429 [-0.1902, -0.0991] | 0.2146 | -0.0618 [-0.0863, -0.0399] | +0.0568 | 0.2301 | -0.0194 [-0.0364, -0.0048] | +0.0850 | 0.0160 / 0.0203 |
| GT-T12 | 0.0189 | -0.1469 [-0.1944, -0.1034] | 0.0632 | -0.2131 [-0.2622, -0.1636] | -0.0945 | 0.2361 | -0.0134 [-0.0329, +0.0052] | +0.0909 | 0.0169 / 0.0220 |
| GT-T123 | 0.0199 | -0.1459 [-0.1927, -0.1022] | 0.0677 | -0.2087 [-0.2568, -0.1608] | -0.0901 | 0.0762 | -0.1733 [-0.2223, -0.1277] | -0.0689 | 0.0166 / 0.0220 |
| OWN-T1 | 0.1534 | -0.0125 [-0.0277, +0.0020] | 0.2634 | -0.0129 [-0.0263, -0.0015] | +0.1057 | 0.2420 | -0.0075 [-0.0256, +0.0093] | +0.0969 | 0.0169 / 0.0228 |
| OWN-T12 | 0.1539 | -0.0120 [-0.0270, +0.0024] | 0.2639 | -0.0125 [-0.0256, -0.0010] | +0.1061 | 0.2435 | -0.0060 [-0.0246, +0.0108] | +0.0984 | 0.0169 / 0.0228 |
| OWN-T123 | 0.1544 | -0.0115 [-0.0256, +0.0025] | 0.2639 | -0.0125 [-0.0258, -0.0010] | +0.1061 | 0.2425 | -0.0070 [-0.0254, +0.0094] | +0.0974 | 0.0170 / 0.0228 |
| DER-T1 | 0.2296 | +0.0637 [+0.0339, +0.0954] | 0.3127 | +0.0364 [+0.0159, +0.0581] | +0.1550 | 0.3028 | +0.0533 [+0.0271, +0.0820] | +0.1577 | 0.0328 / 0.0251 |
| DER-T12 | 0.2301 | +0.0642 [+0.0336, +0.0962] | 0.3123 | +0.0359 [+0.0152, +0.0580] | +0.1545 | 0.3028 | +0.0533 [+0.0271, +0.0820] | +0.1577 | 0.0328 / 0.0251 |
| DER-T123 | 0.2380 | +0.0722 [+0.0370, +0.1091] | 0.3177 | +0.0413 [+0.0179, +0.0672] | +0.1599 | 0.3088 | +0.0593 [+0.0299, +0.0932] | +0.1636 | 0.0342 / 0.0253 |
| OWN-CAL-T1 | 0.1648 | -0.0010 [-0.0025, +0.0000] | 0.2759 | -0.0005 [-0.0015, +0.0000] | +0.1181 | 0.2495 | +0.0000 [-0.0015, +0.0015] | +0.1044 | 0.0183 / 0.0197 |
| DER-CAL-T1 | 0.1887 | +0.0229 [+0.0056, +0.0433] | 0.2903 | +0.0139 [+0.0010, +0.0279] | +0.1325 | 0.2654 | +0.0159 [+0.0020, +0.0318] | +0.1203 | 0.0219 / 0.0209 |
| HUMAN | 0.0190 | - | 0.1578 | - | +0.0000 | 0.1451 | - | +0.0000 | 0.0077 / 0.0150 |

T2 / T3 are read RELATIVE to the HUMAN floor (the 'minus HUMAN' columns), never as an absolute bar. nocls (code 0) is UNKNOWN, not a violation (AMENDMENT 1); its share is the COVERAGE of the check.

## GT vs OWN gap per tier (S6-compliant; share of the GT-oracle gain the deployable map recovers)

| tier | metric | BASE | GT | OWN | DER | GT gain | OWN gain | OWN share of GT gain |
|---|---|---|---|---|---|---|---|---|
| T1 | off_drivable | 0.1629 | 0.0247 | 0.1584 | 0.2402 | 0.1381 | 0.0044 | 0.0321 |
| T1 | edge_contact | 0.2871 | 0.2300 | 0.2776 | 0.3289 | 0.0570 | 0.0095 | 0.1667 |
| T1 | lane_cross | 0.2586 | 0.2370 | 0.2535 | 0.3112 | 0.0215 | 0.0051 | 0.2353 |
| T12 | off_drivable | 0.1629 | 0.0196 | 0.1591 | 0.2402 | 0.1432 | 0.0038 | 0.0265 |
| T12 | edge_contact | 0.2871 | 0.0659 | 0.2782 | 0.3276 | 0.2212 | 0.0089 | 0.0401 |
| T12 | lane_cross | 0.2586 | 0.2414 | 0.2548 | 0.3112 | 0.0171 | 0.0038 | 0.2222 |
| T123 | off_drivable | 0.1629 | 0.0196 | 0.1597 | 0.2503 | 0.1432 | 0.0032 | 0.0221 |
| T123 | edge_contact | 0.2871 | 0.0691 | 0.2782 | 0.3333 | 0.2180 | 0.0089 | 0.0407 |
| T123 | lane_cross | 0.2586 | 0.0817 | 0.2541 | 0.3169 | 0.1768 | 0.0044 | 0.0251 |
| T1_CAL | off_drivable | 0.1629 | 0.0247 | 0.1622 | 0.1933 | 0.1381 | 0.0006 | 0.0046 |
| T1_CAL | edge_contact | 0.2871 | 0.2300 | 0.2864 | 0.3080 | 0.0570 | 0.0006 | 0.0111 |
| T1_CAL | lane_cross | 0.2586 | 0.2370 | 0.2592 | 0.2776 | 0.0215 | -0.0006 | -0.0294 |

## Verdict clauses (OWN arms)

| arm | C1 off-drivable separated below BASE | C2 no four-family row separated worse | C3 deranged does not beat BASE | C4 STOP guard | PASS |
|---|---|---|---|---|---|
| OWN-T1 | False (-0.0044 [-0.0180, +0.0115]) | False (S6c_stage:ade_m, S6c_stage:fde_m, S6c_stage:LAT_heading_mae_deg, S6c_stage:LAT_curvature_mae_1pm_valid, S6c_stage:LAT_cross_mae_m, S6c_stage:LAT_cross_abs_final_m) | True | False (path-len -0.8076 [-1.1816, -0.4936] m; stop-share +0.0196 [+0.0081, +0.0338]; guard rows worse: S6c_stage:false_decel) | **False** |
| OWN-CAL-T1 | False (-0.0006 [-0.0019, +0.0000]) | False (S6c_stage:LON_accel_mae_mps2) | True | False (path-len -0.0180 [-0.0406, -0.0013] m; stop-share +0.0000 [+0.0000, +0.0000]; guard rows worse: S6c_stage:LON_accel_mae_mps2) | **False** |
| OWN-T12 | False (-0.0038 [-0.0175, +0.0120]) | False (S6c_stage:ade_m, S6c_stage:fde_m, S6c_stage:LAT_heading_mae_deg, S6c_stage:LAT_curvature_mae_1pm_valid, S6c_stage:LAT_yaw_rate_mae_radps_valid, S6c_stage:LAT_cross_mae_m) | True | False (path-len -0.8135 [-1.1895, -0.5001] m; stop-share +0.0196 [+0.0081, +0.0338]; guard rows worse: S6c_stage:false_decel) | **False** |
| OWN-T123 | False (-0.0032 [-0.0164, +0.0127]) | False (S6c_stage:ade_m, S6c_stage:fde_m, S6c_stage:LON_speed_mae_mps, S6c_stage:LAT_heading_mae_deg, S6c_stage:LAT_curvature_mae_1pm_valid, S6c_stage:LAT_yaw_rate_mae_radps_valid) | True | False (path-len -0.8258 [-1.2002, -0.5137] m; stop-share +0.0196 [+0.0081, +0.0338]; guard rows worse: S6c_stage:LON_speed_mae_mps, S6c_stage:false_decel, S2c_stage:LON_along_mae_m) | **False** |

## STOP-trap guard (S6-compliant, EMITTED staged plan; delta = arm - BASE)

| arm | mean path length to 6 s (m) | delta vs BASE [CI] | stop share (6 s displacement < 1 m) | delta [CI] |
|---|---|---|---|---|
| BASE | 66.556 | - | 0.0311 | - |
| GT-T1 | 65.931 | -0.6242 [-0.9303, -0.3575] | 0.0311 | +0.0000 [+0.0000, +0.0000] |
| GT-T12 | 65.369 | -1.1863 [-1.7020, -0.7398] | 0.0317 | +0.0006 [+0.0000, +0.0020] |
| GT-T123 | 64.294 | -2.2615 [-2.9425, -1.6909] | 0.0374 | +0.0063 [+0.0007, +0.0137] |
| OWN-T1 | 65.748 | -0.8076 [-1.1816, -0.4936] | 0.0507 | +0.0196 [+0.0081, +0.0338] |
| OWN-T12 | 65.742 | -0.8135 [-1.1895, -0.5001] | 0.0507 | +0.0196 [+0.0081, +0.0338] |
| OWN-T123 | 65.730 | -0.8258 [-1.2002, -0.5137] | 0.0507 | +0.0196 [+0.0081, +0.0338] |
| DER-T1 | 64.896 | -1.6595 [-2.3308, -1.0720] | 0.0475 | +0.0165 [+0.0062, +0.0291] |
| DER-T12 | 64.878 | -1.6774 [-2.3537, -1.0820] | 0.0475 | +0.0165 [+0.0062, +0.0291] |
| DER-T123 | 64.779 | -1.7763 [-2.5354, -1.1317] | 0.0475 | +0.0165 [+0.0062, +0.0291] |
| OWN-CAL-T1 | 66.538 | -0.0180 [-0.0406, -0.0013] | 0.0311 | +0.0000 [+0.0000, +0.0000] |
| DER-CAL-T1 | 66.054 | -0.5018 [-0.8853, -0.1749] | 0.0311 | +0.0000 [+0.0000, +0.0000] |
| HUMAN | 64.949 | - | 0.0241 | - |

## CALIBRATED own-map arm (OWN-CAL-T1): tau = 0.8196078538894653; human paths passing at tau 0.9906593406593407, at the hard rule (P >= 0.502) 0.8362637362637363 (= 1 - the plan-level FALSE-ALARM rate of the hard own-map rule on human paths); n human paths 1820. Calibrated ON the eval human paths (privileged GT trajectories, no outcome metric); a train-side calibration is not available in this roll.

## GT-T1 is the T0-ORACLE BOUND for the learned-selector lever (a DrivableCritic / Hydra-MDP++ / DDv2-style selector with map-derived labels); OWN-* is what the head's own map delivers with NO training.

## Own-map tier increments (PREDICTED before the roll: OWN-T12 ~ OWN-T1, the own edge channel is empty)

{
 "OWN-T12_vs_OWN-T1_changed_pick_share": 0.002545608824777259,
 "OWN-T123_vs_OWN-T12_changed_pick_share": 0.006364022061943148,
 "GT-T12_vs_GT-T1_changed_pick_share": 0.16291896478574458,
 "GT-T123_vs_GT-T12_changed_pick_share": 0.17013152312261348,
 "note": "PREDICTED before the roll (prereg sec. 3.4): the own edge channel is empty (IoU 0.001) and lane IoU is 0.2 -> OWN-T12 ~ OWN-T1 (< 2 % of windows differ)"
}


## Four families -- worst rows per arm (S6c and S2c, +stage, delta = arm - BASE; 'worse' = CI excludes 0 on the bad side)

* S6c_stage GT-T1: worse rows ['false_decel']; separated (other direction or unsigned) ['LAT_heading_mae_deg', 'missed_decel', 'along_signed_final_m@GTcruise', 'speed_err_signed_mps@GTcruise']
* S6c_stage GT-T12: worse rows ['LON_speed_mae_mps', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'along_signed_final_m@GTcruise', 'speed_err_signed_mps@GTcruise']
* S6c_stage GT-T123: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_curvature_mae_1pm_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'along_signed_final_m@GTcruise', 'speed_err_signed_mps@GTcruise']
* S6c_stage OWN-T1: worse rows ['ade_m', 'fde_m', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'speed_err_signed_mps@GTcruise']
* S6c_stage OWN-T12: worse rows ['ade_m', 'fde_m', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'speed_err_signed_mps@GTcruise']
* S6c_stage OWN-T123: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'speed_err_signed_mps@GTcruise']
* S6c_stage DER-T1: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'TAC_traj_lat_correct', 'TAC_traj_lon_correct', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'along_signed_final_m@GTcruise', 'speed_err_signed_mps@GTcruise']
* S6c_stage DER-T12: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'TAC_traj_lat_correct', 'TAC_traj_lon_correct', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'along_signed_final_m@GTcruise', 'speed_err_signed_mps@GTcruise']
* S6c_stage DER-T123: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'TAC_traj_lat_correct', 'TAC_traj_lon_correct', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'along_signed_final_m@GTcruise', 'speed_err_signed_mps@GTcruise']
* S6c_stage OWN-CAL-T1: worse rows ['LON_accel_mae_mps2']; separated (other direction or unsigned) ['LON_along_abs_final_m']
* S6c_stage DER-CAL-T1: worse rows ['ade_m', 'fde_m', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'TAC_traj_lat_correct', 'false_decel']; separated (other direction or unsigned) ['missed_decel']
* S2c_stage GT-T1: worse rows none; separated (other direction or unsigned) none
* S2c_stage GT-T12: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m']; separated (other direction or unsigned) none
* S2c_stage GT-T123: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m']; separated (other direction or unsigned) none
* S2c_stage OWN-T1: worse rows ['ade_m', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid']; separated (other direction or unsigned) none
* S2c_stage OWN-T12: worse rows ['ade_m', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid']; separated (other direction or unsigned) none
* S2c_stage OWN-T123: worse rows ['ade_m', 'LON_along_mae_m', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m']; separated (other direction or unsigned) none
* S2c_stage DER-T1: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'TAC_traj_lat_correct', 'TAC_traj_lon_correct']; separated (other direction or unsigned) none
* S2c_stage DER-T12: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'TAC_traj_lat_correct', 'TAC_traj_lon_correct']; separated (other direction or unsigned) none
* S2c_stage DER-T123: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'TAC_traj_lat_correct', 'TAC_traj_lon_correct']; separated (other direction or unsigned) none
* S2c_stage OWN-CAL-T1: worse rows none; separated (other direction or unsigned) none
* S2c_stage DER-CAL-T1: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m', 'TAC_traj_lat_correct']; separated (other direction or unsigned) none

## Availability of a tier-compliant eligible candidate in the 149-fan (share of windows whose set did not need the fallback)

{
 "gt": {
  "T1_set_nonempty": 0.9889690284259652,
  "T12_after_T1": 0.9529062367416207,
  "T123_after_T12": 0.9410267288926601
 },
 "own": {
  "T1_set_nonempty": 0.9503606279168435,
  "T12_after_T1": 0.9983029274501485,
  "T123_after_T12": 0.9991514637250742
 },
 "der": {
  "T1_set_nonempty": 0.9244802715316079,
  "T12_after_T1": 1.0,
  "T123_after_T12": 0.9889690284259652
 },
 "cal": {
  "T1_set_nonempty": 0.9987271955876114
 }
}

## Candidate-level (all windows): share of windows whose pick changed; fallback shares (T1, T2, T3)

* BASE: changed 0.0000; fallbacks [0.0, 0.0, 0.0]; kept-set median 144.0
* GT-T1: changed 0.1604; fallbacks [0.01103097157403479, 0.0, 0.0]; kept-set median 66.0
* GT-T12: changed 0.2647; fallbacks [0.01103097157403479, 0.047093763258379294, 0.0]; kept-set median 57.0
* GT-T123: changed 0.3742; fallbacks [0.01103097157403479, 0.047093763258379294, 0.05897327110733984]; kept-set median 37.0
* OWN-T1: changed 0.1124; fallbacks [0.04963937208315655, 0.0, 0.0]; kept-set median 81.0
* OWN-T12: changed 0.1146; fallbacks [0.04963937208315655, 0.0016970725498515061, 0.0]; kept-set median 81.0
* OWN-T123: changed 0.1201; fallbacks [0.04963937208315655, 0.0016970725498515061, 0.0008485362749257531]; kept-set median 77.0
* DER-T1: changed 0.2792; fallbacks [0.07551972846839203, 0.0, 0.0]; kept-set median 77.0
* DER-T12: changed 0.2834; fallbacks [0.07551972846839203, 0.0, 0.0]; kept-set median 77.0
* DER-T123: changed 0.3110; fallbacks [0.07551972846839203, 0.0, 0.01103097157403479]; kept-set median 70.0
* OWN-CAL-T1: changed 0.0115; fallbacks [0.0012728044123886295, 0.0, 0.0]; kept-set median 119.0
* DER-CAL-T1: changed 0.1192; fallbacks [0.006364022061943148, 0.0, 0.0]; kept-set median 119.0

## NEXT LEVER (mechanical, PREREG sec. 6.3)

VOID: repair the named instrument defect (void_reasons) and re-run; no lever is read.

{
 "gt_T1_clears_C1_C2_C4": false,
 "own_T1_captures_share_of_gt_T1_gain": 0.03211009174311927,
 "own_cal_T1_captures_share": 0.004587155963302924
}


## Evidence class: MEASURED (raw artifacts: MAPSEL_RESULT.json, features_s0.npz). Not computed: distance-keeping and STRATEGIC rows (no lead track in the banked dumps / --no-strategic; n = 0).