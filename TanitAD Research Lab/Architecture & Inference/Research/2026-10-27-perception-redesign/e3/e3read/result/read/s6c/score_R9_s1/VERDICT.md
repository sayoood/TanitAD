# refcv9 MAP-SELECT -- VERDICT: VOID

tier: T1 self-action OPEN LOOP on logged eval139 frames (not driving performance); GT-* arms = T0-ORACLE BOUND (privileged map)
estimator: paired episode-cluster bootstrap (pair_read_r8.paired_cell -> taniteval.ci, B 2000, seed 0, over EPISODES) = 'another draw of episodes' ONLY; one checkpoint (EMA-48,852), one inference seed (0): NOT another training run, NOT another inference run.
prereg sha256: e9be326e692a6402e70bf79c98097770a5cec24259f27d1d6a01d179c64a3bc9 (seal ok: True)
windows: 2357; lane-change exception active: True

## VOID reasons (the instrument is broken; nothing below is a result)

* K_G_fields
* K_A_roll_equals_L1_BASEos
* K_LIVE_own_map_beats_deranged_donor
* K_SENS_blind_lateral_shift

## Controls

| control | pass | detail |
|---|---|---|
| K_G_fields | False | {"n_windows": 2357, "fan_n_seen": [149], "batch_gt1": 0, "rule_seen": [], "logit_shapes": [[1, 1, 1, 1]], "decide_mismatch_cells": 0, "decide_checked": 0, "n_stack": 3} |
| K_B_emitted_equals_fan_at_sel_idx | True | {"max_abs": 0.0} |
| K_C_sel_idx_is_argmax_over_e9_eligible | True | {"share": 1.0, "emitted_eligible_share": 1.0} |
| K_A_roll_equals_L1_BASEos | False | {"n_compared": 2357, "n_bit_equal": 55, "max_abs": 41.43510818481445} |
| K_RAST_all_windows_have_a_raster | True | {"missing": 0, "n": 2357} |
| K_LC_JOIN | True | {"n_checked": 393, "n_agree": 359, "agree": 0.9134860050890585, "clips_checked": 12, "clips_agree_ge_0p99": 11, "ok": true, "n_lc_windows": 0} |
| TAU_CAL | True | {"tau": 0.0, "rule": "AMENDMENT 1: tau = quantile_0.99(method=higher) of the HUMAN paths' MAX own-map P^(sidewalk) over the in-range FP5 points (S6-valid human windows with an own raster); a candidate is rejected iff its max P^(sidewalk) > tau; privileged GT trajectories, NO outcome metric; calibrat |
| K_LIVE_own_map_beats_deranged_donor | False | {"acc_own_vs_GT_drivable": 0.7693941710216823, "acc_deranged_donor_vs_GT_drivable": 0.7693941710216823, "n_gt_windows": 2357, "margin_required": 0.02} |
| K_DERANGED_donor_is_another_episode | True | {"n_no_donor": 0} |
| K_BASE_arm_equals_emitted_pick | True | {"share": 1.0} |
| K_STAGE_BASE_staged_equals_banked_S2_pos | True | {"amended": "A2: battery S2_plan8 staged through the arms' call == S2_pos", "descriptive_BASEos_staged_differs_from_banked_n": 2296} |
| K_S6_alignment | True | {} |
| K_HUMAN_off_drivable_le_2pct | True | {"rate_S6c": 0.019011406844106463, "n": 1578, "max": 0.02} |
| K_SENS_blind_lateral_shift | False | {"note": "result/K_HUMAN.json missing"} |
| K_GTLIVE_GT_T1_lowers_off_drivable | True | {"delta": -0.135, "hi": -0.0906} |

## MAP-COMPLIANCE vs the GT map, S6-compliant (6 instants, 1-6 s): n compliant 1578, with GT 1578 (EMITTED plan after the shipped stage; paired delta vs BASE)

| arm | off-drivable (sidewalk) rate | delta vs BASE [CI] | edge-contact rate | delta vs BASE [CI] | minus HUMAN | lane-cross rate | delta vs BASE [CI] | minus HUMAN | COVERAGE nocls / not-seen (share of in-range check points) |
|---|---|---|---|---|---|---|---|---|---|
| BASE | 0.1527 | - | 0.2719 | - | +0.1141 | 0.2630 | - | +0.1179 | 0.0178 / 0.0157 |
| GT-T1 | 0.0177 | -0.1350 [-0.1854, -0.0906] | 0.2193 | -0.0526 [-0.0770, -0.0311] | +0.0615 | 0.2452 | -0.0177 [-0.0384, +0.0006] | +0.1001 | 0.0131 / 0.0169 |
| GT-T12 | 0.0146 | -0.1381 [-0.1903, -0.0928] | 0.0697 | -0.2022 [-0.2537, -0.1504] | -0.0881 | 0.2459 | -0.0171 [-0.0429, +0.0070] | +0.1008 | 0.0144 / 0.0186 |
| GT-T123 | 0.0139 | -0.1388 [-0.1915, -0.0929] | 0.0691 | -0.2028 [-0.2550, -0.1507] | -0.0887 | 0.0906 | -0.1724 [-0.2208, -0.1280] | -0.0545 | 0.0129 / 0.0186 |
| OWN-T1 | 0.1527 | +0.0000 [+0.0000, +0.0000] | 0.2719 | +0.0000 [+0.0000, +0.0000] | +0.1141 | 0.2630 | +0.0000 [+0.0000, +0.0000] | +0.1179 | 0.0178 / 0.0157 |
| OWN-T12 | 0.1527 | +0.0000 [+0.0000, +0.0000] | 0.2719 | +0.0000 [+0.0000, +0.0000] | +0.1141 | 0.2630 | +0.0000 [+0.0000, +0.0000] | +0.1179 | 0.0178 / 0.0157 |
| OWN-T123 | 0.1527 | +0.0000 [+0.0000, +0.0000] | 0.2719 | +0.0000 [+0.0000, +0.0000] | +0.1141 | 0.2630 | +0.0000 [+0.0000, +0.0000] | +0.1179 | 0.0178 / 0.0157 |
| DER-T1 | 0.1527 | +0.0000 [+0.0000, +0.0000] | 0.2719 | +0.0000 [+0.0000, +0.0000] | +0.1141 | 0.2630 | +0.0000 [+0.0000, +0.0000] | +0.1179 | 0.0178 / 0.0157 |
| DER-T12 | 0.1527 | +0.0000 [+0.0000, +0.0000] | 0.2719 | +0.0000 [+0.0000, +0.0000] | +0.1141 | 0.2630 | +0.0000 [+0.0000, +0.0000] | +0.1179 | 0.0178 / 0.0157 |
| DER-T123 | 0.1527 | +0.0000 [+0.0000, +0.0000] | 0.2719 | +0.0000 [+0.0000, +0.0000] | +0.1141 | 0.2630 | +0.0000 [+0.0000, +0.0000] | +0.1179 | 0.0178 / 0.0157 |
| OWN-CAL-T1 | 0.1527 | +0.0000 [+0.0000, +0.0000] | 0.2719 | +0.0000 [+0.0000, +0.0000] | +0.1141 | 0.2630 | +0.0000 [+0.0000, +0.0000] | +0.1179 | 0.0178 / 0.0157 |
| DER-CAL-T1 | 0.1527 | +0.0000 [+0.0000, +0.0000] | 0.2719 | +0.0000 [+0.0000, +0.0000] | +0.1141 | 0.2630 | +0.0000 [+0.0000, +0.0000] | +0.1179 | 0.0178 / 0.0157 |
| HUMAN | 0.0190 | - | 0.1578 | - | +0.0000 | 0.1451 | - | +0.0000 | 0.0077 / 0.0150 |

## MAP-COMPLIANCE vs the GT map, S2-compliant (4 instants, 0.5-2 s): n compliant 2008, with GT 2008 (EMITTED plan after the shipped stage; paired delta vs BASE)

| arm | off-drivable (sidewalk) rate | delta vs BASE [CI] | edge-contact rate | delta vs BASE [CI] | minus HUMAN | lane-cross rate | delta vs BASE [CI] | minus HUMAN | COVERAGE nocls / not-seen (share of in-range check points) |
|---|---|---|---|---|---|---|---|---|---|
| BASE | 0.1514 | - | 0.2629 | - | +0.1052 | 0.2495 | - | +0.1044 | 0.0177 / 0.0194 |
| GT-T1 | 0.0169 | -0.1345 [-0.1820, -0.0921] | 0.2117 | -0.0513 [-0.0738, -0.0318] | +0.0539 | 0.2326 | -0.0169 [-0.0372, +0.0010] | +0.0874 | 0.0137 / 0.0204 |
| GT-T12 | 0.0149 | -0.1365 [-0.1851, -0.0922] | 0.0687 | -0.1942 [-0.2432, -0.1458] | -0.0891 | 0.2311 | -0.0184 [-0.0441, +0.0041] | +0.0860 | 0.0150 / 0.0217 |
| GT-T123 | 0.0149 | -0.1365 [-0.1860, -0.0916] | 0.0712 | -0.1917 [-0.2405, -0.1432] | -0.0866 | 0.0812 | -0.1683 [-0.2134, -0.1266] | -0.0639 | 0.0138 / 0.0217 |
| OWN-T1 | 0.1514 | +0.0000 [+0.0000, +0.0000] | 0.2629 | +0.0000 [+0.0000, +0.0000] | +0.1052 | 0.2495 | +0.0000 [+0.0000, +0.0000] | +0.1044 | 0.0177 / 0.0194 |
| OWN-T12 | 0.1514 | +0.0000 [+0.0000, +0.0000] | 0.2629 | +0.0000 [+0.0000, +0.0000] | +0.1052 | 0.2495 | +0.0000 [+0.0000, +0.0000] | +0.1044 | 0.0177 / 0.0194 |
| OWN-T123 | 0.1514 | +0.0000 [+0.0000, +0.0000] | 0.2629 | +0.0000 [+0.0000, +0.0000] | +0.1052 | 0.2495 | +0.0000 [+0.0000, +0.0000] | +0.1044 | 0.0177 / 0.0194 |
| DER-T1 | 0.1514 | +0.0000 [+0.0000, +0.0000] | 0.2629 | +0.0000 [+0.0000, +0.0000] | +0.1052 | 0.2495 | +0.0000 [+0.0000, +0.0000] | +0.1044 | 0.0177 / 0.0194 |
| DER-T12 | 0.1514 | +0.0000 [+0.0000, +0.0000] | 0.2629 | +0.0000 [+0.0000, +0.0000] | +0.1052 | 0.2495 | +0.0000 [+0.0000, +0.0000] | +0.1044 | 0.0177 / 0.0194 |
| DER-T123 | 0.1514 | +0.0000 [+0.0000, +0.0000] | 0.2629 | +0.0000 [+0.0000, +0.0000] | +0.1052 | 0.2495 | +0.0000 [+0.0000, +0.0000] | +0.1044 | 0.0177 / 0.0194 |
| OWN-CAL-T1 | 0.1514 | +0.0000 [+0.0000, +0.0000] | 0.2629 | +0.0000 [+0.0000, +0.0000] | +0.1052 | 0.2495 | +0.0000 [+0.0000, +0.0000] | +0.1044 | 0.0177 / 0.0194 |
| DER-CAL-T1 | 0.1514 | +0.0000 [+0.0000, +0.0000] | 0.2629 | +0.0000 [+0.0000, +0.0000] | +0.1052 | 0.2495 | +0.0000 [+0.0000, +0.0000] | +0.1044 | 0.0177 / 0.0194 |
| HUMAN | 0.0190 | - | 0.1578 | - | +0.0000 | 0.1451 | - | +0.0000 | 0.0077 / 0.0150 |

T2 / T3 are read RELATIVE to the HUMAN floor (the 'minus HUMAN' columns), never as an absolute bar. nocls (code 0) is UNKNOWN, not a violation (AMENDMENT 1); its share is the COVERAGE of the check.

## GT vs OWN gap per tier (S6-compliant; share of the GT-oracle gain the deployable map recovers)

| tier | metric | BASE | GT | OWN | DER | GT gain | OWN gain | OWN share of GT gain |
|---|---|---|---|---|---|---|---|---|
| T1 | off_drivable | 0.1527 | 0.0177 | 0.1527 | 0.1527 | 0.1350 | 0.0000 | 0.0000 |
| T1 | edge_contact | 0.2719 | 0.2193 | 0.2719 | 0.2719 | 0.0526 | 0.0000 | 0.0000 |
| T1 | lane_cross | 0.2630 | 0.2452 | 0.2630 | 0.2630 | 0.0177 | 0.0000 | 0.0000 |
| T12 | off_drivable | 0.1527 | 0.0146 | 0.1527 | 0.1527 | 0.1381 | 0.0000 | 0.0000 |
| T12 | edge_contact | 0.2719 | 0.0697 | 0.2719 | 0.2719 | 0.2022 | 0.0000 | 0.0000 |
| T12 | lane_cross | 0.2630 | 0.2459 | 0.2630 | 0.2630 | 0.0171 | 0.0000 | 0.0000 |
| T123 | off_drivable | 0.1527 | 0.0139 | 0.1527 | 0.1527 | 0.1388 | 0.0000 | 0.0000 |
| T123 | edge_contact | 0.2719 | 0.0691 | 0.2719 | 0.2719 | 0.2028 | 0.0000 | 0.0000 |
| T123 | lane_cross | 0.2630 | 0.0906 | 0.2630 | 0.2630 | 0.1724 | 0.0000 | 0.0000 |
| T1_CAL | off_drivable | 0.1527 | 0.0177 | 0.1527 | 0.1527 | 0.1350 | 0.0000 | 0.0000 |
| T1_CAL | edge_contact | 0.2719 | 0.2193 | 0.2719 | 0.2719 | 0.0526 | 0.0000 | 0.0000 |
| T1_CAL | lane_cross | 0.2630 | 0.2452 | 0.2630 | 0.2630 | 0.0177 | 0.0000 | 0.0000 |

## Verdict clauses (OWN arms)

| arm | C1 off-drivable separated below BASE | C2 no four-family row separated worse | C3 deranged does not beat BASE | C4 STOP guard | PASS |
|---|---|---|---|---|---|
| OWN-T1 | False (+0.0000 [+0.0000, +0.0000]) | True (none) | True | True (path-len +0.0000 [+0.0000, +0.0000] m; stop-share +0.0000 [+0.0000, +0.0000]; guard rows worse: none) | **False** |
| OWN-CAL-T1 | False (+0.0000 [+0.0000, +0.0000]) | True (none) | True | True (path-len +0.0000 [+0.0000, +0.0000] m; stop-share +0.0000 [+0.0000, +0.0000]; guard rows worse: none) | **False** |
| OWN-T12 | False (+0.0000 [+0.0000, +0.0000]) | True (none) | True | True (path-len +0.0000 [+0.0000, +0.0000] m; stop-share +0.0000 [+0.0000, +0.0000]; guard rows worse: none) | **False** |
| OWN-T123 | False (+0.0000 [+0.0000, +0.0000]) | True (none) | True | True (path-len +0.0000 [+0.0000, +0.0000] m; stop-share +0.0000 [+0.0000, +0.0000]; guard rows worse: none) | **False** |

## STOP-trap guard (S6-compliant, EMITTED staged plan; delta = arm - BASE)

| arm | mean path length to 6 s (m) | delta vs BASE [CI] | stop share (6 s displacement < 1 m) | delta [CI] |
|---|---|---|---|---|
| BASE | 66.213 | - | 0.0311 | - |
| GT-T1 | 65.872 | -0.3406 [-0.5598, -0.1551] | 0.0317 | +0.0006 [+0.0000, +0.0020] |
| GT-T12 | 65.132 | -1.0805 [-1.5349, -0.6531] | 0.0317 | +0.0006 [+0.0000, +0.0020] |
| GT-T123 | 64.263 | -1.9493 [-2.5882, -1.3685] | 0.0355 | +0.0044 [+0.0006, +0.0096] |
| OWN-T1 | 66.213 | +0.0000 [+0.0000, +0.0000] | 0.0311 | +0.0000 [+0.0000, +0.0000] |
| OWN-T12 | 66.213 | +0.0000 [+0.0000, +0.0000] | 0.0311 | +0.0000 [+0.0000, +0.0000] |
| OWN-T123 | 66.213 | +0.0000 [+0.0000, +0.0000] | 0.0311 | +0.0000 [+0.0000, +0.0000] |
| DER-T1 | 66.213 | +0.0000 [+0.0000, +0.0000] | 0.0311 | +0.0000 [+0.0000, +0.0000] |
| DER-T12 | 66.213 | +0.0000 [+0.0000, +0.0000] | 0.0311 | +0.0000 [+0.0000, +0.0000] |
| DER-T123 | 66.213 | +0.0000 [+0.0000, +0.0000] | 0.0311 | +0.0000 [+0.0000, +0.0000] |
| OWN-CAL-T1 | 66.213 | +0.0000 [+0.0000, +0.0000] | 0.0311 | +0.0000 [+0.0000, +0.0000] |
| DER-CAL-T1 | 66.213 | +0.0000 [+0.0000, +0.0000] | 0.0311 | +0.0000 [+0.0000, +0.0000] |
| HUMAN | 64.949 | - | 0.0241 | - |

## CALIBRATED own-map arm (OWN-CAL-T1): tau = 0.0; human paths passing at tau 1.0, at the hard rule (P >= 0.502) 1.0 (= 1 - the plan-level FALSE-ALARM rate of the hard own-map rule on human paths); n human paths 1820. Calibrated ON the eval human paths (privileged GT trajectories, no outcome metric); a train-side calibration is not available in this roll.

## GT-T1 is the T0-ORACLE BOUND for the learned-selector lever (a DrivableCritic / Hydra-MDP++ / DDv2-style selector with map-derived labels); OWN-* is what the head's own map delivers with NO training.

## Own-map tier increments (PREDICTED before the roll: OWN-T12 ~ OWN-T1, the own edge channel is empty)

{
 "OWN-T12_vs_OWN-T1_changed_pick_share": 0.0,
 "OWN-T123_vs_OWN-T12_changed_pick_share": 0.0,
 "GT-T12_vs_GT-T1_changed_pick_share": 0.16249469664828173,
 "GT-T123_vs_GT-T12_changed_pick_share": 0.1535850657615613,
 "note": "PREDICTED before the roll (prereg sec. 3.4): the own edge channel is empty (IoU 0.001) and lane IoU is 0.2 -> OWN-T12 ~ OWN-T1 (< 2 % of windows differ)"
}


## Four families -- worst rows per arm (S6c and S2c, +stage, delta = arm - BASE; 'worse' = CI excludes 0 on the bad side)

* S6c_stage GT-T1: worse rows ['false_decel']; separated (other direction or unsigned) ['fde_m', 'LON_along_abs_final_m', 'TAC_traj_lon_correct', 'missed_decel', 'along_signed_final_m@GTcruise', 'speed_err_signed_mps@GTcruise']
* S6c_stage GT-T12: worse rows ['LON_speed_mae_mps', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'along_signed_final_m@GTcruise', 'speed_err_signed_mps@GTcruise']
* S6c_stage GT-T123: worse rows ['LON_speed_mae_mps', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_curvature_mae_1pm_valid', 'TAC_traj_lat_correct', 'false_decel']; separated (other direction or unsigned) ['missed_decel', 'along_signed_final_m@GTcruise', 'speed_err_signed_mps@GTcruise']
* S6c_stage OWN-T1: worse rows none; separated (other direction or unsigned) none
* S6c_stage OWN-T12: worse rows none; separated (other direction or unsigned) none
* S6c_stage OWN-T123: worse rows none; separated (other direction or unsigned) none
* S6c_stage DER-T1: worse rows none; separated (other direction or unsigned) none
* S6c_stage DER-T12: worse rows none; separated (other direction or unsigned) none
* S6c_stage DER-T123: worse rows none; separated (other direction or unsigned) none
* S6c_stage OWN-CAL-T1: worse rows none; separated (other direction or unsigned) none
* S6c_stage DER-CAL-T1: worse rows none; separated (other direction or unsigned) none
* S2c_stage GT-T1: worse rows ['LON_speed_mae_mps', 'LON_along_mae_m', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid']; separated (other direction or unsigned) none
* S2c_stage GT-T12: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m']; separated (other direction or unsigned) none
* S2c_stage GT-T123: worse rows ['ade_m', 'fde_m', 'LON_speed_mae_mps', 'LON_along_mae_m', 'LON_along_abs_final_m', 'LON_speed_within_0p5', 'LON_accel_mae_mps2', 'LAT_heading_mae_deg', 'LAT_curvature_mae_1pm_valid', 'LAT_yaw_rate_mae_radps_valid', 'LAT_cross_mae_m', 'LAT_cross_abs_final_m']; separated (other direction or unsigned) none
* S2c_stage OWN-T1: worse rows none; separated (other direction or unsigned) none
* S2c_stage OWN-T12: worse rows none; separated (other direction or unsigned) none
* S2c_stage OWN-T123: worse rows none; separated (other direction or unsigned) none
* S2c_stage DER-T1: worse rows none; separated (other direction or unsigned) none
* S2c_stage DER-T12: worse rows none; separated (other direction or unsigned) none
* S2c_stage DER-T123: worse rows none; separated (other direction or unsigned) none
* S2c_stage OWN-CAL-T1: worse rows none; separated (other direction or unsigned) none
* S2c_stage DER-CAL-T1: worse rows none; separated (other direction or unsigned) none

## Availability of a tier-compliant eligible candidate in the 149-fan (share of windows whose set did not need the fallback)

{
 "gt": {
  "T1_set_nonempty": 0.9902418328383539,
  "T12_after_T1": 0.9550275774289351,
  "T123_after_T12": 0.9355112431056427
 },
 "own": {
  "T1_set_nonempty": 1.0,
  "T12_after_T1": 1.0,
  "T123_after_T12": 1.0
 },
 "der": {
  "T1_set_nonempty": 1.0,
  "T12_after_T1": 1.0,
  "T123_after_T12": 1.0
 },
 "cal": {
  "T1_set_nonempty": 1.0
 }
}

## Candidate-level (all windows): share of windows whose pick changed; fallback shares (T1, T2, T3)

* BASE: changed 0.0000; fallbacks [0.0, 0.0, 0.0]; kept-set median 113.0
* GT-T1: changed 0.1426; fallbacks [0.00975816716164616, 0.0, 0.0]; kept-set median 50.0
* GT-T12: changed 0.2503; fallbacks [0.00975816716164616, 0.044972422571064916, 0.0]; kept-set median 44.0
* GT-T123: changed 0.3513; fallbacks [0.00975816716164616, 0.044972422571064916, 0.06448875689435724]; kept-set median 29.0
* OWN-T1: changed 0.0000; fallbacks [0.0, 0.0, 0.0]; kept-set median 113.0
* OWN-T12: changed 0.0000; fallbacks [0.0, 0.0, 0.0]; kept-set median 113.0
* OWN-T123: changed 0.0000; fallbacks [0.0, 0.0, 0.0]; kept-set median 113.0
* DER-T1: changed 0.0000; fallbacks [0.0, 0.0, 0.0]; kept-set median 113.0
* DER-T12: changed 0.0000; fallbacks [0.0, 0.0, 0.0]; kept-set median 113.0
* DER-T123: changed 0.0000; fallbacks [0.0, 0.0, 0.0]; kept-set median 113.0
* OWN-CAL-T1: changed 0.0000; fallbacks [0.0, 0.0, 0.0]; kept-set median 113.0
* DER-CAL-T1: changed 0.0000; fallbacks [0.0, 0.0, 0.0]; kept-set median 113.0

## NEXT LEVER (mechanical, PREREG sec. 6.3)

VOID: repair the named instrument defect (void_reasons) and re-run; no lever is read.

{
 "gt_T1_clears_C1_C2_C4": false,
 "own_T1_captures_share_of_gt_T1_gain": 0.0,
 "own_cal_T1_captures_share": 0.0
}


## Evidence class: MEASURED (raw artifacts: MAPSEL_RESULT.json, features_s0.npz). Not computed: distance-keeping and STRATEGIC rows (no lead track in the banked dumps / --no-strategic; n = 0).