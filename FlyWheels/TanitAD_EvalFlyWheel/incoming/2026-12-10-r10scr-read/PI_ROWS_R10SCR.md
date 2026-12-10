# R10-SCR navtest read: every separated-worse row, and the four metric families (MM, 2026-12-10)

Outcome **ADVERSE** (status OK). Tier: T1-family, NAVSIM v1.1 PDMS, non-reactive open loop, backend B_POD (RTX A5000 CUDA roll, pod CPU scorer; never closed loop). Estimator: paired log-cluster bootstrap, single-stage token mean, B 2000, seed 0, cluster log_name, sensitivity nuplan_drive (SPEC 5 conjunction), percentile 95 %; answers 'another draw of LOGS' only (not another TRAINING run, not another INFERENCE run).

One training seed: a separated CI here answers 'another draw of LOGS / DRIVES', not 'another training run' (H-ESTIM-SEED-1). The inference-seed floor F_inf = 0.0709 PDMS points (A1X-C's two reads).


## A. Every separated-worse row (`pi_list_every_separated_worse_row`, verbatim from the verdict)

| row | n | delta x100 | CI (log) | CI (drive) | deciding |
|---|---|---|---|---|---|
| all tokens EP s0 | 12146 | -7.6307 | [-8.3926, -6.8263] | [-8.4656, -6.9059] | yes |
| all tokens EP s1 | 12146 | -7.5372 | [-8.2855, -6.7593] | [-8.3957, -6.7673] | yes |
| all_tokens PDMS s0 | 12146 | -2.2040 | [-3.0476, -1.2672] | [-3.1014, -1.3735] | yes |
| all_tokens EP s0 | 12146 | -7.6307 | [-8.3926, -6.8263] | [-8.4656, -6.9059] | beside |
| all_tokens PDMS s1 | 12146 | -2.1619 | [-3.0175, -1.2755] | [-3.1211, -1.2825] | yes |
| all_tokens EP s1 | 12146 | -7.5372 | [-8.2855, -6.7593] | [-8.3957, -6.7673] | beside |
| cap1 PDMS s0 | 7669 | -1.5475 | [-2.5080, -0.4943] | [-2.4570, -0.5493] | yes |
| cap1 EP s0 | 7669 | -6.2835 | [-7.2352, -5.3448] | [-7.2764, -5.2767] | beside |
| cap1 PDMS s1 | 7669 | -1.1910 | [-2.0599, -0.2271] | [-2.1277, -0.1418] | yes |
| cap1 EP s1 | 7669 | -6.0152 | [-6.9270, -5.1186] | [-7.0508, -4.9859] | beside |
| cap2_any EP s0 | 223 | -6.1603 | [-10.4182, -2.4046] | [-11.0049, -1.7431] | beside |
| cap2_any EP s1 | 223 | -4.6135 | [-8.3046, -1.3352] | [-8.4673, -0.8830] | beside |
| cap2_left EP s0 | 64 | -8.4223 | [-17.1070, -1.4447] | [-18.2521, -1.5437] | beside |
| cap2_right EP s0 | 159 | -5.2498 | [-9.6577, -0.6455] | [-10.2220, -0.2811] | beside |
| cap2_right EP s1 | 159 | -5.6192 | [-10.3108, -0.8344] | [-10.7432, -0.5075] | beside |
| cap3_turn PDMS s0 | 2630 | -4.6667 | [-6.5130, -2.7246] | [-6.7104, -3.0788] | yes |
| cap3_turn EP s0 | 2630 | -12.3679 | [-14.1605, -10.3275] | [-14.1088, -10.7749] | beside |
| cap3_turn PDMS s1 | 2630 | -5.6356 | [-7.6718, -3.5110] | [-8.0707, -3.9013] | yes |
| cap3_turn EP s1 | 2630 | -12.9823 | [-14.9243, -10.8888] | [-14.9331, -11.3639] | beside |
| cap3_turn_left PDMS s0 | 1685 | -5.9607 | [-8.5412, -3.4410] | [-8.8066, -3.7449] | yes |
| cap3_turn_left EP s0 | 1685 | -12.5556 | [-14.8864, -10.2947] | [-15.0052, -10.5001] | beside |
| cap3_turn_left PDMS s1 | 1685 | -6.8929 | [-9.6151, -4.2783] | [-10.0745, -4.5076] | yes |
| cap3_turn_left EP s1 | 1685 | -13.3568 | [-15.9183, -10.8624] | [-16.1876, -11.3133] | beside |
| cap3_turn_right EP s0 | 945 | -12.0331 | [-14.9096, -8.9188] | [-14.3584, -9.4896] | beside |
| cap3_turn_right PDMS s1 | 945 | -3.3938 | [-6.1880, -0.4062] | [-5.6767, -1.1280] | beside |
| cap3_turn_right EP s1 | 945 | -12.3144 | [-15.4118, -9.0557] | [-14.5555, -9.6747] | beside |
| cap3_straight_through EP s0 | 3613 | -5.1721 | [-6.3745, -3.8552] | [-6.4393, -3.8967] | beside |
| cap3_straight_through EP s1 | 3613 | -5.1031 | [-6.1901, -3.8552] | [-6.4413, -3.6947] | beside |
| cap6_red DAC s0 | 1574 | -1.3342 | [-2.2924, -0.4102] | [-2.2934, -0.2990] | beside |
| cap6_red EP s0 | 1574 | -7.0716 | [-9.1131, -4.7844] | [-9.0505, -4.5696] | beside |
| cap6_red DAC s1 | 1574 | -1.4612 | [-2.4951, -0.5575] | [-2.3093, -0.5401] | beside |
| cap6_red EP s1 | 1574 | -7.4334 | [-9.4169, -5.2230] | [-9.4087, -4.9178] | beside |
| cap6_not_red EP s0 | 540 | -4.1412 | [-7.0307, -1.3208] | [-6.9655, -1.4668] | beside |
| cap6_not_red PDMS s1 | 540 | -3.0273 | [-6.2390, -0.1432] | [-5.8592, -0.4879] | beside |
| cap6_not_red EP s1 | 540 | -4.6648 | [-7.5626, -1.8597] | [-7.5333, -2.3365] | beside |
| cap5_a_steady PDMS s0 | 364 | -5.8424 | [-9.0756, -2.0232] | [-9.1440, -1.9445] | beside |
| cap5_a_steady TTC s0 | 364 | -4.3956 | [-7.5000, -0.9966] | [-7.1441, -1.1171] | beside |
| cap5_a_steady EP s0 | 364 | -11.6459 | [-16.0589, -6.8577] | [-15.9366, -6.7862] | beside |
| cap5_a_steady EP s1 | 364 | -12.0129 | [-17.8523, -5.6402] | [-17.2197, -5.6024] | beside |
| cap5_b_braking EP s0 | 762 | -5.1644 | [-7.8604, -1.8118] | [-7.9676, -1.5603] | beside |
| cap5_b_braking EP s1 | 762 | -4.3649 | [-7.3091, -1.0778] | [-7.2496, -0.9908] | beside |
| cap5_c_stopped_queue EP s0 | 1607 | -7.7669 | [-9.9409, -5.4095] | [-9.8867, -5.6020] | beside |
| cap5_c_stopped_queue DAC s1 | 1607 | -1.4935 | [-2.6818, -0.5151] | [-2.9067, -0.4667] | beside |
| cap5_c_stopped_queue EP s1 | 1607 | -8.1712 | [-10.2618, -5.9006] | [-10.4493, -5.7179] | beside |
| cap5_d_cut_in EP s0 | 2225 | -6.9004 | [-8.7023, -5.2162] | [-8.7923, -5.2970] | beside |
| cap5_d_cut_in EP s1 | 2225 | -7.3932 | [-9.1662, -5.7717] | [-9.3835, -5.6483] | beside |
| cap5_e_leaving PDMS s0 | 1143 | -2.9372 | [-4.5626, -1.3905] | [-4.6266, -1.1863] | yes |
| cap5_e_leaving TTC s0 | 1143 | -1.8373 | [-3.4576, -0.2804] | [-3.9777, +0.0000] | beside |
| cap5_e_leaving EP s0 | 1143 | -5.8087 | [-7.7183, -3.9939] | [-7.6415, -4.0796] | beside |
| cap5_e_leaving PDMS s1 | 1143 | -3.2116 | [-4.7696, -1.6894] | [-4.6252, -1.7284] | yes |
| cap5_e_leaving EP s1 | 1143 | -6.2654 | [-8.0797, -4.5098] | [-7.9994, -4.5431] | beside |

51 rows.


## B. The four metric families (R10-SCR minus A1X-C; paired episode-cluster bootstrap over 136 logs; positive error delta = worse)


### inference seed s0 (n tokens 12146, controls all_pass True)

| family | metric | delta | 95 % CI | separated |
|---|---|---|---|---|
| ADE | ade_m | +0.7829 | [+0.7396, +0.8272] | True |
| ADE | fde_m | +1.9438 | [+1.8248, +2.0662] | True |
| LONGITUDINAL | LON_speed_mae_mps | +0.4893 | [+0.4586, +0.5200] | True |
| LONGITUDINAL | LON_along_mae_m | +0.7463 | [+0.7009, +0.7942] | True |
| LONGITUDINAL | LON_accel_mae_mps2 | +0.2856 | [+0.2707, +0.3013] | True |
| LATERAL | LAT_cross_mae_m | +0.1486 | [+0.1320, +0.1643] | True |
| LATERAL | LAT_heading_mae_deg | +1.1045 | [+0.9803, +1.2326] | True |
| LATERAL | LAT_yaw_rate_mae_radps | +0.0225 | [+0.0204, +0.0245] | True |
| LATERAL | LAT_curvature_mae_1pm | +0.0084 | [+0.0076, +0.0091] | True |
| LATERAL | LAT_yaw_rate_mae_masked_radps | +0.0225 | [+0.0204, +0.0245] | True |
| TACTICAL | TAC_traj_lat_correct | -0.0731 | [-0.0837, -0.0617] | True |
| TACTICAL | TAC_traj_lon_correct | -0.1840 | [-0.2054, -0.1631] | True |

unavailable: {"strategic": {"status": "UNAVAILABLE", "n": 12146, "reason": "NavSim scores no strategic decision and the refcv8 NavSim bridge exports no strategic output; the PhysicalAI battery carries the strategic family"}, "longitudinal.distance_keeping": {"status": "UNAVAILABLE", "n": 12146, "reason": "no lead-agent track on the NavSim bridge (taniteval/adapters/navsim.py lead_block); a WORK ITEM, not a pass"}}

direction: "R10SCR_R8_LEGAL - A1XC_R8_LEGAL"

### inference seed s1 (n tokens 12146, controls all_pass True)

| family | metric | delta | 95 % CI | separated |
|---|---|---|---|---|
| ADE | ade_m | +0.7884 | [+0.7464, +0.8318] | True |
| ADE | fde_m | +1.9622 | [+1.8471, +2.0786] | True |
| LONGITUDINAL | LON_speed_mae_mps | +0.4926 | [+0.4633, +0.5218] | True |
| LONGITUDINAL | LON_along_mae_m | +0.7524 | [+0.7079, +0.7985] | True |
| LONGITUDINAL | LON_accel_mae_mps2 | +0.2872 | [+0.2729, +0.3016] | True |
| LATERAL | LAT_cross_mae_m | +0.1484 | [+0.1315, +0.1646] | True |
| LATERAL | LAT_heading_mae_deg | +1.1040 | [+0.9735, +1.2441] | True |
| LATERAL | LAT_yaw_rate_mae_radps | +0.0222 | [+0.0200, +0.0243] | True |
| LATERAL | LAT_curvature_mae_1pm | +0.0083 | [+0.0076, +0.0091] | True |
| LATERAL | LAT_yaw_rate_mae_masked_radps | +0.0222 | [+0.0200, +0.0243] | True |
| TACTICAL | TAC_traj_lat_correct | -0.0699 | [-0.0806, -0.0586] | True |
| TACTICAL | TAC_traj_lon_correct | -0.1866 | [-0.2087, -0.1655] | True |

unavailable: {"strategic": {"status": "UNAVAILABLE", "n": 12146, "reason": "NavSim scores no strategic decision and the refcv8 NavSim bridge exports no strategic output; the PhysicalAI battery carries the strategic family"}, "longitudinal.distance_keeping": {"status": "UNAVAILABLE", "n": 12146, "reason": "no lead-agent track on the NavSim bridge (taniteval/adapters/navsim.py lead_block); a WORK ITEM, not a pass"}}

direction: "R10SCR_R8_LEGAL_s1 - A1XC_R8_LEGAL_s1"

families: {"LONGITUDINAL": {"s0": {"LON_speed_mae_mps": {"delta": 0.4893, "lo": 0.4586, "hi": 0.52, "ci95": 0.0307, "p_delta_gt0": 1.0, "separated": true, "reducer": "mean", "n_windows": 12146, "n_episodes": 136, "n_boot": 2000, "estimator": "paired_episode_cluster_bootstrap", "n_dropped_nonfinite": 0}, "LON_along_mae_m": {"delta": 0.7463, "lo": 0.7009, "hi": 0.7942, "ci95": 0.0467, "p_delta_gt0": 1.0, "separated": true, "reducer": "mean", "n_windows": 12146, "n_episodes": 136, "n_boot": 2000, "estimator": "paired_episode_cluster_bootstrap", "n_dropped_nonfinite": 0}, "LON_accel_mae_mps2": {"delta": 0.2856, "lo": 0.2707, "hi": 0.3013, "ci95": 0.0153, "p_delta_gt0": 1.0, "separated": true, "reducer": "mean", "n_windows": 12146, "n_episodes": 136, "n_boot": 2000, "estimator": "paired_episode_cluster_b
