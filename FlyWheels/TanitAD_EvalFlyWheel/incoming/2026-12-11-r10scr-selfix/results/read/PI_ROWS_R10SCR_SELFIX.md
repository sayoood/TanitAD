# R10-SCR selector fix read: every separated-worse row (navtest, EMA 21,837, 2 inference seeds)

MEASURED. NAVSIM v1.1 PDMS x100, non-reactive OPEN loop (T1-family), B_POD; paired episode-cluster bootstrap, 136 logs (44 drives beside). One training seed. Comparator `attr` = the same weights ranked by A1X-C's blended key (84.11 / 84.08).

**Outcome: SELFIX-NONE.** Controls 19/19 PASS.

| arm | rule | PDMS s0 / s1 | mean D vs attr | outcome |
|---|---|---|---|---|
| sv | blended key + veto by the heads (NC or DAC < 0.5) | 84.13 / 84.08 | +0.006 | NULL |
| sp | heads' aggregate with geometric progress | 79.85 / 79.94 | -4.207 | ADVERSE |

## Arm sv: 0 separated-worse rows


## Arm sp: 109 separated-worse rows

| row | delta | CI (log) | n |
|---|---|---|---|
| sp minus attr, all tokens PDMS s0 | -4.2651 | [-5.1687, -3.363] | 12146 |
| sp minus attr, all tokens PDMS s1 | -4.1488 | [-5.0264, -3.2771] | 12146 |
| sp minus attr, all tokens NC s0 | -1.0086 | [-1.4326, -0.5896] | 12146 |
| sp minus attr, all tokens NC s1 | -1.2144 | [-1.7231, -0.7097] | 12146 |
| sp minus attr, all tokens DAC s0 | -2.7252 | [-3.4857, -2.0267] | 12146 |
| sp minus attr, all tokens DAC s1 | -2.544 | [-3.2188, -1.9395] | 12146 |
| sp minus attr, all tokens TTC s0 | -2.3382 | [-3.1792, -1.5226] | 12146 |
| sp minus attr, all tokens TTC s1 | -2.19 | [-3.0212, -1.4219] | 12146 |
| sp minus attr, all tokens EP s0 | -4.5156 | [-5.4256, -3.58] | 12146 |
| sp minus attr, all tokens EP s1 | -4.4911 | [-5.46, -3.5635] | 12146 |
| sp minus attr, all tokens C s0 | -0.1729 | [-0.2541, -0.0965] | 12146 |
| sp minus attr, all tokens C s1 | -0.1647 | [-0.2729, -0.0771] | 12146 |
| sp minus attr, all_tokens PDMS s0 | -4.2651 | [-5.1687, -3.363] | 12146 |
| sp minus attr, all_tokens NC s0 | -1.0086 | [-1.4326, -0.5896] | 12146 |
| sp minus attr, all_tokens DAC s0 | -2.7252 | [-3.4857, -2.0267] | 12146 |
| sp minus attr, all_tokens TTC s0 | -2.3382 | [-3.1792, -1.5226] | 12146 |
| sp minus attr, all_tokens EP s0 | -4.5156 | [-5.4256, -3.58] | 12146 |
| sp minus attr, all_tokens PDMS s1 | -4.1488 | [-5.0264, -3.2771] | 12146 |
| sp minus attr, all_tokens NC s1 | -1.2144 | [-1.7231, -0.7097] | 12146 |
| sp minus attr, all_tokens DAC s1 | -2.544 | [-3.2188, -1.9395] | 12146 |
| sp minus attr, all_tokens TTC s1 | -2.19 | [-3.0212, -1.4219] | 12146 |
| sp minus attr, all_tokens EP s1 | -4.4911 | [-5.46, -3.5635] | 12146 |
| sp minus attr, cap1 PDMS s0 | -4.2929 | [-5.2604, -3.3853] | 7669 |
| sp minus attr, cap1 NC s0 | -1.2714 | [-1.8054, -0.7494] | 7669 |
| sp minus attr, cap1 DAC s0 | -2.6861 | [-3.5429, -1.9397] | 7669 |
| sp minus attr, cap1 TTC s0 | -2.9469 | [-4.0295, -1.828] | 7669 |
| sp minus attr, cap1 EP s0 | -3.7649 | [-4.7655, -2.7789] | 7669 |
| sp minus attr, cap1 PDMS s1 | -4.1907 | [-5.1518, -3.248] | 7669 |
| sp minus attr, cap1 NC s1 | -1.6365 | [-2.2962, -0.9713] | 7669 |
| sp minus attr, cap1 DAC s1 | -2.4905 | [-3.283, -1.7565] | 7669 |
| sp minus attr, cap1 TTC s1 | -2.647 | [-3.6592, -1.6461] | 7669 |
| sp minus attr, cap1 EP s1 | -3.8789 | [-4.9503, -2.8653] | 7669 |
| sp minus attr, cap2_right PDMS s0 | -5.2523 | [-9.8548, -0.9281] | 159 |
| sp minus attr, cap2_right NC s0 | -3.7736 | [-6.8977, -0.8464] | 159 |
| sp minus attr, cap2_right TTC s0 | -6.9182 | [-13.9244, -0.649] | 159 |
| sp minus attr, cap3_turn PDMS s0 | -5.2778 | [-7.2354, -3.224] | 2630 |
| sp minus attr, cap3_turn DAC s0 | -3.0418 | [-5.1353, -0.8337] | 2630 |
| sp minus attr, cap3_turn TTC s0 | -2.0532 | [-3.6597, -0.5591] | 2630 |
| sp minus attr, cap3_turn EP s0 | -7.3597 | [-9.1661, -5.4037] | 2630 |
| sp minus attr, cap3_turn PDMS s1 | -5.7763 | [-7.6134, -3.8532] | 2630 |
| sp minus attr, cap3_turn DAC s1 | -3.4601 | [-5.364, -1.3865] | 2630 |
| sp minus attr, cap3_turn TTC s1 | -1.9772 | [-3.4966, -0.5295] | 2630 |
| sp minus attr, cap3_turn EP s1 | -7.8296 | [-9.4637, -6.0432] | 2630 |
| sp minus attr, cap3_turn_left PDMS s0 | -6.3776 | [-8.5439, -4.1355] | 1685 |
| sp minus attr, cap3_turn_left DAC s0 | -5.1039 | [-7.4726, -2.6065] | 1685 |
| sp minus attr, cap3_turn_left TTC s0 | -2.0772 | [-4.049, -0.3688] | 1685 |
| sp minus attr, cap3_turn_left EP s0 | -7.1178 | [-9.055, -5.0029] | 1685 |
| sp minus attr, cap3_turn_left PDMS s1 | -6.8156 | [-8.9378, -4.7936] | 1685 |
| sp minus attr, cap3_turn_left NC s1 | -1.2166 | [-2.22, -0.4197] | 1685 |
| sp minus attr, cap3_turn_left DAC s1 | -5.4006 | [-7.6396, -3.2236] | 1685 |
| sp minus attr, cap3_turn_left TTC s1 | -2.1365 | [-3.9046, -0.4149] | 1685 |
| sp minus attr, cap3_turn_left EP s1 | -7.5211 | [-9.5273, -5.4779] | 1685 |
| sp minus attr, cap3_turn_right PDMS s0 | -3.3169 | [-6.1525, -0.1411] | 945 |
| sp minus attr, cap3_turn_right EP s0 | -7.7911 | [-10.6413, -4.6374] | 945 |
| sp minus attr, cap3_turn_right PDMS s1 | -3.9231 | [-6.7199, -0.7932] | 945 |
| sp minus attr, cap3_turn_right EP s1 | -8.3796 | [-11.1144, -5.5352] | 945 |
| sp minus attr, cap3_straight_through PDMS s0 | -2.8707 | [-4.0083, -1.6779] | 3613 |
| sp minus attr, cap3_straight_through NC s0 | -0.9272 | [-1.6584, -0.1312] | 3613 |
| sp minus attr, cap3_straight_through DAC s0 | -1.9098 | [-2.8206, -1.0694] | 3613 |
| sp minus attr, cap3_straight_through TTC s0 | -2.7955 | [-4.209, -1.3328] | 3613 |
| sp minus attr, cap3_straight_through EP s0 | -1.8693 | [-3.1797, -0.5606] | 3613 |
| sp minus attr, cap3_straight_through PDMS s1 | -2.8962 | [-4.1604, -1.7476] | 3613 |
| sp minus attr, cap3_straight_through NC s1 | -1.0933 | [-1.9427, -0.1853] | 3613 |
| sp minus attr, cap3_straight_through DAC s1 | -1.8544 | [-2.8662, -0.9555] | 3613 |
| sp minus attr, cap3_straight_through TTC s1 | -2.3526 | [-3.554, -1.1781] | 3613 |
| sp minus attr, cap3_straight_through EP s1 | -2.0707 | [-3.4985, -0.6863] | 3613 |
| sp minus attr, cap6_red PDMS s0 | -3.3462 | [-5.2687, -1.5691] | 1574 |
| sp minus attr, cap6_red DAC s0 | -2.859 | [-4.5279, -1.3404] | 1574 |
| sp minus attr, cap6_red EP s0 | -6.0294 | [-7.9716, -4.233] | 1574 |
| sp minus attr, cap6_red PDMS s1 | -4.3613 | [-6.5215, -2.3908] | 1574 |
| sp minus attr, cap6_red DAC s1 | -3.0496 | [-4.7933, -1.5881] | 1574 |
| sp minus attr, cap6_red EP s1 | -6.6503 | [-8.9754, -4.5861] | 1574 |
| sp minus attr, cap6_not_red TTC s0 | -5.5556 | [-9.3698, -1.6868] | 540 |
| sp minus attr, cap6_not_red PDMS s1 | -4.3197 | [-7.4884, -1.3168] | 540 |
| sp minus attr, cap6_not_red NC s1 | -2.8704 | [-5.5877, -0.3689] | 540 |
| sp minus attr, cap6_not_red TTC s1 | -6.2963 | [-10.1322, -2.5223] | 540 |
| sp minus attr, cap5_a_steady PDMS s0 | -9.8043 | [-13.8636, -5.1101] | 364 |
| sp minus attr, cap5_a_steady NC s0 | -5.0824 | [-7.8029, -1.9815] | 364 |
| sp minus attr, cap5_a_steady TTC s0 | -13.1868 | [-18.0095, -7.2464] | 364 |
| sp minus attr, cap5_a_steady EP s0 | -7.8994 | [-11.9521, -3.4579] | 364 |
| sp minus attr, cap5_a_steady PDMS s1 | -7.3457 | [-10.5321, -3.5516] | 364 |
| sp minus attr, cap5_a_steady NC s1 | -3.8462 | [-5.8826, -1.8955] | 364 |
| sp minus attr, cap5_a_steady TTC s1 | -9.3407 | [-13.2354, -5.4792] | 364 |
| sp minus attr, cap5_a_steady EP s1 | -6.9088 | [-10.029, -2.9472] | 364 |
| sp minus attr, cap5_b_braking EP s0 | -3.2125 | [-5.9851, -0.7957] | 762 |
| sp minus attr, cap5_b_braking PDMS s1 | -3.1596 | [-6.3224, -0.0518] | 762 |
| sp minus attr, cap5_b_braking DAC s1 | -1.9685 | [-3.5913, -0.3439] | 762 |
| sp minus attr, cap5_b_braking EP s1 | -4.5474 | [-7.3937, -1.5767] | 762 |
| sp minus attr, cap5_c_stopped_queue PDMS s0 | -2.9291 | [-4.7877, -1.2144] | 1607 |
| sp minus attr, cap5_c_stopped_queue DAC s0 | -2.178 | [-3.5753, -0.9648] | 1607 |
| sp minus attr, cap5_c_stopped_queue EP s0 | -4.4824 | [-6.4849, -2.6285] | 1607 |
| sp minus attr, cap5_c_stopped_queue PDMS s1 | -3.5825 | [-5.5529, -1.6452] | 1607 |
| sp minus attr, cap5_c_stopped_queue DAC s1 | -2.8625 | [-4.2524, -1.6806] | 1607 |
| sp minus attr, cap5_c_stopped_queue EP s1 | -5.2505 | [-7.4396, -3.2329] | 1607 |
| sp minus attr, cap5_d_cut_in PDMS s0 | -2.3816 | [-3.807, -1.0354] | 2225 |
| sp minus attr, cap5_d_cut_in EP s0 | -4.7517 | [-6.2324, -3.2555] | 2225 |
| sp minus attr, cap5_d_cut_in PDMS s1 | -2.8954 | [-4.4789, -1.3765] | 2225 |
| sp minus attr, cap5_d_cut_in DAC s1 | -1.8427 | [-2.9894, -0.5862] | 2225 |
| sp minus attr, cap5_d_cut_in EP s1 | -5.2108 | [-6.8686, -3.503] | 2225 |
| sp minus attr, cap5_e_leaving PDMS s0 | -4.0989 | [-6.0165, -2.2129] | 1143 |
| sp minus attr, cap5_e_leaving NC s0 | -1.3561 | [-2.3914, -0.3897] | 1143 |
| sp minus attr, cap5_e_leaving DAC s0 | -1.6623 | [-3.1397, -0.1769] | 1143 |
| sp minus attr, cap5_e_leaving TTC s0 | -4.4619 | [-6.4239, -2.3971] | 1143 |
| sp minus attr, cap5_e_leaving EP s0 | -3.0532 | [-4.8815, -1.1439] | 1143 |
| sp minus attr, cap5_e_leaving PDMS s1 | -4.1246 | [-5.8503, -2.4917] | 1143 |
| sp minus attr, cap5_e_leaving NC s1 | -1.5748 | [-2.5318, -0.7073] | 1143 |
| sp minus attr, cap5_e_leaving DAC s1 | -1.4873 | [-3.0553, -0.0944] | 1143 |
| sp minus attr, cap5_e_leaving TTC s1 | -4.6369 | [-6.2293, -2.9196] | 1143 |
| sp minus attr, cap5_e_leaving EP s1 | -2.6609 | [-4.218, -1.0915] | 1143 |

## Arm sv, metric families vs attr: 14 separated-worse rows (errors in metres, m/s, degrees; `correct` = share of scenes)

| seed | family | metric | delta | CI (log) |
|---|---|---|---|---|
| s0 | ADE | ade_m | +0.0006 | [0.0001, 0.0011] |
| s0 | ADE | fde_m | +0.00132 | [3e-05, 0.00272] |
| s0 | LATERAL | LAT_cross_mae_m | +0.0007 | [0.0001, 0.0014] |
| s0 | LATERAL | LAT_heading_mae_deg | +0.0098 | [0.0013, 0.0202] |
| s0 | LATERAL | LAT_yaw_rate_mae_radps | +8e-05 | [1e-05, 0.00019] |
| s0 | LATERAL | LAT_yaw_rate_mae_masked_radps | +8e-05 | [1e-05, 0.00019] |
| s1 | ADE | ade_m | +0.0009 | [0.0003, 0.0016] |
| s1 | ADE | fde_m | +0.0021 | [0.0008, 0.0038] |
| s1 | LONGITUDINAL | LON_accel_mae_mps2 | +0.000144 | [5e-06, 0.000334] |
| s1 | LATERAL | LAT_cross_mae_m | +0.001 | [0.0003, 0.0019] |
| s1 | LATERAL | LAT_heading_mae_deg | +0.0109 | [0.0025, 0.0214] |
| s1 | LATERAL | LAT_yaw_rate_mae_radps | +9e-05 | [2e-05, 0.00018] |
| s1 | LATERAL | LAT_curvature_mae_1pm | +2.3e-05 | [2e-06, 5.2e-05] |
| s1 | LATERAL | LAT_yaw_rate_mae_masked_radps | +9e-05 | [2e-05, 0.00018] |

## Arm sp, metric families vs attr: 24 separated-worse rows (errors in metres, m/s, degrees; `correct` = share of scenes)

| seed | family | metric | delta | CI (log) |
|---|---|---|---|---|
| s0 | ADE | ade_m | +0.5048 | [0.4796, 0.5283] |
| s0 | ADE | fde_m | +1.2388 | [1.1691, 1.3063] |
| s0 | LONGITUDINAL | LON_speed_mae_mps | +0.3 | [0.2846, 0.315] |
| s0 | LONGITUDINAL | LON_along_mae_m | +0.453 | [0.4302, 0.4751] |
| s0 | LONGITUDINAL | LON_accel_mae_mps2 | +0.2029 | [0.195, 0.2108] |
| s0 | LATERAL | LAT_cross_mae_m | +0.1426 | [0.1275, 0.1566] |
| s0 | LATERAL | LAT_heading_mae_deg | +1.1455 | [1.0193, 1.2742] |
| s0 | LATERAL | LAT_yaw_rate_mae_radps | +0.0214 | [0.0196, 0.0232] |
| s0 | LATERAL | LAT_curvature_mae_1pm | +0.0076 | [0.0069, 0.0083] |
| s0 | LATERAL | LAT_yaw_rate_mae_masked_radps | +0.0214 | [0.0196, 0.0232] |
| s0 | TACTICAL | TAC_traj_lat_correct | -0.0632 | [-0.0719, -0.0541] |
| s0 | TACTICAL | TAC_traj_lon_correct | -0.1427 | [-0.1602, -0.1269] |
| s1 | ADE | ade_m | +0.5079 | [0.4823, 0.5307] |
| s1 | ADE | fde_m | +1.2444 | [1.1766, 1.3073] |
| s1 | LONGITUDINAL | LON_speed_mae_mps | +0.2996 | [0.2843, 0.3134] |
| s1 | LONGITUDINAL | LON_along_mae_m | +0.4576 | [0.4346, 0.4789] |
| s1 | LONGITUDINAL | LON_accel_mae_mps2 | +0.2029 | [0.1955, 0.2099] |
| s1 | LATERAL | LAT_cross_mae_m | +0.1434 | [0.1272, 0.1577] |
| s1 | LATERAL | LAT_heading_mae_deg | +1.1736 | [1.0552, 1.2913] |
| s1 | LATERAL | LAT_yaw_rate_mae_radps | +0.0218 | [0.02, 0.0235] |
| s1 | LATERAL | LAT_curvature_mae_1pm | +0.0077 | [0.0071, 0.0084] |
| s1 | LATERAL | LAT_yaw_rate_mae_masked_radps | +0.0218 | [0.02, 0.0235] |
| s1 | TACTICAL | TAC_traj_lat_correct | -0.0688 | [-0.0767, -0.0608] |
| s1 | TACTICAL | TAC_traj_lon_correct | -0.1428 | [-0.1594, -0.127] |
