# READ_ACFAM -- four families, bar 3 of ADD185 on box 2 + the AM2 machine check (one base, RH_s0)

TIER: T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged camera frames; the lead does not react); never driving performance

B 2000; seeds (bases) pooled: [0]; module sha256 0a4408b1f6abbc9c

## ADD185 bar 3: **{'V2DB-C0R0B': 'FAIL', 'V2DBb-C0R0Bb': 'PASS'}**
* V2DB-C0R0B (named arm V2DB_s0 against C0R0B_s0 (box 2, seed 0; bar 3 of ACTCONS-V2D)): FAIL; separated-worse cells (2): STRATEGIC:pos_50m_tick3, STRATEGIC:pos_80m_tick3; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* V2DBb-C0R0Bb (seed replicate V2DBb_s0 against C0R0Bb_s0 (box 2, fine-tune seed 100; bar 3 of ACTCONS-V2D)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* FLOOR C0R0Bb-C0R0B (beside (the AM2 floor pair: fine-tune seed 100 minus seed 0 of the C0 recipe, both trained on box 2)): FAIL; separated-worse cells (2): STRATEGIC:pos_30m_tick3, STRATEGIC:pos_50m_tick3; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* MACH C0R0B-C0R0 (AM2 machine check, beside: box-2 C0R0B_s0 minus pod C0R0_s0 (decides no name)): FAIL; separated-worse cells (3): LONGITUDINAL:along_mae_m, LONGITUDINAL:speed_mae_mps, TACTICAL:ade_tac_m; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* MACH C0R0Bb-C0R0b (AM2 machine check, beside: box-2 C0R0Bb_s0 minus pod C0R0b_s0 (decides no name)): FAIL; separated-worse cells (2): STRATEGIC:pos_30m_tick3, STRATEGIC:pos_50m_tick3; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* MACH V2TB-V2T (AM2 machine check, beside: box-2 V2TB_s0 minus pod V2T_s0 (decides no name)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* V2DB-V2TB (beside: V2DB_s0 minus V2TB_s0, both box 2 (the dose's own effect; decides no name)): FAIL; separated-worse cells (1): LATERAL:yaw_rate_mae_degps; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* V2DB-U2D10 (beside: V2DB_s0 (box 2) minus ADD182's U2D10_s0 (pod; cross-machine, see the machine check; decides no name)): FAIL; separated-worse cells (1): LATERAL:yaw_rate_mae_degps; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}

## Cells (D, 95% interval, floor C0R0Bb-C0R0B D)

### V2DB-C0R0B
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0066 | [-0.0117, -0.0016] | INSIDE-SPREAD |  | -0.0380 |
| LONGITUDINAL:along_mae_m | -0.0054 | [-0.0148, 0.0044] | OPEN |  | -0.0631 |
| LATERAL:cross_mae_m | -0.0031 | [-0.0124, 0.0062] | OPEN |  | 0.0091 |
| LATERAL:heading_mae_deg | 0.0036 | [-0.0484, 0.0556] | OPEN |  | 0.1602 |
| LATERAL:curvature_mae_1pm | 0.0004 | [-0.0041, 0.0051] | OPEN |  | 0.0044 |
| LATERAL:yaw_rate_mae_degps | -0.0033 | [-0.1344, 0.1271] | OPEN |  | -0.0873 |
| TACTICAL:lon_err_rate | -0.0004 | [-0.0079, 0.0067] | OPEN |  | -0.0096 |
| TACTICAL:lat_err_rate | -0.0033 | [-0.0096, 0.0025] | OPEN |  | 0.0025 |
| TACTICAL:joint_err_rate | 0.0013 | [-0.0046, 0.0075] | OPEN |  | 0.0025 |
| TACTICAL:ade_tac_m | -0.0112 | [-0.0273, 0.0056] | OPEN |  | -0.0682 |
| STRATEGIC:pos_30m_tick3 | 0.0793 | [-0.0056, 0.1694] | NOT-SEPARATED |  | 0.2389 |
| STRATEGIC:pos_50m_tick3 | 0.2135 | [0.0215, 0.4084] | WORSE | YES | 0.4415 |
| STRATEGIC:pos_80m_tick3 | 0.4962 | [0.0747, 0.9285] | WORSE | YES | 0.5787 |

### V2DBb-C0R0Bb
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0012 | [-0.0075, 0.0050] | OPEN |  | -0.0380 |
| LONGITUDINAL:along_mae_m | -0.0028 | [-0.0159, 0.0111] | OPEN |  | -0.0631 |
| LATERAL:cross_mae_m | 0.0071 | [-0.0057, 0.0209] | OPEN |  | 0.0091 |
| LATERAL:heading_mae_deg | 0.0024 | [-0.0544, 0.0603] | OPEN |  | 0.1602 |
| LATERAL:curvature_mae_1pm | -0.0045 | [-0.0090, -0.0001] | INSIDE-SPREAD |  | 0.0044 |
| LATERAL:yaw_rate_mae_degps | -0.1667 | [-0.3660, 0.0105] | OPEN |  | -0.0873 |
| TACTICAL:lon_err_rate | 0.0021 | [-0.0046, 0.0088] | OPEN |  | -0.0096 |
| TACTICAL:lat_err_rate | 0.0038 | [-0.0029, 0.0108] | OPEN |  | 0.0025 |
| TACTICAL:joint_err_rate | 0.0033 | [-0.0033, 0.0100] | OPEN |  | 0.0025 |
| TACTICAL:ade_tac_m | 0.0056 | [-0.0188, 0.0318] | OPEN |  | -0.0682 |
| STRATEGIC:pos_30m_tick3 | -0.1012 | [-0.2063, -0.0017] | BETTER |  | 0.2389 |
| STRATEGIC:pos_50m_tick3 | -0.2115 | [-0.4185, -0.0299] | BETTER |  | 0.4415 |
| STRATEGIC:pos_80m_tick3 | -0.4277 | [-0.8430, -0.0711] | BETTER |  | 0.5787 |

### FLOOR C0R0Bb-C0R0B
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0380 | [-0.0586, -0.0189] | INSIDE-SPREAD |  | -0.0380 |
| LONGITUDINAL:along_mae_m | -0.0631 | [-0.1028, -0.0261] | INSIDE-SPREAD |  | -0.0631 |
| LATERAL:cross_mae_m | 0.0091 | [-0.0096, 0.0285] | OPEN |  | 0.0091 |
| LATERAL:heading_mae_deg | 0.1602 | [-0.0469, 0.4748] | OPEN |  | 0.1602 |
| LATERAL:curvature_mae_1pm | 0.0044 | [-0.0038, 0.0134] | OPEN |  | 0.0044 |
| LATERAL:yaw_rate_mae_degps | -0.0873 | [-0.3844, 0.2041] | OPEN |  | -0.0873 |
| TACTICAL:lon_err_rate | -0.0096 | [-0.0258, 0.0067] | OPEN |  | -0.0096 |
| TACTICAL:lat_err_rate | 0.0025 | [-0.0100, 0.0146] | OPEN |  | 0.0025 |
| TACTICAL:joint_err_rate | 0.0025 | [-0.0138, 0.0179] | OPEN |  | 0.0025 |
| TACTICAL:ade_tac_m | -0.0682 | [-0.1234, -0.0152] | INSIDE-SPREAD |  | -0.0682 |
| STRATEGIC:pos_30m_tick3 | 0.2389 | [0.0561, 0.4233] | WORSE | YES | 0.2389 |
| STRATEGIC:pos_50m_tick3 | 0.4415 | [0.1037, 0.7845] | WORSE | YES | 0.4415 |
| STRATEGIC:pos_80m_tick3 | 0.5787 | [-0.0040, 1.2041] | NOT-SEPARATED |  | 0.5787 |

### MACH C0R0B-C0R0
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0102 | [0.0046, 0.0159] | INSIDE-SPREAD | YES | -0.0380 |
| LONGITUDINAL:along_mae_m | 0.0120 | [0.0017, 0.0223] | INSIDE-SPREAD | YES | -0.0631 |
| LATERAL:cross_mae_m | 0.0081 | [-0.0037, 0.0217] | OPEN |  | 0.0091 |
| LATERAL:heading_mae_deg | 0.0140 | [-0.0329, 0.0649] | OPEN |  | 0.1602 |
| LATERAL:curvature_mae_1pm | 0.0020 | [-0.0017, 0.0066] | OPEN |  | 0.0044 |
| LATERAL:yaw_rate_mae_degps | 0.1142 | [-0.0017, 0.2725] | OPEN |  | -0.0873 |
| TACTICAL:lon_err_rate | 0.0025 | [-0.0050, 0.0100] | OPEN |  | -0.0096 |
| TACTICAL:lat_err_rate | 0.0008 | [-0.0042, 0.0058] | OPEN |  | 0.0025 |
| TACTICAL:joint_err_rate | -0.0013 | [-0.0075, 0.0054] | OPEN |  | 0.0025 |
| TACTICAL:ade_tac_m | 0.0237 | [0.0053, 0.0425] | INSIDE-SPREAD | YES | -0.0682 |
| STRATEGIC:pos_30m_tick3 | -0.1732 | [-0.2877, -0.0660] | BETTER |  | 0.2389 |
| STRATEGIC:pos_50m_tick3 | -0.2901 | [-0.4999, -0.0884] | BETTER |  | 0.4415 |
| STRATEGIC:pos_80m_tick3 | -0.5250 | [-0.8918, -0.1551] | BETTER |  | 0.5787 |

### MACH C0R0Bb-C0R0b
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0380 | [-0.0586, -0.0189] | INSIDE-SPREAD |  | -0.0380 |
| LONGITUDINAL:along_mae_m | -0.0631 | [-0.1028, -0.0261] | INSIDE-SPREAD |  | -0.0631 |
| LATERAL:cross_mae_m | 0.0091 | [-0.0096, 0.0285] | OPEN |  | 0.0091 |
| LATERAL:heading_mae_deg | 0.1602 | [-0.0469, 0.4748] | OPEN |  | 0.1602 |
| LATERAL:curvature_mae_1pm | 0.0044 | [-0.0038, 0.0134] | OPEN |  | 0.0044 |
| LATERAL:yaw_rate_mae_degps | -0.0873 | [-0.3844, 0.2041] | OPEN |  | -0.0873 |
| TACTICAL:lon_err_rate | -0.0096 | [-0.0258, 0.0067] | OPEN |  | -0.0096 |
| TACTICAL:lat_err_rate | 0.0025 | [-0.0100, 0.0146] | OPEN |  | 0.0025 |
| TACTICAL:joint_err_rate | 0.0025 | [-0.0138, 0.0179] | OPEN |  | 0.0025 |
| TACTICAL:ade_tac_m | -0.0682 | [-0.1234, -0.0152] | INSIDE-SPREAD |  | -0.0682 |
| STRATEGIC:pos_30m_tick3 | 0.2389 | [0.0561, 0.4233] | WORSE | YES | 0.2389 |
| STRATEGIC:pos_50m_tick3 | 0.4415 | [0.1037, 0.7845] | WORSE | YES | 0.4415 |
| STRATEGIC:pos_80m_tick3 | 0.5787 | [-0.0040, 1.2041] | NOT-SEPARATED |  | 0.5787 |

### MACH V2TB-V2T
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0028 | [-0.0078, 0.0018] | OPEN |  | -0.0380 |
| LONGITUDINAL:along_mae_m | -0.0107 | [-0.0210, -0.0004] | INSIDE-SPREAD |  | -0.0631 |
| LATERAL:cross_mae_m | -0.0099 | [-0.0210, 0.0003] | OPEN |  | 0.0091 |
| LATERAL:heading_mae_deg | -0.0082 | [-0.0686, 0.0623] | OPEN |  | 0.1602 |
| LATERAL:curvature_mae_1pm | 0.0031 | [-0.0002, 0.0073] | OPEN |  | 0.0044 |
| LATERAL:yaw_rate_mae_degps | 0.0868 | [-0.0465, 0.2450] | OPEN |  | -0.0873 |
| TACTICAL:lon_err_rate | 0.0000 | [-0.0058, 0.0054] | OPEN |  | -0.0096 |
| TACTICAL:lat_err_rate | -0.0046 | [-0.0100, 0.0004] | OPEN |  | 0.0025 |
| TACTICAL:joint_err_rate | -0.0021 | [-0.0083, 0.0042] | OPEN |  | 0.0025 |
| TACTICAL:ade_tac_m | -0.0240 | [-0.0432, -0.0065] | INSIDE-SPREAD |  | -0.0682 |
| STRATEGIC:pos_30m_tick3 | 0.0682 | [-0.0277, 0.1698] | NOT-SEPARATED |  | 0.2389 |
| STRATEGIC:pos_50m_tick3 | 0.1018 | [-0.0671, 0.2917] | NOT-SEPARATED |  | 0.4415 |
| STRATEGIC:pos_80m_tick3 | 0.2044 | [-0.1354, 0.5832] | NOT-SEPARATED |  | 0.5787 |

### V2DB-V2TB
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0038 | [-0.0008, 0.0086] | OPEN |  | -0.0380 |
| LONGITUDINAL:along_mae_m | 0.0073 | [-0.0022, 0.0170] | OPEN |  | -0.0631 |
| LATERAL:cross_mae_m | 0.0056 | [-0.0047, 0.0172] | OPEN |  | 0.0091 |
| LATERAL:heading_mae_deg | 0.0251 | [-0.0781, 0.0988] | OPEN |  | 0.1602 |
| LATERAL:curvature_mae_1pm | 0.0015 | [-0.0013, 0.0040] | OPEN |  | 0.0044 |
| LATERAL:yaw_rate_mae_degps | 0.1196 | [0.0173, 0.2214] | INSIDE-SPREAD | YES | -0.0873 |
| TACTICAL:lon_err_rate | 0.0042 | [-0.0013, 0.0096] | OPEN |  | -0.0096 |
| TACTICAL:lat_err_rate | 0.0033 | [-0.0013, 0.0083] | OPEN |  | 0.0025 |
| TACTICAL:joint_err_rate | 0.0042 | [-0.0017, 0.0104] | OPEN |  | 0.0025 |
| TACTICAL:ade_tac_m | 0.0168 | [-0.0010, 0.0359] | OPEN |  | -0.0682 |
| STRATEGIC:pos_30m_tick3 | 0.0044 | [-0.1039, 0.1198] | NOT-SEPARATED |  | 0.2389 |
| STRATEGIC:pos_50m_tick3 | 0.1012 | [-0.0981, 0.3031] | NOT-SEPARATED |  | 0.4415 |
| STRATEGIC:pos_80m_tick3 | 0.2169 | [-0.1579, 0.5654] | NOT-SEPARATED |  | 0.5787 |

### V2DB-U2D10
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0001 | [-0.0040, 0.0037] | OPEN |  | -0.0380 |
| LONGITUDINAL:along_mae_m | -0.0034 | [-0.0128, 0.0053] | OPEN |  | -0.0631 |
| LATERAL:cross_mae_m | -0.0073 | [-0.0164, 0.0016] | OPEN |  | 0.0091 |
| LATERAL:heading_mae_deg | -0.0037 | [-0.0394, 0.0358] | OPEN |  | 0.1602 |
| LATERAL:curvature_mae_1pm | 0.0027 | [-0.0002, 0.0061] | OPEN |  | 0.0044 |
| LATERAL:yaw_rate_mae_degps | 0.1135 | [0.0093, 0.2324] | INSIDE-SPREAD | YES | -0.0873 |
| TACTICAL:lon_err_rate | 0.0050 | [0.0000, 0.0100] | OPEN |  | -0.0096 |
| TACTICAL:lat_err_rate | -0.0017 | [-0.0063, 0.0029] | OPEN |  | 0.0025 |
| TACTICAL:joint_err_rate | 0.0013 | [-0.0042, 0.0067] | OPEN |  | 0.0025 |
| TACTICAL:ade_tac_m | -0.0097 | [-0.0263, 0.0054] | OPEN |  | -0.0682 |
| STRATEGIC:pos_30m_tick3 | -0.0700 | [-0.1608, 0.0212] | NOT-SEPARATED |  | 0.2389 |
| STRATEGIC:pos_50m_tick3 | -0.0538 | [-0.2239, 0.1077] | NOT-SEPARATED |  | 0.4415 |
| STRATEGIC:pos_80m_tick3 | 0.1385 | [-0.1922, 0.4761] | NOT-SEPARATED |  | 0.5787 |

## Not read

## Gaps
* headway / time-gap (LONGITUDINAL distance keeping) is read by headway_read_r2.py (run_assemble_b2.sh) and carried beside by assemble_b2.py; this file carries the family cell tables of bar 3
