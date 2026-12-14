# READ_ACFAM -- four families, bar 3 of ADD186 on box 2 (one base, RH_s0)

TIER: T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged camera frames; the lead does not react); never driving performance

B 2000; seeds (bases) pooled: [0]; module sha256 0a4408b1f6abbc9c

## ADD186 bar 3: **{'V2E-C0R0B': 'PASS', 'V2Eb-C0R0Bb': 'PASS', 'V2F-C0R0B': 'FAIL', 'V2Fb-C0R0Bb': 'PASS'}**
* V2E-C0R0B (dose E (x9) seed 0: V2E_s0 against C0R0B_s0 (ADD185, box 2; bar 3 of the dose)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* V2Eb-C0R0Bb (dose E (x9) seed 100: V2Eb_s0 against C0R0Bb_s0 (ADD185, box 2; bar 3 of the dose)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* V2F-C0R0B (dose F (x3 sqrt(3)) seed 0: V2F_s0 against C0R0B_s0 (ADD185, box 2; bar 3 of the dose)): FAIL; separated-worse cells (3): STRATEGIC:pos_30m_tick3, STRATEGIC:pos_50m_tick3, STRATEGIC:pos_80m_tick3; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* V2Fb-C0R0Bb (dose F (x3 sqrt(3)) seed 100: V2Fb_s0 against C0R0Bb_s0 (ADD185, box 2; bar 3 of the dose)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* FLOOR C0R0Bb-C0R0B (beside (the cost floor pair: fine-tune seed 100 minus seed 0 of the C0 recipe, ADD185 controls, both trained on box 2)): FAIL; separated-worse cells (2): STRATEGIC:pos_30m_tick3, STRATEGIC:pos_50m_tick3; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}

## Cells (D, 95% interval, floor C0R0Bb-C0R0B D)

### V2E-C0R0B
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0083 | [-0.0135, -0.0031] | INSIDE-SPREAD |  | -0.0380 |
| LONGITUDINAL:along_mae_m | -0.0124 | [-0.0229, -0.0018] | INSIDE-SPREAD |  | -0.0631 |
| LATERAL:cross_mae_m | -0.0023 | [-0.0096, 0.0056] | OPEN |  | 0.0091 |
| LATERAL:heading_mae_deg | -0.0486 | [-0.1321, 0.0201] | OPEN |  | 0.1602 |
| LATERAL:curvature_mae_1pm | -0.0036 | [-0.0097, 0.0016] | OPEN |  | 0.0044 |
| LATERAL:yaw_rate_mae_degps | -0.1981 | [-0.4527, 0.0149] | OPEN |  | -0.0873 |
| TACTICAL:lon_err_rate | -0.0025 | [-0.0092, 0.0037] | OPEN |  | -0.0096 |
| TACTICAL:lat_err_rate | -0.0021 | [-0.0071, 0.0029] | OPEN |  | 0.0025 |
| TACTICAL:joint_err_rate | 0.0000 | [-0.0054, 0.0054] | OPEN |  | 0.0025 |
| TACTICAL:ade_tac_m | -0.0173 | [-0.0337, -0.0009] | INSIDE-SPREAD |  | -0.0682 |
| STRATEGIC:pos_30m_tick3 | 0.0629 | [-0.0136, 0.1449] | NOT-SEPARATED |  | 0.2389 |
| STRATEGIC:pos_50m_tick3 | 0.0948 | [-0.0478, 0.2476] | NOT-SEPARATED |  | 0.4415 |
| STRATEGIC:pos_80m_tick3 | 0.0067 | [-0.2565, 0.2802] | NOT-SEPARATED |  | 0.5787 |

### V2Eb-C0R0Bb
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0031 | [-0.0091, 0.0027] | OPEN |  | -0.0380 |
| LONGITUDINAL:along_mae_m | -0.0016 | [-0.0140, 0.0110] | OPEN |  | -0.0631 |
| LATERAL:cross_mae_m | 0.0041 | [-0.0062, 0.0144] | OPEN |  | 0.0091 |
| LATERAL:heading_mae_deg | 0.0007 | [-0.0504, 0.0543] | OPEN |  | 0.1602 |
| LATERAL:curvature_mae_1pm | -0.0023 | [-0.0058, 0.0011] | OPEN |  | 0.0044 |
| LATERAL:yaw_rate_mae_degps | -0.0679 | [-0.2123, 0.0686] | OPEN |  | -0.0873 |
| TACTICAL:lon_err_rate | -0.0029 | [-0.0146, 0.0071] | OPEN |  | -0.0096 |
| TACTICAL:lat_err_rate | 0.0021 | [-0.0042, 0.0092] | OPEN |  | 0.0025 |
| TACTICAL:joint_err_rate | -0.0025 | [-0.0133, 0.0067] | OPEN |  | 0.0025 |
| TACTICAL:ade_tac_m | 0.0005 | [-0.0197, 0.0210] | OPEN |  | -0.0682 |
| STRATEGIC:pos_30m_tick3 | 0.0035 | [-0.0896, 0.0990] | NOT-SEPARATED |  | 0.2389 |
| STRATEGIC:pos_50m_tick3 | -0.0157 | [-0.1981, 0.1686] | NOT-SEPARATED |  | 0.4415 |
| STRATEGIC:pos_80m_tick3 | -0.0819 | [-0.4461, 0.2694] | NOT-SEPARATED |  | 0.5787 |

### V2F-C0R0B
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0118 | [-0.0184, -0.0059] | INSIDE-SPREAD |  | -0.0380 |
| LONGITUDINAL:along_mae_m | -0.0082 | [-0.0200, 0.0048] | OPEN |  | -0.0631 |
| LATERAL:cross_mae_m | -0.0033 | [-0.0144, 0.0070] | OPEN |  | 0.0091 |
| LATERAL:heading_mae_deg | -0.0043 | [-0.0577, 0.0487] | OPEN |  | 0.1602 |
| LATERAL:curvature_mae_1pm | -0.0040 | [-0.0087, -0.0002] | INSIDE-SPREAD |  | 0.0044 |
| LATERAL:yaw_rate_mae_degps | -0.1685 | [-0.3041, -0.0645] | INSIDE-SPREAD |  | -0.0873 |
| TACTICAL:lon_err_rate | -0.0042 | [-0.0112, 0.0025] | OPEN |  | -0.0096 |
| TACTICAL:lat_err_rate | -0.0013 | [-0.0067, 0.0042] | OPEN |  | 0.0025 |
| TACTICAL:joint_err_rate | 0.0004 | [-0.0063, 0.0071] | OPEN |  | 0.0025 |
| TACTICAL:ade_tac_m | -0.0192 | [-0.0393, 0.0007] | OPEN |  | -0.0682 |
| STRATEGIC:pos_30m_tick3 | 0.2168 | [0.1139, 0.3416] | WORSE | YES | 0.2389 |
| STRATEGIC:pos_50m_tick3 | 0.3953 | [0.1856, 0.6446] | WORSE | YES | 0.4415 |
| STRATEGIC:pos_80m_tick3 | 0.7063 | [0.2975, 1.1530] | WORSE | YES | 0.5787 |

### V2Fb-C0R0Bb
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0015 | [-0.0040, 0.0068] | OPEN |  | -0.0380 |
| LONGITUDINAL:along_mae_m | -0.0052 | [-0.0166, 0.0058] | OPEN |  | -0.0631 |
| LATERAL:cross_mae_m | -0.0019 | [-0.0144, 0.0086] | OPEN |  | 0.0091 |
| LATERAL:heading_mae_deg | -0.0439 | [-0.0980, 0.0056] | OPEN |  | 0.1602 |
| LATERAL:curvature_mae_1pm | -0.0004 | [-0.0046, 0.0038] | OPEN |  | 0.0044 |
| LATERAL:yaw_rate_mae_degps | -0.0352 | [-0.1977, 0.1224] | OPEN |  | -0.0873 |
| TACTICAL:lon_err_rate | 0.0017 | [-0.0062, 0.0104] | OPEN |  | -0.0096 |
| TACTICAL:lat_err_rate | -0.0067 | [-0.0138, 0.0000] | OPEN |  | 0.0025 |
| TACTICAL:joint_err_rate | 0.0021 | [-0.0063, 0.0104] | OPEN |  | 0.0025 |
| TACTICAL:ade_tac_m | -0.0102 | [-0.0296, 0.0081] | OPEN |  | -0.0682 |
| STRATEGIC:pos_30m_tick3 | -0.1989 | [-0.3174, -0.0899] | BETTER |  | 0.2389 |
| STRATEGIC:pos_50m_tick3 | -0.4455 | [-0.7001, -0.2129] | BETTER |  | 0.4415 |
| STRATEGIC:pos_80m_tick3 | -0.7715 | [-1.2637, -0.3664] | BETTER |  | 0.5787 |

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

## Not read

## Gaps
* headway / time-gap (LONGITUDINAL distance keeping) is read by headway_read_r2.py (two seeds, run_assemble_a186.sh) and carried beside by assemble_a186.py; this file carries the family cell tables of bar 3
