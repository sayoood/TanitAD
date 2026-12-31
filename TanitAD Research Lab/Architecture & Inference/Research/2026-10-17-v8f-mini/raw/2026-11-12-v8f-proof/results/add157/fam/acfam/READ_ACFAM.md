# READ_ACFAM -- four families, bar 3 of ADD157

TIER: T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged camera frames; the lead does not react); never driving performance

B 2000; seeds (bases) pooled: [0, 1]; module sha256 0a4408b1f6abbc9c

## ADD157 bar 3: **PASS**
* C1R1-C0R1 (named arm C1R1 (decides ACTCONS-RH-PASS)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* C1R0-C0R0 (C1R0 (decides ACTCONS-RH-PASS-NOREACH)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* C0R1-C0R0 (beside (the reach alone)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* FLOOR C0R0b-C0R0 (beside (noise floor, seed 0 only)): FAIL; separated-worse cells (2): LATERAL:cross_mae_m, LATERAL:heading_mae_deg; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* NEG-C0R1 (beside (regression arm, seed 0 only)): FAIL; separated-worse cells (1): LATERAL:cross_mae_m; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}

## Cells (D, 95% interval, floor C0R0b-C0R0 D)

### C1R1-C0R1
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0002 | [-0.0043, 0.0041] | OPEN |  | -0.0262 |
| LONGITUDINAL:along_mae_m | 0.0035 | [-0.0032, 0.0103] | OPEN |  | -0.0528 |
| LATERAL:cross_mae_m | 0.0009 | [-0.0097, 0.0112] | OPEN |  | 0.0230 |
| LATERAL:heading_mae_deg | -0.0029 | [-0.0757, 0.0769] | OPEN |  | 0.2023 |
| LATERAL:curvature_mae_1pm | -0.0021 | [-0.0087, 0.0027] | OPEN |  | 0.0021 |
| LATERAL:yaw_rate_mae_degps | -0.0060 | [-0.2202, 0.1752] | OPEN |  | -0.0407 |
| TACTICAL:lon_err_rate | -0.0027 | [-0.0065, 0.0010] | OPEN |  | -0.0058 |
| TACTICAL:lat_err_rate | 0.0015 | [-0.0029, 0.0058] | OPEN |  | 0.0058 |
| TACTICAL:joint_err_rate | -0.0033 | [-0.0079, 0.0010] | OPEN |  | 0.0017 |
| TACTICAL:ade_tac_m | 0.0066 | [-0.0114, 0.0253] | OPEN |  | -0.0395 |
| STRATEGIC:pos_30m_tick3 | 0.0163 | [-0.0491, 0.0938] | NOT-SEPARATED |  | 0.0794 |
| STRATEGIC:pos_50m_tick3 | 0.0138 | [-0.1160, 0.1573] | NOT-SEPARATED |  | 0.1347 |
| STRATEGIC:pos_80m_tick3 | 0.0444 | [-0.1930, 0.2880] | NOT-SEPARATED |  | 0.0268 |

### C1R0-C0R0
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0005 | [-0.0086, 0.0082] | OPEN |  | -0.0262 |
| LONGITUDINAL:along_mae_m | 0.0025 | [-0.0086, 0.0139] | OPEN |  | -0.0528 |
| LATERAL:cross_mae_m | 0.0005 | [-0.0078, 0.0098] | OPEN |  | 0.0230 |
| LATERAL:heading_mae_deg | -0.0531 | [-0.1470, 0.0036] | OPEN |  | 0.2023 |
| LATERAL:curvature_mae_1pm | -0.0005 | [-0.0049, 0.0054] | OPEN |  | 0.0021 |
| LATERAL:yaw_rate_mae_degps | -0.0223 | [-0.2117, 0.2311] | OPEN |  | -0.0407 |
| TACTICAL:lon_err_rate | -0.0004 | [-0.0046, 0.0044] | OPEN |  | -0.0058 |
| TACTICAL:lat_err_rate | -0.0029 | [-0.0071, 0.0013] | OPEN |  | 0.0058 |
| TACTICAL:joint_err_rate | -0.0015 | [-0.0052, 0.0023] | OPEN |  | 0.0017 |
| TACTICAL:ade_tac_m | 0.0033 | [-0.0142, 0.0213] | OPEN |  | -0.0395 |
| STRATEGIC:pos_30m_tick3 | -0.0541 | [-0.1305, 0.0230] | NOT-SEPARATED |  | 0.0794 |
| STRATEGIC:pos_50m_tick3 | -0.1471 | [-0.2977, 0.0042] | NOT-SEPARATED |  | 0.1347 |
| STRATEGIC:pos_80m_tick3 | -0.3435 | [-0.6158, -0.0760] | BETTER |  | 0.0268 |

### C0R1-C0R0
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0027 | [-0.0059, 0.0003] | OPEN |  | -0.0262 |
| LONGITUDINAL:along_mae_m | -0.0046 | [-0.0126, 0.0029] | OPEN |  | -0.0528 |
| LATERAL:cross_mae_m | -0.0045 | [-0.0130, 0.0035] | OPEN |  | 0.0230 |
| LATERAL:heading_mae_deg | -0.0015 | [-0.0709, 0.0778] | OPEN |  | 0.2023 |
| LATERAL:curvature_mae_1pm | 0.0015 | [-0.0031, 0.0076] | OPEN |  | 0.0021 |
| LATERAL:yaw_rate_mae_degps | -0.0067 | [-0.1459, 0.1662] | OPEN |  | -0.0407 |
| TACTICAL:lon_err_rate | 0.0017 | [-0.0021, 0.0060] | OPEN |  | -0.0058 |
| TACTICAL:lat_err_rate | -0.0013 | [-0.0060, 0.0036] | OPEN |  | 0.0058 |
| TACTICAL:joint_err_rate | 0.0027 | [-0.0010, 0.0071] | OPEN |  | 0.0017 |
| TACTICAL:ade_tac_m | -0.0110 | [-0.0247, 0.0014] | OPEN |  | -0.0395 |
| STRATEGIC:pos_30m_tick3 | -0.0750 | [-0.1376, -0.0183] | BETTER |  | 0.0794 |
| STRATEGIC:pos_50m_tick3 | -0.1328 | [-0.2602, -0.0182] | BETTER |  | 0.1347 |
| STRATEGIC:pos_80m_tick3 | -0.2512 | [-0.4520, -0.0711] | BETTER |  | 0.0268 |

### FLOOR C0R0b-C0R0
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0262 | [-0.0445, -0.0104] | INSIDE-SPREAD |  | -0.0262 |
| LONGITUDINAL:along_mae_m | -0.0528 | [-0.0888, -0.0202] | INSIDE-SPREAD |  | -0.0528 |
| LATERAL:cross_mae_m | 0.0230 | [0.0022, 0.0456] | INSIDE-SPREAD | YES | 0.0230 |
| LATERAL:heading_mae_deg | 0.2023 | [0.0023, 0.5251] | INSIDE-SPREAD | YES | 0.2023 |
| LATERAL:curvature_mae_1pm | 0.0021 | [-0.0061, 0.0110] | OPEN |  | 0.0021 |
| LATERAL:yaw_rate_mae_degps | -0.0407 | [-0.3584, 0.2717] | OPEN |  | -0.0407 |
| TACTICAL:lon_err_rate | -0.0058 | [-0.0196, 0.0083] | OPEN |  | -0.0058 |
| TACTICAL:lat_err_rate | 0.0058 | [-0.0054, 0.0175] | OPEN |  | 0.0058 |
| TACTICAL:joint_err_rate | 0.0017 | [-0.0129, 0.0163] | OPEN |  | 0.0017 |
| TACTICAL:ade_tac_m | -0.0395 | [-0.0942, 0.0088] | OPEN |  | -0.0395 |
| STRATEGIC:pos_30m_tick3 | 0.0794 | [-0.0819, 0.2757] | NOT-SEPARATED |  | 0.0794 |
| STRATEGIC:pos_50m_tick3 | 0.1347 | [-0.1323, 0.4256] | NOT-SEPARATED |  | 0.1347 |
| STRATEGIC:pos_80m_tick3 | 0.0268 | [-0.4913, 0.5732] | NOT-SEPARATED |  | 0.0268 |

### NEG-C0R1
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0023 | [-0.0030, 0.0078] | OPEN |  | -0.0262 |
| LONGITUDINAL:along_mae_m | 0.0007 | [-0.0104, 0.0119] | OPEN |  | -0.0528 |
| LATERAL:cross_mae_m | 0.0131 | [0.0017, 0.0255] | INSIDE-SPREAD | YES | 0.0230 |
| LATERAL:heading_mae_deg | 0.0332 | [-0.0570, 0.1071] | OPEN |  | 0.2023 |
| LATERAL:curvature_mae_1pm | -0.0004 | [-0.0038, 0.0025] | OPEN |  | 0.0021 |
| LATERAL:yaw_rate_mae_degps | 0.0080 | [-0.1376, 0.1560] | OPEN |  | -0.0407 |
| TACTICAL:lon_err_rate | -0.0038 | [-0.0088, 0.0012] | OPEN |  | -0.0058 |
| TACTICAL:lat_err_rate | 0.0029 | [-0.0037, 0.0096] | OPEN |  | 0.0058 |
| TACTICAL:joint_err_rate | -0.0042 | [-0.0108, 0.0025] | OPEN |  | 0.0017 |
| TACTICAL:ade_tac_m | 0.0166 | [-0.0021, 0.0366] | OPEN |  | -0.0395 |
| STRATEGIC:pos_30m_tick3 | 0.0934 | [-0.0198, 0.2197] | NOT-SEPARATED |  | 0.0794 |
| STRATEGIC:pos_50m_tick3 | 0.1842 | [-0.0343, 0.4278] | NOT-SEPARATED |  | 0.1347 |
| STRATEGIC:pos_80m_tick3 | 0.2695 | [-0.0900, 0.6422] | NOT-SEPARATED |  | 0.0268 |

## Not read

## Gaps
* headway / time-gap (LONGITUDINAL distance keeping) is read by headway_read_r2.py (run_assemble_a157.sh step 3) and carried beside by assemble_a157.py; this file carries the family cell tables of bar 3
