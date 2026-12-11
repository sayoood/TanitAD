# READ_ACFAM -- four families, bar 3 of ADD177

TIER: T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged camera frames; the lead does not react); never driving performance

B 2000; seeds (bases) pooled: [0, 1]; module sha256 0a4408b1f6abbc9c

## ADD177 bar 3: **PASS**
* AXC1-CTL (named (decides bar 3)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* AXC1-RKHI (beside (decides nothing)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* AXC1-AXRK4 (beside (decides nothing)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* AXC1-AXRK (beside (decides nothing)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}

## Cells (D, 95% interval, floor CTLb-CTL D)

### AXC1-CTL
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0030 | [-0.0078, 0.0016] | OPEN |  | -0.0290 |
| LONGITUDINAL:along_mae_m | -0.0082 | [-0.0194, 0.0040] | OPEN |  | -0.0582 |
| LATERAL:cross_mae_m | 0.0086 | [-0.0010, 0.0200] | OPEN |  | 0.0145 |
| LATERAL:heading_mae_deg | 0.0024 | [-0.0458, 0.0512] | OPEN |  | 0.1192 |
| LATERAL:curvature_mae_1pm | -0.0023 | [-0.0060, 0.0012] | OPEN |  | -0.0027 |
| LATERAL:yaw_rate_mae_degps | -0.0720 | [-0.2355, 0.0663] | OPEN |  | -0.1631 |
| TACTICAL:lon_err_rate | -0.0023 | [-0.0083, 0.0029] | OPEN |  | 0.0017 |
| TACTICAL:lat_err_rate | 0.0015 | [-0.0035, 0.0065] | OPEN |  | -0.0038 |
| TACTICAL:joint_err_rate | -0.0040 | [-0.0096, 0.0008] | OPEN |  | -0.0038 |
| TACTICAL:ade_tac_m | -0.0042 | [-0.0214, 0.0147] | OPEN |  | -0.0684 |
| STRATEGIC:pos_30m_tick3 | -0.0320 | [-0.0812, 0.0223] | NOT-SEPARATED |  | -0.0616 |
| STRATEGIC:pos_50m_tick3 | -0.0403 | [-0.1252, 0.0528] | NOT-SEPARATED |  | -0.0481 |
| STRATEGIC:pos_80m_tick3 | -0.1215 | [-0.2764, 0.0447] | NOT-SEPARATED |  | 0.0876 |

### AXC1-RKHI
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0031 | [-0.0090, 0.0019] | OPEN |  | -0.0290 |
| LONGITUDINAL:along_mae_m | -0.0074 | [-0.0242, 0.0090] | OPEN |  | -0.0582 |
| LATERAL:cross_mae_m | 0.0069 | [-0.0041, 0.0191] | OPEN |  | 0.0145 |
| LATERAL:heading_mae_deg | -0.0035 | [-0.0632, 0.0611] | OPEN |  | 0.1192 |
| LATERAL:curvature_mae_1pm | -0.0020 | [-0.0053, 0.0011] | OPEN |  | -0.0027 |
| LATERAL:yaw_rate_mae_degps | -0.0872 | [-0.2338, 0.0669] | OPEN |  | -0.1631 |
| TACTICAL:lon_err_rate | -0.0015 | [-0.0075, 0.0038] | OPEN |  | 0.0017 |
| TACTICAL:lat_err_rate | 0.0027 | [-0.0038, 0.0092] | OPEN |  | -0.0038 |
| TACTICAL:joint_err_rate | -0.0017 | [-0.0073, 0.0040] | OPEN |  | -0.0038 |
| TACTICAL:ade_tac_m | -0.0071 | [-0.0308, 0.0121] | OPEN |  | -0.0684 |
| STRATEGIC:pos_30m_tick3 | -0.0055 | [-0.0567, 0.0490] | NOT-SEPARATED |  | -0.0616 |
| STRATEGIC:pos_50m_tick3 | -0.0104 | [-0.1173, 0.1011] | NOT-SEPARATED |  | -0.0481 |
| STRATEGIC:pos_80m_tick3 | -0.0911 | [-0.2919, 0.1144] | NOT-SEPARATED |  | 0.0876 |

### AXC1-AXRK4
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0043 | [-0.0083, -0.0002] | INSIDE-SPREAD |  | -0.0290 |
| LONGITUDINAL:along_mae_m | -0.0116 | [-0.0204, -0.0026] | INSIDE-SPREAD |  | -0.0582 |
| LATERAL:cross_mae_m | 0.0029 | [-0.0063, 0.0120] | OPEN |  | 0.0145 |
| LATERAL:heading_mae_deg | 0.0127 | [-0.0425, 0.0834] | OPEN |  | 0.1192 |
| LATERAL:curvature_mae_1pm | -0.0006 | [-0.0046, 0.0024] | OPEN |  | -0.0027 |
| LATERAL:yaw_rate_mae_degps | -0.0584 | [-0.2285, 0.0638] | OPEN |  | -0.1631 |
| TACTICAL:lon_err_rate | -0.0004 | [-0.0069, 0.0060] | OPEN |  | 0.0017 |
| TACTICAL:lat_err_rate | 0.0023 | [-0.0029, 0.0083] | OPEN |  | -0.0038 |
| TACTICAL:joint_err_rate | 0.0002 | [-0.0071, 0.0079] | OPEN |  | -0.0038 |
| TACTICAL:ade_tac_m | -0.0120 | [-0.0282, 0.0043] | OPEN |  | -0.0684 |
| STRATEGIC:pos_30m_tick3 | -0.0090 | [-0.0539, 0.0366] | NOT-SEPARATED |  | -0.0616 |
| STRATEGIC:pos_50m_tick3 | 0.0115 | [-0.0763, 0.0980] | NOT-SEPARATED |  | -0.0481 |
| STRATEGIC:pos_80m_tick3 | -0.0215 | [-0.1911, 0.1437] | NOT-SEPARATED |  | 0.0876 |

### AXC1-AXRK
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0062 | [-0.0114, -0.0013] | INSIDE-SPREAD |  | -0.0290 |
| LONGITUDINAL:along_mae_m | -0.0124 | [-0.0217, -0.0025] | INSIDE-SPREAD |  | -0.0582 |
| LATERAL:cross_mae_m | -0.0008 | [-0.0118, 0.0117] | OPEN |  | 0.0145 |
| LATERAL:heading_mae_deg | 0.0032 | [-0.0578, 0.0697] | OPEN |  | 0.1192 |
| LATERAL:curvature_mae_1pm | -0.0004 | [-0.0038, 0.0021] | OPEN |  | -0.0027 |
| LATERAL:yaw_rate_mae_degps | 0.0065 | [-0.1050, 0.1063] | OPEN |  | -0.1631 |
| TACTICAL:lon_err_rate | -0.0010 | [-0.0067, 0.0044] | OPEN |  | 0.0017 |
| TACTICAL:lat_err_rate | 0.0008 | [-0.0050, 0.0063] | OPEN |  | -0.0038 |
| TACTICAL:joint_err_rate | 0.0002 | [-0.0048, 0.0052] | OPEN |  | -0.0038 |
| TACTICAL:ade_tac_m | -0.0190 | [-0.0354, -0.0032] | INSIDE-SPREAD |  | -0.0684 |
| STRATEGIC:pos_30m_tick3 | -0.0153 | [-0.0640, 0.0371] | NOT-SEPARATED |  | -0.0616 |
| STRATEGIC:pos_50m_tick3 | -0.0211 | [-0.1065, 0.0685] | NOT-SEPARATED |  | -0.0481 |
| STRATEGIC:pos_80m_tick3 | -0.0433 | [-0.2081, 0.1164] | NOT-SEPARATED |  | 0.0876 |

## Not read

## Gaps
* headway / time-gap (LONGITUDINAL distance keeping) is read by headway_read_r2.py in reads_acfam.sh, not here; this file carries the four family cell tables of bar 3
