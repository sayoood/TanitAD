# READ_ACFAM -- four families, bar 3 of ADD178

TIER: T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged camera frames; the lead does not react); never driving performance

B 2000; seeds (bases) pooled: [0, 1]; module sha256 0a4408b1f6abbc9c

## ADD178 bar 3: **FAIL**
* AXC1D-CTL (named (decides bar 3)): FAIL; separated-worse cells (2): LATERAL:yaw_rate_mae_degps, LONGITUDINAL:speed_mae_mps; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* AXC1D-RKHI (beside (decides nothing)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* AXC1D-AXC1 (beside (decides nothing)): FAIL; separated-worse cells (4): LATERAL:yaw_rate_mae_degps, LONGITUDINAL:along_mae_m, LONGITUDINAL:speed_mae_mps, TACTICAL:ade_tac_m; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* AXC1D-AXRK4 (beside (decides nothing)): FAIL; separated-worse cells (4): LATERAL:curvature_mae_1pm, LATERAL:yaw_rate_mae_degps, LONGITUDINAL:speed_mae_mps, TACTICAL:joint_err_rate; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}

## Cells (D, 95% interval, floor CTLb-CTL D)

### AXC1D-CTL
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0061 | [0.0005, 0.0118] | INSIDE-SPREAD | YES | -0.0290 |
| LONGITUDINAL:along_mae_m | 0.0092 | [-0.0037, 0.0227] | OPEN |  | -0.0582 |
| LATERAL:cross_mae_m | 0.0036 | [-0.0057, 0.0125] | OPEN |  | 0.0145 |
| LATERAL:heading_mae_deg | 0.0281 | [-0.0322, 0.0866] | OPEN |  | 0.1192 |
| LATERAL:curvature_mae_1pm | 0.0018 | [-0.0031, 0.0065] | OPEN |  | -0.0027 |
| LATERAL:yaw_rate_mae_degps | 0.1546 | [0.0159, 0.2941] | WORSE | YES | -0.1631 |
| TACTICAL:lon_err_rate | 0.0015 | [-0.0054, 0.0081] | OPEN |  | 0.0017 |
| TACTICAL:lat_err_rate | 0.0021 | [-0.0044, 0.0081] | OPEN |  | -0.0038 |
| TACTICAL:joint_err_rate | 0.0025 | [-0.0063, 0.0108] | OPEN |  | -0.0038 |
| TACTICAL:ade_tac_m | 0.0166 | [-0.0034, 0.0366] | OPEN |  | -0.0684 |
| STRATEGIC:pos_30m_tick3 | -0.0127 | [-0.0588, 0.0298] | NOT-SEPARATED |  | -0.0616 |
| STRATEGIC:pos_50m_tick3 | -0.0502 | [-0.1420, 0.0285] | NOT-SEPARATED |  | -0.0481 |
| STRATEGIC:pos_80m_tick3 | -0.1297 | [-0.2954, 0.0268] | NOT-SEPARATED |  | 0.0876 |

### AXC1D-RKHI
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0060 | [-0.0002, 0.0121] | OPEN |  | -0.0290 |
| LONGITUDINAL:along_mae_m | 0.0100 | [-0.0080, 0.0277] | OPEN |  | -0.0582 |
| LATERAL:cross_mae_m | 0.0019 | [-0.0078, 0.0121] | OPEN |  | 0.0145 |
| LATERAL:heading_mae_deg | 0.0191 | [-0.0341, 0.0668] | OPEN |  | 0.1192 |
| LATERAL:curvature_mae_1pm | 0.0015 | [-0.0038, 0.0079] | OPEN |  | -0.0027 |
| LATERAL:yaw_rate_mae_degps | 0.1240 | [-0.0418, 0.3071] | OPEN |  | -0.1631 |
| TACTICAL:lon_err_rate | 0.0023 | [-0.0048, 0.0092] | OPEN |  | 0.0017 |
| TACTICAL:lat_err_rate | 0.0033 | [-0.0050, 0.0115] | OPEN |  | -0.0038 |
| TACTICAL:joint_err_rate | 0.0048 | [-0.0060, 0.0148] | OPEN |  | -0.0038 |
| TACTICAL:ade_tac_m | 0.0137 | [-0.0092, 0.0347] | OPEN |  | -0.0684 |
| STRATEGIC:pos_30m_tick3 | 0.0137 | [-0.0348, 0.0666] | NOT-SEPARATED |  | -0.0616 |
| STRATEGIC:pos_50m_tick3 | -0.0203 | [-0.1090, 0.0679] | NOT-SEPARATED |  | -0.0481 |
| STRATEGIC:pos_80m_tick3 | -0.0993 | [-0.2580, 0.0624] | NOT-SEPARATED |  | 0.0876 |

### AXC1D-AXC1
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0091 | [0.0051, 0.0132] | INSIDE-SPREAD | YES | -0.0290 |
| LONGITUDINAL:along_mae_m | 0.0174 | [0.0092, 0.0261] | INSIDE-SPREAD | YES | -0.0582 |
| LATERAL:cross_mae_m | -0.0050 | [-0.0153, 0.0043] | OPEN |  | 0.0145 |
| LATERAL:heading_mae_deg | 0.0223 | [-0.0420, 0.0853] | OPEN |  | 0.1192 |
| LATERAL:curvature_mae_1pm | 0.0031 | [-0.0004, 0.0077] | OPEN |  | -0.0027 |
| LATERAL:yaw_rate_mae_degps | 0.1912 | [0.0521, 0.3581] | WORSE | YES | -0.1631 |
| TACTICAL:lon_err_rate | 0.0038 | [-0.0019, 0.0100] | OPEN |  | 0.0017 |
| TACTICAL:lat_err_rate | 0.0006 | [-0.0040, 0.0054] | OPEN |  | -0.0038 |
| TACTICAL:joint_err_rate | 0.0065 | [-0.0015, 0.0142] | OPEN |  | -0.0038 |
| TACTICAL:ade_tac_m | 0.0209 | [0.0048, 0.0358] | INSIDE-SPREAD | YES | -0.0684 |
| STRATEGIC:pos_30m_tick3 | 0.0192 | [-0.0351, 0.0692] | NOT-SEPARATED |  | -0.0616 |
| STRATEGIC:pos_50m_tick3 | -0.0099 | [-0.1161, 0.0830] | NOT-SEPARATED |  | -0.0481 |
| STRATEGIC:pos_80m_tick3 | -0.0082 | [-0.1823, 0.1508] | NOT-SEPARATED |  | 0.0876 |

### AXC1D-AXRK4
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0048 | [0.0013, 0.0085] | INSIDE-SPREAD | YES | -0.0290 |
| LONGITUDINAL:along_mae_m | 0.0058 | [-0.0014, 0.0131] | OPEN |  | -0.0582 |
| LATERAL:cross_mae_m | -0.0021 | [-0.0108, 0.0061] | OPEN |  | 0.0145 |
| LATERAL:heading_mae_deg | 0.0363 | [-0.0139, 0.0871] | OPEN |  | 0.1192 |
| LATERAL:curvature_mae_1pm | 0.0037 | [0.0011, 0.0064] | INSIDE-SPREAD | YES | -0.0027 |
| LATERAL:yaw_rate_mae_degps | 0.1726 | [0.0589, 0.3032] | WORSE | YES | -0.1631 |
| TACTICAL:lon_err_rate | 0.0033 | [-0.0021, 0.0090] | OPEN |  | 0.0017 |
| TACTICAL:lat_err_rate | 0.0029 | [-0.0015, 0.0079] | OPEN |  | -0.0038 |
| TACTICAL:joint_err_rate | 0.0067 | [0.0017, 0.0119] | INSIDE-SPREAD | YES | -0.0038 |
| TACTICAL:ade_tac_m | 0.0089 | [-0.0060, 0.0221] | OPEN |  | -0.0684 |
| STRATEGIC:pos_30m_tick3 | 0.0102 | [-0.0382, 0.0613] | NOT-SEPARATED |  | -0.0616 |
| STRATEGIC:pos_50m_tick3 | 0.0016 | [-0.0882, 0.0887] | NOT-SEPARATED |  | -0.0481 |
| STRATEGIC:pos_80m_tick3 | -0.0297 | [-0.1765, 0.1065] | NOT-SEPARATED |  | 0.0876 |

## Not read

## Gaps
* headway / time-gap (LONGITUDINAL distance keeping) is read by headway_read_r2.py in reads_acfam.sh, not here; this file carries the four family cell tables of bar 3
