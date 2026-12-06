# READ_ACFAM -- four families, bar 3 of ADD156 and ADD174

TIER: T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged camera frames; the lead does not react); never driving performance

B 2000; seeds (bases) pooled: [0, 1]; module sha256 0a4408b1f6abbc9c

## ADD174-AM4 bar 3: **PASS**
* AXRK4-CTL (named (decides bar 3)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* AXRK4-RKHI (beside (decides nothing)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* AXRK4-AXRK (beside (decides nothing)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}

## Cells (D, 95% interval, floor CTLb-CTL D)

### AXRK4-CTL
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0013 | [-0.0044, 0.0068] | OPEN |  | -0.0290 |
| LONGITUDINAL:along_mae_m | 0.0034 | [-0.0084, 0.0154] | OPEN |  | -0.0582 |
| LATERAL:cross_mae_m | 0.0057 | [-0.0042, 0.0153] | OPEN |  | 0.0145 |
| LATERAL:heading_mae_deg | -0.0089 | [-0.0671, 0.0371] | OPEN |  | 0.1192 |
| LATERAL:curvature_mae_1pm | -0.0013 | [-0.0059, 0.0028] | OPEN |  | -0.0027 |
| LATERAL:yaw_rate_mae_degps | -0.0006 | [-0.1326, 0.1417] | OPEN |  | -0.1631 |
| TACTICAL:lon_err_rate | -0.0019 | [-0.0088, 0.0042] | OPEN |  | 0.0017 |
| TACTICAL:lat_err_rate | -0.0008 | [-0.0081, 0.0054] | OPEN |  | -0.0038 |
| TACTICAL:joint_err_rate | -0.0042 | [-0.0119, 0.0027] | OPEN |  | -0.0038 |
| TACTICAL:ade_tac_m | 0.0078 | [-0.0097, 0.0263] | OPEN |  | -0.0684 |
| STRATEGIC:pos_30m_tick3 | -0.0230 | [-0.0689, 0.0243] | NOT-SEPARATED |  | -0.0616 |
| STRATEGIC:pos_50m_tick3 | -0.0518 | [-0.1339, 0.0338] | NOT-SEPARATED |  | -0.0481 |
| STRATEGIC:pos_80m_tick3 | -0.1000 | [-0.2519, 0.0643] | NOT-SEPARATED |  | 0.0876 |

### AXRK4-RKHI
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0012 | [-0.0048, 0.0073] | OPEN |  | -0.0290 |
| LONGITUDINAL:along_mae_m | 0.0042 | [-0.0113, 0.0209] | OPEN |  | -0.0582 |
| LATERAL:cross_mae_m | 0.0040 | [-0.0051, 0.0131] | OPEN |  | 0.0145 |
| LATERAL:heading_mae_deg | -0.0205 | [-0.0753, 0.0246] | OPEN |  | 0.1192 |
| LATERAL:curvature_mae_1pm | -0.0015 | [-0.0058, 0.0028] | OPEN |  | -0.0027 |
| LATERAL:yaw_rate_mae_degps | -0.0244 | [-0.2067, 0.1990] | OPEN |  | -0.1631 |
| TACTICAL:lon_err_rate | -0.0010 | [-0.0081, 0.0048] | OPEN |  | 0.0017 |
| TACTICAL:lat_err_rate | 0.0004 | [-0.0083, 0.0085] | OPEN |  | -0.0038 |
| TACTICAL:joint_err_rate | -0.0019 | [-0.0115, 0.0073] | OPEN |  | -0.0038 |
| TACTICAL:ade_tac_m | 0.0049 | [-0.0145, 0.0242] | OPEN |  | -0.0684 |
| STRATEGIC:pos_30m_tick3 | 0.0035 | [-0.0393, 0.0460] | NOT-SEPARATED |  | -0.0616 |
| STRATEGIC:pos_50m_tick3 | -0.0219 | [-0.1005, 0.0587] | NOT-SEPARATED |  | -0.0481 |
| STRATEGIC:pos_80m_tick3 | -0.0696 | [-0.2259, 0.0948] | NOT-SEPARATED |  | 0.0876 |

### AXRK4-AXRK
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0019 | [-0.0069, 0.0034] | OPEN |  | -0.0290 |
| LONGITUDINAL:along_mae_m | -0.0008 | [-0.0107, 0.0105] | OPEN |  | -0.0582 |
| LATERAL:cross_mae_m | -0.0037 | [-0.0138, 0.0055] | OPEN |  | 0.0145 |
| LATERAL:heading_mae_deg | -0.0120 | [-0.0563, 0.0317] | OPEN |  | 0.1192 |
| LATERAL:curvature_mae_1pm | 0.0003 | [-0.0022, 0.0029] | OPEN |  | -0.0027 |
| LATERAL:yaw_rate_mae_degps | 0.0659 | [-0.0404, 0.2001] | OPEN |  | -0.1631 |
| TACTICAL:lon_err_rate | -0.0006 | [-0.0104, 0.0075] | OPEN |  | 0.0017 |
| TACTICAL:lat_err_rate | -0.0015 | [-0.0100, 0.0060] | OPEN |  | -0.0038 |
| TACTICAL:joint_err_rate | 0.0000 | [-0.0090, 0.0083] | OPEN |  | -0.0038 |
| TACTICAL:ade_tac_m | -0.0070 | [-0.0240, 0.0096] | OPEN |  | -0.0684 |
| STRATEGIC:pos_30m_tick3 | -0.0062 | [-0.0530, 0.0384] | NOT-SEPARATED |  | -0.0616 |
| STRATEGIC:pos_50m_tick3 | -0.0326 | [-0.1098, 0.0432] | NOT-SEPARATED |  | -0.0481 |
| STRATEGIC:pos_80m_tick3 | -0.0218 | [-0.1602, 0.1270] | NOT-SEPARATED |  | 0.0876 |

## Not read

## Gaps
* headway / time-gap (LONGITUDINAL distance keeping) is read by headway_read_r2.py in reads_acfam.sh, not here; this file carries the four family cell tables of bar 3
