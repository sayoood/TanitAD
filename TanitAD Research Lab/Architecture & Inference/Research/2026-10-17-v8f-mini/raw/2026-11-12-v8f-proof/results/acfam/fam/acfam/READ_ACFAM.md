# READ_ACFAM -- four families, bar 3 of ADD156 and ADD174

TIER: T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged camera frames; the lead does not react); never driving performance

B 2000; seeds (bases) pooled: [0, 1]; module sha256 0a4408b1f6abbc9c

## ADD156 bar 3: **PASS**
* RKHI-CTL (named (decides bar 3)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* RKLO-CTL (beside (decides nothing)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}

## ADD174 bar 3: **PASS**
* AXRK-CTL (named (decides bar 3)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* AX1-CTL (beside (decides nothing)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* AXRK-RKHI (beside (decides nothing)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}

## Cells (D, 95% interval, floor CTLb-CTL D)

### RKHI-CTL
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0001 | [-0.0034, 0.0042] | OPEN |  | -0.0290 |
| LONGITUDINAL:along_mae_m | -0.0008 | [-0.0104, 0.0095] | OPEN |  | -0.0582 |
| LATERAL:cross_mae_m | 0.0017 | [-0.0099, 0.0132] | OPEN |  | 0.0145 |
| LATERAL:heading_mae_deg | 0.0047 | [-0.0468, 0.0533] | OPEN |  | 0.1192 |
| LATERAL:curvature_mae_1pm | -0.0002 | [-0.0033, 0.0025] | OPEN |  | -0.0027 |
| LATERAL:yaw_rate_mae_degps | 0.0149 | [-0.1278, 0.1340] | OPEN |  | -0.1631 |
| TACTICAL:lon_err_rate | -0.0008 | [-0.0050, 0.0033] | OPEN |  | 0.0017 |
| TACTICAL:lat_err_rate | -0.0013 | [-0.0060, 0.0029] | OPEN |  | -0.0038 |
| TACTICAL:joint_err_rate | -0.0023 | [-0.0077, 0.0031] | OPEN |  | -0.0038 |
| TACTICAL:ade_tac_m | 0.0029 | [-0.0123, 0.0199] | OPEN |  | -0.0684 |
| STRATEGIC:pos_30m_tick3 | -0.0264 | [-0.0770, 0.0238] | NOT-SEPARATED |  | -0.0616 |
| STRATEGIC:pos_50m_tick3 | -0.0299 | [-0.1209, 0.0563] | NOT-SEPARATED |  | -0.0481 |
| STRATEGIC:pos_80m_tick3 | -0.0304 | [-0.1925, 0.1313] | NOT-SEPARATED |  | 0.0876 |

### RKLO-CTL
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0032 | [-0.0004, 0.0068] | OPEN |  | -0.0290 |
| LONGITUDINAL:along_mae_m | 0.0033 | [-0.0036, 0.0101] | OPEN |  | -0.0582 |
| LATERAL:cross_mae_m | 0.0048 | [-0.0086, 0.0173] | OPEN |  | 0.0145 |
| LATERAL:heading_mae_deg | -0.0025 | [-0.0572, 0.0575] | OPEN |  | 0.1192 |
| LATERAL:curvature_mae_1pm | -0.0015 | [-0.0042, 0.0008] | OPEN |  | -0.0027 |
| LATERAL:yaw_rate_mae_degps | -0.0885 | [-0.1880, -0.0166] | BETTER |  | -0.1631 |
| TACTICAL:lon_err_rate | -0.0004 | [-0.0042, 0.0038] | OPEN |  | 0.0017 |
| TACTICAL:lat_err_rate | -0.0021 | [-0.0067, 0.0027] | OPEN |  | -0.0038 |
| TACTICAL:joint_err_rate | -0.0023 | [-0.0067, 0.0019] | OPEN |  | -0.0038 |
| TACTICAL:ade_tac_m | 0.0094 | [-0.0097, 0.0278] | OPEN |  | -0.0684 |
| STRATEGIC:pos_30m_tick3 | -0.0345 | [-0.0747, 0.0074] | NOT-SEPARATED |  | -0.0616 |
| STRATEGIC:pos_50m_tick3 | -0.0553 | [-0.1229, 0.0142] | NOT-SEPARATED |  | -0.0481 |
| STRATEGIC:pos_80m_tick3 | -0.0896 | [-0.2116, 0.0326] | NOT-SEPARATED |  | 0.0876 |

### AXRK-CTL
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0032 | [-0.0017, 0.0081] | OPEN |  | -0.0290 |
| LONGITUDINAL:along_mae_m | 0.0042 | [-0.0040, 0.0123] | OPEN |  | -0.0582 |
| LATERAL:cross_mae_m | 0.0094 | [-0.0034, 0.0229] | OPEN |  | 0.0145 |
| LATERAL:heading_mae_deg | 0.0038 | [-0.0556, 0.0686] | OPEN |  | 0.1192 |
| LATERAL:curvature_mae_1pm | -0.0017 | [-0.0056, 0.0017] | OPEN |  | -0.0027 |
| LATERAL:yaw_rate_mae_degps | -0.0773 | [-0.2039, 0.0340] | OPEN |  | -0.1631 |
| TACTICAL:lon_err_rate | -0.0013 | [-0.0075, 0.0046] | OPEN |  | 0.0017 |
| TACTICAL:lat_err_rate | 0.0006 | [-0.0038, 0.0050] | OPEN |  | -0.0038 |
| TACTICAL:joint_err_rate | -0.0042 | [-0.0094, 0.0008] | OPEN |  | -0.0038 |
| TACTICAL:ade_tac_m | 0.0148 | [-0.0021, 0.0345] | OPEN |  | -0.0684 |
| STRATEGIC:pos_30m_tick3 | -0.0167 | [-0.0726, 0.0336] | NOT-SEPARATED |  | -0.0616 |
| STRATEGIC:pos_50m_tick3 | -0.0192 | [-0.1067, 0.0650] | NOT-SEPARATED |  | -0.0481 |
| STRATEGIC:pos_80m_tick3 | -0.0782 | [-0.2619, 0.0944] | NOT-SEPARATED |  | 0.0876 |

### AX1-CTL
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0039 | [-0.0015, 0.0094] | OPEN |  | -0.0290 |
| LONGITUDINAL:along_mae_m | 0.0066 | [-0.0025, 0.0158] | OPEN |  | -0.0582 |
| LATERAL:cross_mae_m | 0.0033 | [-0.0074, 0.0145] | OPEN |  | 0.0145 |
| LATERAL:heading_mae_deg | -0.0206 | [-0.0754, 0.0276] | OPEN |  | 0.1192 |
| LATERAL:curvature_mae_1pm | 0.0000 | [-0.0045, 0.0043] | OPEN |  | -0.0027 |
| LATERAL:yaw_rate_mae_degps | 0.0183 | [-0.0822, 0.1199] | OPEN |  | -0.1631 |
| TACTICAL:lon_err_rate | 0.0002 | [-0.0046, 0.0046] | OPEN |  | 0.0017 |
| TACTICAL:lat_err_rate | -0.0023 | [-0.0069, 0.0021] | OPEN |  | -0.0038 |
| TACTICAL:joint_err_rate | -0.0023 | [-0.0067, 0.0021] | OPEN |  | -0.0038 |
| TACTICAL:ade_tac_m | 0.0112 | [-0.0039, 0.0268] | OPEN |  | -0.0684 |
| STRATEGIC:pos_30m_tick3 | -0.0323 | [-0.0783, 0.0118] | NOT-SEPARATED |  | -0.0616 |
| STRATEGIC:pos_50m_tick3 | -0.0312 | [-0.1058, 0.0429] | NOT-SEPARATED |  | -0.0481 |
| STRATEGIC:pos_80m_tick3 | -0.0239 | [-0.1744, 0.1353] | NOT-SEPARATED |  | 0.0876 |

### AXRK-RKHI
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0031 | [-0.0005, 0.0071] | OPEN |  | -0.0290 |
| LONGITUDINAL:along_mae_m | 0.0050 | [-0.0066, 0.0152] | OPEN |  | -0.0582 |
| LATERAL:cross_mae_m | 0.0077 | [-0.0011, 0.0163] | OPEN |  | 0.0145 |
| LATERAL:heading_mae_deg | -0.0059 | [-0.0485, 0.0376] | OPEN |  | 0.1192 |
| LATERAL:curvature_mae_1pm | -0.0016 | [-0.0052, 0.0021] | OPEN |  | -0.0027 |
| LATERAL:yaw_rate_mae_degps | -0.0955 | [-0.2246, 0.0272] | OPEN |  | -0.1631 |
| TACTICAL:lon_err_rate | -0.0004 | [-0.0071, 0.0058] | OPEN |  | 0.0017 |
| TACTICAL:lat_err_rate | 0.0019 | [-0.0025, 0.0062] | OPEN |  | -0.0038 |
| TACTICAL:joint_err_rate | -0.0019 | [-0.0067, 0.0029] | OPEN |  | -0.0038 |
| TACTICAL:ade_tac_m | 0.0119 | [-0.0087, 0.0311] | OPEN |  | -0.0684 |
| STRATEGIC:pos_30m_tick3 | 0.0098 | [-0.0371, 0.0537] | NOT-SEPARATED |  | -0.0616 |
| STRATEGIC:pos_50m_tick3 | 0.0106 | [-0.0718, 0.0938] | NOT-SEPARATED |  | -0.0481 |
| STRATEGIC:pos_80m_tick3 | -0.0479 | [-0.2273, 0.1258] | NOT-SEPARATED |  | 0.0876 |

## Not read

## Gaps
* headway / time-gap (LONGITUDINAL distance keeping) is read by headway_read_r2.py in reads_acfam.sh, not here; this file carries the four family cell tables of bar 3
