# READ_ACFAM -- four families, bar 3 of ADD179

TIER: T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged camera frames; the lead does not react); never driving performance

B 2000; seeds (bases) pooled: [0, 1, 2]; module sha256 0a4408b1f6abbc9c

## ADD179 bar 3: **PASS**
* C1P-C0R0 (named arm C1P (bar 3 of ACTCONS-CAL)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* FLOOR C0R0b-C0R0 (beside (noise floor, seed 0 only)): FAIL; separated-worse cells (2): LATERAL:cross_mae_m, LATERAL:heading_mae_deg; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* NEG3-C0R0 (beside (regression arm, seed 0 only)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}

## Cells (D, 95% interval, floor C0R0b-C0R0 D)

### C1P-C0R0
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0003 | [-0.0039, 0.0046] | OPEN |  | -0.0262 |
| LONGITUDINAL:along_mae_m | 0.0042 | [-0.0062, 0.0134] | OPEN |  | -0.0528 |
| LATERAL:cross_mae_m | -0.0001 | [-0.0131, 0.0126] | OPEN |  | 0.0230 |
| LATERAL:heading_mae_deg | -0.0358 | [-0.1396, 0.0472] | OPEN |  | 0.2023 |
| LATERAL:curvature_mae_1pm | 0.0018 | [-0.0007, 0.0048] | OPEN |  | 0.0021 |
| LATERAL:yaw_rate_mae_degps | 0.0222 | [-0.0763, 0.1333] | OPEN |  | -0.0407 |
| TACTICAL:lon_err_rate | -0.0031 | [-0.0068, 0.0007] | OPEN |  | -0.0058 |
| TACTICAL:lat_err_rate | 0.0001 | [-0.0029, 0.0036] | OPEN |  | 0.0058 |
| TACTICAL:joint_err_rate | -0.0003 | [-0.0042, 0.0039] | OPEN |  | 0.0017 |
| TACTICAL:ade_tac_m | 0.0061 | [-0.0169, 0.0277] | OPEN |  | -0.0395 |
| STRATEGIC:pos_30m_tick3 | -0.0082 | [-0.0559, 0.0429] | NOT-SEPARATED |  | 0.0794 |
| STRATEGIC:pos_50m_tick3 | 0.0030 | [-0.0942, 0.1100] | NOT-SEPARATED |  | 0.1347 |
| STRATEGIC:pos_80m_tick3 | -0.0027 | [-0.1823, 0.1900] | NOT-SEPARATED |  | 0.0268 |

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

### NEG3-C0R0
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0042 | [-0.0007, 0.0092] | OPEN |  | -0.0262 |
| LONGITUDINAL:along_mae_m | 0.0051 | [-0.0056, 0.0154] | OPEN |  | -0.0528 |
| LATERAL:cross_mae_m | 0.0044 | [-0.0057, 0.0159] | OPEN |  | 0.0230 |
| LATERAL:heading_mae_deg | -0.0127 | [-0.0981, 0.0582] | OPEN |  | 0.2023 |
| LATERAL:curvature_mae_1pm | -0.0002 | [-0.0028, 0.0030] | OPEN |  | 0.0021 |
| LATERAL:yaw_rate_mae_degps | -0.0221 | [-0.1536, 0.1029] | OPEN |  | -0.0407 |
| TACTICAL:lon_err_rate | 0.0008 | [-0.0046, 0.0067] | OPEN |  | -0.0058 |
| TACTICAL:lat_err_rate | -0.0017 | [-0.0067, 0.0033] | OPEN |  | 0.0058 |
| TACTICAL:joint_err_rate | 0.0008 | [-0.0058, 0.0079] | OPEN |  | 0.0017 |
| TACTICAL:ade_tac_m | 0.0094 | [-0.0100, 0.0297] | OPEN |  | -0.0395 |
| STRATEGIC:pos_30m_tick3 | -0.1282 | [-0.2485, -0.0099] | BETTER |  | 0.0794 |
| STRATEGIC:pos_50m_tick3 | -0.2220 | [-0.4338, -0.0124] | BETTER |  | 0.1347 |
| STRATEGIC:pos_80m_tick3 | -0.4334 | [-0.7908, -0.0778] | BETTER |  | 0.0268 |

## Not read

## Gaps
* headway / time-gap (LONGITUDINAL distance keeping) is read by headway_read_r2.py (run_assemble_a179.sh) and carried beside by assemble_a179.py; this file carries the family cell tables of bar 3
