# READ_ACFAM -- four families, bar 3 of ADD181 (one base, RH_s0)

TIER: T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged camera frames; the lead does not react); never driving performance

B 2000; seeds (bases) pooled: [0]; module sha256 0a4408b1f6abbc9c

## ADD181 bar 3: **{'U2M77-C0R0': 'FAIL', 'U2D3-C0R0': 'FAIL'}**
* U2M77-C0R0 (named arm U2M77 (bar 3 of ACTCONS-U2D)): FAIL; separated-worse cells (3): LONGITUDINAL:along_mae_m, LONGITUDINAL:speed_mae_mps, TACTICAL:ade_tac_m; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* U2D3-C0R0 (named arm U2D3 (bar 3 of ACTCONS-U2D)): FAIL; separated-worse cells (2): LONGITUDINAL:speed_mae_mps, TACTICAL:ade_tac_m; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* FLOOR C0R0b-C0R0 (beside (noise floor, seed 0 only)): FAIL; separated-worse cells (2): LATERAL:cross_mae_m, LATERAL:heading_mae_deg; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}

## Cells (D, 95% interval, floor C0R0b-C0R0 D)

### U2M77-C0R0
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0069 | [0.0011, 0.0127] | INSIDE-SPREAD | YES | -0.0262 |
| LONGITUDINAL:along_mae_m | 0.0141 | [0.0027, 0.0256] | INSIDE-SPREAD | YES | -0.0528 |
| LATERAL:cross_mae_m | 0.0079 | [-0.0039, 0.0200] | OPEN |  | 0.0230 |
| LATERAL:heading_mae_deg | 0.0512 | [-0.0053, 0.1137] | OPEN |  | 0.2023 |
| LATERAL:curvature_mae_1pm | 0.0006 | [-0.0036, 0.0053] | OPEN |  | 0.0021 |
| LATERAL:yaw_rate_mae_degps | -0.0043 | [-0.1460, 0.1771] | OPEN |  | -0.0407 |
| TACTICAL:lon_err_rate | -0.0017 | [-0.0075, 0.0050] | OPEN |  | -0.0058 |
| TACTICAL:lat_err_rate | 0.0008 | [-0.0042, 0.0063] | OPEN |  | 0.0058 |
| TACTICAL:joint_err_rate | 0.0004 | [-0.0050, 0.0063] | OPEN |  | 0.0017 |
| TACTICAL:ade_tac_m | 0.0253 | [0.0031, 0.0478] | INSIDE-SPREAD | YES | -0.0395 |
| STRATEGIC:pos_30m_tick3 | -0.0090 | [-0.1053, 0.0970] | NOT-SEPARATED |  | 0.0794 |
| STRATEGIC:pos_50m_tick3 | -0.0160 | [-0.1957, 0.1781] | NOT-SEPARATED |  | 0.1347 |
| STRATEGIC:pos_80m_tick3 | -0.0401 | [-0.3699, 0.3045] | NOT-SEPARATED |  | 0.0268 |

### U2D3-C0R0
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0058 | [0.0009, 0.0110] | INSIDE-SPREAD | YES | -0.0262 |
| LONGITUDINAL:along_mae_m | 0.0075 | [-0.0018, 0.0173] | OPEN |  | -0.0528 |
| LATERAL:cross_mae_m | 0.0052 | [-0.0049, 0.0161] | OPEN |  | 0.0230 |
| LATERAL:heading_mae_deg | 0.0623 | [-0.0004, 0.1339] | OPEN |  | 0.2023 |
| LATERAL:curvature_mae_1pm | 0.0014 | [-0.0026, 0.0061] | OPEN |  | 0.0021 |
| LATERAL:yaw_rate_mae_degps | 0.0711 | [-0.0928, 0.2489] | OPEN |  | -0.0407 |
| TACTICAL:lon_err_rate | -0.0013 | [-0.0071, 0.0042] | OPEN |  | -0.0058 |
| TACTICAL:lat_err_rate | -0.0042 | [-0.0096, 0.0013] | OPEN |  | 0.0058 |
| TACTICAL:joint_err_rate | -0.0054 | [-0.0108, 0.0000] | OPEN |  | 0.0017 |
| TACTICAL:ade_tac_m | 0.0177 | [0.0017, 0.0352] | INSIDE-SPREAD | YES | -0.0395 |
| STRATEGIC:pos_30m_tick3 | -0.2055 | [-0.3281, -0.0870] | BETTER |  | 0.0794 |
| STRATEGIC:pos_50m_tick3 | -0.3885 | [-0.6268, -0.1675] | BETTER |  | 0.1347 |
| STRATEGIC:pos_80m_tick3 | -0.7677 | [-1.1769, -0.3794] | BETTER |  | 0.0268 |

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

## Not read

## Gaps
* headway / time-gap (LONGITUDINAL distance keeping) is read by headway_read_r2.py (run_assemble_a181.sh) and carried beside by assemble_a181.py; this file carries the family cell tables of bar 3
