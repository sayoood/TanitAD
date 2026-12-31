# READ_ACFAM -- four families, bar 3 of ADD180 (one base, RH_s0)

TIER: T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged camera frames; the lead does not react); never driving performance

B 2000; seeds (bases) pooled: [0]; module sha256 0a4408b1f6abbc9c

## ADD180 bar 3: **{'L1F-C0R0': 'PASS', 'U2-C0R0': 'FAIL'}**
* L1F-C0R0 (named arm L1F (bar 3 of ACTCONS-L1)): PASS; separated-worse cells (0): none; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* U2-C0R0 (named arm U2 (bar 3 of ACTCONS-U2)): FAIL; separated-worse cells (1): LATERAL:heading_mae_deg; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}
* FLOOR C0R0b-C0R0 (beside (noise floor, seed 0 only)): FAIL; separated-worse cells (2): LATERAL:cross_mae_m, LATERAL:heading_mae_deg; cells read 13; families {'LONGITUDINAL': 'READ', 'LATERAL': 'READ', 'TACTICAL': 'READ', 'STRATEGIC': 'READ'}

## Cells (D, 95% interval, floor C0R0b-C0R0 D)

### L1F-C0R0
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | 0.0028 | [-0.0010, 0.0066] | OPEN |  | -0.0262 |
| LONGITUDINAL:along_mae_m | 0.0028 | [-0.0053, 0.0111] | OPEN |  | -0.0528 |
| LATERAL:cross_mae_m | 0.0068 | [-0.0043, 0.0184] | OPEN |  | 0.0230 |
| LATERAL:heading_mae_deg | -0.0268 | [-0.1009, 0.0398] | OPEN |  | 0.2023 |
| LATERAL:curvature_mae_1pm | 0.0013 | [-0.0032, 0.0062] | OPEN |  | 0.0021 |
| LATERAL:yaw_rate_mae_degps | 0.0364 | [-0.1574, 0.2500] | OPEN |  | -0.0407 |
| TACTICAL:lon_err_rate | -0.0038 | [-0.0083, 0.0008] | OPEN |  | -0.0058 |
| TACTICAL:lat_err_rate | -0.0025 | [-0.0079, 0.0025] | OPEN |  | 0.0058 |
| TACTICAL:joint_err_rate | -0.0046 | [-0.0096, 0.0000] | OPEN |  | 0.0017 |
| TACTICAL:ade_tac_m | 0.0127 | [-0.0037, 0.0289] | OPEN |  | -0.0395 |
| STRATEGIC:pos_30m_tick3 | -0.0654 | [-0.1439, 0.0173] | NOT-SEPARATED |  | 0.0794 |
| STRATEGIC:pos_50m_tick3 | -0.1496 | [-0.2944, -0.0093] | BETTER |  | 0.1347 |
| STRATEGIC:pos_80m_tick3 | -0.3026 | [-0.6036, -0.0158] | BETTER |  | 0.0268 |

### U2-C0R0
| cell | D | interval | module verdict | worse | floor D |
|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | -0.0009 | [-0.0055, 0.0037] | OPEN |  | -0.0262 |
| LONGITUDINAL:along_mae_m | -0.0054 | [-0.0147, 0.0039] | OPEN |  | -0.0528 |
| LATERAL:cross_mae_m | 0.0044 | [-0.0049, 0.0142] | OPEN |  | 0.0230 |
| LATERAL:heading_mae_deg | 0.0820 | [0.0007, 0.2037] | INSIDE-SPREAD | YES | 0.2023 |
| LATERAL:curvature_mae_1pm | 0.0017 | [-0.0013, 0.0054] | OPEN |  | 0.0021 |
| LATERAL:yaw_rate_mae_degps | 0.0826 | [-0.0142, 0.1834] | OPEN |  | -0.0407 |
| TACTICAL:lon_err_rate | 0.0013 | [-0.0042, 0.0062] | OPEN |  | -0.0058 |
| TACTICAL:lat_err_rate | 0.0013 | [-0.0033, 0.0063] | OPEN |  | 0.0058 |
| TACTICAL:joint_err_rate | 0.0004 | [-0.0046, 0.0054] | OPEN |  | 0.0017 |
| TACTICAL:ade_tac_m | -0.0031 | [-0.0195, 0.0128] | OPEN |  | -0.0395 |
| STRATEGIC:pos_30m_tick3 | -0.0688 | [-0.1583, 0.0256] | NOT-SEPARATED |  | 0.0794 |
| STRATEGIC:pos_50m_tick3 | -0.0960 | [-0.2523, 0.0627] | NOT-SEPARATED |  | 0.1347 |
| STRATEGIC:pos_80m_tick3 | -0.1007 | [-0.4148, 0.2153] | NOT-SEPARATED |  | 0.0268 |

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
* headway / time-gap (LONGITUDINAL distance keeping) is read by headway_read_r2.py (run_assemble_a180.sh) and carried beside by assemble_a180.py; this file carries the family cell tables of bar 3
