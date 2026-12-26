# VERDICT_A176 -- ADD176 (INT vs the route-matched control CTLr)

TIER: T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged frames; the lead does not react): diagnostic, never driving performance

Estimator: paired episode-cluster bootstrap pooled over the two bases (RH_s0, RH_s1), B 2,000, rng 0; family cells two-level (seeds = bases, then episodes)

## Name: **INT-COSTS**

* controls all pass: True (q3 True, strategic True, headway True, eval caches {'E0': True, 'E1_s0': True})
* family or headway cells separated worse (INT - CTLr): LATERAL:yaw_rate_mae_degps
* U or C separated better beyond the floor: none; separated better but not beyond the floor: none
* name if the headway cells are NOT part of the worse test (decision D1): INT-COSTS

## INT-CTLr (PRIMARY (AM1))

| cell | D | interval | worse | better | floor D | beyond floor |
|---|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0051 | [-0.0045, +0.0158] |  |  | -0.0290 | no |
| LONGITUDINAL:along_mae_m | +0.0096 | [-0.0120, +0.0327] |  |  | -0.0582 | no |
| LATERAL:cross_mae_m | -0.0060 | [-0.0238, +0.0130] |  |  | +0.0145 | no |
| LATERAL:heading_mae_deg | -0.0573 | [-0.1526, +0.0175] |  |  | +0.1192 | no |
| LATERAL:curvature_mae_1pm | +0.0048 | [-0.0004, +0.0102] |  |  | -0.0027 | YES |
| LATERAL:yaw_rate_mae_degps | +0.2173 | [+0.0182, +0.4343] | YES |  | -0.1631 | YES |
| TACTICAL:lon_err_rate | +0.0096 | [-0.0085, +0.0286] |  |  | +0.0017 | YES |
| TACTICAL:lat_err_rate | -0.0002 | [-0.0083, +0.0075] |  |  | -0.0038 | no |
| TACTICAL:joint_err_rate | +0.0063 | [-0.0098, +0.0225] |  |  | -0.0038 | YES |
| TACTICAL:ade_tac_m | +0.0028 | [-0.0307, +0.0373] |  |  | -0.0684 | no |
| STRATEGIC:pos_30m_tick3 | -0.0029 | [-0.0992, +0.1016] |  |  | -0.0616 | no |
| STRATEGIC:pos_50m_tick3 | +0.0204 | [-0.1388, +0.1849] |  |  | -0.0481 | no |
| STRATEGIC:pos_80m_tick3 | +0.1969 | [-0.1257, +0.5193] |  |  | +0.0876 | YES |
| HEADWAY:U | +0.0027 | [-0.0066, +0.0127] |  |  | +0.0036 | no |
| HEADWAY:C | -0.0008 | [-0.0073, +0.0053] |  |  | -0.0047 | no |
| HEADWAY:F | +0.0062 | [-0.0054, +0.0200] |  |  | -0.0078 | no |

## INT-CTL (beside (decides nothing))

| cell | D | interval | worse | better | floor D | beyond floor |
|---|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0053 | [-0.0048, +0.0159] |  |  | -0.0290 | no |
| LONGITUDINAL:along_mae_m | +0.0077 | [-0.0135, +0.0312] |  |  | -0.0582 | no |
| LATERAL:cross_mae_m | -0.0006 | [-0.0193, +0.0191] |  |  | +0.0145 | no |
| LATERAL:heading_mae_deg | -0.0515 | [-0.1228, +0.0200] |  |  | +0.1192 | no |
| LATERAL:curvature_mae_1pm | +0.0029 | [-0.0021, +0.0081] |  |  | -0.0027 | YES |
| LATERAL:yaw_rate_mae_degps | +0.1296 | [-0.0629, +0.3351] |  |  | -0.1631 | no |
| TACTICAL:lon_err_rate | +0.0083 | [-0.0056, +0.0231] |  |  | +0.0017 | YES |
| TACTICAL:lat_err_rate | -0.0023 | [-0.0096, +0.0046] |  |  | -0.0038 | no |
| TACTICAL:joint_err_rate | +0.0023 | [-0.0108, +0.0154] |  |  | -0.0038 | no |
| TACTICAL:ade_tac_m | +0.0071 | [-0.0291, +0.0437] |  |  | -0.0684 | no |
| STRATEGIC:pos_30m_tick3 | -0.0377 | [-0.1428, +0.0637] |  |  | -0.0616 | no |
| STRATEGIC:pos_50m_tick3 | -0.0332 | [-0.2088, +0.1391] |  |  | -0.0481 | no |
| STRATEGIC:pos_80m_tick3 | +0.0818 | [-0.2153, +0.3947] |  |  | +0.0876 | no |
| HEADWAY:U | +0.0053 | [+0.0000, +0.0112] |  |  | +0.0036 | YES |
| HEADWAY:C | -0.0016 | [-0.0102, +0.0048] |  |  | -0.0047 | no |
| HEADWAY:F | +0.0039 | [-0.0105, +0.0203] |  |  | -0.0078 | no |

## CTLr-CTL (beside (decides nothing))

| cell | D | interval | worse | better | floor D | beyond floor |
|---|---|---|---|---|---|---|
| LONGITUDINAL:speed_mae_mps | +0.0002 | [-0.0040, +0.0043] |  |  | -0.0290 | no |
| LONGITUDINAL:along_mae_m | -0.0018 | [-0.0114, +0.0072] |  |  | -0.0582 | no |
| LATERAL:cross_mae_m | +0.0053 | [-0.0039, +0.0163] |  |  | +0.0145 | no |
| LATERAL:heading_mae_deg | +0.0080 | [-0.0437, +0.0718] |  |  | +0.1192 | no |
| LATERAL:curvature_mae_1pm | -0.0014 | [-0.0044, +0.0011] |  |  | -0.0027 | no |
| LATERAL:yaw_rate_mae_degps | -0.0801 | [-0.1887, +0.0130] |  |  | -0.1631 | no |
| TACTICAL:lon_err_rate | -0.0013 | [-0.0079, +0.0056] |  |  | +0.0017 | no |
| TACTICAL:lat_err_rate | -0.0021 | [-0.0071, +0.0025] |  |  | -0.0038 | no |
| TACTICAL:joint_err_rate | -0.0040 | [-0.0098, +0.0015] |  |  | -0.0038 | YES |
| TACTICAL:ade_tac_m | +0.0043 | [-0.0115, +0.0208] |  |  | -0.0684 | no |
| STRATEGIC:pos_30m_tick3 | -0.0348 | [-0.0894, +0.0183] |  |  | -0.0616 | no |
| STRATEGIC:pos_50m_tick3 | -0.0533 | [-0.1440, +0.0396] |  |  | -0.0481 | YES |
| STRATEGIC:pos_80m_tick3 | -0.1151 | [-0.2946, +0.0769] |  |  | +0.0876 | YES |
| HEADWAY:U | +0.0027 | [-0.0036, +0.0109] |  |  | +0.0036 | no |
| HEADWAY:C | -0.0008 | [-0.0037, +0.0023] |  |  | -0.0047 | no |
| HEADWAY:F | -0.0023 | [-0.0082, +0.0022] |  |  | -0.0078 | no |

## Gaps and decisions
* headway / time-gap (LONGITUDINAL distance keeping) is read by headway_read_r2.py in reads_acfam.sh, not here; this file carries the four family cell tables of bar 3
* mechanism read (T0, ADD155 A1 probe of the lead gap at L2/L3, INT vs CTLr, 30-60 m bin; names nothing) is NOT in this assemble
