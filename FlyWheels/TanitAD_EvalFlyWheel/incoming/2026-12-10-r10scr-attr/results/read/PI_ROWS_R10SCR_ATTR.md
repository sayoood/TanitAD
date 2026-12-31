# R10-SCR attribution read: selector vs decoder (navtest, EMA 21,837, 2 inference seeds)

MEASURED. NAVSIM v1.1 PDMS (x100), non-reactive, open loop, model-own plan; estimator: paired episode-cluster bootstrap (log_name 136 clusters, nuplan_drive 44). Sealed card `PREREG_R10SCR_ATTR.md` (sha256 f4b19453...). Verdict file `R10_R10SCR_ATTR_VERDICT.json`.

**Outcome: SELECTOR-DOMINANT.** R = +2.2214 (threshold +1.09); recovered fraction of the heads' loss 1.018; R above threshold: True; separated above 0 at both seeds, log and drive: True. Named next arm: fix the selector with ZERO training first: an EP calibration of the rank key (pre-registered before it is run); then a selector-only training change.

| read | s0 | s1 |
|---|---|---|
| attr (R10-SCR EMA, ranked by A1X-C's blended key) | 84.1148 | 84.0838 |
| heads (R10-SCR as trained: ranked by its heads) | 81.8923 | 81.8634 |
| A1X-C (control) | 84.0963 | 84.0254 |

Controls: 15/15 pass; failed: none.

## attr minus heads (the selector's effect), all 12,146 tokens

| score | seed | delta x100 | CI log | CI drive | W/T/L |
|---|---|---|---|---|---|
| PDMS | s0 | +2.2225 | [+1.2591, +3.1241] | [+1.3675, +3.1681] | 6923/3097/2126 |
| PDMS | s1 | +2.2204 | [+1.3322, +3.1115] | [+1.3466, +3.1483] | 6909/3106/2131 |
| NC | s0 | -0.9345 | [-1.4035, -0.4731] | [-1.4184, -0.4800] | 155/11741/250 |
| NC | s1 | -0.8562 | [-1.3371, -0.3768] | [-1.3601, -0.3924] | 176/11709/261 |
| DAC | s0 | +0.1811 | [-0.4944, +0.8526] | [-0.5508, +1.0336] | 445/11278/423 |
| DAC | s1 | +0.1070 | [-0.5286, +0.7848] | [-0.5977, +0.9259] | 430/11299/417 |
| TTC | s0 | -2.0830 | [-3.1152, -1.1101] | [-3.2400, -0.9788] | 392/11109/645 |
| TTC | s1 | -1.8607 | [-2.8082, -0.9047] | [-2.8899, -0.8985] | 416/11088/642 |
| EP | s0 | +7.7059 | [+6.8411, +8.5162] | [+6.9273, +8.5553] | 7108/3278/1760 |
| EP | s1 | +7.6526 | [+6.8158, +8.5158] | [+6.8622, +8.5414] | 7084/3281/1781 |

## attr minus A1X-C (R10-SCR's decoder under A1X-C's key), all 12,146 tokens

| score | seed | delta x100 | CI log | CI drive | W/T/L |
|---|---|---|---|---|---|
| PDMS | s0 | +0.0185 | [-0.2630, +0.3307] | [-0.3162, +0.3239] | 3683/4485/3978 |
| PDMS | s1 | +0.0585 | [-0.2382, +0.3724] | [-0.2076, +0.2853] | 3660/4471/4015 |
| NC | s0 | -0.0494 | [-0.1888, +0.0992] | [-0.1967, +0.0891] | 51/12042/53 |
| NC | s1 | -0.1400 | [-0.3254, +0.0475] | [-0.3017, +0.0393] | 48/12034/64 |
| DAC | s0 | +0.1482 | [-0.1162, +0.4429] | [-0.1625, +0.4294] | 145/11874/127 |
| DAC | s1 | +0.3129 | [+0.0369, +0.5953] | [+0.0437, +0.5440] | 143/11898/105 |
| TTC | s0 | -0.1070 | [-0.3482, +0.1260] | [-0.3548, +0.1416] | 94/11945/107 |
| TTC | s1 | -0.2388 | [-0.4897, -0.0160] | [-0.4625, -0.0417] | 93/11931/122 |
| EP | s0 | +0.0751 | [-0.2210, +0.3791] | [-0.2321, +0.3670] | 3650/4550/3946 |
| EP | s1 | +0.1153 | [-0.1865, +0.4211] | [-0.1587, +0.3577] | 3634/4539/3973 |

## Beside, deciding nothing

* EP attr minus heads x100: s0 +7.7059, s1 +7.6526.
* Selected-plan path length mean (m): attr 20.128, heads 17.403, A1X-C 20.115; plans under 1 m: attr 0.0140, heads 0.0472, A1X-C 0.0128.
* The R10-SCR card's own outcome row for attr vs A1X-C (decides nothing here): ADVERSE; metric guard {"worse_at_seeds": {"NC": [], "DAC": [], "TTC": ["s1"], "EP": []}, "worse_at_log_level_only_beside": {"NC": [], "DAC": [], "TTC": [], "EP": []}, "holds": false}; CAP guard holds: True.

## Four metric families, attr minus A1X-C (paired episode-cluster bootstrap, T1 minus T1)

* R8_LEGAL: 12 cells, separated: 4: longitudinal.LON_accel_mae_mps2 +0.0039 [+0.0023, +0.0054]; lateral.LAT_yaw_rate_mae_radps +0.0005 [+0.0002, +0.0007]; lateral.LAT_curvature_mae_1pm +0.0002 [+0.0001, +0.0003]; lateral.LAT_yaw_rate_mae_masked_radps +0.0005 [+0.0002, +0.0007].
  unavailable (per family, with reason): {"strategic": {"status": "UNAVAILABLE", "n": 12146, "reason": "NavSim scores no strategic decision and the refcv8 NavSim bridge exports no strategic output; the PhysicalAI battery carries the strategic family"}, "longitudinal.distance_keeping": {"status": "UNAVAILABLE", "n": 12146, "reason": "no lead-agent track on the NavSim bridge (taniteval/adapters/navsim.py lead_block); a WORK ITEM, not a pass"}}
* R8_LEGAL_s1: 12 cells, separated: 8: ADE.ade_m -0.0062 [-0.0110, -0.0017]; ADE.fde_m -0.0170 [-0.0301, -0.0049]; longitudinal.LON_speed_mae_mps -0.0035 [-0.0063, -0.0009]; longitudinal.LON_along_mae_m -0.0065 [-0.0108, -0.0026]; longitudinal.LON_accel_mae_mps2 +0.0042 [+0.0029, +0.0056]; lateral.LAT_yaw_rate_mae_radps +0.0003 [+0.0000, +0.0005]; lateral.LAT_curvature_mae_1pm +0.0002 [+0.0001, +0.0002]; lateral.LAT_yaw_rate_mae_masked_radps +0.0003 [+0.0000, +0.0005].
  unavailable (per family, with reason): {"strategic": {"status": "UNAVAILABLE", "n": 12146, "reason": "NavSim scores no strategic decision and the refcv8 NavSim bridge exports no strategic output; the PhysicalAI battery carries the strategic family"}, "longitudinal.distance_keeping": {"status": "UNAVAILABLE", "n": 12146, "reason": "no lead-agent track on the NavSim bridge (taniteval/adapters/navsim.py lead_block); a WORK ITEM, not a pass"}}
* STRATEGIC: refc runs with the strategic layer off (`strategic_off`); the family has no prediction to score on this arm (see `unavailable`).

## Every separated-worse row (CLAUDE.md: every failing row goes to the PI)

### attr minus heads

* attr minus heads, all tokens NC s0: -0.9345, CI log [-1.4035, -0.4731], n 12146
* attr minus heads, all tokens NC s1: -0.8562, CI log [-1.3371, -0.3768], n 12146
* attr minus heads, all tokens TTC s0: -2.0830, CI log [-3.1152, -1.1101], n 12146
* attr minus heads, all tokens TTC s1: -1.8607, CI log [-2.8082, -0.9047], n 12146
* attr minus heads, cap9 PDMS s1: -9.5722, CI log [-17.7835, -4.7033], n 91
* attr minus heads, cap5_b_braking PDMS s1: -3.4375, CI log [-6.9574, -0.2489], n 762

### attr minus A1X-C

* all tokens TTC s1: -0.2388, CI log [-0.4897, -0.016], n 12146, deciding True
* all_tokens TTC s1: -0.2388, CI log [-0.4897, -0.016], n 12146, deciding False (slice sub-score beside; not a sealed deciding row (HANDOFF D4))
* cap2_left PDMS s0: -3.8294, CI log [-8.4611, -0.0608], n 64, deciding False
* cap2_left EP s0: -4.8856, CI log [-11.3254, -0.1441], n 64, deciding False (slice sub-score beside; not a sealed deciding row (HANDOFF D4))
* cap3_turn_right TTC s1: -0.9524, CI log [-2.0047, -0.1143], n 945, deciding False (slice sub-score beside; not a sealed deciding row (HANDOFF D4))
* cap6_red TTC s0: -0.6989, CI log [-1.404, -0.0563], n 1574, deciding False (slice sub-score beside; not a sealed deciding row (HANDOFF D4))
* cap5_c_stopped_queue PDMS s1: -0.7332, CI log [-1.4382, -0.092], n 1607, deciding False
* cap5_c_stopped_queue NC s1: -0.8712, CI log [-1.5348, -0.3079], n 1607, deciding False (slice sub-score beside; not a sealed deciding row (HANDOFF D4))
* cap5_c_stopped_queue EP s1: -0.8138, CI log [-1.6203, -0.0724], n 1607, deciding False (slice sub-score beside; not a sealed deciding row (HANDOFF D4))
* cap5_d_cut_in TTC s1: -0.8090, CI log [-1.4776, -0.2036], n 2225, deciding False (slice sub-score beside; not a sealed deciding row (HANDOFF D4))
