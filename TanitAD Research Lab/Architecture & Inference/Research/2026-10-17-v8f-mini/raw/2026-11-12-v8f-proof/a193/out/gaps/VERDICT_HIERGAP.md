# VERDICT_HIERGAP (HIERREP gap rows; MEASURED once run; T1-kin (kinematic rollout on the model's own actions, logged scene); a diagnostic, never driving performance)

these rows complete the four metric families; they are not card criteria. STRATEGIC: PAUSED (PI item 25), never a pass.

Relaxation in force: --no-card-counts: six-seed label gate relaxed to the seeds given; these tags are not HIERREP arms

Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0, paired draws; same engine as hierrep_read.py), exact sign-flip over seed differences, t interval (decides nothing); AUROC episode-weighted.
Differences are hierarchical minus flat. Part A rows: lower is better (negative = hierarchy better). Part B rows: higher is better (positive = hierarchy better). Label per R10 (HIER / FLAT / OPEN).

## HIER_vs_FLAT: seeds [0, 1, 2] (n = 3), 2399 windows, 141 episodes (T1-kin dump)
Part A units (window, knot with a lead): per seed [27582, 27582, 27582], windows with a unit [1063, 1063, 1063], episodes with a unit 74; time-gap denominator (logged tg >= 1.0 s) [25764, 25764, 25764]; rolled through the lead (hier / flat) [341, 453, 286] / [385, 447, 290]; cross-path offset > 2.0 m (hier / flat) [5370, 5919, 4989] / [5724, 5291, 5310].
Part B rows (seed 0, hierarchical arm): stop-goal rows all ticks 6662 (380 positive), tick 0 2246 (131 positive), episodes with a positive 25; lon rows 6175 (380 STOP).

| row | family | D [95 % interval A] | all d_s same sign | sign-flip p | label | n seeds |
|---|---|---|---|---|---|---|
| A:gap_abs | LONGITUDINAL (m) | +0.2093 [-0.1235, +0.5010] | False | 0.5000 | OPEN  | 3 |
| A:gap_signed | LONGITUDINAL (m) | +0.0652 [-0.2770, +0.3751] | False | 0.7500 | OPEN  | 3 |
| A:tg_abs | LONGITUDINAL (s) | +0.0992 [-0.2981, +0.5206] | False | 0.7500 | OPEN  | 3 |
| A:tg_share | LONGITUDINAL (share) | +0.0040 [-0.0041, +0.0127] | False | 0.5000 | OPEN  | 3 |
| B:stop_all | TACTICAL | +0.0060 [-0.0112, +0.0227] | True | 0.2500 | OPEN  | 3 |
| B:stop_t0 | TACTICAL | +0.0006 [-0.0185, +0.0171] | False | 1.0000 | OPEN  | 3 |
| B:lon_stop | TACTICAL | +0.0067 [-0.0185, +0.0354] | False | 1.0000 | OPEN  | 3 |
| B:goal_f1 | TACTICAL | -0.0160 [-0.0342, +0.0032] | True | 0.2500 | OPEN  | 3 |
| B:stop_auroc_all | TACTICAL | +0.0105 [-0.0147, +0.0347] | True | 0.2500 | OPEN  | 3 |
| B:stop_auroc_t0 | TACTICAL | +0.0142 [-0.0102, +0.0373] | False | 0.5000 | OPEN  | 3 |

## DAG_vs_FLATDAG: seeds [0, 1, 2] (n = 3), 2399 windows, 141 episodes (T1-kin dump)
Part A units (window, knot with a lead): per seed [27582, 27582, 27582], windows with a unit [1063, 1063, 1063], episodes with a unit 74; time-gap denominator (logged tg >= 1.0 s) [25764, 25764, 25764]; rolled through the lead (hier / flat) [390, 575, 495] / [396, 450, 480]; cross-path offset > 2.0 m (hier / flat) [3202, 3355, 2997] / [3845, 4017, 4136].
Part B rows (seed 0, hierarchical arm): stop-goal rows all ticks 6662 (380 positive), tick 0 2246 (131 positive), episodes with a positive 25; lon rows 6175 (380 STOP).

| row | family | D [95 % interval A] | all d_s same sign | sign-flip p | label | n seeds |
|---|---|---|---|---|---|---|
| A:gap_abs | LONGITUDINAL (m) | -0.0654 [-0.1636, +0.0341] | True | 0.2500 | OPEN  | 3 |
| A:gap_signed | LONGITUDINAL (m) | -0.3782 [-0.5430, -0.1996] | True | 0.2500 | HIER  | 3 |
| A:tg_abs | LONGITUDINAL (s) | -0.2449 [-0.4280, -0.0625] | True | 0.2500 | HIER  | 3 |
| A:tg_share | LONGITUDINAL (share) | +0.0066 [-0.0023, +0.0156] | False | 0.5000 | OPEN  | 3 |
| B:stop_all | TACTICAL | -0.0024 [-0.0189, +0.0119] | False | 1.0000 | OPEN  | 3 |
| B:stop_t0 | TACTICAL | +0.0086 [-0.0053, +0.0266] | True | 0.2500 | OPEN  | 3 |
| B:lon_stop | TACTICAL | -0.0029 [-0.0220, +0.0171] | False | 0.7500 | OPEN  | 3 |
| B:goal_f1 | TACTICAL | -0.0139 [-0.0339, +0.0048] | False | 0.5000 | OPEN  | 3 |
| B:stop_auroc_all | TACTICAL | +0.0108 [-0.0105, +0.0314] | True | 0.2500 | OPEN  | 3 |
| B:stop_auroc_t0 | TACTICAL | +0.0089 [-0.0087, +0.0267] | True | 0.2500 | OPEN  | 3 |

## Controls
* g3_completeness: {"PASS": true, "problems": [], "expect_files": 141}
* g2_identity: {"PASS": true, "max_abs_sum_per_metric": {"gap_abs": 0.0, "gap_signed": 0.0, "tg_abs": 0.0, "tg_share": 0.0}, "arm_used": "HIER seed 0", "n_units": 27582}
* g4_alignment: {"PASS": true, "median_abs_dv_mps": 0.07593568685408503, "n_units": 330984, "limit_mps": 0.5}
* g1_shuffle_HIER_vs_FLAT: {"PASS": null, "status": "NOT-INFORMATIVE (n seeds < 4)", "n_open_of_20_per_row": {"A:gap_abs": 15, "A:gap_signed": 15, "A:tg_abs": 20, "A:tg_share": 20, "B:stop_all": 20, "B:stop_t0": 20, "B:lon_stop": 20, "B:goal_f1": 20, "B:stop_auroc_all": 20, "B:stop_auroc_t0": 20}, "n_boot_control": 500, "nominal_rate_note": "rows must read OPEN in >= 18 of 20 draws"}
* g1_shuffle_DAG_vs_FLATDAG: {"PASS": null, "status": "NOT-INFORMATIVE (n seeds < 4)", "n_open_of_20_per_row": {"A:gap_abs": 20, "A:gap_signed": 13, "A:tg_abs": 13, "A:tg_share": 16, "B:stop_all": 20, "B:stop_t0": 20, "B:lon_stop": 20, "B:goal_f1": 20, "B:stop_auroc_all": 20, "B:stop_auroc_t0": 20}, "n_boot_control": 500, "nominal_rate_note": "rows must read OPEN in >= 18 of 20 draws"}
* ALL_PASS: True

## Named gaps that remain (not passes)
* A: the lead does not react to the rolled ego (logged scene replays the logged lead)
* A: only the along-path offset of the rolled ego enters the gap; lateral departure is counted (offset > 2.0 m), not scored
* A: knots with no lead in the lead file have no gap; lead identity and class are not in the file
* B: the label is multi-hot, so no argmax-selection confusion exists; token-wise rows only
* B: ticks 1 and 2 decide about frames seen from the rolled pose while the label belongs to the logged frame; tick 0 is printed beside the pooled row
* STRATEGIC: PAUSED (PI item 25), never a pass, never omitted
