# VERDICT_HIERGAP (HIERREP gap rows; MEASURED once run; T1-kin (kinematic rollout on the model's own actions, logged scene); a diagnostic, never driving performance)

these rows complete the four metric families; they are not card criteria. STRATEGIC: PAUSED (PI item 25), never a pass.

Relaxation in force: --no-card-counts: six-seed label gate relaxed to the seeds given; these tags are not HIERREP arms

Estimator: two-level bootstrap seeds then episodes (B 2000, rng 0, paired draws; same engine as hierrep_read.py), exact sign-flip over seed differences, t interval (decides nothing); AUROC episode-weighted.
Differences are hierarchical minus flat. Part A rows: lower is better (negative = hierarchy better). Part B rows: higher is better (positive = hierarchy better). Label per R10 (HIER / FLAT / OPEN).

## HIER_vs_FLAT: seeds [0, 1, 2] (n = 3), 2399 windows, 141 episodes (T1-kin dump)
Part A units (window, knot with a lead): per seed [27582, 27582, 27582], windows with a unit [1063, 1063, 1063], episodes with a unit 74; time-gap denominator (logged tg >= 1.0 s) [25764, 25764, 25764]; rolled through the lead (hier / flat) [585, 710, 509] / [551, 626, 615]; cross-path offset > 2.0 m (hier / flat) [4593, 5707, 4856] / [4961, 5103, 5406].
Part B rows (seed 0, hierarchical arm): stop-goal rows all ticks 6662 (380 positive), tick 0 2246 (131 positive), episodes with a positive 25; lon rows 6175 (380 STOP).

| row | family | D [95 % interval A] | all d_s same sign | sign-flip p | label | n seeds |
|---|---|---|---|---|---|---|
| A:gap_abs | LONGITUDINAL (m) | +0.4669 [+0.1952, +0.7498] | True | 0.2500 | FLAT  | 3 |
| A:gap_signed | LONGITUDINAL (m) | +0.4883 [+0.2788, +0.7285] | True | 0.2500 | FLAT  | 3 |
| A:tg_abs | LONGITUDINAL (s) | +0.2593 [+0.1420, +0.3765] | True | 0.2500 | FLAT  | 3 |
| A:tg_share | LONGITUDINAL (share) | -0.0030 [-0.0080, +0.0019] | True | 0.2500 | OPEN  | 3 |
| B:stop_all | TACTICAL | -0.0039 [-0.0127, +0.0043] | True | 0.2500 | OPEN  | 3 |
| B:stop_t0 | TACTICAL | +0.0010 [-0.0136, +0.0176] | False | 1.0000 | OPEN  | 3 |
| B:lon_stop | TACTICAL | -0.0017 [-0.0132, +0.0076] | False | 0.7500 | OPEN  | 3 |
| B:goal_f1 | TACTICAL | -0.0269 [-0.0472, -0.0088] | True | 0.2500 | FLAT  | 3 |
| B:stop_auroc_all | TACTICAL | -0.0018 [-0.0314, +0.0283] | False | 1.0000 | OPEN  | 3 |
| B:stop_auroc_t0 | TACTICAL | +0.0099 [-0.0259, +0.0425] | False | 0.5000 | OPEN  | 3 |

## DAG_vs_FLATDAG: seeds [0, 1, 2] (n = 3), 2399 windows, 141 episodes (T1-kin dump)
Part A units (window, knot with a lead): per seed [27582, 27582, 27582], windows with a unit [1063, 1063, 1063], episodes with a unit 74; time-gap denominator (logged tg >= 1.0 s) [25764, 25764, 25764]; rolled through the lead (hier / flat) [925, 636, 633] / [573, 616, 522]; cross-path offset > 2.0 m (hier / flat) [2862, 3944, 3595] / [4467, 4505, 4752].
Part B rows (seed 0, hierarchical arm): stop-goal rows all ticks 6662 (380 positive), tick 0 2246 (131 positive), episodes with a positive 25; lon rows 6175 (380 STOP).

| row | family | D [95 % interval A] | all d_s same sign | sign-flip p | label | n seeds |
|---|---|---|---|---|---|---|
| A:gap_abs | LONGITUDINAL (m) | -0.1866 [-0.4034, +0.0432] | True | 0.2500 | OPEN  | 3 |
| A:gap_signed | LONGITUDINAL (m) | -0.7580 [-1.1403, -0.2925] | True | 0.2500 | HIER  | 3 |
| A:tg_abs | LONGITUDINAL (s) | -0.0373 [-0.2046, +0.1687] | False | 1.0000 | OPEN  | 3 |
| A:tg_share | LONGITUDINAL (share) | +0.0065 [-0.0034, +0.0183] | False | 0.5000 | OPEN  | 3 |
| B:stop_all | TACTICAL | -0.0014 [-0.0151, +0.0082] | False | 1.0000 | OPEN  | 3 |
| B:stop_t0 | TACTICAL | -0.0015 [-0.0186, +0.0096] | False | 1.0000 | OPEN  | 3 |
| B:lon_stop | TACTICAL | +0.0038 [-0.0079, +0.0164] | False | 0.5000 | OPEN  | 3 |
| B:goal_f1 | TACTICAL | -0.0168 [-0.0309, -0.0030] | True | 0.2500 | FLAT  | 3 |
| B:stop_auroc_all | TACTICAL | +0.0109 [-0.0133, +0.0389] | True | 0.2500 | OPEN  | 3 |
| B:stop_auroc_t0 | TACTICAL | +0.0474 [+0.0059, +0.0949] | True | 0.2500 | HIER  | 3 |

## Controls
* g3_completeness: {"PASS": true, "problems": [], "expect_files": 141}
* g2_identity: {"PASS": true, "max_abs_sum_per_metric": {"gap_abs": 0.0, "gap_signed": 0.0, "tg_abs": 0.0, "tg_share": 0.0}, "arm_used": "HIER seed 0", "n_units": 27582}
* g4_alignment: {"PASS": true, "median_abs_dv_mps": 0.07593568685408503, "n_units": 330984, "limit_mps": 0.5}
* g1_shuffle_HIER_vs_FLAT: {"PASS": null, "status": "NOT-INFORMATIVE (n seeds < 4)", "n_open_of_20_per_row": {"A:gap_abs": 13, "A:gap_signed": 13, "A:tg_abs": 13, "A:tg_share": 20, "B:stop_all": 20, "B:stop_t0": 20, "B:lon_stop": 20, "B:goal_f1": 13, "B:stop_auroc_all": 20, "B:stop_auroc_t0": 16}, "n_boot_control": 500, "nominal_rate_note": "rows must read OPEN in >= 18 of 20 draws"}
* g1_shuffle_DAG_vs_FLATDAG: {"PASS": null, "status": "NOT-INFORMATIVE (n seeds < 4)", "n_open_of_20_per_row": {"A:gap_abs": 20, "A:gap_signed": 13, "A:tg_abs": 15, "A:tg_share": 20, "B:stop_all": 16, "B:stop_t0": 16, "B:lon_stop": 16, "B:goal_f1": 13, "B:stop_auroc_all": 20, "B:stop_auroc_t0": 13}, "n_boot_control": 500, "nominal_rate_note": "rows must read OPEN in >= 18 of 20 draws"}
* ALL_PASS: True

## Named gaps that remain (not passes)
* A: the lead does not react to the rolled ego (logged scene replays the logged lead)
* A: only the along-path offset of the rolled ego enters the gap; lateral departure is counted (offset > 2.0 m), not scored
* A: knots with no lead in the lead file have no gap; lead identity and class are not in the file
* B: the label is multi-hot, so no argmax-selection confusion exists; token-wise rows only
* B: ticks 1 and 2 decide about frames seen from the rolled pose while the label belongs to the logged frame; tick 0 is printed beside the pooled row
* STRATEGIC: PAUSED (PI item 25), never a pass, never omitted
