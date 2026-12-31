# E3 final-read verdict: FAIL  (refcv9 (EMA-73280) vs refcv8)

PASS = every bold bar + W1, W2, MAP-4, MAP-5 (BOX-4 beside); a missed bar is reported FAILED as written, then the section-5.4 lever runs (Rule Zero).

K-BASE: TRUE

| bar | status | split | tier | seeds not PASS |
|---|---|---|---|---|
| MAP-1 | **FAIL** | hold | T1 self-action open loop (not driving performance) | 0,1 |
| MAP-2 | **FAIL** | hold | T0 (label level) | - |
| MAP-3 | **FAIL** | hold | T0 (label level) | - |
| MAP-4 | **PASS** | hold | T0 (label level) | - |
| MAP-5 | **FAIL** | hold | T0 (label level) | - |
| BOX-1 | **FAIL** | hold | T0 (label level) | - |
| BOX-2 | **FAIL** | hold | T0 (label level) | - |
| BOX-3 | **FAIL** | hold | T0 (label level) | - |
| BOX-4 (beside) | **BESIDE** | hold | T0 (label level) | - |
| FAM-1 | **FAIL** | all | T1 self-action open loop (not driving performance) | 0,1 |
| FAM-2 | **FAIL** | hold | T1 self-action open loop (not driving performance) | 0,1 |
| W1 | **FAIL** | all | T1 self-action open loop (not driving performance) | 0,1 |
| W2 | **PASS** | all | T1 self-action open loop (not driving performance) | - |
| W4 | **PASS** | all | T1 self-action open loop (not driving performance) | - |
| W5 | **FAIL** | all | T1 self-action open loop (not driving performance) | 0,1 |

FAILED as written: MAP-1 -- next lever: map good / selector ignores it: critic weight + candidate generation filtered by own drv_sdf at train time (5.4 'MAP-2 PASS, MAP-1 FAIL')

FAILED as written: MAP-2 -- next lever: 0-5 m only: T1 temporal (needs D3); 5-40 m: the next Q1-branch lever not yet in the run (5.4)

FAILED as written: MAP-3 -- next lever: map representation lever (5.4 MAP-2 FAIL at 5-40 m family): next Q1-branch lever

FAILED as written: MAP-5 -- next lever: identity broken: the writer / mask path is wrong, not a tuning matter

FAILED as written: BOX-1 -- next lever: BOX-1 PASS / BOX-2 FAIL at 40-60 m -> LiDAR depth (D4); otherwise the box-head lever of 4.3 (B2/B3/B4)

FAILED as written: BOX-2 -- next lever: far range: LiDAR depth (D4); long-range adaptive queries with range-modulated DN at 80-100 m (5.4)

FAILED as written: BOX-3 -- next lever: de-dup not trained in: in-loss BEV-NMS (B3') if not in; more DN groups (5.4)

FAILED as written: FAM-1 -- next lever: name the row; attribute with the trace-fixed method (MAPFT K-PLAN-ID) and E2 K0 vs K2 (5.4)

FAILED as written: FAM-2 -- next lever: name the row; planner wiring (C8) / critic weight

FAILED as written: W1 -- next lever: decel gating / H2cn stage

FAILED as written: W5 -- next lever: reported FIRST, no ship request: the planner does not use the camera beyond the ego inputs (5.4)

## four families, inference seed 0
* LONGITUDINAL: FAIL (n rows 12)
* LATERAL: FAIL (n rows 5)
* TACTICAL: FAIL (n rows 3)
* STRATEGIC: REPORT-ONLY -- REPORT-ONLY: the strategic layer was switched back on by the PI on 2026-11-16 and is reported in full; FAM-1 is the bar of REFCV9_DESIGN section 5, sealed over LONGITUDINAL / LATERAL / TACTICAL / ade_m (STRATEGIC was outside it), so STRATEGIC rows are shown BESIDE FAM-1 and never enter it; never a pass, never omitted.

## four families, inference seed 1
* LONGITUDINAL: FAIL (n rows 12)
* LATERAL: PASS (n rows 5)
* TACTICAL: FAIL (n rows 3)
* STRATEGIC: NOT-SUPPLIED -- NOT-SUPPLIED: the families input carried no STRATEGIC rows (never a pass, never omitted); the strategic numbers are computed by taniteval/tools/openloop_suite.py:943 (_strategic_block: the route head vs the v2.1 route label under nav true / shuffled / zero; headline at :1140) and taniteval/tools/refcv3_arm.py:2646 (_navcomp_row) and are not yet paired {delta, lo, hi, separated, better} rows, so none reach this reader; reported BESIDE FAM-1, outside it.

STRATEGIC: REPORT-ONLY: the strategic layer was switched back on by the PI on 2026-11-16 and is reported in full; FAM-1 is the bar of REFCV9_DESIGN section 5, sealed over LONGITUDINAL / LATERAL / TACTICAL / ade_m (STRATEGIC was outside it), so STRATEGIC rows are shown BESIDE FAM-1 and never enter it; never a pass, never omitted.
Splits: perception, map and S6c bars on HOLD (eval139 odd half); four families and W1/W2/W4/W5 on all of eval139 (design 5.1); a DEV input is refused
Seeds: planner bars at inference seeds 0 AND 1 (both must hold); perception read once (deterministic)
Estimator: paired episode-cluster bootstrap B 2000 seed 0 over EPISODES (taniteval/ci.py); never overlapping_holdout_se
Caveat: H-ESTIM-SEED-1: the paired interval answers another draw of EPISODES, not another TRAINING run; ONE training run per arm -- training variance at full length not estimated (design 5.3). Perception = T0 label level; planner = T1 self-action open loop on logged eval139 frames (not driving performance).
