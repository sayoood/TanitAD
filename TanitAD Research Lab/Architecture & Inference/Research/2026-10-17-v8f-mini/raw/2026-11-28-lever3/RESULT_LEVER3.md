# RESULT LEVER3 (card PREREG_V8F_LEVER3_V2, sha256 707c5225, amendments AM1 to AM5): a longer stage B does not separate on the age cost

**Name of section 6: `LEVER3-NO-GAIN`** (aged tactical track error not separated). Read 2026-11-30, 15:28Z to 18:29Z, dev box CPU, by `read/read_seq.py`: status `READS_DONE`, every control PASS.

* Tier: **T1-kin** (rollout on the model's own actions over logged frames, readout K, executor of row 211). A diagnostic tier; not driving performance.
* Estimator: paired episode-cluster bootstrap, two levels (seeds, then episodes; B 2000), pooled over seeds 0 and 1. The interval answers "another draw of episodes"; the two seeds answer "another training run". The planner is deterministic, so inference variance is not sampled.
* Floor F: the spread of `D3K` over seeds 0 and 1, per cell.
* Evidence class: MEASURED (ours). Files: `read/RESULT_AGED.json`, `read/RESULT_FRESH_DECIDE.json`, `read/RESULT_AGED_DECIDE.json`, `read/NAMES.json`, `read/READ_SEQ.json`, `read/work/frozen/{q3,hw}_{fresh,aged}/`.
* Arms (MEASURED, `ARMS_TRAINED_20261130.json`): `D3K_sK`, RH's argv on the rebuilt union, 3,000 steps (1,419 s and 1,747 s on the RTX 4060); `D9K_sK`, the same with `--steps 9000` (4,947 s and 5,791 s). Checkpoints on private HF `Sayood/tanitad-v8f-rollhist-runs`, `lever3/runs_20261130/`, sha256 checked against the hub.
* Sign: every cell is an error, `D` = D9K minus D3K, below 0 means D9K is lower.

## 1. Primary: the age cost, aged `D9K - D3K` on the 1,271-window grid after a 30-step (6 s) pre-roll
| cell | D | interval | per seed (s0 / s1) | F | verdict |
|---|---|---|---|---|---|
| TACTICAL:ade_tac_m (primary) | **-0.769 m** | [-1.707, +0.087] | -1.420 / -0.119 | 0.701 | **NOT-SEPARATED** |

* The stated guess before data was 1 to 3 m lower. The point estimate lies below that range and its interval reaches +0.087 m.
* The HELPS bar needs three things: the interval below 0, both seeds below 0 and |D| > F. Two hold: both seeds are below 0, and |D| exceeds F by 0.068 m. The interval misses by 0.087 m.
* Each arm's own age cost (aged minus fresh on the same 1,271 windows, C5 form), tactical track error:

| arm | age cost | verdict |
|---|---|---|
| D3K | +13.321 m [+12.058, +14.640] | WORSE |
| D9K | +12.689 m [+11.551, +13.891] | WORSE |
| RH (pod), beside | +13.310 m | WORSE |

  The longer stage B takes back about 0.6 m of an age cost of about 13 m.
* Tactical track-error levels (ADE6 over all windows, q3 reader, m, s0 / s1): fresh D3K 2.459 / 2.330 and D9K 2.307 / 2.343; aged D3K 14.567 / 13.971 and D9K 13.409 / 13.915.

## 2. Four families, both ages (STRATEGIC in full)
### Aged (l3_aged, own-start handling of the pre-rolled runs; the read of record at this age)
| family | cell | D | interval | per seed | F | verdict |
|---|---|---|---|---|---|---|
| LONGITUDINAL | speed_mae_mps | -0.112 | [-0.228, +0.009] | -0.193 / -0.031 | 0.115 | NOT-SEPARATED |
| | along_mae_m | -0.494 | [-1.121, +0.132] | -0.927 / -0.061 | 0.489 | NOT-SEPARATED |
| | **family** | | | | | **NOT-SEPARATED** |
| LATERAL | heading_mae_deg | -1.409 | [-1.933, -0.947] | -1.499 / -1.320 | 1.059 | BETTER |
| | yaw_rate_mae_degps | -2.341 | [-4.176, -0.847] | -3.437 / -1.245 | 5.516 | NOT-SEPARATED (inside F) |
| | **family** | | | | | **MIXED** |
| TACTICAL | ade_tac_m | -0.769 | [-1.707, +0.087] | -1.420 / -0.119 | 0.701 | NOT-SEPARATED |
| | **family** | | | | | **NOT-SEPARATED** |
| STRATEGIC | checkpoint distance at 30 m arc | -0.234 | [-0.687, +0.154] | -0.286 / -0.181 | 0.492 | NOT-SEPARATED |
| | at 50 m | -0.449 | [-1.092, +0.137] | -0.504 / -0.395 | 1.286 | NOT-SEPARATED |
| | at 80 m | -0.759 | [-1.732, +0.175] | -0.922 / -0.595 | 2.083 | NOT-SEPARATED |
| | **family** | | | | | **NOT-SEPARATED** |

STRATEGIC levels, aged (m, s0 / s1, 30 / 50 / 80 m): D3K 13.39 / 12.90, 19.50 / 18.22, 30.03 / 27.94; D9K 13.10 / 12.73, 19.01 / 17.82, 29.14 / 27.35. STRATEGIC age cost: D3K +8.44 / +10.61 / +14.04 m, D9K +8.51 / +10.67 / +14.01 m, all WORSE.

### Fresh (eval-141, 2,399 windows, 141 episodes; the frozen readers, every control PASS; STRATEGIC from l3_aged)
| family | cell | D | interval | F (or spread) | verdict |
|---|---|---|---|---|---|
| LONGITUDINAL | speed_mae_mps | -0.037 | [-0.080, +0.004] | 0.040 | NOT-SEPARATED |
| | along_mae_m | -0.059 | [-0.156, +0.033] | 0.108 | NOT-SEPARATED |
| | **family** | | | | **NOT-SEPARATED** |
| LATERAL | cross_mae_m | -0.020 | [-0.046, +0.006] | 0.017 | OPEN |
| | heading_mae_deg | -0.132 | [-0.305, +0.055] | 0.198 | NOT-SEPARATED |
| | curvature_mae_1pm | -0.011 | [-0.022, +0.001] | 0.005 | OPEN |
| | yaw_rate_mae_degps | -0.714 | [-1.333, -0.157] | 0.164 | BETTER |
| | **family** | | | | **MIXED** |
| TACTICAL | ade_tac_m | -0.108 | [-0.268, +0.043] | 0.180 | NOT-SEPARATED |
| | lon_err_rate (manoeuvre decision) | -0.021 | [-0.044, -0.003] | 0.015 | BETTER |
| | lat_err_rate | -0.018 | [-0.027, -0.009] | 0.009 | BETTER |
| | joint_err_rate | -0.030 | [-0.049, -0.013] | 0.012 | BETTER |
| | **family (decide reads ade_tac_m)** | | | | **NOT-SEPARATED** |
| STRATEGIC | checkpoint distance at 30 m | -0.287 | [-0.401, -0.189] | 0.391 | NOT-SEPARATED (below 0, inside F) |
| | at 50 m | -0.431 | [-0.634, -0.263] | 0.733 | NOT-SEPARATED (below 0, inside F) |
| | at 80 m | -0.508 | [-0.870, -0.155] | 1.090 | NOT-SEPARATED (below 0, inside F) |
| | **family** | | | | **NOT-SEPARATED** |

Joint manoeuvre-class error levels, fresh: D3K 0.457 / 0.445, D9K 0.418 / 0.425. The three decision-rate cells are a post-hoc reading here: they name nothing, and each would need its own card.

## 3. Distance keeping: U, C, F
| age | cell | D9K - D3K | interval | F (or spread) | verdict | levels D3K / D9K (mean of seeds) |
|---|---|---|---|---|---|---|
| fresh | U model-induced unsafe rate | +0.0018 | [-0.0058, +0.0084] | 0.0125 | NOT-SEPARATED | 0.060 / 0.061 |
| fresh | C contact rate | +0.0000 | [-0.0024, +0.0024] | 0.0078 | OPEN | 0.013 / 0.013 |
| fresh | F falls behind > 10 m | -0.0389 | [-0.0687, -0.0174] | 0.0498 | INSIDE-SPREAD | 0.187 / 0.148 |
| aged (l3_aged) | U | +0.0089 | [-0.0035, +0.0244] | 0.0107 | NOT-SEPARATED; both seeds above 0 (+0.0071 / +0.0107) | 0.123 / 0.132 |
| aged | C (levels) | | | | | 0.037 / 0.042 |
| aged | F (levels) | | | | | 0.534 / 0.495 |

* U is not HIGHER at either age, and no family is WORSE at either age. So COST is not reached.
* **The beside aged frozen read**, which has no own-start handling, names nothing and agrees with the primary on the primary cell, bit for bit.
  * Position cells are equal in both readers: ade_tac_m, along_mae_m, and C and F levels.
  * The step-1 derivative cells differ: speed, heading, yaw rate and U. The frozen headway reader puts the aged D3K's U at 0.554, against 0.123 here. T1 readers prepend the origin, so the first step of a pre-rolled track gets a speed of its whole pre-roll offset, which makes a near-zero time gap at that step.
  * So the frozen aged levels of U, speed, heading and yaw rate are not levels of record.

## 4. The rebuild against the pod (beside: `D3K - RH (pod)`)
* Tactical track error: aged +0.004 m [-0.137, +0.140], fresh +0.004 m [-0.017, +0.023]. Both are NOT-SEPARATED.
* Fresh yaw rate +0.202 deg/s [+0.040, +0.385] is WORSE beyond its floor of 0.050.
* The dev-box rebuild (mixed encode, own banks) reproduces RH within 4 mm of tactical track error at both ages. Comparisons inside this rebuild therefore carry over to RH.

## 5. What this means, and the next lever (RULE ZERO)
* **The age cost is not a training-length lever at p 0.1.** Three times the stage-B steps takes back about 0.6 m of about 13 m, and that is not separated on two seeds. On the fresh windows the longer stage B improves manoeuvre decisions and yaw rate, and no family is worse.
* **Section 4's third-seed clause.** The card says *"a third seed only if a cell lands within the floor of a bar"*, and the primary cell lands within its floor of the HELPS bar on two counts (above). The PI's go covers seeds 0 and 1 only, so a third seed is a PI decision. Its cost (ESTIMATED from the measured runs): a bank on UE_s2.A at 2 to 5 h of CPU, about 0.45 + 1.5 GPU-h on the 4060, and 4 rollouts at about 0.6 h of CPU. ⚠️ Even a HELPS would leave about 12 m of the age cost in place.
* **The committed next (section 6): a deeper own-history bank.**
  * The present bank stores the own state at ticks 1 and 2, that is 2.0 and 4.0 s into the rollout (`v8f_dagger.py:41`, `TICKS = (1, 2)`; ROLLHIST card section 2). The aged read scores the model after 6.0 s, an age the bank never shows.
  * The next arm adds tick 3 (6.0 s) and keeps everything else of `D3K`, so the `D3K` arms and their rollouts serve as its control unchanged.
  * **Ceiling (INHERITED, ROLLHIST card section 9, coordinator rows 129-131, measured on the line model, not on RH):** at 6 s the tactical track error splits into a pose part (7.29 m, from the carried pose) and a state part (7.33 m, from the own state). Own-history training reaches only the state part. The pose part needs the recovery label for off-route states (`H-ST-RECOVERYLABEL-1`).
* **Blockers:** the deeper bank needs a generator change and its own card, both being built now (no GPU), then a PI go for its banks and training. The third seed needs a PI go.
