# nt-r10rl-veto-s0, stage 2 (the offline read): OFFLINE-PASS, by a margin of 0.014 (2026-12-23, MM 4a3d05)

> **CORRECTION 2026-12-23 (`D-R10RL-PLANGRID-1`, `../plan_grid_fix/README.md`).** Every family row below (LONGITUDINAL, LATERAL, TACTICAL, STRATEGIC, distance keeping) was computed on the wrong time grid: the plan's knots at 0.5, 1, 1.5, 2, 3, 4, 5, 6 s were read as 0.5 .. 4.0 s. **Those rows are withdrawn; the table in this block replaces them.** The scores, the five clauses, the outcome and every PDMS / fan row are unaffected (the labeller knows the knot times).

### The four families, corrected (delta > 0 = this arm better; B / W = separated better / worse, ns = not separated)

| family, metric (base level, hold seed 0) | sample 0 | sample 1 | hold 0 | hold 1 |
|---|---|---|---|---|
| LONGITUDINAL target_speed_error (0.702 m/s) | -0.011 [-0.034, +0.010] ns | -0.012 [-0.035, +0.007] ns | +0.000 [-0.012, +0.013] ns | -0.003 [-0.017, +0.011] ns |
| LATERAL cross_track_error (0.522 m) | +0.003 [-0.012, +0.015] ns | +0.002 [-0.012, +0.014] ns | +0.004 [-0.004, +0.012] ns | +0.000 [-0.010, +0.010] ns |
| LATERAL heading_error (12.00 deg) | -0.31 [-1.95, +1.19] ns | -0.11 [-1.33, +1.07] ns | -0.06 [-0.90, +0.82] ns | +0.05 [-0.73, +0.93] ns |
| LATERAL yaw_rate_error (0.0306 rad/s) | -0.0001 [-0.0004, +0.0001] ns | +0.0000 [-0.0002, +0.0002] ns | +0.0000 [-0.0001, +0.0002] ns | -0.0000 [-0.0002, +0.0002] ns |
| LATERAL curvature_error (0.01211 1/m) | -0.00012 [-0.00023, -0.00002] **W** | +0.00000 [-0.00010, +0.00010] ns | -0.00005 [-0.00009, -0.00000] **W** | +0.00000 [-0.00010, +0.00010] ns |
| TACTICAL lateral_decision (93.50 % correct) | +0.00 [-0.48, +0.42] ns | -0.24 [-0.76, +0.32] ns | -0.30 [-0.75, +0.11] ns | +0.10 [-0.21, +0.42] ns |
| TACTICAL longitudinal_decision (99.12 % correct) | +0.05 [-0.22, +0.28] ns | +0.05 [-0.19, +0.22] ns | +0.15 [-0.02, +0.33] ns | +0.20 [+0.00, +0.42] ns |
| STRATEGIC s_goal_endpoint_error_m (1.629 m) | -0.039 [-0.072, -0.005] **W** | -0.047 [-0.086, -0.012] **W** | -0.006 [-0.026, +0.012] ns | -0.009 [-0.031, +0.011] ns |
| STRATEGIC s_dec_adherent_turn_active (0.9140 share) | -0.0031 [-0.0137, +0.0073] ns | +0.0000 [-0.0146, +0.0142] ns | -0.0035 [-0.0085, +0.0020] ns | -0.0049 [-0.0108, +0.0007] ns |
| LONGITUDINAL distance keeping headway_min_m (13.37 m, human 14.01) | +0.31 [+0.28, +0.35] larger | +0.30 [+0.26, +0.34] larger | +0.30 [+0.27, +0.33] larger | +0.28 [+0.25, +0.31] larger |
| LONGITUDINAL distance keeping time_gap_min_s (4.112 s, human 4.385) | +0.085 [+0.071, +0.098] larger | +0.082 [+0.067, +0.096] larger | +0.083 [+0.072, +0.095] larger | +0.071 [+0.060, +0.083] larger |
| LONGITUDINAL distance keeping min_ttc_s (14.06 s, human 14.34) | +0.37 [+0.24, +0.52] larger | +0.37 [+0.25, +0.48] larger | +0.37 [+0.27, +0.47] larger | +0.42 [+0.30, +0.55] larger |
| LONGITUDINAL distance keeping tg2_s (5.26 s, human 5.40) | +0.29 [+0.24, +0.34] larger | +0.31 [+0.27, +0.34] larger | +0.32 [+0.27, +0.37] larger | +0.27 [+0.23, +0.30] larger |
| path length over 4 s, plan / human (descriptive) | 1.032 -> 0.991 | 1.033 -> 0.992 | 1.033 -> 1.000 | 1.033 -> 0.999 |

Separated-worse family rows, corrected (4; they replace the family rows of the list below, the 16 PDMS / fan rows there stand):

* sample / 0: LATERAL curvature_error -0.00012 [-0.00023, -0.00002]
* hold / 0: LATERAL curvature_error -0.00005 [-0.00009, -0.00000]
* sample / 0: STRATEGIC s_goal_endpoint_error_m -0.03890 [-0.07200, -0.00470]
* sample / 1: STRATEGIC s_goal_endpoint_error_m -0.04740 [-0.08560, -0.01230]

Card: `PREREG_R10RL_VETO.md` (blob 7545740826d6). PI go 2026-12-22, verbatim "Yes, run it", to "Run the veto-only RL arm, a quarter epoch, on Thor (about 4 GPU-hours)?". Navtest is not covered by that go and was not run.

**Arm:** the NC / DAC / TTC veto alone, no positive reward, on A1X-C's plan generator: 356 updates, final EMA `probe_356/ckpt_ema_356.pt`. Commit b941030d, launch gate 8 of 8 PASS. No halt; zero-gradient gate PASS.
**Dose:** mean chain reward 0.7456 (updates 1 to 36) to 0.7697 (321 to 356), +2.41 points (bar +1.0: pass; s0 +2.3 over the same windows). Vetoed share 0.2344 to 0.1949 (s0: 0.2013).
**Tier (the reader's stamp):** "T0-style open-loop NAVSIM v1.1 PDMS, non-reactive; best of fan is an oracle"; families T1-family, NAVSIM v1.1 non-reactive open loop. Never a closed-loop claim.
**Estimator:** paired navsim log-cluster bootstrap B=2000 seed=0 alpha=0.05. It answers "would another draw of LOGS say this?". Two inference seeds give the inference floor. **One training seed**, so nothing here speaks for another training run (H-ESTIM-SEED-1).
**Comparator:** A1X-C EMA 21,837, Thor, same tokens and seeds (the dumps of s0's read, sha256-checked file by file).

## The five clauses

| clause | value | bar | result |
|---|---|---|---|
| 1 hold pick gain, seed mean; log CI-lo at both seeds | **+1.0136**; +0.727 / +0.580 | >= +1.0 and CI-lo > 0 at both | PASS |
| 2 sample pick gain, seed mean | **+1.1076** (interval +1.108 [+0.521, +1.663], does not decide) | >= +1.0 | PASS |
| 3 gain >= 2 x the inference floor | sample 1.108 vs 0.736; hold 1.014 vs 0.128 | per set | PASS |
| 4 NC, DAC, TTC, EP of the pick: none separated worse | none | none | PASS |
| 5 best of fan not lower by more than 1.0 | all within [-0.05, 0.00] | >= -1.0 | PASS |

The hold gain clears its bar by 0.0136. Its own interval over logs is +1.014 [+0.709, +1.320], so a pass at another draw of logs is not assured. All 12 reader controls pass. KEY-MISMATCH does not hold (G +0.983, S +0.031).
**Independent check** (`independent_check.txt`, own loader and bootstrap, no shared code): the same four gains to four decimals, seed means +1.0136 and +1.1076, self-control exactly 0. Leaving out any one log moves the hold gain within [1.035, 1.126] (seed 0) and [0.870, 0.986] (seed 1).

## The pick, per set and seed (PDMS x 100)

| set / seed | A1X-C | this arm | gain [log CI] | NC | DAC | TTC | EP |
|---|---|---|---|---|---|---|---|
| sample / 0 | 90.44 | 91.48 | **+1.039 [+0.456, +1.624]** | +0.62 [+0.23, +1.13] | +0.43 [+0.05, +0.88] | +2.35 [+1.41, +3.31] | -0.54 [-1.14, +0.29] |
| sample / 1 | 90.07 | 91.25 | **+1.176 [+0.486, +1.780]** | +0.55 [+0.12, +0.97] | +0.48 [+0.08, +0.89] | +2.58 [+1.74, +3.35] | -0.42 [-1.13, +0.15] |
| hold / 0 | 87.41 | 88.49 | **+1.083 [+0.727, +1.456]** | +0.53 [+0.21, +0.88] | +0.96 [+0.67, +1.27] | +1.31 [+0.90, +1.73] | -0.03 [-0.41, +0.39] |
| hold / 1 | 87.47 | 88.42 | **+0.945 [+0.580, +1.313]** | +0.50 [+0.27, +0.76] | +0.78 [+0.46, +1.14] | +1.29 [+0.89, +1.69] | -0.18 [-0.56, +0.23] |

Comfort is 100.0 for both picks everywhere.

## The four families (report-only; positive = this arm better, distance keeping = larger gap)

| family, metric | sample 0 | sample 1 | hold 0 | hold 1 |
|---|---|---|---|---|
| LONGITUDINAL target_speed_error | +0.530 [+0.362, +0.693] B | +0.547 [+0.389, +0.702] B | +0.819 [+0.737, +0.901] B | +0.816 [+0.734, +0.896] B |
| LATERAL cross_track_error | +0.292 [+0.191, +0.404] B | +0.296 [+0.196, +0.406] B | +0.404 [+0.340, +0.467] B | +0.404 [+0.339, +0.468] B |
| LATERAL heading_error | +0.519 [+0.317, +0.743] B | +0.537 [+0.329, +0.764] B | +0.762 [+0.621, +0.908] B | +0.745 [+0.580, +0.902] B |
| LATERAL yaw_rate_error | +0.0025 [+0.0015, +0.0035] B | +0.0026 [+0.0016, +0.0037] B | +0.0035 [+0.0028, +0.0041] B | +0.0036 [+0.0029, +0.0043] B |
| LATERAL curvature_error | -0.0002 [-0.0003, -0.0001] W | -0.0001 [-0.0002, +0.0000] ns | -0.0002 [-0.0002, -0.0001] W | -0.0001 [-0.0002, -0.0001] W |
| TACTICAL lateral_decision | +1.39 [+0.48, +2.37] B | +0.57 [-0.11, +1.25] ns | +0.58 [+0.13, +1.08] B | +0.35 [-0.05, +0.77] ns |
| TACTICAL longitudinal_decision | -0.10 [-0.46, +0.19] ns | +0.00 [-0.27, +0.20] ns | +0.15 [-0.02, +0.33] ns | +0.20 [+0.00, +0.42] ns |
| STRATEGIC s_goal_endpoint_error_m | +1.083 [+0.974, +1.175] B | +1.101 [+1.010, +1.176] B | +1.207 [+1.161, +1.257] B | +1.200 [+1.155, +1.248] B |
| STRATEGIC s_dec_adherent_turn_active | -0.0186 [-0.0337, -0.0060] W | -0.0155 [-0.0376, +0.0000] ns | -0.0049 [-0.0098, +0.0000] ns | -0.0028 [-0.0066, +0.0007] ns |
| LONGITUDINAL distance keeping headway_min_m | +0.908 [+0.803, +1.015] B | +0.914 [+0.793, +1.015] B | +0.841 [+0.735, +0.937] B | +0.849 [+0.745, +0.945] B |
| LONGITUDINAL distance keeping time_gap_min_s | +0.232 [+0.198, +0.263] B | +0.238 [+0.199, +0.269] B | +0.229 [+0.189, +0.265] B | +0.215 [+0.173, +0.253] B |
| LONGITUDINAL distance keeping min_ttc_s | +0.483 [+0.244, +0.694] B | +0.478 [+0.276, +0.663] B | +0.483 [+0.298, +0.648] B | +0.477 [+0.296, +0.639] B |

B = separated better, W = separated worse, ns = not separated. Frame check for distance keeping: PASS, n 200, max residual 1.85e-06 m.

## Every separated-worse row (20)

| set / seed | row | delta [CI] |
|---|---|---|
| sample / 0 | fan_mean COMFORT | -0.0405 [-0.0537, -0.0300] |
| sample / 0 | tenth_best EP | -0.2909 [-0.3815, -0.2111] |
| sample / 0 | tenth_best PDMS | -0.1212 [-0.1589, -0.0880] |
| sample / 0 | STRATEGIC s_dec_adherent_turn_active | -0.0186 [-0.0337, -0.0060] |
| sample / 0 | LATERAL curvature_error | -0.0002 [-0.0003, -0.0001] |
| sample / 1 | fan_mean COMFORT | -0.0366 [-0.0501, -0.0251] |
| sample / 1 | tenth_best EP | -0.2318 [-0.3191, -0.1591] |
| sample / 1 | tenth_best PDMS | -0.0966 [-0.1330, -0.0663] |
| hold / 0 | fan_mean COMFORT | -0.0469 [-0.0552, -0.0383] |
| hold / 0 | tenth_best EP | -0.1991 [-0.2610, -0.1385] |
| hold / 0 | tenth_best PDMS | -0.0662 [-0.0961, -0.0303] |
| hold / 0 | best_of_fan EP | -0.0509 [-0.0938, -0.0072] |
| hold / 0 | best_of_fan PDMS | -0.0422 [-0.0928, -0.0073] |
| hold / 0 | LATERAL curvature_error | -0.0002 [-0.0002, -0.0001] |
| hold / 1 | fan_mean COMFORT | -0.0421 [-0.0508, -0.0331] |
| hold / 1 | tenth_best EP | -0.2690 [-0.3650, -0.1869] |
| hold / 1 | tenth_best PDMS | -0.1446 [-0.2038, -0.0976] |
| hold / 1 | best_of_fan EP | -0.0387 [-0.0764, -0.0034] |
| hold / 1 | best_of_fan PDMS | -0.0266 [-0.0548, -0.0040] |
| hold / 1 | LATERAL curvature_error | -0.0001 [-0.0002, -0.0001] |

None is a PDMS sub-score of the chosen plan (clause 4). Curvature and turn-command adherence are properties of the chosen plan and are report-only.

## Beside it, deciding nothing: this arm minus s0's final model (1,422 updates), same tokens

PDMS: hold -1.055 [-1.469, -0.640] / -1.088 [-1.574, -0.615]; sample -0.269 [-0.811, +0.126] / -0.839 [-1.443, -0.376]. EP: sample +0.853 [+0.430, +1.204] / +0.453 [-0.236, +1.004]; hold -0.340 / -0.377, not separated. TTC -1.1 to -2.0, separated. This mixes the lever with a four times larger dose, so it is not the lever's effect.

## Reading

* The veto alone, at a quarter of s0's dose, gives about half of s0's hold gain (+1.01 against +2.09).
* EP is not separated worse in any cell, but its point estimate is negative in all four (-0.54, -0.42, -0.03, -0.18). The supported statement is "no measurable progress loss at this dose", not "no loss".
* Card section 6, OFFLINE-PASS: next is navtest at both inference seeds, then the same arm at training seed 1. Both need the PI's go. The primary bar also needs LEVER-PASS on navtest (mean gain >= +1.0, intervals above 0 at log and drive level at both seeds), and a gain this close to 1.0 can miss it.

Files: `read.json`, `read_table.txt`, `families_table.txt`, `frame_record_scrubbed.json`, `independent_check.py` / `.txt`, `../gate_b941030da7dc/`. Thor: `/home/nvidia/r8ns/nt/r10rl_kit/b941030da7dc/stage2/`.
