# R10-RL stage 2 (the offline read) — outcome ADVERSE (2026-12-21, MM 4a3d05)

> **CORRECTION 2026-12-23 (`D-R10RL-PLANGRID-1`, `../plan_grid_fix/README.md`).** Every family row below (LONGITUDINAL, LATERAL, TACTICAL, STRATEGIC, distance keeping) was computed on the wrong time grid: the plan's knots at 0.5, 1, 1.5, 2, 3, 4, 5, 6 s were read as 0.5 .. 4.0 s. **Those rows are withdrawn; the table in this block replaces them.** The scores, the five clauses, the outcome and every PDMS / fan row are unaffected (the labeller knows the knot times).

### The four families, corrected (delta > 0 = this arm better; B / W = separated better / worse, ns = not separated)

| family, metric (base level, hold seed 0) | sample 0 | sample 1 | hold 0 | hold 1 |
|---|---|---|---|---|
| LONGITUDINAL target_speed_error (0.702 m/s) | -0.054 [-0.095, -0.013] **W** | -0.047 [-0.087, -0.008] **W** | -0.020 [-0.039, +0.001] ns | -0.019 [-0.040, +0.002] ns |
| LATERAL cross_track_error (0.522 m) | -0.005 [-0.029, +0.017] ns | -0.006 [-0.030, +0.015] ns | -0.011 [-0.025, +0.004] ns | -0.012 [-0.026, +0.003] ns |
| LATERAL heading_error (12.00 deg) | -3.13 [-4.49, -1.75] **W** | -1.73 [-3.77, +0.12] ns | -1.53 [-2.63, -0.52] **W** | -1.07 [-2.22, +0.15] ns |
| LATERAL yaw_rate_error (0.0305 rad/s) | -0.0007 [-0.0011, -0.0003] **W** | -0.0008 [-0.0012, -0.0004] **W** | -0.0006 [-0.0009, -0.0003] **W** | -0.0007 [-0.0010, -0.0004] **W** |
| LATERAL curvature_error (0.01179 1/m) | -0.00030 [-0.00050, -0.00020] **W** | -0.00040 [-0.00050, -0.00020] **W** | -0.00020 [-0.00020, -0.00010] **W** | -0.00020 [-0.00030, -0.00010] **W** |
| TACTICAL lateral_decision (93.50 % correct) | -0.19 [-0.98, +0.59] ns | -0.14 [-0.81, +0.62] ns | -0.38 [-0.84, +0.08] ns | +0.05 [-0.37, +0.47] ns |
| TACTICAL longitudinal_decision (99.12 % correct) | +0.38 [+0.05, +0.73] B | +0.29 [+0.00, +0.55] ns | +0.08 [-0.15, +0.29] ns | +0.13 [-0.12, +0.39] ns |
| STRATEGIC s_goal_endpoint_error_m (1.629 m) | -0.121 [-0.186, -0.056] **W** | -0.111 [-0.177, -0.044] **W** | -0.045 [-0.078, -0.015] **W** | -0.048 [-0.081, -0.015] **W** |
| STRATEGIC s_dec_adherent_turn_active (0.9140 share) | -0.0155 [-0.0329, +0.0000] ns | -0.0109 [-0.0304, +0.0065] ns | +0.0000 [-0.0062, +0.0061] ns | -0.0127 [-0.0190, -0.0064] **W** |
| LONGITUDINAL distance keeping headway_min_m (13.37 m, human 14.01) | +0.55 [+0.49, +0.61] larger | +0.55 [+0.49, +0.61] larger | +0.53 [+0.48, +0.57] larger | +0.49 [+0.43, +0.54] larger |
| LONGITUDINAL distance keeping time_gap_min_s (4.112 s, human 4.385) | +0.151 [+0.130, +0.172] larger | +0.151 [+0.135, +0.168] larger | +0.145 [+0.127, +0.165] larger | +0.120 [+0.101, +0.140] larger |
| LONGITUDINAL distance keeping min_ttc_s (14.06 s, human 14.34) | +0.65 [+0.50, +0.81] larger | +0.68 [+0.54, +0.84] larger | +0.61 [+0.44, +0.78] larger | +0.58 [+0.41, +0.75] larger |
| LONGITUDINAL distance keeping tg2_s (5.26 s, human 5.40) | +0.60 [+0.54, +0.66] larger | +0.61 [+0.53, +0.68] larger | +0.54 [+0.48, +0.60] larger | +0.56 [+0.49, +0.63] larger |
| path length over 4 s, plan / human (descriptive) | 1.032 -> 0.960 | 1.033 -> 0.962 | 1.033 -> 0.981 | 1.033 -> 0.980 |

Separated-worse family rows, corrected (17; they replace the family rows of the list below, the 14 PDMS / fan rows there stand):

* sample / 0: LONGITUDINAL target_speed_error -0.05410 [-0.09480, -0.01350]
* sample / 1: LONGITUDINAL target_speed_error -0.04730 [-0.08710, -0.00840]
* sample / 0: LATERAL heading_error -3.13030 [-4.49320, -1.74630]
* hold / 0: LATERAL heading_error -1.52810 [-2.63030, -0.51660]
* sample / 0: LATERAL yaw_rate_error -0.00070 [-0.00110, -0.00030]
* sample / 1: LATERAL yaw_rate_error -0.00080 [-0.00120, -0.00040]
* hold / 0: LATERAL yaw_rate_error -0.00060 [-0.00090, -0.00030]
* hold / 1: LATERAL yaw_rate_error -0.00070 [-0.00100, -0.00040]
* sample / 0: LATERAL curvature_error -0.00030 [-0.00050, -0.00020]
* sample / 1: LATERAL curvature_error -0.00040 [-0.00050, -0.00020]
* hold / 0: LATERAL curvature_error -0.00020 [-0.00020, -0.00010]
* hold / 1: LATERAL curvature_error -0.00020 [-0.00030, -0.00010]
* sample / 0: STRATEGIC s_goal_endpoint_error_m -0.12060 [-0.18570, -0.05620]
* sample / 1: STRATEGIC s_goal_endpoint_error_m -0.11100 [-0.17700, -0.04430]
* hold / 0: STRATEGIC s_goal_endpoint_error_m -0.04550 [-0.07780, -0.01470]
* hold / 1: STRATEGIC s_goal_endpoint_error_m -0.04750 [-0.08090, -0.01470]
* hold / 1: STRATEGIC s_dec_adherent_turn_active -0.01270 [-0.01900, -0.00640]

PI go 2026-12-21 ~14:10Z, verbatim *"Run the reads"* (stage 2, and stage 3 only on OFFLINE-PASS). The outcome is **ADVERSE**, so **stage 3 (navtest) was not run**.

**Arm:** `nt-r10rl-s0`, reinforcement fine-tuning of A1X-C's plan generator (base A1X-C EMA 21,837), 1,422 updates, final EMA `probe_1422/ckpt_ema_1422.pt`
(md5 4182d28e…, 415,838,506 bytes, Thor only). Halt record `{"halted": false, "update": 1422}`. Dose: reward rose **+2.15 points** between the first and last tenth (bar +1.0: pass).
**Comparator:** A1X-C EMA 21,837 on the same backend (Thor), same tokens, same inference seeds.
**Tier (the reader's stamp):** "T0-style open-loop NAVSIM v1.1 PDMS, non-reactive; best of fan is an oracle". The families carry "T1-family, NAVSIM v1.1 non-reactive open loop".
**Estimator:** paired NAVSIM log-cluster bootstrap, B 2000, seed 0, alpha 0.05. It answers *"would another draw of LOGS say this?"*. The two inference seeds give the
inference floor. **One training seed** (no RL-s1), so H-ESTIM-SEED-1 applies: no claim here is about another training run.
**Sets (never pooled):** sample = the 2,089-token navtrain selection sample (30 logs); hold = RL-HOLD, 3,968 tokens (at most 50 per log, 108 logs the RL run never trained on).
Token overlap between the sets: 0. Token lists by sha256 only: sample 9dd68698…, hold bf5d068c….

## The verdict (`read_r10rl_s2_fix3b.json`, sha256 3ec40985…)

| clause (PREREG_R10RL sec. 5) | value | bar | result |
|---|---|---|---|
| 1 hold pick gain, seed mean; log CI-lo at both seeds | **+2.085**; CI-lo +1.609 / +1.479 | >= +1.0 and CI-lo > 0 at both | PASS |
| 2 sample pick gain, seed mean | **+1.661** (interval [+0.855, +2.517], does not decide) | >= +1.0 | PASS |
| 3 gain >= 2 x the set's inference-seed floor | sample 1.661 vs 2 x 0.368; hold 2.085 vs 2 x 0.064 | per set | PASS |
| 4 NC, DAC, TTC, EP of the pick: none separated worse | **EP separated worse on the SAMPLE set at both seeds**: -1.394 [-2.207, -0.289] and -0.876 [-1.641, -0.073] | none | **FAIL** |
| 5 best of fan not lower by more than 1.0 | all within [-0.05, +0.01] | >= -1.0 | PASS |

KEY-MISMATCH does not hold (hold G mean +2.013, S mean +0.072; the bar needs S <= -0.5). No halt, dose passed. Precedence makes the row **ADVERSE**; the card's committed
next arm is *"rows to the PI. Next: a veto-only arm, a quarter epoch (H-RL-VETO-1)"*, which is training and waits for the PI (power pause, 2026-12-21).

## The pick, per set and seed (PDMS x 100)

| set / seed | A1X-C | R10-RL | RL - base [log CI] | NC | DAC | TTC | EP |
|---|---|---|---|---|---|---|---|
| sample / 0 | 90.44 | 91.75 | **+1.308** [+0.442, +2.322] | +1.05 | +0.48 | +3.69 | **-1.39 W** |
| sample / 1 | 90.07 | 92.09 | **+2.014** [+1.195, +2.818] | +1.15 | +0.81 | +4.60 | **-0.88 W** |
| hold / 0 | 87.41 | 89.55 | **+2.138** [+1.609, +2.701] | +0.93 | +1.59 | +2.42 | +0.31 |
| hold / 1 | 87.47 | 89.50 | **+2.032** [+1.479, +2.601] | +0.86 | +1.49 | +2.44 | +0.19 |

Comfort is 100.0 for both picks everywhere. The gain is the generator's (G = RL - base at the base's own pick index: hold +2.09 / +1.94, sample +1.62 / +1.98); the switch
term S is about zero (hold +0.05 / +0.09, sample -0.31 / +0.03). The best of fan does not move (|delta| <= 0.05).
**What the numbers say:** RL makes the plans safer (TTC +2.4 to +4.6, NC about +1, DAC +0.5 to +1.6) and slower. On the hold set the progress term holds (EP +0.2 / +0.3,
not separated); on the sample set it drops by 0.9 to 1.4 points, which is the guard that fails.

## Every separated-worse row (21; RL worse than A1X-C, log CI-hi < 0)

| set / seed | row | delta [CI] |
|---|---|---|
| sample / 0 | pick EP | -1.394 [-2.207, -0.289] |
| sample / 0 | fan mean COMFORT | -0.053 [-0.076, -0.033] |
| sample / 0 | 10th best EP | -0.646 [-0.803, -0.489] |
| sample / 0 | 10th best PDMS | -0.269 [-0.334, -0.204] |
| sample / 0 | switch term S, PDMS | -0.313 [-0.591, -0.068] |
| sample / 0 | STRATEGIC turn-command adherence (turn-active, n 645) | -0.037 [-0.063, -0.015] |
| sample / 0 | LATERAL curvature error (1/m) | -0.0007 [-0.0009, -0.0005] |
| sample / 1 | pick EP | -0.876 [-1.641, -0.073] |
| sample / 1 | fan mean COMFORT | -0.047 [-0.067, -0.027] |
| sample / 1 | 10th best EP | -0.548 [-0.692, -0.413] |
| sample / 1 | 10th best PDMS | -0.228 [-0.288, -0.172] |
| sample / 1 | STRATEGIC turn-command adherence (turn-active) | -0.037 [-0.069, -0.011] |
| sample / 1 | LATERAL curvature error (1/m) | -0.0008 [-0.0009, -0.0006] |
| hold / 0 | fan mean COMFORT | -0.075 [-0.090, -0.060] |
| hold / 0 | 10th best EP | -0.189 [-0.309, -0.065] |
| hold / 0 | LATERAL curvature error (1/m) | -0.0004 [-0.0005, -0.0003] |
| hold / 1 | fan mean COMFORT | -0.063 [-0.079, -0.047] |
| hold / 1 | 10th best EP | -0.243 [-0.348, -0.141] |
| hold / 1 | 10th best PDMS | -0.122 [-0.176, -0.068] |
| hold / 1 | LATERAL curvature error (1/m) | -0.0005 [-0.0006, -0.0004] |
| hold / 1 | TACTICAL lateral decision accuracy (points) | -0.907 [-1.751, -0.070] |

## The four families (delta > 0 = RL better; full table `families_table.txt`)

All three human-plan families read on the dump's logged human future (`gt_future`, frame-checked below), n = every token of the cell.

| family | metric | sample s0 / s1 | hold s0 / s1 |
|---|---|---|---|
| LONGITUDINAL | target-speed error (m/s), base -> RL | 3.71 -> 3.16 / 3.70 -> 3.15 (better, separated) | 4.82 -> 4.00 / 4.83 -> 4.02 (better, separated) |
| LONGITUDINAL | distance keeping, all lead tokens: min headway / min time gap / min TTC / time gap at 2 s | +1.35 m / +0.36 s / +0.77 s / +0.60 s (n 1,367) and +1.35 / +0.36 / +0.93 / +0.61 | +1.25 / +0.33 / +0.69 / +0.54 (n 1,947) and +1.23 / +0.30 / +0.52 / +0.56 |
| LATERAL | cross-track error (m) | 1.91 -> 1.43 / 1.91 -> 1.44 (better) | 2.82 -> 2.20 / 2.83 -> 2.23 (better) |
| LATERAL | heading error (deg) | 25.9 -> 25.4 / 25.8 -> 25.3 (better) | 17.2 -> 16.5 / 17.2 -> 16.6 (better) |
| LATERAL | yaw-rate error (rad/s) | 0.038 -> 0.036 (better) both | 0.050 -> 0.047 (better) both |
| LATERAL | curvature error (1/m) | 0.0127 -> 0.0134 / 0.0128 -> 0.0136 (**worse**) | 0.0122 -> 0.0126 / 0.0122 -> 0.0127 (**worse**) |
| TACTICAL | lateral decision accuracy (%) | 88.75 -> 89.61 / 89.80 -> 90.09 (ns) | 88.99 -> 88.28 (ns) / 89.24 -> 88.33 (**worse**) |
| TACTICAL | longitudinal decision accuracy (%) | 97.85 -> 98.09 both (ns) | 99.12 -> 99.22 / 99.02 -> 99.14 (ns) |
| STRATEGIC | turn-command adherence, turn-active | **worse** -0.037 both (n 645) | -0.007 / -0.006 (ns, n 1,418) |
| STRATEGIC | goal end-point error (m) | 7.58 -> 6.13 / 7.57 -> 6.11 (better) | 9.60 -> 8.08 / 9.62 -> 8.11 (better) |
| STRATEGIC | goal heading error | UNAVAILABLE: the dump holds the plan as xy only | same |

Distance keeping is descriptive (the card names no better / worse direction for headway or time gap): RL keeps about 1.2 to 1.4 m more headway and 0.3 s more time gap
to the lead agent, in every situation slice. The heading error is not masked at standstill, so its level (17 to 26 degrees) is dominated by near-stationary tokens.

## Checks

* **Controls (sec. 8 item 12), all four cells:** base against itself = exactly 0; a shuffled pairing widens the interval (e.g. hold s0 width 1.093 -> 3.161); G + S = total, residual 0.0.
* **Parity with the in-run probe (zero GPU, `parity_inrun.py`, output `parity_inrun.txt`):** on the 1,000 hold tokens the in-run probe scored at update 1422 (seed R8_LEGAL),
  the stage-2 RL dump picks the same plan on **1,000 / 1,000**, with `feat_plan` and `feat_q` bit-identical (max abs diff 0.0). The stage-2 RL arm is the model the run's own probe read.
* **Reproducibility:** the first read (`--no-frame-check`, sha256 df7d7832…) and this one agree exactly on the outcome, all clauses, the key-mismatch block, every paired
  score row and the STRATEGIC family; this one adds the three human-plan families and the quotable distance keeping.

## Instruments fixed on the live run (zero GPU; GOALS D-R10RL-S2-INSTR-1)

1. The RL arm loaded the run's own `config.json`, whose argv names the trainer's agent-join files: the eval loader refused. Now the RL arm defaults to the `--config` named
   in `probe_bridge.json` (the split bridge config the in-run probe loads).
2. The frame check went UNREADABLE (`frame_first_unreadable.json`): the NAVSIM v1.1 metric cache carries **no human trajectory** (its `trajectory` is the PDM-Closed
   reference) and pickles its TimePoint as `{"time_us"}`. It now takes the human future from the NAVSIM log, frames i+1..i+8 **by index** (as NAVSIM cuts
   `human_future_poses`), with the ego pose at t0 from the cache. Probes: `probe_tp.py`, `probe_log.py`. **Frame check PASS: n 200, max residual 1.85e-6 m, bar 0.10 m**
   (`frame_record_fix3b_scrubbed.json`); 1 of the 200 tokens has a missing log frame (+0.499 s) and still matches by index. **Distance keeping is quotable.**
3. LONGITUDINAL target speed, LATERAL and TACTICAL read UNAVAILABLE: stage 2 ran without `--human-knots`, so `human_present` was False on every token. The reader now
   reads the human plan from the dump's own `gt_future` (both arms must agree to 1e-4 m) and names the source in each cell.

No clause of the card reads any of these instruments, and the verdict did not change between the two reads.

## Files

`read_r10rl_s2_fix3b.json` (the quotable read), `frame_record_fix3b_scrubbed.json`, `frame_first_unreadable.json`, `families_table.txt`, `read_table.txt`,
`parity_inrun.py` + `parity_inrun.txt`, `probe_tp.py`, `probe_log.py`, `show_read.py`, `show_fam2.py`, and the Thor wrappers `thor/run_r10rl_s2.sh` (dumps + first frame try),
`thor/run_r10rl_s2_read.sh` (first read), `thor/run_r10rl_s2_fix3b.sh` (frame + read with the fixed kit). Thor: dumps `/home/nvidia/r8ns/nt/r10rl_kit/d3e50e9a3666/stage2/dumps/`
(114 MB), records `.../d3e50e9a3666_fix3b/stage2/`.
