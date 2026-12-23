# Stage 3, navtest: nt-r10rl-veto-s0 reads **PASS** (LEVER-PASS and OFFLINE-PASS), one training seed (`D-R10RL-VETO-NAVTEST-1`, MM 4a3d05, 2026-12-23)

Card: `PREREG_R10RL_VETO.md` sec. 6 with `PREREG_R10RL.md` sec. 6-7. PI go 2026-12-23, verbatim "Yes, run it", to "Run the navtest benchmark for the veto-only arm on Thor (about 2 hours)?".

**Arm:** R10-RL with the NC / DAC / TTC veto alone, 356 updates of the plan generator from A1X-C; EMA `probe_356/ckpt_ema_356.pt` (sha256 2b53f740...). **Comparator:** A1X-C EMA 21,837 on the same backend (Thor), same 12,146 tokens, same seeds.
**Tier:** NAVSIM v1.1 PDMS x100, non-reactive open loop (T1-family). Never a closed-loop claim. **Estimator:** paired log-cluster bootstrap (136 logs) and drive level (44), B 2000, seed 0. It answers "another draw of logs", not "another training run" (H-ESTIM-SEED-1): **one training seed**.

## Verdict against the sealed bar

| clause | reading | |
|---|---|---|
| gain separated above 0 at log and drive level, both inference seeds | see below | holds |
| mean gain >= max(1.0, 2 x F_inf 0.0495) = 1.0 | +1.0608 | holds, by 0.06 |
| none of NC, DAC, TTC, EP separated worse | NC, DAC, TTC separated better; EP ns | holds |
| no CAP slice with n >= 50 separated worse | 0 of 17 | holds |

Scores: A1X-C 84.0794 / 84.0299, this arm **85.1862 / 85.0446** (inference seeds 0 / 1; mean 85.12).
The point estimate clears 1.0. Its interval does not exclude a true gain below 1.0: seed mean +1.061 [+0.818, +1.306] (own bootstrap, `indep_nav.txt`).

| x100 | seed 0 | seed 1 |
|---|---|---|
| PDMS | +1.107 log [+0.808, +1.420] drive [+0.842, +1.371] B | +1.015 log [+0.740, +1.320] drive [+0.742, +1.301] B |
| NC | +0.556 log [+0.366, +0.773] drive [+0.376, +0.766] B | +0.547 log [+0.334, +0.794] drive [+0.342, +0.808] B |
| DAC | +0.766 log [+0.511, +1.022] drive [+0.478, +1.018] B | +0.692 log [+0.445, +0.945] drive [+0.426, +0.918] B |
| TTC | +1.482 log [+1.169, +1.813] drive [+1.162, +1.875] B | +1.449 log [+1.126, +1.812] drive [+1.073, +1.891] B |
| EP | -0.039 log [-0.316, +0.267] drive [-0.281, +0.227] ns | -0.095 log [-0.381, +0.209] drive [-0.384, +0.230] ns |

Levels, seed 0 and seed 1: NC 97.20 -> 97.76, 97.20 -> 97.74; DAC 93.39 -> 94.15, 93.31 -> 94.00; TTC 92.29 -> 93.77, 92.42 -> 93.87; EP 79.19 -> 79.15, 79.06 -> 78.96; comfort 99.99 -> 100.00.

## Where the gain comes from (`shape.txt`, `cost.txt`; post-hoc, descriptive)

* **Fewer failures.** Scenes scored 0 fall from 1,094 to 940 and from 1,106 to 958 (-1.27 and -1.22 points of all scenes, separated). 199 / 194 scenes are repaired, 45 / 46 newly fail.
* **Paid for with progress almost everywhere.** 584 / 567 scenes improve and 7,266 / 7,296 get worse, most of them slightly (median -0.6 points where no safety score changed; 94 / 100 scenes lose more than 5 points). Where both arms pass NC and DAC, EP falls **-1.29 [-1.37, -1.21]** and **-1.33 [-1.42, -1.24]**; PDMS there is flat (+0.05, ns).
  The all-scene EP row reads "ns" only because repaired scenes regain their progress term. So the arm trades about 1.3 points of progress for about 14 % fewer failed scenes.
* The arm drives about 3 % less far than A1X-C (4 s path length over the human's 1.039 -> 1.008) and its end point sits 7 cm further to the right (signed lateral offset -0.07 m, A1X-C 0.00).

## The four families (`navfam_s0.json`, `navfam_s1.json`, `navtab.txt`; delta > 0 = this arm better; B / W = separated better / worse; floor = A1X-C seed 1 minus seed 0)

| family, metric | seed 0 | seed 1 | floor |
|---|---|---|---|
| LONGITUDINAL target_speed_error (m/s) | 0.768 -> 0.779, -0.011 [-0.021, -0.000] **W** | 0.765 -> 0.776, -0.011 [-0.022, -0.000] **W** | +0.003 |
| LATERAL cross_track_error (m) | 0.629 -> 0.627, +0.003 [-0.004, +0.009] ns | 0.632 -> 0.630, +0.003 [-0.005, +0.010] ns | -0.003 |
| LATERAL heading_error (deg) | 13.00 -> 13.21, -0.20 [-0.60, +0.24] ns | 13.18 -> 13.34, -0.16 [-0.56, +0.26] ns | -0.18 |
| LATERAL yaw_rate_error (rad/s) | 0.03355 -> 0.03364, -0.00010 [-0.00020, +0.00010] ns | 0.03364 -> 0.03363, +0.00000 [-0.00010, +0.00020] ns | -0.00010 |
| LATERAL curvature_error (1/m) | 0.01271 -> 0.01274, -0.00000 [-0.00010, +0.00000] ns | 0.01276 -> 0.01276, +0.00000 [-0.00000, +0.00000] ns | -0.00000 |
| TACTICAL lateral_decision (% correct) | 90.67 -> 90.71, +0.04 [-0.16, +0.26] ns | 90.52 -> 90.50, -0.02 [-0.27, +0.26] ns | -0.16 |
| TACTICAL longitudinal_decision (% correct) | 98.83 -> 98.86, +0.03 [-0.06, +0.13] ns | 98.90 -> 98.91, +0.02 [-0.09, +0.12] ns | +0.07 |
| STRATEGIC s_dec_adherent_turn_active (share) | 0.8940 -> 0.8911, -0.0029 [-0.0065, +0.0008] ns | 0.8955 -> 0.8889, -0.0066 [-0.0104, -0.0025] **W** | +0.0015 |
| STRATEGIC s_goal_endpoint_error_m (m) | 1.781 -> 1.805, -0.024 [-0.039, -0.009] **W** | 1.781 -> 1.805, -0.024 [-0.041, -0.007] **W** | -0.000 |
| LONGITUDINAL distance keeping headway_min_m (m; human 14.08) | 13.33 -> 13.56, +0.27 [+0.25, +0.29] larger | 13.35 -> 13.59, +0.27 [+0.25, +0.30] larger | -0.00 |
| LONGITUDINAL distance keeping time_gap_min_s (s; human 4.516) | 4.211 -> 4.268, +0.074 [+0.066, +0.082] larger | 4.224 -> 4.281, +0.076 [+0.068, +0.085] larger | +0.001 |
| LONGITUDINAL distance keeping min_ttc_s (s; human 15.54) | 14.71 -> 15.03, +0.38 [+0.30, +0.46] larger | 14.71 -> 15.06, +0.39 [+0.31, +0.47] larger | -0.01 |
| LONGITUDINAL distance keeping tg2_s (s; human 5.15) | 5.07 -> 5.29, +0.28 [+0.27, +0.31] larger | 5.09 -> 5.30, +0.29 [+0.26, +0.31] larger | +0.02 |
| STRATEGIC s_goal_route_progress_token_ratio (descriptive) | 1.039 -> 1.008, -0.031 [-0.033, -0.029] | 1.038 -> 1.007, -0.031 [-0.033, -0.029] | -0.001 |
| STRATEGIC s_goal_lateral_offset_m (descriptive) | -0.001 -> -0.075, -0.073 [-0.085, -0.060] | -0.011 -> -0.082, -0.071 [-0.083, -0.058] | -0.009 |

The stage-3 kit's notes (`RUNBOOK_S3.md`, `FIXES_S3.md`) call STRATEGIC and distance keeping unavailable on navtest. They are not: `navfam.py` computes both from the plans already rolled and the public logs, with no GPU step (n 12,146; 4,076 turn-command scenes; 6,536 scenes with a lead). The frame check passes (200 scenes, max residual 1.9e-6 m).
Distance keeping is descriptive (no better / worse); every CAP-5 slice is in `navtab.txt`. 1,030 scenes have truncated agent lists. The S_GOAL heading error is UNAVAILABLE (the dump's plan is xy only).
The human's own turn-command adherence is 0.881, so 0.89 is at the ceiling of that labeller.

## CAP slices (PDMS delta, log interval)

| slice | n | seed 0 | seed 1 |
|---|---|---|---|
| all_tokens | 12146 | +1.11 [+0.81, +1.42] | +1.01 [+0.74, +1.32] |
| cap1 | 7669 | +0.93 [+0.54, +1.35] | +0.94 [+0.60, +1.32] |
| cap2_any | 223 | +2.02 [+0.65, +3.60] | +1.53 [+0.36, +2.62] |
| cap2_left | 64 | +0.63 [-1.96, +3.78] | +2.81 [-0.21, +5.83] |
| cap2_right | 159 | +2.57 [+0.67, +5.04] | +1.01 [-0.03, +2.20] |
| cap3_turn | 2630 | +1.24 [+0.65, +1.85] | +1.11 [+0.48, +1.77] |
| cap3_turn_left | 1685 | +1.12 [+0.35, +1.87] | +0.83 [+0.07, +1.68] |
| cap3_turn_right | 945 | +1.47 [+0.33, +2.56] | +1.61 [+0.46, +2.86] |
| cap3_straight_through | 3613 | +1.01 [+0.49, +1.55] | +0.92 [+0.41, +1.43] |
| cap6_red | 1574 | +1.88 [+0.89, +2.99] | +2.11 [+1.11, +3.25] |
| cap6_not_red | 540 | +0.13 [-0.90, +1.07] | +0.73 [-0.27, +1.88] |
| cap9 | 91 | +1.66 [+0.08, +3.63] | +0.48 [-1.66, +4.18] |
| cap5_a_steady | 364 | +0.71 [-0.43, +2.34] | -0.41 [-1.30, +0.68] |
| cap5_b_braking | 762 | +1.77 [+0.88, +2.76] | +2.15 [+0.81, +3.68] |
| cap5_c_stopped_queue | 1607 | +2.45 [+1.44, +3.50] | +2.37 [+1.50, +3.31] |
| cap5_d_cut_in | 2225 | +1.52 [+0.85, +2.17] | +1.24 [+0.52, +1.90] |
| cap5_e_leaving | 1143 | +0.53 [-0.24, +1.42] | -0.04 [-0.50, +0.50] |

## Every separated-worse row

Slice sub-scores (3; beside, not deciding):
* cap6_not_red EP s0 -0.69 log [-1.43, -0.01] drive [-1.38, -0.11], n 540
* cap5_a_steady EP s1 -2.08 log [-3.27, -0.60] drive [-3.11, -0.62], n 364
* cap5_e_leaving EP s1 -0.69 log [-1.21, -0.08] drive [-1.24, -0.02], n 1143

Families (5):
* s0 LONGITUDINAL target_speed_error -0.0107 [-0.0210, -0.0004] m/s
* s1 LONGITUDINAL target_speed_error -0.0113 [-0.0221, -0.0004] m/s
* s1 STRATEGIC s_dec_adherent_turn_active -0.0066 [-0.0104, -0.0025] share
* s0 STRATEGIC s_goal_endpoint_error_m -0.0244 [-0.0393, -0.0094] m
* s1 STRATEGIC s_goal_endpoint_error_m -0.0235 [-0.0408, -0.0068] m

The shared family program `paired_families_navsim.py` (10; errors, so positive = worse; mean over the whole 4 s, not the end point only):
* s0 ade_m +0.0108 [+0.0057, +0.0162]
* s0 fde_m +0.0244 [+0.0094, +0.0393]
* s0 LON_speed_mae_mps +0.0064 [+0.0027, +0.0104]
* s0 LON_along_mae_m +0.0115 [+0.0064, +0.0170]
* s0 LON_accel_mae_mps2 +0.0021 [+0.0001, +0.0041]
* s1 ade_m +0.0107 [+0.0049, +0.0168]
* s1 fde_m +0.0235 [+0.0068, +0.0408]
* s1 LON_speed_mae_mps +0.0063 [+0.0022, +0.0105]
* s1 LON_along_mae_m +0.0116 [+0.0060, +0.0176]
* s1 LON_accel_mae_mps2 +0.0023 [+0.0001, +0.0044]

Post-hoc (2): EP on scenes both arms drive cleanly, -1.29 and -1.33 (above).

The two family programs agree on speed, position and decisions. They differ on curvature: the shared program reads it separated better by 0.0001 1/m, the ported cell reads ns (different masks for slow steps). Neither is quoted as an effect.

## Checks

* `EQ_A1XC.json`: A1X-C re-rolled through this commit's bridge equals its banked plans, 0.0 m on 20 scenes at both seeds. `PLAN_MOVED.json`: this arm's plans differ from A1X-C's on 20 of 20 smoke scenes.
* Roll 0.19 s per scene, 12,146 of 12,146 at both seeds, no stand-in rows; post-gate clean; scorer 12,146 valid rows each (`*.counts.json`).
* Reader control (`known.out`): R10-H s0's landed verdict reproduced, 2,803 values, 0 different.
* `indep_nav.py`: own code (csv + numpy, another random stream) gives the same deltas to 4e-5 and the same separations; the score formula holds to 3e-14.
* First read said `presentable: false`: the shared family program had crashed because the small reader export lacked `taniteval/tools`. Rerun from the b941030d tree (`fam_legacy.sh`); the second read differs from the first in `families` and `presentable` only.
* Backup: private HF `Sayood/tanitad-nt-thor-runs`, `runs/nt-r10rl-veto-s0_b941030d/navtest_r10rlv_s0.tar.gz`. Thor: `/home/nvidia/r8ns/nt/thor_read/r10rlv_s0/`, `/home/nvidia/r8ns/nt/r10rl_kit/s3read_01ea14c6/`.

## Next

Card: the same arm at training seed 1 (about 4 GPU-hours with its offline read, then 1.6 h of navtest). `PREREG_R10RL.md` sec. 7 also asks for a shuffled-label arm (SHUF) before "RL is a lever" may be written. Both need the PI's own go (power pause 2026-12-21).
