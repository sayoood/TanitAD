# E-P0 / E-P1 results (2026-12-05, Sonnet agent; nothing committed/staged)

## E-P0 true-scene selection ceiling on A1's own fan -- outcome: **LARGE**
Arm nt-a1-s0 EMA 12,478. Tier T1-family NAVSIM v1.1 PDMS, non-reactive open loop, 2,089-token navtrain selection sample, 30 logs (never navtest). Evidence MEASURED.
Data: pod /workspace/r8ns/nt/x2x3/fanhead/{roll_fh12478/bridge/fan_R8_LEGAL*.npz, scores_s0, scores_s1} (the banked E-NS-HEAD fan + 149 per-candidate scores; pulled to ep_work, deleted after). Script ep0.py, raw ep0.json.
Estimator: paired log-cluster bootstrap, `taniteval/ci.py::paired_episode_cluster_bootstrap` (f08608c3), clusters = log_name, 10,000 draws, seed 20260927. Interval answers "another draw of LOGS" only (blind to training/inference variance; one A1 seed).
Check: S_best - S_own = 9.9736 (s0) / 10.1997 (s1), two-seed mean 10.0867 = banked E-NS-HEAD H exactly. PASS.
(Dev-box fans/sample s0 is a different roll, H 9.88; not used.)

Delta vs S_own, x100 PDMS, [95 % CI]  (primary = A1's own pick kept if it survives the veto, else top by dumped sel_score; sel_score is the pre-graft score, argmax==own on only 1,914/1,907 of 2,089)
| arm | seed 0 | seed 1 |
|---|---|---|
| S_best (check) | +9.97 [8.09, 11.92] | +10.20 [8.26, 12.19] |
| S_vetoGT (NC,DAC) | +3.96 [2.73, 5.23] | +4.05 [2.59, 5.42] |
| **S_vetoGT_ttc (NC,DAC,TTC)** | **+6.67 [4.80, 8.60]** | **+6.84 [4.79, 8.89]** |
| S_vetoDAC | +1.81 [0.75, 2.93] | +2.02 [0.80, 3.26] |
| S_vetoNC | +2.12 [1.27, 3.20] | +1.93 [1.11, 2.99] |
Sensitivity (pure argmax of dumped sel_score among survivors): vetoGT_ttc +6.62 [4.75, 8.55] / +6.77 [4.72, 8.83].
Own means s0: PDMS 89.673, NC .9732 DAC .9799 EP .8713 TTC .9143; vetoGT_ttc pick sub-score gains (pp): NC +2.68, DAC +2.01, EP +4.10, TTC +8.57 (s0). Full per-arm sub-scores in ep0.json. No token had zero survivors.
Own pick fails (s0/s1), and a passing candidate exists in all of them: NC 2.6/2.4 %, DAC 2.0/2.4 %, TTC 8.6/8.5 %, any of the three 10.1/10.2 %. n tokens 2,089, n logs 30.
**Rule: S_vetoGT_ttc - S_own >= 3.0 with CI-lo > 0 on both seeds (lo 4.80 / 4.79) => LARGE.** Caveat: the veto reads GROUND-TRUTH sub-scores (a ceiling, not a capability); 0.5 is a value TTC/NC can take (nc values 0, .5, 1) -- "= 0" is the rule used. TTC carries ~2/3 of it.

## E-P1 who trains the backbone in A1X-C -- outcome: **PARTIAL** (borderline: pooled trunk share 1.06 % / 1.19 %, just above the 1 % line)
Data: Thor metrics.jsonl of nt-a1-s0 (250 cd rows, steps 1-12,451, every 50) and nt-a1x-cont-s0 (8 cd rows, steps 12,501-12,851 -- only a few rows exist so far). Copies m_*.jsonl. Script ep1.py, raw ep1.json. Evidence MEASURED (training diagnostic, not an eval tier).
Definitions (source stack/tanitad/train/grad_conflict.py, refc_v3_train.py at f08608c3): `_conflict_terms` (refc_v3_train.py ~9866) builds L_traj = TRAJ_WEIGHT*traj ONLY (CONFLICT_PLAN_TERMS, ~9795) and L_aux = sum of w*loss over the live perception terms (CONFLICT_PERCEPTION_TERMS 9802: bev, map, box3d, tac_v6, r7_wta, r7_scorer, map_hires, agent). `measure` (grad_conflict.py:566, probe mode, `torch.autograd.grad`, row() 440-455) gives per group: gn_traj=|g_traj|, gn_aux=|g_aux|, ratio=gn_aux/gn_traj, cos, proj=<g_traj,g_aux>/|g_traj|^2. Both from the SAME forward/batch/step, weighted, pre-clip, unclipped, float64 accumulation. Groups: trunk = all core.encoder.* (58.2 M params), split stem / stage_layer1..4 / fuse (default_group_of); `heads` = the non-trunk parameters (38.1 M), a structural control (cos ~ 5e-6). Logged every 50 steps.
Limits: (a) A1's exact aux term list is UNVERIFIED (its config.json not read; E3's config lists agent, box3d, map_hires, tac_v6). (b) "traj share" = gn_traj/(gn_traj+gn_aux) is a share of {traj, aux} gradient NORM only; other planner terms (e.g. r8_drv, scorer) are in neither side, so it is not a share of the whole update. (c) with cos ~ 0 the two are orthogonal, so norm share overstates and squared-norm share (reported too) understates the traj contribution.
Medians [IQR]:
| group | A1 aux/traj | A1 cos | A1 traj share (norm) | A1X-C traj share (n=8) |
|---|---|---|---|---|
| trunk (pooled) | 93 [76,120] | +0.023 [-0.077,0.094] | **1.06 %** [0.83,1.30] (sq-norm 0.012 %) | **1.19 %** [0.94,1.44] |
| stem | 98.6 | +0.005 | 1.00 % | 0.77 % |
| layer1 | 102 | +0.025 | 0.98 % | 1.03 % |
| layer2 | 96.6 | +0.022 | 1.03 % | 1.08 % |
| layer3 | 109 | -0.005 | 0.91 % | 1.18 % |
| layer4 | 67.1 | -0.002 | 1.47 % | 1.89 % |
| fuse | 60.8 | +0.000 | 1.62 % | 2.09 % |
| heads (non-trunk) | 10.9 | 0 | 8.4 % | 9.7 % |
A1 by step window (trunk share median): 0-2k 0.85 %, 2-6k 1.06 %, 6-10k 1.07 %, 10-13k 1.14 %. A1X-C aux/traj 84 [68,105], cos -0.013.
**Rule: pooled trunk median 1.06 % (A1) / 1.19 % (A1X-C) is between 1 % and 5 % => PARTIAL.** Reading: aux gradient is ~90x the traj gradient on the trunk and orthogonal to it (cos ~ 0), i.e. detection-side losses dominate the trunk by norm; but it is not below 1 % at the pooled level, and stem/layer3 sit at or just under 1 % in A1. A1X-C has only 8 rows: re-read when more exist.
