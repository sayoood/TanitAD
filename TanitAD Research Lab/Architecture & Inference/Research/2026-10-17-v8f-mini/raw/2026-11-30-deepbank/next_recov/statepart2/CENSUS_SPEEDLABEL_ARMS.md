# Census: can statepart2 be applied to RH / RL / RK / RA (2026-12-05, read-only)

Needed per arm and seed (statepart.py:90, :24-25): aged dump `I10<ARM>_RR50E1P30_s<k>/dump_*/ep*.npz` (141 files), fresh `I10<ARM>_RR50E1_s<k>`, replay record `REC_<ARM>_s<k>.npz` (offset_replay.py), plus ckpt for CPU rollouts.

Roots: R = F:/TanitAD-scratch/rollhist ; ART = E:/Projects/TanitAD-artifacts ; repo = origin/agent/arch-inf-20260803 mirror (C:/Users/Admin/tanitad-push/.git), package root `TanitAD Research Lab/Architecture & Inference/Research/2026-10-17-v8f-mini/raw/`.

| arm_seed | aged P30 dump (RR50E1P30) | fresh dump (RR50E1) | replay record (own+logged) | checkpoint | argv of record (training) | existing dumps: form / grid |
|---|---|---|---|---|---|---|
| RH_s0 | none | none | none | R/read/ckpts/RH_s0/ckpt_last.pt (86,971,477 B, sha 351bb5f2.. = HF hub) | repo raw/2026-11-22-reclab/pod/src/RH_s0_argv.json | R0 family, hb0.2, no pre-roll, eval_grid_windows.json: R/read/out/t1/I10RH_{R0Hb20,R0C10Hb20,R0G50Hb20,R0G0Hb20,R0KHb20,R0C10XHb20}_s0 (T1_DONE) |
| RH_s1 | none | none | none | R/read/ckpts/RH_s1/ckpt_last.pt (sha c387f4ce..) | .../pod/src/RH_s1_argv.json | same, _s1 |
| RL_s0 | none | none | none | R/read/ckpts/RL_s0/ckpt_last.pt (86,971,541 B, sha df14a424..) | only generator raw/2026-11-22-reclab/pod/rl_argv.py (RH argv + `--dagger-label speed_v1`); no RL_s0 argv.json in repo | R0 family (6 forms), as RH; R/read/out/t1/I10RL_*_s0 |
| RL_s1 | none | none | none | R/read/ckpts/RL_s1/ckpt_last.pt (sha 8c12eaa0..) | same generator | same, _s1 |
| RK_s0 | none | none | none | R/read/ckpts/RK_s0/ckpt_last.pt (86,971,797 B, sha 0c2cc58d..) | repo raw/2026-11-23-kinlab/read/pod_rk/RK_s0/argv.json (also rk_prep/pod/dry_results/RK_s0/argv.json) | R0 family; R/read/out/t1/I10RK_*_s0 |
| RK_s1 | none | none | none | R/read/ckpts/RK_s1/ckpt_last.pt (sha e2330cb9..) | .../pod_rk/RK_s1/argv.json | same, _s1 |
| RA_s0 | none | none | none | R/read/ckpts/RA_s0/ckpt_last.pt (86,971,605 B, sha 8bc1a936..) | repo raw/2026-11-22-rolladd/read/pod_ra/RA_s0/argv.json | R0 family; R/read/out/t1/I10RA_*_s0 |
| RA_s1 | none | none | none | R/read/ckpts/RA_s1/ckpt_last.pt (sha a445b32a..) | .../pod_ra/RA_s1/argv.json | same, _s1 |

Existing arm dumps use form `R0` (executor v8f_t1_eval_hb.py / rzgi, `--readout pinned`, `--eval-grid F:/TanitAD-scratch/strat1/read/inputs/eval_grid_windows.json`, join_eval141.npz, replan 10, deadreckon nav, periodic, causal). This is NOT RR50E1 (reader TK16 + rule, executor rzgfh, readout causal_g) and has no `--preroll-steps` (grid_p30.json not used). Evidence of the cells: `ls` + `cat argv.txt` of R/read/out/t1/I10RL_R0Hb20_s0 (141 ep npz, arrays g,ws,eid,clip_index,v0,cl,ol,fl,ha0 present); R/read/out/t1 holds 98 dirs, and only `grep RR50|P30` hits are I10T6_*/I10T7_* under R/deepbank/read/out/t1 and R/deepbank/next_recov/read7/out/t1; `ls R/deepbank/next_recov/replay` = REC_T6_s0/s1 only, read7/replay = REC_T7_s0/s1 only; R/read/out/replay is empty. A broad `find` for I10(RH|RL|RK|RA)*RR50E1*/*P30* under F:, C:/Users/Admin, E:/Projects/TanitAD-artifacts found none (UNVERIFIED for D:, which does not exist on this box; pods/box 2 not reachable).

CPU-roll prerequisites present locally: reader R/lever3/read/inputs/lr16/TK16_s0 (+ s1 checked in listing), qmap QMAP_LR16_s{0,1}_q50.json, executors rzgfh/rzgfhq in R/lever3/read/inputs/build, grid R/lever3/read_inputs/grid_p30.json, inputs `ART/sfresh_inputs`, venv C:/Users/Admin/venvs/tanitad. Hardest dependency: the argv template of the T6 runs (R/deepbank/read/out/t1/I10T6_RR50E1P30_s0/argv.txt) with --ckpt swapped; r7_roll.py is the T7 analogue (ckpt path C:/Users/Admin/lever3/runs/T7_s<K>/train).

## Conclusion
1. Measurable now with statepart2 as is: none of RH/RL/RK/RA (no RR50E1 / RR50E1P30 dump, no replay record for any of them).
2. Need CPU rollouts only: all 8 arm-seeds (ckpt local and sha-matched to HF for RH; pod sha list for the others), each needing fresh + aged rollouts (RR50E1, RR50E1P30 with reader TK16 and grid_p30) and then offset_replay.py on the aged argv; the reader/qmap/grid inputs are local. RL has no stored training argv.json (regenerate by rl_argv.py), the rest are in the repo.
3. Not reachable: nothing blocking on this box; pod-only items (RH/RA banks, raw pod run dirs) are not needed for rollouts.

## CORRECTION (2026-12-05, after the background find finished) -- supersedes the RH rows and conclusion above
The first-pass find had not finished; it later found, locally:
`F:/TanitAD-scratch/rollhist/lever3/read/rh_dumps/I10RH_{RR50E1P30,RR50E1}_s{0,1}/dump_*_m10_causal_heads/` -- each 141 ep*.npz, RUN_DONE.json rc 0 (found via `find ... -name "*RR50E1*" -o -name "*P30*"`; `ls` + RUN_DONE.json dump_files 141).
argv.json (aged s0): form RR, executor rzgfhq, reader TK16_s0, `--preroll-steps 30`, grid pins/grid_p30.json, join_eval141, readout causal_g, replan 10, ckpt RH_s0, run on a D:/tanitad box (GPU, `--device cuda`, tag H_RQ50KE1_P30_s0; 2026-11-25). So the RH aged+fresh dumps are the right form and grid, made on box 2 (D: does not exist here; copies were pulled to F:).
Still NONE locally: any RR50E1/RR50E1P30 dump for RL, RK, RA (only a falltrace test dir I10RLcKF5P30Hb20, a different RL = a lead-rule arm, not RL_s*). No replay record (REC_*.npz) exists for RH either: only REC_T6 and REC_T7.
Updated conclusion:
1. RH_s0/s1: dumps present; need only the CPU replay (offset_replay.py on the aged argv, paths remapped D:/tanitad -> local, ckpt F:/.../read/ckpts/RH_s{k}) to produce REC_RH_s{k}.npz. statepart2 would also need a DUMP_ROOT/REC entry for RH (keys I10RH_..., not I10T6_...).
2. RL, RK, RA (s0,s1): CPU rollouts needed, fresh + aged, then replay (ckpts local).
3. Nothing unreachable except box-2 raw run dirs (not needed).
