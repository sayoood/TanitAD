# Real-model trial of the armed Thor read queues, 2026-12-13

**What this is.** The three navtest reads (A1X-C, R10-BEV, R10-WPS), X-TAC and SCR-REWEIGHT stage A start on Thor by themselves after R10-BEV ends (about 16:10Z on 2026-12-14). Their tests used stand-ins.
Here each chain ran on the dev-box CPU with the **exact code trees and checkpoints that Thor holds**, on 4 real navtrain sample clips at 2 inference seeds.
**This is a build check, never a reading: n = 4, CPU arithmetic, no score is quoted.** Tier: none. Evidence class: MEASURED (ours; scripts in `scripts/`).

| Check | Result |
|---|---|
| R10-BEV, kit's reach check, own config, EMA checkpoint 15,598, tree 3201be5c | PASS (6 of 6) |
| R10-BEV, forward pass, 8 rolls | runs |
| R10-BEV, K0 / KD / premises controls | PASS (3 of 3) |
| R10-WPS, kit's reach check, EMA checkpoint 21,837, tree 36e701ca | PASS (6 of 6) |
| EQ check in miniature: A1X-C's plans, tree fb47a583 vs 3201be5c | max 1.9e-6 m (bar 1e-4 m) |
| EQ check in miniature: A1X-C's plans, tree fb47a583 vs 36e701ca | 0 m |
| X-TAC: ground truth, OWN, SELF, K-CUT, K-CUT D1, K-SHUF, O-SHARP, O-HYP, O-GOAL2, O-ALL | all run; SELF = OWN bit for bit |
| SCR-REWEIGHT: reach + rank check, fan dump off / on, dump check, per-candidate scoring | all run; 4 of 4 clips scored |
| SCR-REWEIGHT: dump on = dump off | equal to 9.5e-7 m; two identical "off" rolls differ by the same amount on this CPU, and "on" equals the second "off" bit for bit |
| Every path in R10-BEV's remapped config exists on Thor | 22 of 23; `sam3_gt_v3_eval` is absent and is not needed (the model builds without it) |
| Dry run of the first queue on Thor | refuses only because the trainer is alive and R10-BEV is not finished |

**One fault found and fixed.** `thor_navtest_read.sh` refuses (`ZZREFUSE_python_busy`) while any python process of the user is alive, and the health monitor `bevhealth.py` was one.
It would have stayed up to 10 minutes after the run ended. It is replaced by `scripts/bevhealth_loop.sh`, a shell loop that starts python for a few seconds per poll. No kit file was changed.

**Not covered.** NavSim scoring of the navtest reads and of X-TAC, X-TAC's final reader on real score files, Thor's GPU, and the CUDA form of the controls (they run at the start of each read).

**Note on K-SHUF.** Its donor clip must be inside the rolled set. With ground truth from the full 2,089-clip sample and only 4 clips rolled it refuses, as it should. On Thor the whole sample is rolled.
