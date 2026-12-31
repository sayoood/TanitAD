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

## Addendum, 2026-12-13 23:20 local: the steps the first trial left out

Four more faults, all in steps that had passed their tests and dry runs. Each is fixed on Thor.

| # | Step | Fault | Effect if it had run | Fix |
|---|---|---|---|---|
| 1 | X-TAC, last step (`xtac_read.py read`) | it loads `../../2026-12-02-nt-a1-navtest-read/code/x2_read.py` (which imports `nt_decide_rules.py`); neither file was shipped with the kit | crash after all GPU rolls and scoring | both files added to `nt/thor_kit2/` at that path (sha256 `34d00a94...`, `f5ec0b7f...` = the repo blobs); no existing kit file changed |
| 2 | WP10 strategic labels | the interpreter (`tanitad-train`) has no `navsim` package | 0 rows built, the chain refuses | `thor/navpy39.sh` + `thor/shim39/` (runs the `navsim-cpu` venv; the shim drops the dataclass keyword `slots`, unknown to Python 3.9) |
| 3 | WP10 strategic labels | `LOGS_DIR` pointed one level too high (the logs are in `navsim_logs/trainval`) | "token not in the log" for every row | `thor/wp10_env_fix.sh` |
| 4 | WP10 strategic labels | NAVSIM builds a map object for every scene and needs `NUPLAN_MAPS_ROOT`, although the builder's header says no map is needed | TypeError for every row | set in `thor/navpy39.sh` |

Faults 2 to 4 would also have held up every read: the hier-aux chain waits for `ZZWP10-DONE` for up to 4 days, E-5 waits for hier-aux, and the read queue waits for all three.

| Check after the fixes (4 to 2,089 real items, CPU, never a reading) | Result |
|---|---|
| X-TAC families, 6 arms x 2 seeds | 12 of 12 files |
| X-TAC final read on the trial rolls (n = 4, shifted copies of unrelated scores, the 8-log floor lowered in a throwaway copy) | status OK, every control passes; the shipped copy refuses below 8 logs, as it should |
| WP10 builder on the 2,089 sample clips (30 logs) | 0 failed, 2,015 valid, 74 masked, 11 s |
| WP10 wrapper on Thor | import probe OK; DRY clean; chain restarted 2026-12-13T22:11:38Z (pid 3356116), waits for the trainer |
| All 1,154 logs named by the token table exist under `trainval` on Thor | yes |
| Hier-aux and hier-const builders on 200 real episodes and the real v9 release | rc 0 |
| E-5: both models load with the run configs the chain uses | yes (its dataset build and GPU part were not run) |
| Every path in the 105 planned commands of both read queues | exists, or is made by an earlier step |

**Still not covered:** PDMS scoring of the new rolls, the GPU, WP10 on all 99,400 rows, E-5's dataset build.
`scripts/watch_chains.sh` wakes the MM if a chain refuses or dies.

## Addendum 2, 2026-12-14 01:00 local: the evaluation on the dev box

Rehearsed end to end (`scripts/rehearse_reads.sh` with `fakessh.sh`): the real scripts, the real training log and launch-gate files of both runs, and A1X-C's banked navtest files standing in for the new scores (its two inference seeds swapped). **No number here is a reading of R10-BEV or R10-WPS.**

| Step | Result |
|---|---|
| A1X-C: pull, backend check | work; a copy of itself reads 0.0 difference |
| R10-BEV: F_inf, pull, families, verdict | work, about 2 minutes; every control passes |
| R10-WPS (stopped run): pull, families, verdict | work; outcome INVALID-DOSE, not presentable, as expected for this run |

**Fault 5, fixed:** `r10_read.py` held Amendment 1's clamp for R10-BEV, [49.4, 69.2]. The run was launched under the sealed Amendment 2, [16.5, 23.1]. The outcome rule (mean share in [0.05, 0.15]) does not use the clamp, but the card (sec. 8 S2.4) also orders a finding: "the clamp, not the controller, set the dose" when more than half the firings sit at one edge. The old values reported all 13 firings as outside the clamp and that finding as false; the right ones give 7 at the lower edge, 5 at the upper, finding true. Two new tests; one compares the reader with `launch_gate._R10B_DOSE_CAL` and the launched argv.

**A noise floor for the slice rows (MEASURED, T1-family, pod backend, one checkpoint):** A1X-C read against itself at the other inference seed gives **8 "separated worse" slice rows** (cap1 PDMS / DAC / EP, cap2 TTC x 2, cap2-right PDMS, cap3-right TTC, cap6-red TTC), up to 2.5 points on small slices: 4 rows in each direction. So a slice row separated at one seed only is not evidence about a lever. This does not measure how often a row separates at both seeds by chance: in a swap the two deltas are mirror images, so that cannot happen by construction.

**Tomorrow:** `scripts/read_after_thor.sh a1xc`, then `r10bev`, then `r10wps`.

## Addendum 3, 2026-12-14 03:05 local: the last step of the R10-RL stage 0, at full size

Stand-in inputs of the real size and format (2,089 sample clips at two seeds, 22,500 pool clips, 108 held-out logs), tiled with noise from 40 + 4 clips of my own CPU trial. **Not a reading of any model.** The reader file is byte-identical to the one shipped to Thor.

| Check | Result |
|---|---|
| `r10rl_probe_read.py`, the runbook's command | rc 0; P0, R1, R2, L1, the curve at 5,000 / 10,000 / 20,000 and the shuffled control are all filled; an outcome row is reached |
| Cost on the dev box, 3 threads | 12 min, 1.9 GB |
| First try with 18,408 pool clips after the hold | NO_VERDICT: the curve needs the 20,000 fit |
| Can the real pool fall short? | No: exactly 20,000 clips, none in a held-out log (0 of 108), and the probe stops instead of skipping a clip |

The SCR-REWEIGHT fit at full size is still running; its result goes into the loop state.

## Addendum 4, 2026-12-14 05:00 local: SCR-REWEIGHT's fit at full size, and E-5 on real clips

**SCR-REWEIGHT `fit-eval`, stand-in inputs at the real size (2,089 clips x 2 seeds), never a reading:** rc 0, all 13 controls pass (pick identity 2,089 / 2,089; the leak arm recovers 0.976; the shuffled labels gain nothing), verdict and both pick seams written. Cost 63 min on the busy dev box, 0.65 GB (the card estimated 32 min).

**E-5 (`measure_r10_e5.py`, tools tree 413d09f7 = the shipped one), dev-box CPU, 5 of the 139 eval clips, the real label files:**

| Step | Result |
|---|---|
| Model build, A1X-C and A1, with the run configs | OK |
| Eval dataset: clip cache, v8 labels, clip clock, v9 eval release, speed sidecar | OK, 855 of 855 windows fed |
| Measurement, 4 windows, batch 2 | OK for both models; 5 situation and 16 action queries, 2 layers, no output missing; the JSON carries the schema tag the chain checks |

The trial turned the trunk's bf16 autocast off (`scripts/e5_cpu_trial.py`): this CPU only emulates bf16 and one forward took more than 5 min. Thor runs bf16 on the GPU as usual. The runner needs three side files next to their data files (`v9_labels_eval139.manifest.json`, `refcv6_speed_max_v8_eval.jsonl.meta.json`, `clip_clock_nt.jsonl.meta.json`); all three exist on Thor. No fault found. 4 windows are a function check, not a measurement.

**Still not covered by any trial:** the full WP10 build (99,400 rows), PDMS scoring of new rolls, the GPU path on Thor.
