# FEASIBILITY_L4MARGIN: raise the teacher's lateral margin to >= 0.60 m, relabel navtrain, retrain the C1 recipe

Agent for the REFe MM, 2026-12-05. Read-only, 0 GPU, nothing committed, launched, downloaded or deleted (except my own temp, see section 8).
Evidence classes: MEASURED (artifact path) / PUBLISHED / INHERITED (another doc, not re-verified) / ESTIMATED (basis stated).
PK = `TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan`; TF = `PK/raw/2026-11-11-teacher-fidelity`. Files read from mirror ref `origin/agent/arch-inf-20260803`, plus local E:/F: probes.

## 0. Bottom line
1. **The 0.37 m vs 0.60 m figure is a conditional number.** It is the median over the 504 navtest tokens whose teacher plan FAILED DAC only after NAVSIM's tracker (class C). It is not a turns-only number and not a population number. On UNSELECTED navtrain held-out targets (n = 1,018) the teacher's median margin is **0.632 m vs the human's 0.685 m**, and 39.4 % of the HUMAN rows are also below 0.60 m.
2. **A 0.60 m margin lever on the label has already been run once and lost.** TF-2 arm M (every footprint corner kept >= 0.60 m, ungated, then Tc20s) scored **-2.35 [-5.15, +0.02] PDMS** vs Tc20s on navtrain held-out. It predates RJ5 / P5-R / REPAIR-D, and it was scored as a label, not through a student.
3. **There is no margin knob in the teacher policy.** Margin parameters exist only in label-side repair stages (REPAIR-D, L1, N7 cascade), gated to DAC-failing rows (0.56 % of navtrain).
4. **The transmission check is cheap and 0-GPU, and every input is on disk** (C1's navtest plans, the human future, the teacher seam, test DBs). Nothing banked already contains it. Run it before any relabel.
5. **Cost:** label-level margin relabel about 40-50 CPU-h; a re-rolled margin-aware teacher about 160 CPU-h (N=1) to 1,550-3,100 CPU-h (TTS selection); training 28.4 h on an L40 (MEASURED) or about 47 h on the A5000 (ESTIMATED). Disk is the first blocker (E: 3.9 GB, F: 6.4 GB, C: 14 GB free).

## 1. How 0.37 m vs 0.60 m was measured
| item | answer |
|---|---|
| Register row | `D-REFE-TEACHER-NAVTEST-1` (GOALS_AND_CLAIMS.md), narrative `PK/eval/RESULT_P4_TEACHER_NAVTEST.md` section 4 "D3" |
| Tool | `PK/eval/p4_dac_margin.py` (full text read), `margin(polys, corners)` at lines 33-42 |
| Definition | per plan, the **minimum over all steps and the 4 footprint corners** of the signed distance to the boundary of the union of the scorer's drivable polygons (ROADBLOCK, INTERSECTION, DRIVABLE_AREA, CARPARK_AREA); positive inside. The plan's own poses (8 poses interpolated to 0.1 s), **no tracker**. Same polygons and Pacifica footprint as `refe/navsim_dac.py`. Step 0 (the ego's current footprint) is inside the minimum. |
| Population | `d1_dac_anatomy.json` token sets: 578 teacher harness-DAC-fail tokens (72 class A, 2 B, 504 C) + 200 pass-control tokens = n 778 |
| Reported | class C (n 504): teacher median **0.367**, human **0.597**, p10 0.116 / 0.201; teacher below human on 73.6 %; teacher < 0.5 m on 71.8 %, human < 0.5 m on 40.3 %. Pass control (n 200): **0.960 vs 0.968**, i.e. equal. Class A (n 72): teacher -0.258, human 0.431. |
| Artifact | `PK/raw/2026-10-05-teacher-navtest/d3_margin.json` (+ `.log`, `ZZD3_DONE`), run 34.1 s, 1 thread, MEASURED, EXPLORATORY (after the verdict) |
| Navtest seam | `PK/raw/2026-10-05-teacher-navtest/refe_p4_teacher_navtest.npz` (present on E:), human = `human_future_poses` of the W3 export |

Caveats that the plan text does not carry (all MEASURED from the files above):
* **Outcome-selected.** Class C is defined by "the teacher failed DAC after the tracker". Low teacher margin is expected there by construction. The human number is on the same tokens, so the paired gap (0.23 m) is real, but it is the gap on failing tokens.
* **"Turns only" is not in D3.** D3 does not stratify by turn. The turn claim rests on D1 (class C sits at 1-10 m/s, 488 of 504) and on P4's goal-bearing deficit table (>= 60 deg: 81.72 vs 94.80 below 10 deg), not on a margin-by-turn table.
* **Unselected navtrain read (P5).** `PK/raw/2026-10-11-p5-target-labels/p5_labels.json`, 1,018 held-out rank-0 targets, 11 logs, `arm_i`: teacher margin median **0.632 m**, p05 0.234; human median **0.685 m**. I recomputed from `rows`: teacher < 0.60 m on **46.1 %** of rows, human < 0.60 m on **39.4 %**; by v0 band (n; teacher/human median): <3 m/s (283; 0.646/0.695), 3-10 (629; 0.597/0.671), >=10 (106; 0.835/0.853). `RESULT_P5.md` section 4 already concluded "a 0.6 m margin flag is NOT VIABLE" (flags 46 % of rows to fix 8 %), and "P5-M is not pursued".
* **Pre-RJ5.** Both measurements are the registered-jerk teacher. RJ5 moves 85 % of rows with p50 0.97 m (`D-REFE-RJ5-NAVTRAIN-LOCAL-1`), and C1's table is built from RJ5 rolls, so the margin of C1's actual labels has never been measured.

## 2. How C1's label table was built, end to end
Chain (MEASURED from the registered rows; code paths in `TF/rj5_navtrain/` and `PK/raw/2026-11-11-p5c-readiness/`):
1. **Bank:** rank-0 teacher rollouts on navtrain, `refe/build_teacher_rollouts.py --source navtrain --rank 0`, DriveRL `checkpoint_2400.pt` (released DriveZero policy), CPU, `REFE_SIM_HZ=10`, registered jerk; 20 poses at 5 Hz. P7 bank = **92,896 rank-0 keys / 1,075 logs** (`RJ5_NAVTRAIN_PLAN.md` s1; 103,037 minus 16 reserve sessions). Rank-1 (57,707 rows) are augmentation twins and stay RAW in the table.
2. **RJ5 re-roll** = same teacher with the positive-jerk limit 1.0 -> 5.0 (`rj5_roll.py`, `rj5_chain.py`, `rj5_merge.py`). Three chains: local dev box 16,133 rows (198 logs), chain A 24,191 + B 38,623 (dev box, nuPlan DBs range-fetched from the public bucket and deleted per batch), chain C 13,949 (pod, 192 logs, 14 procs, 06:25-08:07Z 2026-11-16). Join `rj5_bank_join.jsonl.gz` (67,678,735 B), coverage 92,896/92,896, sha `4670f88a`.
3. **Tc20s** = tracker-compensated 20-pose label: the RJ5 trajectory pre-distorted on its 0.2 s grid so that NAVSIM's LQR + bicycle executes it (`eval/p5_target_labels.py`, `p4_tracker_comp.py`, `refe/navsim_dac.simulated_states`). Needs the DB ego and map per token (`p5c_dual_labels.py:166,179`).
4. **P5-R** = regularised inversion of the tracker, lambda* 3.0 (`D-REFE-P5R-1`, `PK/raw/2026-11-12-p5r/`), applied to the Tc20s of each RJ5 traj; pinned labeller unchanged, re-keyed to the bank-traj sha (`a3/p5c_rj5_path.py`). Output 150,603 rows, 92,896 rank-0 relabelled (92,895 P5-R + 1 Tc20s fallback).
5. **Table:** `P5C_label_table_p5r-rj5_rank0.json.gz`, 94,502,145 B, sha256 `3b198314721fc7e75e6bd0ca9b569b5b0a56ba25178e4fb63a94b215995637a2`. I re-hashed the F: copy today: first 16 hex `3b198314721fc7e7` (MATCH). `LABEL_SELECTION.md`, `D-REFE-P5C-LABEL-1`.
6. **C1** = P7 `model_final` (sha `2613fc17`) + 2,000 steps on that table (`FEASIBILITY_C1DOSE.md` section 1).

Machines and CPU-hours:
| step | machine | cost | class |
|---|---|---|---|
| RJ5 roll, chain C | L40 pod, 14 procs under a 15-CPU cgroup | 1.7 h x 14 = 23.8 proc-h for 13,949 rows = **6.1 s/row** | MEASURED (`WINDOW_STEPS_1_2.md`; includes every-20th control rolls) |
| RJ5 roll, local | dev box, 1-2 procs, 17 batches | 16,133 rows; wall 01:19 local to 11:30Z with one OOM-death and a resume | MEASURED (`RJ5_LOCAL_ROLL.md`) |
| RJ5 roll, chains A+B | dev box, 2 procs each, nuPlan fetch + roll | plan estimate 13-15 h wall for both | ESTIMATED (`RJ5_BULK_FETCH.md`, not re-measured here) |
| Tc20s + P5-R labels | pod 15 shards (rows verified byte-identical across runs 3 and A3.3) | 0.52 s/row P5-R eval (RESULT_P5R), 0.70 s/row dev (label.log); full bank about **22 CPU-h** | MEASURED rates, INHERITED total |
| Whole roll for 92,896 rows at 6.1 s/row | | about **158 CPU-h** | ESTIMATED (arithmetic on the chain-C rate) |

Inputs and where each lives NOW (second location probed for each):
| input | state now |
|---|---|
| Label table (94.5 MB) | F:/tanitad_scratch/rj5nt/label_a33/ (sha verified today); HF private `Sayood/tanitad-refe-scorer1p6`, `evidence/2026-11-16-p5c-label-table-a33/` (LFS sha equals pin, per `POD_END_AUDIT.md`) |
| RJ5 bank join (67.7 MB) | F:/tanitad_scratch/rj5nt/join_c/rj5_bank_join.jsonl.gz; HF `scorer1p6/evidence/2026-11-16-rj5-chainc-join` |
| Raw RJ5 roll rows | HF scorer1p6 evidence tars `rj5_rolls.tar` (720 files), `rj5_local.tar` (50), `rj5c_rows.tar` (`POD_END_AUDIT.md` 2.2) |
| Bank `train_grow_cmd_3c_p7` (519 MB) | HF `Sayood/tanitad-refe-navtrain-banks` `refe_train_grow_cmd_3c_p7.tar.zst`; slim copy E:/Projects/TanitAD-artifacts/_rlfan_work/bank_full/targets_rank0.jsonl (350 MB, 103,037 rows) and F:/tanitad_scratch/rj5nt/bank_p7_rank0_slim.jsonl.gz |
| nuPlan DBs for the 1,075 bank logs | **482 of 1,075 on E: today** (198 in `data/nuplan/nuplan-v1.1/splits/trainval`, 284 flat in `splits/`; MEASURED by name match against `bank_keys_per_log_digest_slim.tsv`). The other ~593 are NOT local: the chains deleted them; the pod's 1,192 DBs (176 GB) went with the pod and are "RE-CREATABLE" from the public bucket (`POD_END_AUDIT.md` 2.3). |
| nuPlan maps | E:/Projects/TanitAD/data/nuplan-maps/nuplan-maps-v1.0 (+ v1.1 zip); also HF-public |
| navtrain metric cache (41.0 GB, 112,589 files; needed by training, not by labels) | pod only; rank-0 core (103,037 files) banked in HF banks `refe_d9_metric_cache_newpod_2026-10-22.tar` (36.3 GB), per-file sha check of that tar NOT finished at audit time (INHERITED) |
| navtrain frames `navtrain_pixels` (77.5 GB, 372,552 files) | not on E: or HF; re-creatable from public NAVSIM blobs (restage_v2 about 1.3 h wall, INHERITED) |
| calib table / ego-yaw table (2 MB each) | listed in `pod_end_audit/bank/manifest.jsonl` as bundled (`bundle_06.tar`); where the bundles sit now I did not verify |
| P7 init `model_final` (1.3 GB, sha 2613fc17) | location not probed (the C1 final model is on HF `Sayood/tanitad-refe-p5c` per `FEASIBILITY_C1DOSE.md`; P7's home not verified here) |
| DriveRL release + `checkpoint_2400` (29 MB tar), venv `driverl-eval` | dev box `C:/Users/Admin/venvs/driverl-eval`, `C:/Users/Admin/dz/DriveZero` (paths from the code; not re-probed) |

## 3. Which knob could impose a lateral margin
| knob | where | what it does | reach | measurement |
|---|---|---|---|---|
| **Teacher policy** (DriveRL) | `release/configs/driverl_teacher.yaml`; N2 protocol knobs (positive jerk, `route_goal_min_speed_mps`, policy rate) | **no margin or boundary term.** The only protocol knobs found move EP (`TFN2_EVIDENCE.md`). A margin term "in the policy" needs a teacher re-train (TF_DESIGN s6: blocked on PI and GPU). | none | none |
| TTS selector (L2a) | `driverl.nuplan.tts.NuPlanTTSSelector`; plan `TF_DESIGN.md` s6: score candidates by min footprint margin, switch only if mode margin < 0.60 m and the best gains >= 0.10 m | would impose margin by selection among the release's own samples | **written, not run**; the release's own critic TTS N=16 repaired 1 of 120 navtest failures (F1, MEASURED `raw/2026-10-05-teacher-navtest/f1/f1_result.json`); candidate sets were never banked | 60-120 s/token CPU (F1: 120 s at N=16) |
| **TF-2 arm M (L2b)** | `TF/tf2/PREREG_TF2.md` s4; `tf2_result.json` | **margin shaping to m* = 0.60 m, ungated**: per pose deficit, shift along the normal, slope-limited 0.10 m per 0.2 s, 3 repeats, cap 1.0 m, then Tc20s | exactly the L4 intent, at label level | **-2.35 [-5.15, +0.02] PDMS** vs Tc20s, DAC 99.02 -> 97.74, NC 99.90 -> 98.43; created 32 new zero rows, **26 at v0 < 3 m/s** (median shift 0.84 m), "0.60 m is neither needed nor feasible" beside a kerb. M transparent comfort C 77.0. Regression arm Mw: DAC-zero 154 vs 10. 1,018 rows / 11 logs, log-cluster bootstrap. |
| REPAIR-D | `TF/n4/a1/n4_geom.py`, `n4_nt_build.py`; `DEV_N4_DAC.md` | shift the TEACHER TARGET along the return vector of the worst outside corner (+ margin), re-run Tc20s + P5-R, up to 5 iterations, accept first certified (DAC = 1, NC/DDC/TTC/C not worse) | **gated to DAC-failing labels only**; parameters margin 0.05 m, cap 5 | navtrain RJ5 labels (198 local logs): 90/16,133 zero-DAC (0.56 %), REPAIR-D repairs 73, 17 residual (`D-REFE-RJ5-NAVTRAIN-REPAIR-1`) |
| L1 | `TF/n5_l1/L1_DEV.md` | two-sided corridor: per-step feasible lateral interval with footprint corners inside the drivable union **eroded by margin 0.05 m**, min-total-variation ramp | gated, same population | 5 tokens INFEASIBLE ("corridor narrower than footprint + margin"); 4 of 20 navtest residual repaired (NOT CONFIRMED at bar 5) |
| N7 cascade T0-T3 | `TF/n7/gen/DEV_N7.md`, `n7_lib.LEVERS` | tiers: T1 REPAIR-D / L1 with **margins 0.05 / 0.10 / 0.20 m** and caps 5/10/20; T2 stretch; T3 lateral offsets 0.05-1.0 m ramped 0.2-2 s | gated, DAC-failing rows | "the margin matters more than the cap": margin 0.20 rescues 5-7 of 17 navtrain residuals vs 0-2 at 0.05. Navtest N7-T3: PDMS **96.499 [96.224, 96.772]**, DAC 99.9835 (CONFIRMED, `D-REFE-TF-N7-1`) |
| `MARGIN_M = 0.6` | `PK/eval/p5_target_labels.py:55` | threshold of the P5 margin FLAG (arm i) only; not a shaping knob | none | NOT VIABLE (46 % flagged for 8 % failing) |
| DAC tolerance | N6 "tolerance certificate" (`n6_tol`) | accepts a repair candidate with DAC = 1 and NC/DDC not worse; TTC and C free. It is a certificate rule, not a geometric slack | gated | N6/N7 |

So: **a margin knob already exists, but only as a gated repair parameter (0.05-0.20 m) on about 0.6 % of rows.** An ungated 0.60 m version was measured and refuted; the same constant is also the bar the human itself misses on about 39 % of rows. What a >= 0.60 m margin cost the teacher: on the label, -2.35 PDMS (TF-2 M, navtrain held-out); no measurement exists on EP of a margin-bearing RJ5 teacher, and none on a student.

## 4. A cheap 0-GPU TRANSMISSION check
Question: does the student inherit the teacher's thin margin? Equivalent: is C1's navtest boundary margin lower than the human's on the same tokens, and is it lower than the teacher's (i.e. inherited) or higher?

**Banked tables that already carry margin: none.** MEASURED by inspection:
* `scorerft_read/propscore/full_SFTC_s{0,1}of2.jsonl` (40 MB each) carry per-proposal NC/DAC/... tracked sub-scores for 64 proposals, no poses, no margin; arm C = C1 + 1,000 steps, not C1.
* The only student margin-like read is raw vs tracked DAC (`D-REFE-P5C-RAWDAC-1`): whole navtest C1 - C0 tracked DAC **+0.20 [-0.10, +0.46]**, **raw -0.54 [-0.89, -0.18]**; the 64-proposal fan's DAC-compliant share, F - C raw **-4.48 [-5.42, -3.51]**. That says C1's raw plans are NOT cleaner than C0's: the gain is tracker-mediated. Margin directly was never computed.

**But every input for a direct read is on disk:**
| input | path |
|---|---|
| C1 / C0 / base navtest 8-pose plans (12,146 tokens; `tokens.npy`, `plans8.npy` 2.3 MB, `plans20.npy` 5.8 MB) | E:/Projects/TanitAD-artifacts/p5c_read/plans/plans_{C1,C0,base}.npz (8,940,212 B each). Inference is deterministic (`seam_determinism_c1.json`). |
| teacher plans, navtest, registered jerk | `PK/raw/2026-10-05-teacher-navtest/refe_p4_teacher_navtest.npz` (E: tree) |
| teacher plans, navtest, RJ5 + repairs (N7-T3 / N5-A) | built inside `TF/n7/run/` (harness CSV tar and build report banked; poses not re-extracted by me) |
| human future + log names | `F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/inputs/navtest_inputs.json.gz` (8.2 MB). NOTE the code constants point to `D:/` and `E:/Archive/devbox-C`; D: is not mounted and E:/Archive/devbox-C is EMPTY. The F: copy is the live one. |
| navtest DBs / maps | E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits/test (1,349 DBs) / `data/nuplan-maps/nuplan-maps-v1.0` |
| instrument | `PK/eval/p4_dac_margin.py` (`margin`), `refe/navsim_dac.py` (`drivable_polygons`, `corners_global`, `at_10hz`), `navtrain_scenarios.build_scenarios_for_log`; interpreter `C:/Users/Admin/venvs/driverl-eval` (the bare `python` on this box has no numpy) |

Needed change (about 40 lines, no new science): `p4_dac_margin.py` reads its token list from `d1_dac_anatomy.json` (778 tokens, outcome-selected) and takes one `--teacher-seam`. A new driver should (i) take ALL 12,146 tokens, or a pre-declared random 3,000, **unselected**, (ii) run the same `margin` on C1, C0, teacher (registered jerk and RJ5) and human, (iii) report **paired** differences, stratified by goal bearing (< 10 / 10-60 / >= 60 deg) and speed, with the log-cluster bootstrap (10,000 draws, seed 20260927, 136 logs), and (iv) include the controls D3 used: pass-control equality and the sign-flipped (toward the edge) regression arm must fail.
Reading it: `margin(C1) < margin(human)` and `margin(C1) ~ margin(teacher)` on the turn stratum would show inheritance; `margin(C1) >= margin(teacher)` or `~ human` would mean the student does not carry the thin margin and L4 has little to move. Pair with the 64-proposal fan only if the card wants fan-level margins; that would need the proposal poses, which the banked tables do not carry.
**Cost (ESTIMATED):** D3 took 34.1 s for 778 tokens on 1 thread, 0.044 s per token including scenario build. 12,146 tokens x 4 plan sets is about 10-25 min on 1 thread, under 2 GB RAM, 0 GPU; navtest map load dominated by 136 logs. Within the "no heavy CPU beside a training run" rule, run it single-threaded at low priority.

## 5. Cost (ESTIMATED, basis in each line)
**(a) Relabel of the 92,896 rank-0 keys** (three options, cheapest first)
| option | what | CPU | basis |
|---|---|---|---|
| A. label-level margin shaping on the EXISTING RJ5 rolls, then Tc20s + P5-R | no re-roll; margin step before the unchanged labeller | **about 40-50 CPU-h**; about 3 h wall on 15 pod cores, 5-8 h on the shared dev box | labels 15-25 CPU-h (0.52-0.98 s/row, MEASURED rates); shaping <= 1 s/row (TF-2 ran all arms of 1,018 rows in 0.65 CPU-h total, so this is an upper bound) |
| B. re-roll the teacher with a margin-aware rule that is NOT a policy change (gated repair, N7-style tiers at margin 0.20 m) | same DB-bound pipeline, repair only the rows below a margin gate; rows below 0.60 m are 46 % of targets | A plus repair iterations on about 46 % of rows; 2-10 s per repaired row (N7 candidates are tracked-scored 40+ times per token) = about 25-130 CPU-h extra | ESTIMATED, no measurement of the repair cost per row on navtrain beyond the 17-token dev set |
| C. re-roll a margin-aware teacher policy (L2a TTS, N = 8-16) | the only version that changes the policy's own path | **1,550-3,100 CPU-h** (60-120 s/token x 92,896); at 14 procs 4.6-9.3 days | `TF_DESIGN.md` s6 and F1 (120 s/token at N=16). Never run; F1 repaired 1/120. Even N=1 re-roll with a code change is **about 158 CPU-h** (6.1 s/row) before labels. |
Data that A and B need on the labelling host: the 92,896 RJ5 trajectories (join, 67.7 MB), the P7 bank rows (350 MB), the 1,075 nuPlan DBs (**593 not local**, ESTIMATED about 92 GiB inflated: the 877-log fetch list was 135.55 GiB at 0.155 GiB average, `RJ5_BULK_FETCH.md`; Las Vegas logs average 0.49 GiB, so this may be 30-50 % higher), and maps (1.4 GB, local). Fetch: 80 s per DB single stream, 17.3 MB/s per stream, 8 streams scale (INHERITED); at 8 streams about 0.2-0.5 h of transfer, but staging must stream in batches with delete (the `rj5_chain.py` pattern with `--min-free-gb`), because **E: has 3.9 GB, F: 6.4 GB, C: 14 GB free** (MEASURED `df` today).

**(b) Training**
* C1 recipe: 2,000 steps, batch 4 x accum 64, from P7 `model_final`, label table swapped, `--seed 0`. **L40: 28.4 h, 51.16 s/step (MEASURED, 102,310 s, C1 `config.json`/`summary.json` as read in `FEASIBILITY_C1DOSE.md`).**
* **RTX A5000 pod (the only GPU now; the L40 pod ended 2026-11-26): about 47 h (38-57 h), ESTIMATED** (bf16 ViT-L, 1.6-2.0 x slower than L40, from the C1-DOSE feasibility). It does NOT fit at micro-batch 4 (L40 peak 41.3 GB; A5000 24.6 GB): micro-batch 1 x accum 256 is a new gate-pinned profile, ESTIMATED 12-14 GB, to be measured by G-LIVE-MEM. The pod is shared under flock, REFe lowest priority, 1 h resumable units.
* A new launch-gate profile and token (binding PI rule 2026-09-26), about 38 pin tests move (`FEASIBILITY_C1DOSE.md` 1.5).
* **Noise floor:** C1r gave d_seed **+0.1158 [-0.1783, +0.4007]**, F_REFe 0.1158 (one draw). A lever below about 0.25 is unreadable; a replicate arm doubles the cost to about 94 h on the A5000. The goal gap is 2.00 (92.55 -> 94.55).
* Read: navtest seam + harness for a new student; the plan quotes 6-8 h on the dev-box 4060 for a seam of this size (INHERITED, `PLAN_REFE_9455.md` L1).

**(c) Data that must move to the training host (A5000 pod, none present)**
| item | size | source |
|---|---|---|
| navtrain frames | 77.5 GB, 372,552 files | re-create from public NAVSIM blobs (about 1-2 h, bandwidth-bound, INHERITED) |
| metric cache | 41.0 GB, 112,589 files | HF banks d9 tar (36.3 GB, rank-0 core) + rebuild of the rest (reserve 4.2 GB, twins 18.6 GB are not needed by C1's 92,896 scenes + 150,603 tuples, UNVERIFIED which parts the trainer reads) |
| P7 init | 1.3 GB | HF |
| DINOv3 ViT-L16 weights | 1.2 GB | `E:/Projects/TanitAD/data/backbones/dinov3-vitl16` (identical sha) or HF-public |
| bank + new label table + calib + ego-yaw | 0.52 GB + about 0.1 GB + 4 MB | HF / F: |
| total | about 120 GB (matches `FEASIBILITY_C1DOSE.md`); the pod volume has 291 GB free |

## 6. What the plan's L4 premise needs, and what the evidence says about the lever
* **Mechanism mismatch.** `PLAN_REFE_9455.md` s1.1: C's selection regret is 6.67 (pick 92.67 vs oracle 99.35), and 97.8 % of tokens already have a proposal >= 0.95 in the 64-fan. L4 changes the generator's labels; the regret is in selection. The counter-evidence in L4's favour: labels DO move the fan (RAWDAC: fan DAC-compliant share, F - C raw -4.48 pp), so a cleaner-margin label could shift the fan, and the plan's own SCORER-FT arms show that pushing selection toward progress costs safety.
* **Student's DAC failures are not mostly teacher-margin failures.** `RESULT_P4_TEACHER_NAVTEST.md`: for the STUDENT only 29 % of simulated-DAC failures are tracker-repairable, vs 83 % for the teacher; "student's own DAC failures are mostly real path failures". The 1.69-pt DAC=0 term of C1's gap (216 tokens, `D-REFE-P5C-READ-1`) is therefore mostly path error, which a margin label could affect only indirectly.
* **Direction of the one measured trade.** TF-2 M reduced the 4 sharp-turn policy failures but created 32, mostly slow cars next to a kerb. Any L4 design needs a gate (margin shaped only where a feasible corridor of width >= footprint + 2 x margin exists), which is what REPAIR-D / L1 already do at 0.05 m on 0.6 % of rows.

## 7. Blockers
1. **GPU.** REFe L40 pod ended 2026-11-26; "no additional pods" (PI 11-22); the A5000 pod is shared, lowest priority, and does not fit the pinned micro-batch. About 47 h + a replicate about 94 h.
2. **Training data not staged on any available GPU host** (about 120 GB; frames re-creatable, metric cache partly banked and its tar sha check unfinished).
3. **Local disk:** E: 3.9 GB, F: 6.4 GB, C: 14 GB free (MEASURED). Any DB staging (about 92 GiB for the 593 missing logs) must stream with delete; rule 5 of the 2026-11-07 sweep (< 5 GB free) is nearly triggered on E:.
4. **593 of 1,075 bank logs have no local nuPlan DB** (public re-fetch, ESTIMATED 92+ GiB). Options A and B need them (DB ego + map per token).
5. **Margin of C1's actual labels and of the student is unmeasured.** The transmission check (section 4) is the missing evidence; its token set must be unselected.
6. **Prior refutation to rule on:** TF-2 M (0.60 m ungated, -2.35). The MM must say what is different this time (RJ5 + P5-R + gating) before a card is frozen.
7. **Policy-level margin (option C) is blocked on a teacher re-train or on an unrun TTS selector at 1,550-3,100 CPU-h.**
8. **New launch-gate profile / token and pin-test churn** for any new table or micro-batch profile; closure-land rule applies.
9. **Seed floor** F_REFe 0.12: a +0.25 effect or less is not readable on one draw.
10. **Stale path constants:** `D:/Archive/devbox-C/...` and `E:/Archive/devbox-C/...` in `p4_dac_margin.py`, `eval_checkpoint.py`, `aux_navtest_forward.py` do not resolve today (D: unmounted, E: copy empty); the live export is at F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/inputs/. A launcher would fail loudly, not silently.

## 8. Housekeeping
Own temp created and deleted at the end of this task (literal paths): C:/Users/Admin/AppData/Local/Temp/gc_l4.md (the register extract, 5.9 MB) and Git-bash `/tmp/{btr.py,p5t.py,tfd.md,tf2.md,lA.txt,lB.txt,l877.txt,ltv.txt,ltv2.txt,lflat.txt,lbank.txt,lall.txt}` (all under 1 MB). Nothing in the scratchpad was touched.

## 9. Deliverable manifest
* `E:/Projects/TanitAD-artifacts/l4margin/FEASIBILITY_L4MARGIN.md` (this file). Not staged, not committed.
