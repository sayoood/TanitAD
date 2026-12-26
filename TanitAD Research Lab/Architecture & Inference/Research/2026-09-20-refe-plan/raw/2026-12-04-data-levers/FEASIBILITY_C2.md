# FEASIBILITY C2: relabel the REFe training bank with the N7-T3 teacher and fine-tune the student (arm "C2")

Feasibility agent for the REFe Master Mind, 2026-12-04. Read-only everywhere except this folder. Nothing was run, staged, committed or pushed. No GPU, no download, one 8-second pass over a local bank file on the dev box, one read-only `ls`/`cat` probe of the A5000 pod.
Evidence classes: **MEASURED** (artifact path named), **INHERITED** (another doc or agent, not re-verified here), **ESTIMATED** (my arithmetic, inputs named), **HYPOTHESIS**, **UNVERIFIED**.
Abbreviations: `PK` = `TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan`; `TF` = `PK/raw/2026-11-11-teacher-fidelity`; mirror = `C:/Users/Admin/tanitad-push`, ref `origin/agent/arch-inf-20260803`.

## 0. Headline (read this)

1. **The brief's premise is partly stale, in the cheap direction.** RJ5 coverage of the P7 rank-0 keys is **1.0 (92,896 / 92,896)**, not 84.98 %: chain C rolled on the L40 pod 2026-11-16 06:25-08:07Z, the join was re-run at `--min-coverage 0.99` (`D-REFE-P5C-JOINC-1`, `PK/raw/2026-11-16-p5c-window/WINDOW_STEPS_1_2.md`, `P5C_JOIN_SHA256` 4670f88a). The RJ5 -> Tc20s -> P5-R label table for all 92,896 rank-0 rows already exists and C1 trained on it (`D-REFE-P5C-LABEL-1`, table sha256 `3b198314721fc7e75e6bd0ca9b569b5b0a56ba25178e4fb63a94b215995637a2`, 150,603 keys). **Filling the 13,949 missing keys costs 0 now.** MEASURED.
2. **What C2 adds over C1 is only the N7 label EDITS, and they touch a tiny fraction of rows.** Rate on the one navtrain slice that was ever scanned (198 logs, 16,133 rows): builder DAC = 0 on **90 (0.56 %)**, REPAIR-D repairs 73, **17 residual** (`TF/rj5_navtrain/repair_nt/REPAIR_NT.md`). Scaled to 92,896 rank-0 rows: ~520 zero-DAC labels (range 520-890), ~98 left after REPAIR-D, ~23 after the T0-T3 cascade (ESTIMATED; the 198 dev-box logs are not a random sample). The edited rows are ~0.56 % of rank-0 rows, ~0.34 % of the 150,603 training tuples.
3. **Label side is cheap and feasible: ~31-35 CPU-h, 0 GPU, ~1 GB persistent disk (ESTIMATED from measured per-token rates, section 3).** It needs the nuPlan scene per token (DBs or the D9 parts cache). Both were on the L40 pod, which **ended 2026-11-26**; they are re-creatable from public data / HF but are on no machine now (section 2).
4. **A stand-alone C2 student arm is probably unreadable on this rig.** Seed floor: C1r - C1 = +0.1158 [-0.178, +0.401] (`PK/raw/2026-11-25-c1r-read/VERDICT_c1r.txt`, F_REFe 0.1158, "effects below ~0.25 are not readable"). The only measured teacher-to-student transfer is C1 vs C0: teacher label +5.80 PDMS (N2-R 95.61 vs N1-T 89.81) gave student +1.17 (ratio 0.20, DERIVED from register rows). N7-T3 vs N2-R is +0.890 at teacher level, so a linear transfer predicts **~+0.18 student PDMS** (HYPOTHESIS, linear transfer assumed) against a readability bar of ~2F = 0.23. Expect SWAMPED. This is the same conclusion `TF/tfnt1/TFNT1_STUDY.md` s6 reached on 2026-11-15 ("label-side deliverable, must not buy a separate 28 L40-h arm").
5. **The failing scene types do not point at label defects.** DAC = 0 student tokens are 216 of 12,146 (1.78 %, 1.69 pts, `D-REFE-P5C-READ-1`); label-side DAC = 0 is 0.56 % of rows. Even if every label zero produced a student zero, labels could explain at most ~31 % of the student's DAC zeros (ESTIMATED upper bound; the real share is lower because the student attenuates and generalises).
6. **Compute for the fine-tune on an A5000 is 45-71 GPU-h for 2,000 steps and 91-142 for 4,000 (ESTIMATED, wide), and the A5000 pod holds none of the training inputs** (pixels 77.5 GB, D9 cache 41 GB, bank, P7 checkpoint; MEASURED probe, section 4).
7. **Recommendation (Rule Zero form: the next lever with a result).** Build the C2 label table now on the dev box after the 12-05 GPU arm ends (0 GPU, ~16-24 h wall at 2 processes, fetch-bound), because it is the only way to learn the real navtrain residual and to unblock any later relabel arm. Do **not** spend a stand-alone 45-71 A5000-h fine-tune on it. Fold the edited table into the next relabel + fine-tune that is already needed, **L4 (teacher margin)** in `PK/raw/2026-11-26-refe-next/PLAN_REFE_9455.md`, so one fine-tune carries both; or, if a pure C2 read is wanted, pre-register it with the seed floor stated and both outcomes committed (SWAMPED is a likely outcome and is not a refutation).

## 1. Q1: which N7 stages ever ran on NAVTRAIN keys, how many, where are the outputs

| # | stage | navtrain keys it ran on | outputs | navtest-only code? |
|---|---|---|---|---|
| S0 | RJ5 roll (jerk 5.0), rank 0 | **92,896 of 92,896** (local 16,133 + chain A 24,191 + chain B 38,623 + chain C 13,949); 0 conflicts | `rj5_bank_join.jsonl.gz` 67,678,735 B, sha 4670f88a: dev `F:/tanitad_scratch/rj5nt/join_c/` (MEASURED `ls`), HF `Sayood/tanitad-refe-scorer1p6` `evidence/2026-11-16-rj5-chainc-join/`; rows tars `evidence/2026-11-13-rj5-navtrain-local`, pod-end bank `rj5_rolls.tar` | no |
| S1 | Tc20s then P5-R (lambda 3.0) | **92,896 rank-0** (92,895 P5-R + 1 Tc20s fallback, TB-5); rank-1 57,707 stay raw (`--rank-policy rank0`) | `P5C_label_table_p5r-rj5_rank0.json.gz` 94,502,145 B, sha 3b198314: dev `F:/tanitad_scratch/rj5nt/label_a33/` (MEASURED `ls`), HF `evidence/2026-11-16-p5c-label-table-a33/` (LFS sha identical, `pod_end_audit/POD_END_AUDIT.md` s2.2) | no |
| S2 | builder tracked scan (DAC/NC/DDC/TTC/C of every label) | **16,133 rows (198 dev-box logs) only**; 0 errors; C-DERIV max dev 0.0 m on 200 tokens | `TF/rj5_navtrain/repair_nt/derive_rows.tar.xz`, `navtrain_residual17.json` (mirror); local labels `F:/tanitad_scratch/rj5nt/label_local/rj5_labels_local.jsonl.gz` (21 MB); HF `evidence/2026-11-13-rj5-navtrain-labels-local` | no (navtest route also exists) |
| S3 | REPAIR-D | same 16,133 rows: 90 DAC-0, **73 repaired**, 17 residual (7 logs). Earlier dev: 469 tokens / 13 logs (`D-REFE-TF-N4-DEV-1`) | `derive_rows.tar.xz`; `TF/n4/DEV_N4_DAC.md` | no |
| S4 | L1 two-sided repair | dev only: DEV30 (30 tokens), stress sets (45 / 30 / 23), RJ5 re-roll scan of 1,884 rows (1 DAC-0 row) | `TF/n5_l1/raw/*`, `L1_DEV.md` | the 25-token navtest residual run (`n5_l1/a1`) is navtest |
| S5 | wider generator T0-T3 (+T4) | **17 residual tokens** (DEV_N7: T0 2, T1 7, T2 2, T3 2, T4 3, none 1) plus a 20-token smoke (17 + 3 already certified) | `TF/n7/gen/DEV_N7.md`, `raw/sel17_floor05.json`, `n7/chain/smoke/SMOKE_N7.md` | the full run (20 residual tokens, 18 certified) is navtest: `TF/n7/run/` |
| S6 | tolerance certificate + selection | same 17 + 20 tokens | same | navtest chain is `n7_nt_chain.py` |
| S7 | harness read (PDMS 96.499 / DAC 99.9835) | **none: no navtrain harness cache exists** (builder tier only) | `TF/n7/run/out/n7_result.json` | navtest only |
| S8 | tracker-aware check G-T1..G-T5 on edited rows | **never run** (designed in `TF/tfnt1/TFNT1_STUDY.md` s5) | none | n/a |

Whole-bank N7 on navtrain = the **TF-NT1** study + DRAFT card (`TF/tfnt1/TFNT1_STUDY.md`, `PREREG_TF_NT1_DRAFT.md`, 2026-11-15, "NOT FROZEN, nothing was run"). Absence probed at two locations: the register (no `NT1` row in `GOALS_AND_CLAIMS.md`, grepped) and the mirror (`tfnt1/` holds only HANDOFF, DRAFT, STUDY). Run trees `F:/tanitad_scratch/n4nt/run_a1` and `C:/Users/Admin/n7nt/run` are **gone** (probed 2026-12-04; deleted under the auto-delete rule); re-creatable from git `n7/chain/build_run_tree.sh` + HF `evidence/2026-11-13-tf-n4-a1`, `evidence/2026-11-14-tf-n7`.

## 2. Q2: per-stage CPU-s per key (MEASURED) and where the inputs live now

### 2a. CPU cost per key

| stage | CPU-s per key | basis |
|---|---|---|
| S0 RJ5 roll | 2.9 (dev box, chain A/B); ~5.7 on the pod EPYC (chain C: 192 logs, 14 procs, 06:25-08:07Z = 1.7 h x 14 = 23.8 CPU-h over 13,949 rows + 954 control rolls) | MEASURED `TF/tfnt1/TFNT1_STUDY.md` s3 (INHERITED chain logs) and `WINDOW_STEPS_1_2.md`; **done, 0 to repeat** |
| S1 Tc20s + P5-R | 0.70 (dev, 16,133 rows in 94 min x 2 shards); pod run 3 wall 09:44-11:49Z on 15 shards for the 150,603-row feed + control pass = ~31 CPU-h upper bound = ~0.74 | MEASURED `label_local/label.log` (INHERITED from STUDY), `run3/p5c_label_a32.log` lines 1 and 22; **done** |
| S2+S3 builder scan + REPAIR-D, **DB route** (nuPlan DB rebuild) | **1.356** all-in: shard 0 8,126 tokens in 11,019.0 s, shard 1 8,007 in 10,856.2 s = 21,875 CPU-s / 16,133 tokens (includes REPAIR-D on the 90 DAC-0 rows x 3 arms: N4D, N4DM, N4X) | MEASURED `TF/rj5_navtrain/repair_nt/derive_s0.log`, `derive_s1.log` |
| S2 scan, **cache route** (D9 parts) | 0.2498 mean all-in (12,146 navtest tokens, 0.8429 CPU-h, **including** 20 cascades each run twice); pure scoring ~0.08-0.2 | MEASURED `TF/n7/run/build/out/n7_build_report.json` `timing`; the 0.08-0.2 is ESTIMATED by subtraction. **Cache-route validity on navtrain is UNVERIFIED** (needs the 200-token C-DERIV, TFNT1 O2) |
| S3 REPAIR-D per DAC-0 token | 12.5-21.2 s | MEASURED `TF/n4/chain/CHAIN_N4.md` s7 smoke (INHERITED via STUDY s3) |
| S4-S6 cascade per residual token | mean **102 s**, max 159 s (every lever run twice + live N6 capture); once only ~51 s | MEASURED `n7/chain/smoke/SMOKE_N7.md` (1,076 s + 1,009 s for 9 + 11 tokens, builder `cpu_h_sum` 0.569); ~51 s is ESTIMATED |
| S8 tracker-aware check G-T1..G-T5 | ~1-3 s per edited row (one build + two scores) | ESTIMATED; ~520 rows -> < 0.5 CPU-h |

### 2b. Where the inputs are today (probed 2026-12-04, two paths each)

| input | size | dev box | A5000 pod | HF / public | status |
|---|---|---|---|---|---|
| RJ5 join | 67.7 MB | `F:/tanitad_scratch/rj5nt/join_c/rj5_bank_join.jsonl.gz` (MEASURED) | no | HF scorer1p6 `evidence/2026-11-16-rj5-chainc-join/` | OK |
| C1 label table (P5-R of RJ5) | 94.5 MB | `F:/tanitad_scratch/rj5nt/label_a33/` (MEASURED) | no | HF `evidence/2026-11-16-p5c-label-table-a33/` | OK |
| `labels_rekeyed.jsonl` (per-row labels incl. keys) | 526.5 MB raw | not found on dev (probed `F:/tanitad_scratch/rj5nt/label_a33` listing) | no | HF `evidence/2026-11-17-p5c-c1-records/labels_rekeyed.jsonl.gz` | needs a pull (small) |
| bank rank-0 (dev copy, 103,037 rows, no `cmd`) | 350.4 MB | `E:/Projects/TanitAD-artifacts/_rlfan_work/bank_full/targets_rank0.jsonl` (MEASURED) | no | HF banks `refe_train_grow_cmd_3c_p7.tar.zst` (519 MB targets) | OK; P7 = this minus 16 reserve sessions = 92,896 |
| nuPlan DBs (navtrain 1,192 logs) | 175.9 GB (`POD_END_AUDIT` s2.3) | **198 of 1,075 P7 logs** (16,133 rows); `splits/trainval` has 1,381 entries, 214 of 1,192 navtrain logs by name (INHERITED `FEASIBILITY_L2.md`) | no | public nuPlan S3; ~24 min at 42 MB/s for the partial 61.8 GiB (INHERITED) | **missing for ~877 logs** |
| nuPlan maps v1.0 | 2.4 GB | `E:/Projects/TanitAD/data/nuplan-maps/nuplan-maps-v1.0` (MEASURED `ls`) | no | public | OK on dev |
| D9 metric cache (parts) | 41.05 GB dir, 112,589 files; banked rank-0 core tar 36.28 GB | not on dev (W-A7 `INPUTS.md` probes; `F:/Archive` has only navhard/warmup/navtest caches, INHERITED) | no | HF banks `refe_d9_metric_cache_newpod_2026-10-22.tar` | needs 36 GB; **does not fit** F: (21 GB free) |
| twin parts (rank-1 rows' scenes) | 18.6 GB, 44,409 files | no | no | **not banked** (RE-CREATABLE only, `POD_END_AUDIT` s2.3) | only matters for the training run, not for labels (rank-1 stays raw) |
| navtrain 4-camera pixels | 77.5 GB, 372,552 jpg | 6 logs only (INHERITED `FEASIBILITY_L2.md`) | no | **not on HF**; re-create from public blobs, ~1.3 h with DBs + D9 on the L40 pod (INHERITED restage_v2) | needed only for the fine-tune |
| ego-yaw table, calib table | 2.0 MB, 2.1 MB | no | no | HF banks (`pod_end/`) | needed only for the fine-tune |
| P7 init checkpoint `p7_reserve_head/model_final.pt` | ~1.5 GB | not probed | no | HF (14 trained models BANKED, `POD_END_AUDIT` s2.2) | needed only for the fine-tune |
| teacher code/venv | 7.6 GB venv | `driverl-eval` venv on dev (INHERITED) | `venvs/navsim-cpu` present (not inspected) | git + pip | OK |

Dev-box disk now (MEASURED `df`): C: 28 GB free, E: 4.3 GB (100 %), F: 21 GB. That bounds the DB route to streamed batches (~1.3 GB per ~12 logs, deleted after use, as `rj5_chain.py` did).

## 3. Q3: totals for the whole bank

Rates: section 2a. Residual-size assumptions: zero-DAC rate 0.56 % (198 logs, MEASURED) with 0.96 % (navtest N2-R, MEASURED) as the high case; REPAIR-D repairs 73/90 = 81 % (MEASURED); cascade certifies 13/17 = 76 % in-sample, 18/20 on navtest (navtest-seen).

**Rank-0 (92,896 rows) = the C2 population.**

| step | rows | CPU-h | note |
|---|---|---|---|
| fill the 13,949 RJ5-missing keys | 13,949 | **0** (done 2026-11-16, coverage 1.0) | repeating would be 22-44 CPU-h (2.9-5.7 s/row) |
| S2+S3 scan + REPAIR-D, DB route, remaining rows | 76,763 (the 16,133 local rows are already done) | **28.9** (1.356 x 76,763 / 3600); 34.9 if all 92,896 are redone | high case (0.96 % zeros) +~1.6 |
| S2+S3, cache route (if validated) | 92,896 | 5-11 (scan 2-5 + REPAIR-D 1.7-3.0 on ~520 + cascade) | UNVERIFIED route; needs the 36 GB cache |
| S4-S6 cascade on ~98 residual (98-170) | ~98 | 1.4-2.8 (51-102 s each); 2.8-4.8 at 170 rows | ESTIMATED |
| S8 tracker-aware gates + table build + TB gates (edited rows only) | ~520 | < 1 | ESTIMATED |
| **TOTAL rank-0, DB route** | | **~31-35 CPU-h** | wall ~16-18 h at 2 procs (CPU) but **fetch-bound 9-24 h** for ~877 logs / ~126-145 GB (INHERITED chain A/B fetch logs) |
| TOTAL rank-0, cache route | | ~6-11 CPU-h | wall ~3-6 h at 2 procs, after a 36 GB pull |

**Rank-1 goal-augmented twins (57,707 rows), if they were relabelled too (not recommended; C1 policy keeps them raw).** There is no RJ5 roll for twins: the twin machinery (route patch, 10 s rollout, commit filter f(10 s) >= 0.75) must be re-run under RJ5 and the kept set can change, which means a new bank sha and new launch tokens (`PK/raw/2026-10-17-twin-bank-3c/`, `RJ5_NAVTRAIN_PLAN.md` s1). Per twin: ~10.2 CPU-s roll (MEASURED, 1.08 twins/s on an 11.05-CPU cgroup, `twin-bank-3c/HANDOFF.md` blocker 2) + 0.7 label + 1.4 scan = ~12.3 CPU-s -> **~197 CPU-h**, plus rebuilding twin parts (18.6 GB, 2-3.5 h x 12 workers = ~24-42 CPU-h, ESTIMATED from an estimate the same handoff found 5x low on compute). **Total rank-1 ~220-240 CPU-h (ESTIMATED)**, ~110-120 h wall at 2 processes.

**Disk.** Persistent: derive rows + candidate plans for the edited rows + new table ~0.5-1 GB (navtest N7 outputs were ~0.6 GB, `CHAIN_N7.md`); run tree ~140 MB; label table 95 MB; join 68 MB. Transient DB route: ~1.3 GB per batch on F: (21 GB free; keep >= 5 GB floor).

## 4. Q4: where it can run without loading a training machine

Probes (all read-only, 2026-12-04):

| machine | what I measured | verdict |
|---|---|---|
| **Dev box (i9-12900F, 24 threads)** | `LoadPercentage` 96 %, 53 python processes, FreeVirtualMemory **2,315 MB** (the N7 chain gated each worker at > 10 GB and the chains at > 5 GB, `CHAIN_N7.md`, `RJ5_NAVTRAIN_PLAN.md`), `F:` 21 GB free, `E:` 4.3 GB | **No CPU work today.** Earliest start: after the GPU arm ends ~2026-12-05 and the box is idle. Then DB route, 2 processes, `CUDA_VISIBLE_DEVICES=-1`, `BLAS threads = 1`, streamed fetch through F:, ~16-24 h wall. The cache route does not fit. |
| **A5000 pod** (RTX A5000 24 GB, 4 days up) | `cpu.max` **765000 100000 = 7.65 CPUs** (`nproc` 96), host load average 14.8, `nr_throttled` 141,851 of 1,631,971 periods (8.7 %); GPU shared by `locks/gpu.lock` with refcv9 (`r8ns`) and Ruled; `/workspace/data` **absent**; a depth-4 `find` for `*navtrain_dbs*`, `metric_cache*`, `nuplan-maps*`, `*navtrain_pixels*` returned nothing; overlay shows 323 GB free (`df` on a pod volume is unreliable, TRAPS) | **Not usable for labels or the fine-tune as it stands:** no DBs, no maps, no cache, no pixels, and Level 3 trains on it until ~2026-12-07 13:40Z + ~10 h read. Needs a PI-approved pod-side public download (DBs 175.9 GB + maps 2.4 GB + pixels 77.5 GB + D9 36-41 GB), and the pod sharing doc says pod-side downloads are fine but home uploads are not. CPU work on it must stay at <= 3 processes to leave Level 3 its share; measured quota is half the old L40 pod's 15.3 CPUs. |
| **L40 pod** (had DBs, D9, pixels, the label job) | **Ended 2026-11-26** (`pod_end_audit/POD_END_AUDIT.md`; the A5000 pod holds none of it) | gone; its contents are banked or re-creatable (s2b) |
| **Box 2** | reserved for another stream (brief) | not used |

Recommended placement for the label build: **dev box after 12-05, DB route**. If the PI prefers speed and approves a 36 GB pull, the cache route needs a drive with >= 40 GB free (none at present: C: 28, F: 21, E: 4.3) or a swept F:; ~6-11 CPU-h.

## 5. Q5: Option B, goal-augmented targets K = 4 instead of K = 2, failing scene types only

**Interpretation (UNVERIFIED, stated because the brief does not define K):** K = targets per scene. Today a scene has the rank-0 teacher target and, for 57,707 of 92,896 scenes, one rank-1 twin (so ~1.6 per scene). Going to 4 adds two accepted twins per scene on the failing types. If K means something else (goal horizons of `augment_search.py`: 8/16/20/6 s; lane ranks K = 1..3 of the 3C bank), the cost model below still holds per accepted twin.

**Failing types** (SELECTOR_LAB definition: command x ego speed at t0; STRAIGHT or TURN; STOP < 0.5, SLOW [0.5, 4), MID [4, 9), FAST >= 9 m/s): STRAIGHT/MID, TURN/MID, TURN/SLOW carry 2.485 + 1.261 + 0.945 = 4.69 of the 6.80 points of navtest regret (69 %) (`PK/raw/2026-11-29-selector-lab/SELECTOR_LAB.md`, MEASURED T1, 12,146 tokens).

**Navtrain count of those types.** The command is not in the dev bank rows (keys: image, cameras, ego, goal, traj, traj_world, origin_world, rank, step, dt_ms, scenario_type, token, log_name, source, sim_hz). Two ESTIMATES, which agree:
- from the SELECTOR_LAB navtrain T0 slice (185 logs, 11,813 tokens, `PART_A.json`, MEASURED): STRAIGHT/MID 3,218 (27.2 %), TURN/MID 2,231 (18.9 %), TURN/SLOW 2,048 (17.3 %) = 7,497 = **63.5 %** -> x 92,896 = **~58,960 rank-0 scenes** (STRAIGHT/MID ~25,300, TURN/MID ~17,550, TURN/SLOW ~16,100);
- from the full dev bank's own t0 speed (`ego[6]`, 103,037 rows, one 8.4 CPU-s pass; MEASURED): STOP 8.15 %, SLOW 36.42 %, MID 44.11 %, FAST 11.31 %. MID (both commands) 44.1 % x 92,896 = 40,980; TURN share of SLOW 50.3 % (T0 slice) x 36.4 % x 92,896 = 17,010; sum **~57,990**.
- Navtest share for comparison: 7,513 / 12,146 = 61.9 %. **Range 58,000-59,000 (62-63 % of rank-0).** The exact count needs the command column from the pod-era bank `train_grow_cmd_3c_p7` (HF, 519 MB; whether it carries `cmd` is UNVERIFIED) or from the DBs.

**Cost.** Needed: +2 accepted twins on ~58,500 scenes = ~117,000 accepted twins. Expected keep share of a lane-rank twin was 0.37 / 0.29 / 0.22 for K = 1 / 2 / 3 (INHERITED probe expectation, `twin-bank-3c/HANDOFF.md`); at 0.22-0.29 for the two extra targets: ~400,000-530,000 attempted twins. Per attempted twin ~10.2 CPU-s roll (MEASURED, 3C) + ~2.7 CPU-s parts (ESTIMATED: 18.6 GB, 44,409 parts, 2-3.5 h on 12 workers); per accepted twin +0.7 label +1.4 scan.
- **Total ~1,400-1,900 CPU-h** (ESTIMATED). That is ~700-950 h wall at 2 dev-box processes, ~100-125 h wall on a 15-CPU pod. **Not feasible in this window**, and the dev box and the A5000 pod are both loaded.
- Unit cost: **~26 CPU-h per 1,000 scenes** (+2 accepted twins each, at yield 0.25). A 5,000-scene pilot (the three types, log-stratified) is ~130 CPU-h, ~65 h wall at 2 procs: the largest option that fits one dev-box week.
- Preconditions that are UNVERIFIED: the twins must be rolled with RJ5 and P5-R-labelled to match C2 (new bank sha, new launch token, rank policy change from `rank0`), and the 18.6 GB twin parts must be rebuilt first.

**Verdict on B:** unsized value (PLAN_REFE_9455 L4 says "not sized"), 14-19x the cost of the C2 label build, and it reaches a different lever (more goal-conditioned supervision on the failing types). Do not start it before C2's label build has produced the real residual and L4's margin relabel is decided.

## 6. Q6: step list for a C2 card

Prerequisite note: C2 = C1's recipe with one input swapped (`--traj-label-table`); no new trainer flag, so no new G-DVB entry is needed (launch-gate rule 3).

**Labels (CPU, 0 GPU; owner: a Sonnet agent per step, ~one deliverable each)**
1. Pull small inputs: join, label table, `labels_rekeyed.jsonl.gz` (526 MB raw) from HF scorer1p6 (download: needs a go; < 1 GB). Rebuild the run tree from git `n7/chain/build_run_tree.sh` + HF evidence tars.
2. Freeze a card from `TF/tfnt1/PREREG_TF_NT1_DRAFT.md` (arms A0 identity / A1 REPAIR-D+L1 / N7-T3 / N7-X / N7-ID; bars B1-B5; controls C-LOCAL, C-DERIV, C-CACHECOV, C-CACHEDB). It states the cascade parameters are frozen (`n7_lib dfd5c7c4`, `n7_select bf2cbfa4`).
3. Control first: re-run the 198 local logs and require 90 / 73 / 17 and the 13 certified of `sel17` bit-identical (C-LOCAL). Then DB-route scan of the other 877 logs in streamed batches (31-35 CPU-h total, ~16-24 h wall).
4. Cascade on the residual; tracker-aware check G-T1..G-T5 on every edited row; rows failing G-T2..G-T4 revert to the unedited label (`source: p5r_unrepaired`), counted; read B1 after the reverts.
5. Re-key to the bank traj sha (TFNT1 O3, the `Table.lookup` key trap) and build the table via `refe/traj_label_table.py build ... --rank-policy rank0`; run the table gates TB-0..TB-9 under A3.3 (R-A tolerance 1e-8). Cross-platform note: the pod table was built on Linux, the edits on Windows; the measured floor is 1.49e-9 (TB-0) / 2.548e-9 (TB-0r), inside the ruled 1e-8 (`D-REFE-P5C-A33-1`).
6. Bank the table + per-row edit log to HF with sha256 verification before anything is deleted.

**Launch gate (new profile; the C1 profile list is MEASURED from `PK/raw/2026-11-16-p5c-window/c0_launch/pod/lg_C0/`)**
7. Register an arm profile for C2 in `stack/scripts/launch_gate.py` (as the C1r arm was: "its launch_gate.py must register refe_p5c_c1r", `PK/raw/2026-11-21-c1r/pod/after_af.sh`), pin the new table sha256, argv sha256 and data-manifest sha256s; run **all ~69 launch_gate tests** (pin edits move profile fingerprints). Checks that must PASS and be bound to commit/argv/manifest: G-HYG, G-DVB, G-LIVE (incl. -LAB: the table label reaches the loss, and -MEM), G-CLOCK, G-EVAL, G-CKPT, G-EGR, G-SUITE. A closure change after minting voids bound tokens, so land the profile before the mint. Mint cost on pod CPU is hours (Level 3's mint 2: 6.7 h, a heavier gate).
8. Set-up on the GPU host (A5000 pod): public re-stage of pixels 77.5 GB, D9 36-41 GB (+ twin parts 18.6 GB rebuilt), DBs if the online labeller needs them (C1's argv names only the metric cache), bank, calib and yaw tables, P7 init. ~1.3 h wall on the old pod (INHERITED) but downloads need a go.

**Fine-tune recipe = C1's (MEASURED argv `PK/raw/2026-11-21-c1r/pod_inputs/ARGS_C1.txt`)**: `--backbone vitl16 --init-from p7_reserve_head/model_final.pt --steps 2000 --batch 4 --accum 64 --lr 5e-5 --weight-decay 0.01 --amp bf16 --score-w 0.1 --w-field 0.0 --scorer-sees-trunk --yaw-wrap off --nav-mode command --labeller online --label-workers 13 --label-chunks 2 --seed 0 --tf32 --compile --workers 2 --traj-label-table <C2 table> --ego-yaw-table ...`. The only argv difference to C1: the table path/sha (and `--out`).

**GPU-h (ESTIMATED)**

| steps | L40-h (INHERITED rate 51.2 s/step, `PREREG_P5C.md` 38/492) | A5000-h (x 1.6-2.5) | note |
|---|---|---|---|
| 2,000 | 28.4 | **45-71** | the C1-matched dose |
| 4,000 | 56.9 | **91-142** | not C1-matched: needs its own C1-4000 control, so effectively double |

The A5000 factor is an assumption (BF16 tensor dense ~111 vs ~181 TFLOPS, memory bandwidth 768 vs 864 GB/s; a step is not purely compute-bound). It is not measured on this recipe; the only A5000 numbers I have are other recipes (Level 3 real-C1 smoke 33.1 s/step at batch 8 / 12 models; Level 3 seed 0 ~124.9 s/step, `H-REFE-LEVEL3-1`). **Not measured:** peak memory of batch 4 x accum 64 at 4 x 1,920 tokens on 24 GB (L40 has 48 GB), and whether 13 online label workers are CPU-bound under the A5000 pod's 7.65-CPU quota. A G-LIVE-MEM smoke on the pod settles both and should precede any commitment.

**Read.** Paired vs C1 (same bank, same seed, table swapped), log-cluster bootstrap over 136 logs, T1 NAVSIM v1.1 tracked + transparent, the four families (STRATEGIC in full since the 2026-11-16 unpause). Pre-register: seed floor F_REFe = 0.1158; separated-and-above-2F is the only "lever" outcome; a smaller separated delta reads "within seed noise, label-side gain delivered". A replicate (C2r) is +45-71 A5000-h and is only worth it if the primary exceeds 2F.

## 7. Open points, not resolved here
- UNVERIFIED: navtrain zero-DAC rate on the 877 un-scanned logs (the 0.56 % is from 198 dev-box logs); the label-side count is therefore a range (520-890 / residual 98-170).
- UNVERIFIED: cache-route validity on navtrain (C-DERIV, TFNT1 O2) and D9 coverage of the 92,896 keys on the banked tar (the tar holds 103,037 rank-0 core files; the dir had 112,589, so ~9,552 non-core files are probably the kept-twin parts and are NOT in the tar: ESTIMATED from 41.05 - 36.28 GB).
- UNVERIFIED: whether `train_grow_cmd_3c_p7` carries the command column (needed for an exact scene-type count).
- UNVERIFIED: A5000 s/step and memory for the C1 recipe (above).
- The two tracker-aware items the register says were never done: G-T1..G-T5 on edited labels, and any student read of N7-edited labels.
- Provenance floor: RJ5 rolls of the 13,949 chain-C keys sit on a pod platform floor and the dev-box ones on a dev floor (R0 control diverges on 30/32 bulk logs, max 0.746 m, `D-REFE-P5C-JOINC-1`); disclosed per log (TB-8), not a label error.

## Deliverable manifest

| artifact | where it lives | single copy? |
|---|---|---|
| `FEASIBILITY_C2.md` (this file) | `E:/Projects/TanitAD-artifacts/c2relabel/FEASIBILITY_C2.md` (not staged, not committed, per the brief) | **yes, one place** |
| speed-bucket pass over the dev bank (8.4 CPU-s, printed to the terminal only) | none saved; numbers are in s5 and reproducible from `E:/Projects/TanitAD-artifacts/_rlfan_work/bank_full/targets_rank0.jsonl` with `ego[6]` buckets (STOP < 0.5, SLOW < 4, MID < 9) | no file |

Temp I created and deleted by literal path (listed in the hand-back): `C:/Users/Admin/AppData/Local/Temp/gc.md` (a 5.9 MB `git show` copy of `GOALS_AND_CLAIMS.md`) and `C:/Users/Admin/AppData/Local/Temp/gs.sh` (a 5-line `git show` helper). Both are re-creatable from the mirror ref. No process was started on the pod, no secret was printed, nothing outside this folder was written except those two temp files.
