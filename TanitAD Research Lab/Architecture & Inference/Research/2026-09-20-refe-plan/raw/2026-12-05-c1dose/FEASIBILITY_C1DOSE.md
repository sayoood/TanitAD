# FEASIBILITY_C1DOSE: sizing a "C1-x2" dose arm (C1 + 2,000 more steps) and a full-schedule arm on the P5-R labels

Agent for the REFe MM, 2026-12-05. Read-only, 0 GPU, nothing committed, launched or deleted. Evidence classes: MEASURED (artifact path), INHERITED, ESTIMATED.
PK = `TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan`; read from the mirror ref `origin/agent/arch-inf-20260803`. Tip files: `PK/refe/train.py` (TR), `PK/refe/launch_gate.py` (LG).

## 0. Bottom line
1. A "continuation" of C1 is a WARM START, not a resume: C1's `model_final.pt` carries no optimizer state, the schedule is cosine to exactly 0, and the trainer refuses to resume a done run. The recipe for it already exists as a precedent (SCORER-FT arm C, section 1.4).
2. A5000 24 GB: does NOT fit at the pinned micro-batch 4 (L40 peak 41.3 GB). Fits at micro-batch 1 with `--accum 256` (ESTIMATED ~12-14 GB), but batch/accum are gate-pinned levers, so it needs a new profile.
3. The A5000 pod has none of the training data (about 120 GB needed). The source is the L40 pod (status not probed) or HF.
4. ESTIMATED wall: C1-x2 about 47 h (range 38-56 h) on the A5000, full 10,075-step schedule about 240 h. The dev-box 4060 is infeasible.

## 1. C1's recipe
### 1.1 Run record (MEASURED, `/workspace/refe/ckpt/p5c/c1/{config.json,summary.json}` on the A5000 pod, read-only `cat`)
- Label: P5-R(Tc20s(RJ5)) rank0 table `P5C_label_table_p5r-rj5_rank0.json.gz`, sha256 `3b198314721fc7e75e6bd0ca9b569b5b0a56ba25178e4fb63a94b215995637a2`, 94,502,145 B. 150,603 rows covered 150,603; 92,896 rank-0 rows differ from raw; rank-1 rows stay raw (LABEL_SELECTION.md, see locations).
- Init: P7 `p7_reserve_head/model_final.pt`, sha256 `2613fc17...fd3fe` (1,298,292,047 B, format `refe-full-v1`, 643 tensors).
- Trainer: `train.py` (source sha256 `56ea5e34...`), torch 2.7.1+cu128, device NVIDIA L40, commit 33824420.
- Params: total 322,078,274, trainable 18,998,850 (DINOv3 ViT-L16 trunk frozen, sha `b0fc2885...`; LoRA + heads train). Cameras: 4 (CAM_F0/L0/R0/B0).
- Run: 2,000 steps, 512,000 samples (summary `epochs_completed` 5; 5.51 epochs of 92,896 scenes), first traj L1 0.4324, last 0.1413, scorer_cov 1.0. `started_at` 2026-11-18T00:49:29Z, `finished_at` 2026-11-19T05:14:39Z.
- Final model: `model_final.pt` 1,288,515,000 B, sha256 `f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4`.

### 1.2 Full argv (MEASURED, `config.json` `argv`; the same flag set as `PK/raw/2026-11-16-p5c-window/c0_launch/pod/ARGS_C0.txt`, plus the table)
`train.py --backbone vitl16 --targets <data>/refe_navtrain/train_grow_cmd_3c_p7 --images <data>/navtrain_pixels --calib <data>/refe_p7/p7_reserve/calib/calib_table.json --metric-cache <data>/refe_navtrain/metric_cache --scorer-sees-trunk --yaw-wrap off --nav-mode command --labeller online --label-workers 13 --label-chunks 2 --init-from <P7 model_final.pt> --epochs 0 --steps 2000 --epoch-unit scenes --batch 4 --accum 64 --lr 5e-5 --weight-decay 0.01 --amp bf16 --score-w 0.1 --w-field 0.0 --ego-yaw-table <data>/refe_navtrain/ego_yaw_navtrain.json.gz --traj-label-table <data>/p5c_label_a33/P5C_label_table_p5r-rj5_rank0.json.gz --seed 0 --tf32 --compile --workers 2 --log-every 1 --ckpt-every-min 20 --out <runs>/p5c_c1 --resume`
- Effective batch 4 x 64 = 256. Aux head off. Seed 0.
- Bank: `train_grow_cmd_3c_p7`, 150,603 tuples / 92,896 scenes, targets sha256 `92af8d663ecdd04a1fe7a2ed5ec0995499ca87d48a01052da4868503a92d385f`.

### 1.3 Schedule, optimizer (TR)
- AdamW (`TR:1541`), lr 5e-5, wd 0.01, no fused. `CosineAnnealingLR(T_max=steps, eta_min=0.0)` (`TR:1549`) stepped per optimizer step. NO warmup anywhere (no warmup code in TR).
- So LR runs 5e-5 -> exactly 0 at step 2,000. The dev-box rehearsal log (`mem.log`, 4-step run) shows `lr 0.00e+00` at the last step.
- bf16 autocast + TF32 + `torch.compile`. Gradient accumulation IS supported (`--accum`; loss divided by accum, `TR:2025-2026`; `cov_norm` held constant so accum equals one large batch, `TR:625`, `TR:1585-1596`).
- The trainer docstring (`TR:2247-2249`) states that accum reproduces the gradient but not micro-batch forward statistics.

### 1.4 What "continue 2,000 steps" means here (decision for the MM)
- `model_final.pt` holds weights only: `refe-full-v1`, no `opt`, no `sched`. The only optimizer-bearing file is `ckpt_last.pt` (`TR:1780-1783`).
- `summary.json` `done: true` makes the trainer refuse a relaunch of that out dir (`TR:1636-1645`). `steps` is an identity arg (`TR:1094-1096`), so a resume with changed steps is refused unless `--declare-change`.
- And LR is already 0 at the end, so there is no live LR state to continue. The sensible arm is `--init-from <C1 model_final.pt>`, fresh AdamW, a NEW cosine 5e-5 -> 0 over 2,000 steps. That is exactly how C1 itself started from P7 (G-LIVE (f) asserts empty optimizer state at the warm start).
- Open choices for the MM: (a) seed (same seed 0 replays C1's sample order, i.e. the same 5.5 epochs again; a new seed reshuffles), (b) restart LR (5e-5 as in C1) versus a smaller one, (c) restart versus one 4,000-step cosine from P7 (a different arm).
- PRECEDENT already measured (MEASURED, `PK/raw/2026-11-24-scorerft-read/{VERDICT_stage1.txt,pod_config_c.json}`): SCORER-FT arm C = C1 `--init-from` + 1,000 steps, seed 0, same labels/bank/recipe, `--rank-w 0.0`, started 2026-11-22T23:01:48Z on the L40. Tracked PDMS **92.67 [91.90, 93.40]**, n=12,146 tokens / 136 logs, paired log-cluster bootstrap; one seed. The MM should compare it with C1's 92.5548 (value from the task text, not re-read here) and F_REFe 0.1158 before spending 2,000 more steps. C is not C1-x2, but it is a dose-1.5x point.
- C1r (seed floor): `PK/raw/2026-11-25-c1r-read/VERDICT_c1r.txt`: d_seed +0.1158 [-0.1783, +0.4007], R-NULL, F_REFe 0.1158 (one draw, 1 df); C1r PDMS 92.6706.

### 1.5 Launch-gate profile
- There is NO profile for a 2,000-step continuation of C1. Existing relevant profiles in LG: `refe_p5c` (C1; base pin `P5C_BASE_SHA256` = P7's `2613fc17`, `LG:445`), `refe_p5c_c1r` (`LG:449-451`), and the four SCORER-FT arms.
- `scorerft_profile("C")` (`LG:748-790`) is the nearest template: `p5c_argv("C1")` with `--init-from` = C1's final (`SCORERFT_BASE_SHA256` = `f09949e2...`, `LG:709`), `--steps SCORERFT_STEPS` (=1000, `LG:708`), `--rank-w 0.0`, own `--out`. A C1-x2 profile is that with steps 2000 (a new constant, never an edit of `SCORERFT_STEPS`) and the arm's seed. It needs its own `exp["steps"]`, G-CLOCK `expect_schedule`, G-DVB rows and token (binding PI rule 2026-09-26).
- A new profile moves pinned fingerprints in about 38 pin tests (see C1r REPORT: tests 37 -> 38; memory note "Pin edit moves profile fingerprints"). The closure-land rule applies (a land that touches `refe/` voids bound records of a running arm).

## 2. Optimizer state and copies of C1
| item | state |
|---|---|
| optimizer state for C1 | NONE found. `model_final.pt` has none by construction. A5000 pod `/workspace/refe/ckpt/p5c/c1/` holds only config.json, model_final.pt, model_final_sha256_C1.txt, summary.json (no `ckpt_last.pt`). L40 pod `/workspace/data/refe_runs/p5c_c1/`: NOT PROBED (no address in scope). A `ckpt_last.pt` may survive there (a sibling script, `PK/raw/2026-11-21-c1r/pod/after_af.sh:19`, renames it to `ckpt_last.post_done.pt`). Not needed for the warm-start design anyway. |
| C1 `model_final.pt` copies | (1) A5000 pod `/workspace/refe/ckpt/p5c/c1/model_final.pt`, 1,288,515,000 B, sha `f09949e2` (MEASURED by `ls`; sha recorded in the pod's sha file, matches `summary.json`); (2) HF private `Sayood/tanitad-refe-p5c` (LG:709 comment: "verified HF pull"); (3) L40 pod `/workspace/data/refe_runs/p5c_c1/` (not probed). |
| local dev box | `E:/Projects/TanitAD-artifacts/p5c_read/arms/C1/p5c/c1/` is EMPTY (only `model_final_sha256_C1.txt` + `pulled_C1.txt` recording the sha; the weights were removed). No copy under `F:/TanitAD-scratch` found at the depth searched. `D:` is not mounted (the exFAT drive is absent). |

## 3. Label store and training data (A5000 pod has none of it)
| item | size / content | where |
|---|---|---|
| label table (92,896 rank-0 keys among 150,603 rows) | 94,502,145 B, sha `3b198314...` | L40 pod `/workspace/data/p5c_label_a33/`; HF private `Sayood/tanitad-refe-scorer1p6`, folder `evidence/2026-11-16-p5c-label-table-a33/` (LFS sha equals the pin, `LABEL_SELECTION.md`); `ZZLABA33_BANK_VERIFIED` |
| bank `train_grow_cmd_3c_p7` | 519,051,148 B (MEASURED, G-LIVE-MEM evidence) | L40 pod; not on E: |
| frames `navtrain_pixels` | **77,507,226,902 B, 372,552 files** (MEASURED, `PK/raw/2026-11-16-p5c-window/c0_launch/pod/lg_C0/evidence_G-LIVE-MEM.json`) | L40 pod `/workspace/data/navtrain_pixels`; not on the A5000 pod, not on E: (`E:/Projects/TanitAD/data/refe_navtrain` holds other things only) |
| `metric_cache` (online labeller input) | **41,047,312,372 B, 112,589 files** (same evidence) | L40 pod; not on the A5000 pod, not on E: |
| calib table / ego-yaw table | 2.1 MB / 2.0 MB | L40 pod; shas in config.json |
| DINOv3 ViT-L16 weights | dev box `E:/Projects/TanitAD/data/backbones/dinov3-vitl16`; A5000 pod: none found by `find -maxdepth 4` | L40 pod `/workspace/data/backbones/dinov3-vitl16` |
- Total fetch for the A5000 pod: about 120 GB (77.5 + 41.0 + 1.3 + 0.1 + weights). Pod volume has 291 GB free (MEASURED `df`, overlay 500 G).
- I did not find where the 77.5 GB frames and the 41 GB metric cache are banked off the L40 pod (not on HF per anything I read; not probed). This is blocker B1 below.

## 4. Per-step cost and memory
- **Wall per step (MEASURED, L40):** (2026-11-19T05:14:39Z - 2026-11-18T00:49:29Z) = 102,310 s over 2,000 steps = **51.16 s/step**, 28.4 h (includes start-up, checkpoints, any resume gap). This confirms the INHERITED 51.2 s/step.
- **Labeller CPU (MEASURED, `evidence_c0/mem_metrics.jsonl`):** 0.93-0.98 CPU-s per labelled set; 256 sets per step is about 246 CPU-s/step, 13 label workers on the L40 pod.
- **Peak GPU memory (MEASURED, `evidence_c0/mem_metrics.jsonl` `cuda_max_mem_gb`):** 41.12 and 41.26 GB at `--batch 4 --accum 64 --compile --amp bf16` on the L40 (48 GB). The RTX A5000 has 24,564 MiB: **does not fit at micro-batch 4.**
- **A5000 fit (ESTIMATED, linear model, not measured):** fixed part about 3 GB (322 M params, 19 M trainable plus Adam), activations about 9.6 GB per sample, so micro-batch 1 about 12-14 GB (fits), micro-batch 2 about 22 GB (borderline), micro-batch 4 about 41 GB (confirmed no). Must be measured by the G-LIVE-MEM probe on the A5000 before any claim.
- **Accumulation:** supported (1.3). But `--batch 4 --accum 64` are template levers: G-DVB `batch`/`accum` rows, and `p5c_refusals` makes every non-path lever equal the template. `--batch 1 --accum 256` needs its own profile (same effective batch 256, same gradient in expectation, NOT bit-identical; micro-batch forward statistics change per `TR:2247-2249`; `torch.compile` recompiles at the new shape).
- Pod now (MEASURED): RTX A5000, 1 MiB used at probe time (idle at that instant, though a v8proof `v8f_mini_train` was just starting), cgroup CPU quota 7.65 cores (`cpu.max 765000 100000`), memory cap 49,999,998,976 B (50 GB), 96 visible cores. The GPU is shared under flock, REFe lowest priority (memory note).

## 5. Wall-clock (ESTIMATED; every figure rests on the step ratio, not measured on this GPU)
Assumption: a bf16 dense ViT-L workload runs 1.6-2.0x slower on an A5000 than on an L40 (peak bf16 tensor throughput ratio about 0.6, memory bandwidth ratio about 0.9; spec-sheet reasoning, not measured here) -> 82-102 s/step, point 85 s.
| arm | L40 (reference) | A5000 point (range) |
|---|---|---|
| C1-x2, 2,000 steps | 28.4 h (MEASURED, C1) | **about 47 h** (38-57 h) |
| full 10,075 steps | about 143 h (ESTIMATED 51.2 x 10,075) | **about 238 h = 9.9 days** (190-285 h) |
- CPU floor on the A5000 pod: 246 CPU-s/step / about 5 free cores = about 49 s/step. That is under the GPU time, so the GPU is the binding term only if at least 5 of the 7.65 quota cores stay free. With a SimScale dump and Level 3 running beside it, the CPU term can bind. Wall is longer by the sharing factor.
- Sharing: REFe is lowest priority, in at most 1 h resumable units (memory note `pi-ruling-a5k-pod-shared`). The trainer checkpoints every 20 min and `--resume` exists, but a killed unit loses up to 20 min, and a resume across hardware/driver is not bit-identical.
- **Dev box RTX 4060 8 GB: infeasible.** (i) VRAM: even micro-batch 1 needs about 12-14 GB (ESTIMATED), vs 8 GB; the trainer has no gradient-checkpointing flag (grep of `train.py` found none). (ii) WDDM spill to shared memory runs 5-30x slower (memory note `devbox-wddm-vram-spill`). (iii) The data (about 120 GB) is not on any local drive and E: has 3.9 GB free, F: 6.4 GB, C: 14 GB (MEASURED `df`). (iv) the dev box is booked by v8proof and Level 2 (memory).

## 6. Artifact locations
| artifact | location |
|---|---|
| C1 run record | A5000 pod `/workspace/refe/ckpt/p5c/c1/{config.json,summary.json}`; copy of the argv in `PK/raw/2026-11-21-c1r/pod_inputs/ARGS_C1.txt` |
| P5-C card + amendments | `PK/raw/2026-11-11-p5c-readiness/PREREG_P5C*.md`; label selection `PK/raw/2026-11-16-p5c-window/label_a33/LABEL_SELECTION.md` |
| launch kit docs | `PK/raw/2026-11-14-p5c-launchkit/{RUNBOOK_P5C,PROFILE,BANK}.md` |
| C1r seed floor | `PK/raw/2026-11-25-c1r-read/{PREREG_C1R_READ.md,VERDICT_c1r.txt}` |
| continuation precedent | `PK/raw/2026-11-24-scorerft-read/{VERDICT_stage1.txt,pod_config_c.json,argv_c.json}`; profile `LG:748-790` |
| memory/CPU evidence | `PK/raw/2026-11-16-p5c-window/c0_launch/pod/evidence_c0/mem_metrics.jsonl`, `lg_C0/evidence_G-LIVE-MEM.json` |
| trainer, gate | `PK/refe/train.py`, `PK/refe/launch_gate.py` (mirror tip) |
| C1 pull record (weights absent) | `E:/Projects/TanitAD-artifacts/p5c_read/arms/C1/` |

## 7. Blockers
- B1 DATA: the A5000 pod has no frames (77.5 GB), metric cache (41.0 GB), bank, tables or DINOv3 weights. The only measured copy is on the L40 pod (liveness not probed). HF banking of frames / metric cache not found. Need: a source decision and about 120 GB transfer, or a rebuild.
- B2 GATE PROFILE: no `refe_p5c_c1x2` (or `refe_scorerft_c`-with-2000-steps) profile; needs new profile + token, fingerprint-pin test churn, closure-land rule. No token, no launch.
- B3 MEMORY: micro-batch 4 needs about 41 GB; the A5000 needs micro-batch 1 (ESTIMATED fit, unmeasured), which changes pinned `--batch/--accum` levers and the numerics (not bit-identical to C1's recipe). G-LIVE-MEM must be re-measured on the A5000.
- B4 OPTIMIZER STATE: none for C1 (warm start only; a restart design choice, not a defect). Choose seed and LR restart explicitly (1.4).
- B5 CPU/GPU SHARING: 7.65-core quota shared with v8proof/Ruled and a lowest-priority GPU lock; wall may be a multiple of the estimates.
- B6 LOCAL DISK: E: 3.9 GB, F: 6.4 GB, C: 14 GB free; nothing here can host the C1 weights plus outputs comfortably (1.3 GB per checkpoint set, but pulls of anything bigger would breach the 5 GB sweep floor).
- B7 NOT PROBED: L40 pod state (whether `p5c_c1/ckpt_last.pt` and the data still exist).
