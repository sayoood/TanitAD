# ARGV_FRJ5 (deliverable 1). Agent for the REFe MM, 2026-12-05. 0 GPU, no download, nothing committed.
PK = `TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan`, read from mirror `origin/agent/arch-inf-20260803` @ `ee797111`.

## P7's real argv (MEASURED)
Source: `PK/raw/2026-11-17-field-p7/raw/p7_config/config_p7_reserve_head.json` (`argv`, P7's own run record, L40 pod, started 2026-11-08T19:20:14Z), identical to `ARGS=` in `PK/raw/2026-11-06-p7-launch-ready/refe/p7_pod.sh:321`.
Its `args` block has **no `traj_label_table` key and the argv carries no `--traj-label-table`** (CONFIRMED: P7 trained on raw `traj`; the flag did not exist in P7's trainer, source sha `eafd03e5...`).
**P7 ran 9,075 steps, not 10,075.** 10,075 is P6's (103,037 scenes). P7 has the session reserve out (92,896 scenes): 25 x ceil(92,896/256) = 9,075 (`config.json args.steps`, `launch_gate.py` P7_STEPS). F-RJ5 on P7's bank is therefore 9,075 steps. Running 10,075 would need the P6 bank (reserve in) - a different arm.

## F-RJ5 argv (one line; pod paths are PROPOSED, the A5000 pod has no /workspace/data)
```
--backbone vitl16 --targets /workspace/refe/data/refe_navtrain/train_grow_cmd_3c_p7 --images /workspace/refe/data/navtrain_pixels --calib /workspace/refe/data/refe_p7/p7_reserve/calib/calib_table.json --metric-cache /workspace/refe/data/refe_navtrain/metric_cache --scorer-sees-trunk --yaw-wrap off --nav-mode command --labeller online --label-workers 5 --label-chunks 2 --epochs 25 --epoch-unit scenes --batch 1 --accum 256 --lr 2e-4 --weight-decay 0.01 --amp bf16 --score-w 0.1 --aux-drv --w-aux-drv 0.1 --aux-drv-tap visual --aux-drv-depth 2 --aux-drv-feed off --aux-drv-labels /workspace/refe/data/refe_navtrain/aux_label_store_p7 --w-field 0.0 --ego-yaw-table /workspace/refe/data/refe_navtrain/ego_yaw_navtrain.json.gz --traj-label-table /workspace/refe/data/p5c_label_a33/P5C_label_table_p5r-rj5_rank0.json.gz --tf32 --compile --workers 2 --log-every 1 --ckpt-every-min 20 --out /workspace/refe/runs/frj5 --resume
```
Run from `/workspace/refe/code` (train.py there). Seed: not named, default 0 = P7's seed (P7's argv has no `--seed`).
Template check (MEASURED, `work/` script run today): `frj5_argv(micro_batch=4)` vs P7's argv: flag sets differ ONLY by `--traj-label-table`; value diffs are only the 8 path/worker/out values below.

## Every changed token
| token | P7 | F-RJ5 | why |
|---|---|---|---|
| `--traj-label-table <rank0 table>` | absent | added | THE lever. sha256 `3b198314721fc7e75e6bd0ca9b569b5b0a56ba25178e4fb63a94b215995637a2`, 94,502,145 B, rank_policy `rank0` (C1's, `launch_gate.py` P5C_LABEL_TABLE_SHA256 / P5C_RANK_POLICY). |
| `--batch 4 --accum 64` -> `--batch 1 --accum 256` | 4 x 64 | 1 x 256 | MEMORY ONLY (see PREP section 3). Effective batch stays 256. NOT a lever of the experiment; ESTIMATED to fit 24 GB; the on-pod probe decides (fallback 2 x 128). This IS a deviation from P7's numerics (forward micro-batch statistics, compile shape); declare it. |
| `--label-workers 13` -> `5` | 13 | 5 | A5000 pod cgroup quota 7.65 cores (MEASURED by `cpu.max`, C1DOSE s.4), 13 oversubscribes. Path-class flag in the gate (presence only), but worker count changes label LAG (online labeller, `lag_hist` in metrics.jsonl); P6 ran 6. Caveat: INHERITED lag sensitivity unmeasured. |
| `--targets --images --calib --metric-cache --aux-drv-labels --ego-yaw-table --out` | `/workspace/data/...` | `/workspace/refe/data/...`, `/workspace/refe/runs/frj5` | A5000 pod layout (own folder under /workspace/refe per SHARING.md). Contents must be sha-identical to P7's (PREP s.2). |
| everything else | | unchanged | lr 2e-4, wd 0.01, cosine to 0 (`train.py:1549`), no warmup, bf16, TF32, compile, aux head ON (P7 had it; it is also part of "same init: fresh LoRA + fresh heads"), `--w-field 0.0`, yaw table ON, `--epochs 25` (=> 9,075 steps). |
NOT in the argv on purpose: `--init-from` (no warm start; `refe_p7` forbids it), `--steps` (derived from epochs; C1 named it, P7 did not).

## Does train.py apply `--traj-label-table` from step 0 in a full run? YES, independent of `--init-from`.
Trace on the mirror tip (`PK/refe/train.py`, blob `229908d4`, local copy `src/train_tip.py`, LF-export sha256 `b1f47518...`):
- argparse: `train.py:2371` `ap.add_argument("--traj-label-table", default=None, ...)`.
- main -> dataset construction: `train.py:1484` `TargetBank(..., traj_label_table=a.traj_label_table or None, ...)`; held-out-bank rebuild at `:1755` (--grow path, refused in refe_p6/p7).
- `TargetBank.__init__` `:859-870`: `TLT.load` + `TLT.apply_to_rows` over the FINAL rows -> `self.traj_label` {row idx: label}; refuses at construction on sha mismatch / uncovered-required / non-[T,3].
- use: `__getitem__` `:987-988` `tgt_t = torch.tensor(self.traj_label[i] if (self.traj_label is not None and i in self.traj_label) else r["traj"])` -> slot 3 (the WTA target) on EVERY item, every step.
- `init_from` appears only at `:1372-1376` (warm start) and in the identity tuple `:1097`; nothing on the label path reads it. Identity binds `traj_label_sha256` (`:1197-1198`), so a resume under a different table is refused; checkpoint meta carries the table sha + coverage (`:1624-1627`).
- C1 itself used it under `--init-from` and still got its labels from step 0 of ITS run, consistent.
Caveats: (a) labels apply to the WTA traj target only; scorer-side labels come from the online PDM labeller on the model's own proposals, unchanged. (b) Coverage 150,603/150,603 rows; rank-1 twin rows keep their raw traj (rank0 policy); 92,896 rank-0 rows differ from raw (INHERITED from `FEASIBILITY_C1DOSE.md` s.1.1 / LABEL_SELECTION.md, not re-measured). (c) The tip trainer is NOT P7's trainer byte-for-byte (P7: `eafd03e5`; C1: `56ea5e34`; tip: newer); added features default off - INHERITED "bit for bit when off" from train.py comments, not re-verified here. The MM should decide whether to run the tip trainer (launch gate requires it) and say so in the pre-reg.
