# PREREG_V8F_PROOF_ADD158 — GRID8X20: does the finer 8x20 token grid let the vision head read the lead's acceleration on eval-141?

Frozen before any tool of this card exists and before any number of its arms. Open at this time: row 230 (card ADD153 amendment 2, `ACCHIST10K-ENS4-CARRIED`: held-out acceleration r 0.401, eval-141 0.2995 under the 0.30 bar, a FAIL on eval-141 as committed). Tier **T0** (a head on cached tokens of logged frames; it says what the tokens allow, not what a model does with them); never driving performance. Asked by the coordinator 2026-11-28 as the next lever named by card ADD153 section 2 and row 230; the run waits for the PI's go. Rows 231 to 232, hold 171.

## 0. Facts measured at this freeze (no outcome data)

* **Source tokens are on the dev box; no encoder pass is needed.** `F:/TanitAD-scratch/speedread/cache/train` holds all 4,572 corpus clip files (95.5 GB; every size equal to its manifest; md5 equal on 3 sampled files). Its `manifest.jsonl` sha256 (661f5d4578a462a0) equals box 2's `D:/tanitad/cache_full/train/manifest.jsonl`. Every clip file already holds both grids from the cache build: `pool4x10` [101, 40, 1024] and `pool8x20` [101, 160, 1024], fp8, stored zip members (4,136,960 and 16,547,840 bytes).
* **Token order:** `pool8x20` is row-major, 8 rows by 20 columns. Pooling it 2x2 reproduces `pool4x10` at r 0.9995 and 0.9996 (2 clips); column-major order gives 0.38 and 0.45, and shuffled tokens 0.36 and 0.41.
* **Eval-141 clips and the corpus label file are only on box 2:** `D:/tanitad/cache/eval` (141 clips, 2.95 GB, manifest sha256 78631f832d73afdb) and `D:/tanitad/data/v9/lead_train4572.npz` (13.7 MB, 25494fd9b490c2e4). `join_eval141.npz` is on the dev box already (sha256 f0ea722f59c1a4d8, equal to box 2's).
* **Disks:**
  * F: is a USB hard disk (StoreJet Transcend). It read 31.5 MB/s sequentially at this freeze, shared with other sessions.
  * E: is a USB SSD (SanDisk Extreme Pro), 98 GB free.
  * C: is NVMe, 66 GB free.
  * Box 2's D: has 1.72 GB free.
* **Dev-box memory:** 31.8 GB RAM, 3.7 GB physical and 6.1 GB commit available at this freeze (other sessions' jobs). The dev-box RTX 4060 lock `devbox_gpu.lock` is held by another session's job.

## 1. The store (dev box; nothing is written to box 2)

* **Crop:** rows 2 to 5 and columns 6 to 13 of the 8x20 grid, 32 tokens per frame. That is the middle half vertically and the central 8 of 20 columns, about the central 48 of the 120 degrees: the own-lane lead at 5 m or farther, in a straight lane.
* **Per frame:** the 40 `pool4x10` tokens followed by the 32 crop tokens, 72 tokens x 1024 bytes (fp8 bytes, unchanged). One file per clip, plus a manifest with each file's sha256.
* **Clips:** the 4,427 labelled corpus clips (3,984 fit, 443 held out; the seed-148 split of card ADD150) and the 141 eval clips.
* **Location:** `E:/TanitAD-artifacts/grid8x20/` (USB SSD). F: is a USB hard disk, and the training's random window reads would be several times slower there. About 33.9 GB (7.4 MB per clip).
* **Inputs:** the eval-141 clips and the label file are read from box 2 by sftp, read only, about 3 GB at about 36 MB/s, about 2 min. No telemetry job is started there, because it writes to D:. They go to `E:/TanitAD-artifacts/grid8x20/src/`.
* **Store lifetime:** the store is re-creatable from the clip files (dev-box F: and box 2), so it is not banked. It is deleted from E: by literal path when this card's rows have landed.

## 2. Arms (dev box GPU, under `devbox_gpu.lock`)

Card ADD153's head `K25D` (H 25 frames, causal Conv1d k 5 at dilations 1, 2, 4, residual; outputs presence, gap, closing and the 1 s change of the closing, all four trained; label run 5), changed only in its input:

| arm | tokens per frame | frame encoder |
|---|---|---|
| `G25DC` | 72: the 4x10 grid + the 8x20 crop | one LayerNorm + Linear per token type (two types), then the attention pool over all 72 |
| `G25D` | 32: the 8x20 crop only | as `K25D` |

Order and seeds: `G25DC` at training seed 148, `G25DC` at training seed 149 (the replicate), then `G25D` at seed 148 (attribution: resolution alone). Training as card ADD153: 30,000 steps, batch 64, AdamW 1e-3 with cosine decay to 1e-4, read of record at 30,000 steps.

A smoke job runs first (each arm 200 steps on 100 fit, 20 held-out and 10 eval clips; names nothing). It measures seconds per step. If its projection of the card exceeds 8 dev-box GPU hours, the run stops and the PI is asked.

## 3. Reads (held-out primary; eval-141 for the consequence)

The reads of card ADD153 section 3, on the same clips and frames (held-out n_S 11,623, n_A 10,325; eval-141 n_S 3,430, n_A 3,035):

* S.
* A (record), from the head's change output.
* Beside: A_derived, A_rel and A_lab2.
* The **ego-only floor A_floor** and **dA_floor** (A minus A_floor, paired clip-cluster bootstrap, 2,000 resamples, seed 151), held out and on eval-141.
* Beside, naming nothing: each arm paired against card ADD153's `K25D` at the same training seed on the same frames, dA and dS (clip-cluster bootstrap, seed 150). `G25D` is paired against `K25D` seed 148. The checkpoints come from the private HF dataset `leadacc/add153_K25D/` and `leadacc/add153_K25D_s149/`, with their sha256 checked against row 219.
* No ensemble is read by this card.

## 4. Controls (must pass before a name is given)

* c1 to c7 of card ADD153, with one change: c5 compares the store bytes against the clip-file members, both grids and the crop slice, on 50 fit, 20 held-out and 20 eval clips, and a planted offset differs.
* k1: the token-order check of section 0, repeated on 20 clips at build time. It needs row-major r >= 0.99 and column-major r < 0.9.
* k2: the store holds every clip of the split and the eval set with shape [T, 72, 1024]. The dev-box corpus manifest sha256 equals box 2's.
* k3: `G25D`'s input holds no 4x10 token (structural, checked on one batch).

## 5. Names and consequence (committed)

* **Per run:** `GRID8X20-CARRIED` if held-out A >= 0.30 and the 95 % lower bound of held-out dA_floor > 0. `-SPEED-ONLY` if not carried and S >= 0.30. `-NOT-CARRIED` otherwise.
* **Card name:** that of the `G25DC` pair when both seeds agree, `GRID8X20-SEED-SPLIT` otherwise.
* **Consequence: the bar is 0.30 on eval-141, at both seeds.**
  * `GRID8X20-CARRIED`, with eval-141 A >= 0.30 and eval-141 dA_floor lower bound > 0 at both `G25DC` seeds: the head's acceleration is the input of card ADD144's constant-acceleration forecast in a reader-form rule arm. That is a successor card (build, rollouts, the PI's go).
  * Otherwise the eval-141 shortfall is named with its value. The head is not the forecast input, and this lane's named levers (history, a trained change output, ensembles, the 8x20 grid) are all spent on this corpus split. What remains is more labelled clips (a data card) or a finer label (the 0.1 s lead rows), each a PI decision.
* `G25D` names nothing for the consequence. It says whether resolution alone carries the gain.

## 6. Cost

* **Encoder pass:** none.
* **Store build:** dev-box CPU, about 1 h. It reads up to 94 GB of clip members from F: at the measured 31.5 MB/s and writes 33.9 GB to E:.
* **Training:** dev-box RTX 4060, under its lock.
  * Each step reads 64 windows x 25 frames x 72 KB = 115 MB of tokens. With 3.7 GB of free RAM at this freeze, that comes mostly from the E: SSD: about 0.15 to 0.3 s per step for `G25DC`, so 1.3 to 2.5 h per run. `G25D` (32 tokens) takes about 0.6 to 1.1 h.
  * The reads take about 10 min per run.
  * About 3.5 to 6.5 dev-box GPU hours in all. The smoke job measures it first.
* **The memory guard of card ADD149** applies unchanged (commit available at least 5.5 GB + clips + 2.5 GB). It would refuse at this freeze (6.1 GB available), so the jobs start only when it and the GPU lock are free.
* **ZeroGPU:** not used. 40 min a day is shorter than one run, and each session would have to download the 34 GB store.
* **HF:** the checkpoints (about 0.6 MB each) are banked to the private dataset as before. No store upload.
* **Box 2:** about 3 GB read once, nothing written.
