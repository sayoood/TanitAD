# PREREG — card ADD170: the native-resolution crop read on ADD164's POOL-MID rows (power on the mid bin), with the unpooled 16 x 40 grid on EVAL-FAR as a secondary read (row 247, hold 176)

Frozen 2026-12-01, before this card has read any lead_gap value or chosen any frame by its label. Before the freeze, only label-free steps ran (true times in `TIMES_NOTE.md`):

* a smoke on the first pool400 clip in clip-id order, at fixed cached frames 20 and 21, chosen by no label:
  * `crop170.encode16` gives the 16 x 40 grid, and its 8 x 20 and 4 x 10 pools are bit-equal to `crop169.encode`;
  * the 8 x 20 pool of the 16 x 40 grid equals crop169's 8 x 20 to 2.4e-7 in fp32, and to 7.3e-4 when the grid is first stored as fp16 (this card's storage);
  * the video frame lies within 6 microseconds of its target time, and the crop is fully inside the native frame;
  * peak working set 2,007 MiB.
* No probe ran on any data. `probe170.py --synthetic` runs inside the chain, after this freeze, on random arrays only, and sets the probe's memory gate.

* **Tier:** T0. A frozen-encoder read on logged frames, never driving performance. Nothing is trained: the encoder is frozen, and only the probes fit.
* **Family:** LONGITUDINAL (whether the input carries the lead's distance). STRATEGIC, LATERAL and TACTICAL are outside this card.
* **Vision-only at inference:** the representations are camera tokens. EGO, the 33-dim ego history, is the comparison baseline, as in every card since ADD155. The labels use ego and agents, which is admissible for ground truth.
* **Compute:** dev-box CPU only. MEASURED: the dev-box GPU runs another session's job at 100 % (`devbox_gpu.lock` held by `refe-ens-ens_ens1`), so it is not used. No pod. Box 2 is used for one read only, the DEP pull below, and only after the ADD158 marker `C:/Users/Admin/box2_ship/BOX2_BUSY.txt` is absent. Nothing is launched on box 2.
* **Hold:** 176, as allocated.

## 0. Why this card

* Row 246 (`NATIVE-MID-NOT`): on eval-141's 48 mid clips the crop's 8 x 20 read was -0.026 over EGO, and the within-bin permutation draws reached +0.094 to +0.133. With that few clips the probe cannot separate a small effect from clip structure.
* ADD164's POOL-MID arm has 146 clips and 4,179 probe rows in the same bin (30 to 60 m), from the train split. This card runs ADD169's read on it, for power.
* The secondary read is row 246's proposal (b): the far bin's crop at the full 16 x 40 patch grid, without pooling. It fits the same gates (570 rows). It decides its own name only and cannot change the primary one.

## 1. Inputs, with their layer

| input | layer | path |
|---|---|---|
| POOL-MID lead gap and bins | augmented label release (ADD163's POOL-400 labels, ADD164's bin) | `C:/Users/Admin/wua_work/pool400/labels/WUA_LABELS.npz` (sha256 to equal ADD164's POOL-MID src_sha256 803ed7d6...) |
| POOL-MID EGO and rows | episode build, through ADD163's POOL-400 stage-B extraction | `C:/Users/Admin/wua_work/pool400/ext/WUA_RH_s0.npz` (ego fields only) |
| EVAL-FAR lead gap, EGO and rows | as in ADD169 | `C:/Users/Admin/wua_work/labels/WUA_LABELS.npz`, `C:/Users/Admin/wua_work/ext/WUA_RH_s0.npz` |
| front-wide video, 1920 x 1080, and per-clip f-theta intrinsics | **program-wide read-set** (`camera_front_wide_120fov`); episode build (`camera_intrinsics`) | `C:/Users/Admin/tanitad-data/physicalai/camera/camera_front_wide_120fov/`, `.../calibration/physicalai_front_wide_intrinsics.csv` (MEASURED: all 400 pool clips have video, timestamps and intrinsics) |
| POOL-MID deployed-frame tokens (DEP) | the train cache stage B read (DINOv3 ViT-L/16, fp8 stored, `pool8x20` and `pool4x10`) | box 2 `D:/tanitad/cache_full/train/clips/<clip>.pt`, pulled by `scp` (throttled to 20 MB/s) into `C:/Users/Admin/wua_work/add170/dep_clips/`, each file's md5 checked against `C:/Users/Admin/wua_work/train/inputs/manifest.jsonl` (sha256 661f5d45..., equal to ADD161's recorded manifest_sha256) |

The DEP of the pool clips is not on the dev box (only the eval cache is), so it is pulled. The pulled files are copies whose source stays on box 2; they are deleted after landing.

## 2. The read

**Rows.**
* POOL-MID (primary): wua_a1's EGO rows (t >= 10 with a finite ego history) on POOL-400 with lead_gap finite and 30 <= gap < 60 m. kL: the count equals ADD164's `RESULT_A1_s0` n in its L1 lead_gap cell (4,179).
* EVAL-FAR (secondary): ADD169's EVAL-FAR rows (570).

**The crop.** ADD169's geometry and encoder, unchanged: cached frame g is raw frame 2g (the video frame nearest the first timestamp + 0.2 g), rectified by `calib.cylindrical_rectify` with the clip's intrinsics into 256 x 640 cylindrical at f 916.7324722 px/rad, encoded by the frozen `facebook/dinov3-vitl16-pretrain-lvd1689m` in fp32 on CPU, 5 special tokens dropped. POOL-MID keeps the 8 x 20 and 4 x 10 pools; EVAL-FAR keeps the 16 x 40 grid. All stored as fp16. Tool `wua/add170/crop170.py`, which imports crop169's functions unedited.

**Representations.**
* POOL-MID: CROP-8x20, DEP-8x20, CROP-4x10, DEP-4x10.
* EVAL-FAR: CROP-16x40 (655,360 dims), and CROP-8x20-from16 (the same grid mean-pooled 2 x 2, crop169's rule), which only checks reproduction (kX).

**Probe (`wua/add170/probe170.py`, importing probe169's helpers unedited).** As ADD169: per outer fold (`wua_a1.fold_of` over the corpus's clips) a label-free PCA to 256 components fitted on that fold's training rows (randomized, random_state 0), then `wua_a1.oof_ridge` on [PCA256, EGO] against [EGO], `wua_a1.r2_stats` with `wua_a1.boot_w` (clip bootstrap, B 2,000, seed 0). Paired readouts: POOL-MID CROP minus DEP at each grid; EVAL-FAR 16x40 minus 8x20-from16.

**Permutation.** ADD169's scheme on each arm's own in-bin clips: 19 clip derangements (rng 100 to 118), each clip's in-bin rows in t order taking the deranged clip's in-bin labels in t order, repeated cyclically; c1 the same at rng 7. Every representation gets the draws and c1.

## 3. Label rule (ADD169's, single read)

* **ENCODED-BEYOND-EGO:** the lower bound is above 0, dR^2 is at least 0.10, and dR^2 exceeds all 19 permutation draws.
* **PARTIAL:** the lower bound is above 0 and the draws are exceeded, but dR^2 is below 0.10.
* **NOT-ENCODED:** otherwise.

## 4. Names (committed, every outcome accepted)

**Primary, on POOL-MID's CROP-8x20 cell:** `POOL-NATIVE-MID-ENCODED`, `-PARTIAL` or `-NOT`, with `RES-GAIN-POOL-MID` yes when the paired CROP-minus-DEP 8 x 20 readout's lower bound is above 0.

**Secondary, on EVAL-FAR's CROP-16x40 cell:** `NATIVE-FAR-16x40-ENCODED`, `-PARTIAL` or `-NOT`.

**Instrument validity.** This card has no near arm (encoding POOL-NEAR's 7,711 rows does not fit the time or the gates). The instrument is the probe ADD169 validated: its kV1 read EVAL-NEAR DEP-8x20 ENCODED-BEYOND-EGO (+0.241) with the same tools and encoder. The card carries that result and reports it; if that control had failed, the primary name would be `POOL-NATIVE-INSTRUMENT-LIMITED`.

**Next lever, committed:**

* **`POOL-NATIVE-MID-ENCODED` with `RES-GAIN-POOL-MID`:** with power, the camera's own pixels carry the mid gap beyond ego, and the deployed frame does not. The lever is the input: a native-resolution crop token stream into the world model. Architecture change with training: the PI's go. Named, not started.
* **`POOL-NATIVE-MID-ENCODED` without `RES-GAIN-POOL-MID`:** the deployed 8 x 20 carries it too; the loss is after the encoder. The lever is an 8 x 20 input to stage B, or B2: the PI's go.
* **`POOL-NATIVE-MID-PARTIAL`:** a small effect exists beyond ego and clip structure. Next: the 16 x 40 read on POOL-MID under its own card (it needs a streaming PCA to fit the gates).
* **`POOL-NATIVE-MID-NOT`:** with 146 clips, a linear read of this frozen encoder's pooled crop tokens does not find the mid gap beyond ego. The remaining levers are the trained distance read (B2-style) and the front tele camera; both need the PI, and neither is started.
* **Secondary `NATIVE-FAR-16x40-ENCODED` or `-PARTIAL`:** pooling loses the far cue. Next: an unpooled (or 16 x 40-pooled) crop input, the PI's go for any training; a zero-training POOL read is not possible on far (the pool labels stop at 60 m).
* **Secondary `NATIVE-FAR-16x40-NOT`:** pooling is not the loss on the far bin; the far levers stay B2 and the tele camera (the PI).

**Beside, deciding nothing:** the 4 x 10 cells and their paired readout; the EVAL-FAR 16x40-minus-8x20 readout; CROP-8x20-from16.

## 5. Controls

**Withhold both names if they fail:**

* **kL, labels:** each label file's sha256 equals ADD164's src_sha256 for the arm, and each arm's row count equals ADD164's (POOL-MID 4,179; EVAL-FAR 570).
* **kR, reproduction:** on each arm the EGO ridge's out-of-fold r2 equals ADD164's r2_ego for the arm within 1e-6.
* **kM, DEP copies:** every pulled file's md5 equals the train manifest's md5 for the clip.
* **kA, alignment on POOL-MID:** the deployed geometry re-encoded for the first two in-bin frames of each of the first 20 POOL-MID clips in clip-id order (as many as exist, up to 40) matches the pulled `pool4x10` at a median cosine of at least 0.95, and the same frames against the DEP 1 s later give a lower median. It runs after the crop encode, because DEP is not on the dev box until box 2 is free; a failure stops the chain before the probe.
* **c1, shuffled labels:** every cell of both arms reads NOT-ENCODED on the rng-7 derangement.

**Withhold the secondary name only if it fails:**

* **kX, reproduction of ADD169:** EVAL-FAR's CROP-8x20-from16 dR^2 is within 0.01 of ADD169's EVAL-FAR CROP-8x20 cell (+0.0999). The 0.01 allows for fp16 storage before pooling here against after pooling in ADD169 (measured at most 7.3e-4 per element in the smoke).

## 6. Run conditions

* CPU, 4 threads, `CUDA_VISIBLE_DEVICES=-1`.
* Chain `wua/add170/run_add170.sh`: rows, crop encode (resumable per clip), wait for `BOX2_BUSY.txt` to be absent (checked every 5 min), DEP pull, kA (stop on failure), `probe170.py --synthetic`, probe.
* **Memory gates:** each step waits for free commit of at least max(5.5 GiB, measured need + 2 GB), from ADD169's MEASURED peaks:
  * rows, pull, kA: 5,632 MiB (kA peak 2,067 MiB in ADD169; pull reads one 21 MB file at a time);
  * encode: 8,710 MiB (ADD169 encode peak 6,802 MiB + 1,907 MiB);
  * synthetic: 12,000 MiB (ADD169 probe peak 10,087 MiB + 1,907 MiB, rounded up);
  * probe: max(12,000 MiB, the synthetic's measured peak + 1,907 MiB).
* While the REFe MM's VDAC-TRK trains, no step starts below its gate.
* **ESTIMATED compute:** about 4.1 h of encode (4,179 + 570 frames at ADD169's MEASURED 3.09 s per frame), the pull (about 3 GB), about 1 h of probe. Gate waits and the box-2 wait come on top.
* Outputs go to `C:/Users/Admin/wua_work/add170/`. The crop and DEP features (about 3.9 GB fp16) and the pulled clip files (about 3 GB) are temporary and re-creatable; they are deleted after landing.
