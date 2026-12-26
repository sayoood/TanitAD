# PREREG — card ADD169: the frozen DINOv3 encoder on a native-resolution centre crop, with a linear lead-gap probe per distance bin on eval-141 (row 246, hold 175)

Frozen 2026-12-01, before this card has read any lead_gap value or chosen any frame by its label. Before the freeze, only label-free steps ran (true times in `TIMES_NOTE.md`):

* a CPU timing of DINOv3 ViT-L/16 on synthetic noise, which MEASURED 2.38 s per 256 x 640 frame at 4 threads;
* `crop169.py --smoke` on one clip at fixed cached frames 20 to 27, which no label selected:
  * the crop and the deployed geometry both give finite 8 x 20 and 4 x 10 tokens;
  * the video frame lies within 19 microseconds of its target time;
  * the deployed-geometry re-encode matches the eval cache's `pool4x10` at cosine 0.993 to 0.996, so the cache's pipeline is reproduced;
  * peak working set 2.48 GB;
* `probe169.py --synthetic` on random arrays of the near arm's shape (peak 4.76 GB, 85 s for one representation).

* **Tier:** T0. A frozen-encoder read on logged frames, never driving performance. Nothing is trained: the encoder is frozen, and only the probes fit.
* **Family:** LONGITUDINAL (whether the input carries the lead's distance). STRATEGIC, LATERAL and TACTICAL are outside this card.
* **Vision-only at inference:** the representations are camera tokens. EGO, the 33-dim ego history, is the comparison baseline of every card since ADD155 (the read is "beyond ego"). The labels use ego and agents, which is admissible for ground truth.
* **Compute:** dev-box CPU only. MEASURED: the dev-box GPU runs another session's training at 100 % utilisation, so it is not used. No pod, and no box 2.
* **Hold:** 175, as allocated.

## 0. Why this card

* Row 245 (`CAM-FAR-SUBPATCH`) MEASURED the far lead at a median 7.1 px in the 256 x 640 frame the encoder sees, under half a 16 px patch. The native sensor resolves it at 21.7 px.
* The committed next lever is the encoder on a native-resolution crop, read by a linear probe. It asks whether giving the frozen encoder the pixels the camera already has puts the far lead's distance, beyond ego, into its tokens.
* Native front-wide video for all 141 eval clips and the ViT-L/16 weights are on the dev box (MEASURED, row 245).

## 1. Inputs, with their layer

| input | layer | path |
|---|---|---|
| lead gap and ADD164's bins | augmented label release | `C:/Users/Admin/wua_work/labels/WUA_LABELS.npz` (sha256 equal to ADD164's src_sha256) |
| EGO (speed, acceleration, yaw rate at t-10 to t) and the probe rows | episode build, through the stage-B extraction | `C:/Users/Admin/wua_work/ext/WUA_RH_s0.npz` (ego fields only; no state is read) |
| front-wide video, 1920 x 1080 | **program-wide read-set** (`camera_front_wide_120fov`) | `C:/Users/Admin/tanitad-data/physicalai/camera/camera_front_wide_120fov/<clip>.mp4` with `.timestamps.parquet` |
| per-clip f-theta intrinsics | episode build (`camera_intrinsics`) | `.../calibration/physicalai_front_wide_intrinsics.csv` |
| deployed-frame tokens (DEP) | the eval cache stage B reads (DINOv3 ViT-L/16, fp8 stored) | `E:/Projects/TanitAD-artifacts/sfresh_inputs/cache/eval/clips/<clip>.pt` |

## 2. The probe

**Rows.** ADD164's arms on wua_a1's EGO rows: t >= 10 with a finite ego history, and lead_gap finite and inside the bin:

* test arms: EVAL-FAR (60 m and over) and EVAL-MID (30 to 60 m);
* positive control: EVAL-NEAR (under 30 m).

kL checks that the counts equal ADD164's (EVAL-FAR 570, EVAL-MID 1,328, EVAL-NEAR 2,217).

**The crop (CROP).**

* The frame is cached frame g, which is raw frame 2g: the video frame nearest the clip's first timestamp + 0.2 g.
* It is rectified with `calib.cylindrical_rectify` and the clip's own intrinsics into a 256 x 640 cylindrical frame at f = 3 x 305.5774907 = 916.7324722 px/rad. The native on-axis focal is 918 to 928 px/rad, so the crop is native scale.
* It covers 40.0 x 16.0 degrees around the boresight.
* It is encoded by the frozen `facebook/dinov3-vitl16-pretrain-lvd1689m` in fp32 on the CPU, with the processor's mean and std, dropping the 5 special tokens (the deployed encoder's rule, `dinov3_fp8_encode_ship.py:108`).
* The 16 x 40 patch grid is average-pooled into equal cells, row-major, to 8 x 20 and 4 x 10, as the cache does.
* Tool: `wua/add169/crop169.py`.

**The deployed frame (DEP).** The eval cache's `pool8x20` and `pool4x10` at the same cached frame: the tokens stage B was given.

**Read (`wua/add169/probe169.py`).** For each arm and each of CROP-8x20, DEP-8x20, CROP-4x10 and DEP-4x10:

1. Per outer fold (`wua_a1.fold_of`), a PCA to 256 components is fitted on that fold's training rows. It reads no label (`sklearn` randomized, random_state 0, as wua_a1's TOK-GRID).
2. `wua_a1.oof_ridge` (alpha by inner clip groups) fits [PCA256, EGO] against `wua_a1.oof_ridge` on [EGO].
3. dR^2 and its interval come from `wua_a1.r2_stats` with `wua_a1.boot_w` (clip bootstrap, B 2,000, seed 0).
4. Paired readout: `r2_stats` with CROP's predictions against DEP's on the same rows and grid. `RES-GAIN` holds if its lower bound is above 0.

**Permutation (test arms), declared as a change from ADD155 Amendment 3.**

* There are 19 clip derangements among the arm's own in-bin clips (`wua_a1_perm.derange`, rng 100 to 118). Each clip's in-bin rows, in t order, take the deranged clip's in-bin labels in t order, repeated cyclically.
* Why: Amendment 3 relabels across all probe rows, which would need the crop for most of eval-141 (about 3 h more CPU per corpus pass). This scheme needs only the in-bin frames.
* It keeps the label marginal and each clip's time structure, and breaks the image-label link.
* c1 is the same scheme at rng 7.

## 3. Label rule

There is one frozen encoder and no model seeds, so the rule applies to the single read.

* **ENCODED-BEYOND-EGO:** the lower bound is above 0, dR^2 is at least 0.10, and, on the test arms, dR^2 exceeds all 19 permutation draws.
* **PARTIAL:** the lower bound is above 0 and the draws are exceeded, but dR^2 is below 0.10.
* **NOT-ENCODED:** otherwise.

## 4. Names (committed, every outcome accepted)

**Primary, on EVAL-FAR's CROP-8x20 cell:** `NATIVE-FAR-ENCODED`, `NATIVE-FAR-PARTIAL` or `NATIVE-FAR-NOT`, with `RES-GAIN-FAR` yes or no from the paired 8 x 20 readout.

**Secondary, on EVAL-MID's CROP-8x20 cell:** `NATIVE-MID-*`, with `RES-GAIN-MID`.

**Instrument validity:** if kV1 fails, the primary name is `NATIVE-INSTRUMENT-LIMITED`, and the computed names are reported beside it.

**Next lever, committed:**

* **`NATIVE-FAR-ENCODED` with `RES-GAIN-FAR`:** the camera's own pixels carry the far gap beyond ego, and the deployed frame does not. The lever is the input: a native-resolution centre-crop token stream into the world model beside the deployed frame. That is an architecture change with training, so it needs the PI's go; it is named and not started.
* **`NATIVE-FAR-ENCODED` without `RES-GAIN-FAR`:** the deployed frame's 8 x 20 tokens carry it too, so the loss happens after the encoder (stage B's 4 x 10 input, or the world model). The 4 x 10 cells beside tell which. The lever is an 8 x 20 input to stage B, or B2; both need the PI's go.
* **`NATIVE-FAR-PARTIAL`:** the same read on the crop's full 16 x 40 patch grid (no pooling, zero training), under its own card.
* **`NATIVE-FAR-NOT`, instrument valid:** even at native scale, a linear read of the frozen encoder's tokens does not find the far gap beyond ego. The cue the camera resolves is then not linearly available in this encoder. Two levers remain, and neither is started:
  * a trained distance read (B2-style, labels at training only, vision at inference), which needs the PI's go;
  * the front tele camera, which needs the PI's OK.
* **`NATIVE-INSTRUMENT-LIMITED`:** the PCA-256 ridge cannot read the near gap from these tokens either. Next is the same read with the near arm's rows at 16 x 40 without pooling, under its own card.

**Beside, deciding nothing:**

* the 4 x 10 cells for both CROP and DEP, and the 4 x 10 paired readout;
* the EVAL-NEAR CROP cells (the crop cuts the near lead more often: ±8 degrees vertically);
* the observed share of the crop's pixels (inside the native frame).

## 5. Controls

**Withhold the names if they fail:**

* **kL, labels:** the label file's sha256 equals ADD164's src_sha256, and each arm's row count equals ADD164's `RESULT_A1_s0` `L1|lead_gap` n.
* **kR, reproduction:** on each arm the EGO ridge's out-of-fold r2 equals ADD164's `L1|lead_gap` r2_ego within 1e-6.
* **kA, alignment.** This runs before the crop encode, and a failure stops the chain. The deployed geometry is re-encoded for 40 frames: the first two in-bin frames of each of the first 20 EVAL-FAR clips in clip-id order. It must match the cache's `pool4x10` at a median cosine of at least 0.95, and the same frames scored against the cache 1 s later must give a lower median.
* **c1, shuffled labels:** on every test cell the rng-7 derangement reads NOT-ENCODED.

**Instrument validity:**

* **kV1, near positive control:** EVAL-NEAR's DEP-8x20 cell reads ENCODED-BEYOND-EGO.

## 6. Run conditions

* CPU, 4 threads, `CUDA_VISIBLE_DEVICES=-1`.
* Chain `wua/add169/run_add169.sh`: rows, then kA (stop on failure), then the crop encode (resumable per clip), then the probe.
* **Memory gates:** each step waits for free commit of at least max(5.5 GiB, its measured need + 2 GB):
  * rows, kA and encode: MEASURED peak 2.48 GB in the smoke, so the floor of 5.5 GiB applies;
  * probe: MEASURED 4.76 GB on the synthetic run, so 6.8 GiB (6,900 MiB).
* While the REFe MM's VDAC-TRK trains, no step starts below its gate.
* **ESTIMATED compute:** about 2.8 h of encode (4,115 frames plus 40 kA frames at 2.38 s), plus about 15 min of probe. Gate waits come on top.
* Outputs go to `C:/Users/Admin/wua_work/add169/`. The crop features (about 1.7 GB, fp16) are temporary and re-creatable; they are deleted after landing.
