# PREREG — card ADD168: does the camera input resolve the lead at 30 m and beyond? A zero-training geometry read of the lead's image size per distance bin on eval-141 (row 245, hold 174)

Frozen 2026-12-01, before this card has read any lead_gap value or any agent cuboid. Before the freeze it read only schemas: the field names and shapes of `WUA_LABELS.npz`, of `join_eval141.npz` and of one agent record (keys and the agent count, no values), the calibration tables' columns, and ADD164's banked counts (already in rows 241 to 244). Printing those schemas also showed the first rows of the front-wide intrinsics table and one clip's extrinsic rows for three sensors; calibration is not a label, and that clip plays no special part in the read. The tool `wua/add168/camres.py` was checked only on synthetic points and boxes (section 5, kP, PASS). The true file times are in `TIMES_NOTE.md`.

* **Tier:** T0. This is a geometry read of the logged scene and of the camera, not a model read. No model is loaded, no state file is read, nothing is trained.
* **Family:** LONGITUDINAL (whether the input can carry the lead's distance). STRATEGIC, LATERAL and TACTICAL are outside this card.
* **Compute:** dev-box CPU only (`CUDA_VISIBLE_DEVICES=-1`). No GPU, no pod and no box 2.
* **Hold:** 174, as allocated.

## 0. Why this card

* Rows 241 to 244: no linear read of the stage-B states finds the lead gap beyond ego from 30 m out (single frame or 5 frames, metres or 1/gap, full input or PCA-64). Two MLP builds failed their own validity controls (rows 243 and 244, `*-INSTRUMENT-LIMITED`).
* ADD167's committed next lever for `PCA-MLP-INSTRUMENT-LIMITED` is this check. It decides whether there is anything at 30 m and beyond for any probe to find: if the lead covers less than one encoder patch, no probe of these states should be expected to read its distance from its size, and the lever is the input, not the probe or the loss.

## 1. Inputs, with their layer

| input | layer | path |
|---|---|---|
| lead gap per frame, and the distance bins | **augmented label release** (ADD164's bins on `wua_labels.py`'s `lead_gap`, from `join_eval141.npz`) | `C:/Users/Admin/wua_work/labels/WUA_LABELS.npz` (sha256 equal to ADD164's banked `src_sha256`) |
| agent cuboids (cx, cy, cz, l, w, h, yaw, cls) in the rig frame | **program-wide read-set** (`obstacle.offline`, through the pod-side 3-D agent join) | `E:/Projects/TanitAD-artifacts/b1-agent-join-3d-20260917/b1eval_agents_3d.jsonl.xz` |
| front-wide camera pose in the rig (`camera_front_wide_120fov`) | **episode build** (`sensor_extrinsics`) | `C:/Users/Admin/tanitad-data/physicalai/calibration/calibration/sensor_extrinsics/*.parquet` |
| native f-theta intrinsics per clip (1920 x 1080) | **episode build** (`camera_intrinsics`) | `C:/Users/Admin/tanitad-data/physicalai/calibration/physicalai_front_wide_intrinsics.csv` |
| the encoder's input frame | the corpus geometry, MEASURED in TRAPS.md and `stack/tanitad/data/calib.py:906` | 256 x 640 **cylindrical**, `f_ref` 305.5774907 px/rad |

Frame convention as `wua_labels.py`: cached frame g is a 0.2 s step; the agent record is the raw frame 2g.

## 2. The read

**Frames.** For each eval arm of ADD164 (EVAL-NEAR under 30 m, EVAL-MID 30 to 60 m, EVAL-FAR 60 m and over), every frame whose `lead_gap` is finite and inside the bin (ADD164's bin rule, half-open intervals).

**The lead's cuboid.** At raw frame 2g, the candidates are the agents of the lead classes of `stack/scripts/build_v9_labels.py:443` (automobile, heavy_truck, bus, trailer, other_vehicle, train_or_tram_car, rider), outside the ego footprint (`x` in (-1.5, 4.5) with `|y|` < 1.2 is excluded), with `cx` > 0. For each candidate the predicted gap is `hypot(cx, cy) - l/2 - 3.6` (the gap rule of `build_v9_labels.py:531` with straight-line distance for path length). The matched lead is the candidate with the smallest `|predicted - lead_gap|`, accepted if that is at most `max(2.0 m, 0.05 * lead_gap)`.

**Projection into the encoder frame.** The eight cuboid corners (yaw-rotated box of l, w, h around (cx, cy, cz)) go to the camera frame with the clip's front-wide extrinsic (+x right, +y down, +z boresight, as `calib.py`). In the cylindrical frame, column = 319.5 + f * atan2(x, z) and row = 127.5 + f * y / hypot(x, z) (`calib.cylindrical_rays`, inverted). Read per frame:

* image height and width in pixels: the spans of the corners' rows and columns;
* the same in ViT-L/16 patches (16 px, the encoder's patch; the 256 x 640 frame is its 16 x 40 grid) and in pool4x10 cells (64 x 64 px, the token grid stage B reads, `wua_extract.py:104`);
* the box's area as a fraction of one pool4x10 cell (`height * width / 4096`, capped at 1);
* whether the box lies inside the frame.

**Beside, deciding nothing:**

* the native height in sensor pixels, from the clip's f-theta polynomial (corners projected as `calib.ftheta_project_rays`, 1920 x 1080);
* each bin's median height as a ratio of the near bin's median;
* the lead's class mix per bin, and the median residual `predicted - lead_gap`.

## 3. Names (committed, every outcome accepted)

**Primary, on EVAL-FAR's matched frames**, from the median image height H in the 256 x 640 encoder frame:

* `CAM-FAR-SUBPATCH` if H < 16 px (less than one encoder patch);
* `CAM-FAR-SUBCELL` if 16 <= H < 64 px (at least a patch, less than one pool4x10 row);
* `CAM-FAR-CELL` if H >= 64 px.

**Secondary, on EVAL-MID's matched frames**, the same rule: `CAM-MID-SUBPATCH`, `CAM-MID-SUBCELL`, `CAM-MID-CELL`.

If kM (section 5) fails on a test bin, that bin's name is `CAM-<BIN>-UNMATCHED` and the computed name is reported beside it.

**Next lever, committed for each outcome:**

* **`CAM-FAR-SUBPATCH`:** the encoder input under-resolves the far lead. The states cannot be expected to carry its distance from its size, so neither another probe nor Phase B lever B2 on these states is the next step for the far bin. The lever is the input's resolution.
  * If the beside native height is at least 16 px at the median, the next card reads the lead gap from the frozen DINOv3 encoder on a native-resolution centre crop of eval-141's front-wide frames (zero training of the world model; it needs the native frames on the dev box, which is checked first and named as the blocker if they are absent).
  * The corpus also has a `camera_front_tele_30fov` sensor (in `sensor_extrinsics`). It is outside the program-wide read-set, so using it needs a download and the PI's OK; it is named, not started.
* **`CAM-FAR-SUBCELL`:** a patch resolves the lead, but the 4 x 10 pooling stage B reads dilutes it into a cell. Next: the same linear probe of the lead gap on the eval cache's `pool8x20` tokens against `pool4x10` (on disk, zero training), under its own card.
* **`CAM-FAR-CELL`:** the input resolves the lead and the states lose it. Next: Phase B lever B2 (a privileged lead-gap loss on the states, labels at training only, vision at inference), which needs the PI's go.
* **`CAM-FAR-UNMATCHED`:** the lead source must be rebuilt first (the join's own lead block, `b1_eval_lead_block.npz`), under its own card.

The secondary name decides the mid bin's lever by the same table.

## 4. n

The in-bin frame counts are ADD164's `kN1` (EVAL-FAR 611, EVAL-MID and EVAL-NEAR as banked). The clip counts are 25 (far), 48 (mid) and 51 (near) at the probe-frame level (ADD164 section 2). The read reports the matched n per bin and the clip-bootstrap interval (B 2,000, clips resampled, seed 0) of each median.

## 5. Controls

**Withhold the names if they fail:**

* **kL, labels:** the label file's sha256 equals ADD164's banked `src_sha256`, and each arm's in-bin count equals ADD164's banked `kN1.n_bin_frames`.
* **kP, projection:** on 200 synthetic camera-frame points the tool's cylindrical projection inverts `calib.cylindrical_rays` within 1e-3 px, and the frame's horizontal field is `640 / f_ref` = 2.0944 rad (120 degrees) within 1e-4. A synthetic 1.5 m-high box at 60 m straight ahead must read `f * 1.5 / 60` within 1 %.
* **kG, camera pose:** on every clip used, the front-wide extrinsic maps the camera boresight (+z) to within 10 degrees of the rig's +x. A clip without a front-wide extrinsic uses the median pose of all clips that have one, and is counted.
* **kM, match:** on each of the three bins, at least 80 % of the in-bin frames have a matched lead.

## 6. Run conditions

* CPU, 2 threads. The read starts only when free commit (`Win32_OperatingSystem.FreeVirtualMemory`) is at least max(5.5 GiB, its need + 2 GB). MEASURED on the synthetic check: peak working set 483 MB. ESTIMATED for the read: at most 1.5 GB (it adds pandas and the in-bin frames' agent lists), so the gate is the 5.5 GiB floor; the read's own peak is measured and stated in the row. At the freeze free commit was 4.3 GiB (the REFe MM's training holds most of the dev box's commit), so the read waits for it.
* ESTIMATED: a few minutes, most of it decompressing the agent join once (streamed, keeping only the in-bin frames).
* Outputs `C:/Users/Admin/wua_work/add168/`, banked to `wua/add168/results/`.
