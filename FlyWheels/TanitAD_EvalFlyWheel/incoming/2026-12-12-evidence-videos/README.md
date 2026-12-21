# Evidence videos on NavSim navtest (2026-12-12, MM 4a3d05; asked by the PI 2026-12-12)

Two reels of 4:26 each, rendered on the CPU from BANKED plans and per-token scores. Nothing was re-rolled or re-scored.

| reel | arms on screen | full navtest PDMS x100 (mean of 2 inference seeds) |
|---|---|---|
| planner progress | A1X-C (orange), A0 = theta_DEC (magenta), refcv8 as trained (grey) | 84.06 / 70.15 / 57.84 |
| BEV path test | A1 (orange), the same A1 with its 4 `bev_wp` gates at zero (magenta), model-free prior (grey) | 83.28 / 59.91 / 58.66 |

* **Clips:** the rule of 2026-10-21 (`../2026-10-21-refcv8-wiseft/videos_navtest/README.md` sec. 1): every navtest log with a contiguous run of at least 40 scenes. Six logs qualify and all six are shown. The rule is older than A1, A1X-C and the knockout. 276 scenes = 2.3 % of navtest, not a representative sample.
* **Clip means (orange minus magenta):** progress +3.9, +36.3, +0.9, +6.8, +5.1, +26.4 (pooled +12.1; full set +13.9). BEV path +3.0, +50.8, +38.6, +58.9, +9.6, +70.2 (pooled +36.4; full set +23.4): the six clips OVERSTATE the BEV effect, the card says both.
* **Scene counts:** in clip 1 A1X-C is lower than A0 in 45 of 58 scenes by small amounts; the frame prints that count and the count of differences above 0.1.
* **Checks:** per-token score means equal MODEL_REGISTRY (asserted at load to 1e-3); plan tokens == score tokens (12,146, asserted); projection, rigs and frames are the 2026-10-21 kit's, unchanged; output packet counts equal the sum of the parts.
* **Tier:** NAVSIM v1.1 PDMS, non-reactive OPEN loop (T1-family). Not closed loop. One training seed per model; A1X-C's sealed outcome is BAND.
* **Files:** the MP4s hold nuPlan camera frames and stay out of git: dev box `C:/Users/Admin/evidence_video/out/` (sha256 in `MANIFEST.json`). Phone copies (720p) were sent to the PI on 2026-12-12.
* Reproduce: `python -I code/means.py`, then `python -I code/ev_driver.py`; needs `nv_render.py`, `nv_select.py`, `r8v_geom.py` of the 2026-10-21 kit beside the code.

## 2026-12-21: R10-H hierarchy reel (asked by the PI: "an evidence video with all extracted information from the newest version and its hierarchy")

One more reel of 4:26, same rule, same six clips (276 scenes), rendered on the CPU from banked plans and scores. Nothing was re-rolled.

| reel | arms on screen | full navtest PDMS x100 (mean of 2 inference seeds) |
|---|---|---|
| R10-H hierarchy | R10-H s0 EMA 21,837 (orange), A1X-C EMA 21,837 (magenta), model-free prior (grey) | 83.75 / 84.05 / 58.66 |

* **Pair:** R10-H and A1X-C are the Thor-rolled, Thor-scored pair of `D-R10S3H-NAVTEST-READ-1` (`../2026-12-13-r10s3-thor-read/results/navtest_r10s3h_s0_2026-12-20/`). Their per-token means equal that verdict exactly (asserted at load to 1e-3; `data/means.json` keys `R10H`, `A1XC_T`). The older `A1XC` key is the pod read (84.06).
* **What the hierarchy shows per scene:** STRATEGIC = the route command (an input; the NavSim bridge exports no strategic output). TACTICAL = R10-H's goal point at 4 s, the seam field `tgp_xy`, drawn as a cyan diamond on the camera and BEV panes. OPERATIVE = R10-H's plan, its 4 s end and its distance to the goal.
* **Goal-point check (`code/tgp_check.py`, `data/tgp_check.json`):** all 276 clip scenes carry a valid goal point (12,146 / 12,146 over navtest), and the seam's `tgp_xy` equals the bridge row's `diag.r10_tgp_mu` on all 276 (0 mismatches). Plan end to goal: median 1.46 m, p90 3.12 m, max 5.99 m.
* **Clip means (R10-H minus A1X-C):** -0.0, -0.6, +0.1, -2.3, -2.3, -2.3 (pooled -1.1; full set -0.3).
* **Cards quote:** the mechanism read (`D-R10S3-MECH-READ-1`: goal shuffled -21.5 / -20.7, true 4 s position +1.3 / +1.2, navtrain sample), the navtest sub-scores, the four families and the failed scene-type guard. Tier: open loop, one training seed; not the HIER-1 verdict (that needs R10-F).
* **Files:** `TanitAD_navtest_R10H_hierarchy_1080p.mp4` (71.3 MB) and `_720p.mp4` (15.1 MB) on the dev box, sha256 in `MANIFEST.json`; the 720p copy was sent to the PI on 2026-12-21. Reproduce: `python -I code/means.py`, then `python -I code/ev_driver.py HIER`.

### 2026-12-21 (later): the strategic and tactical outputs added (PI go: "Yes, run it")

The NavSim bridge does not export R10-H's strategic or manoeuvre outputs, so they were extracted by ONE short diagnostic GPU pass on Thor
(`code/thor/r10h_hierx_roll.sh` + `code/thor/r10h_hierx.py`): R10-H s0 EMA 21,837, the sealed navtest roll's exact bridge argv, restricted to the
276 clip scenes, through a wrapper that installs `r10_s3_tgpseam` unchanged and adds a forward hook copying `g_str`, `r8_logp_lat3` and
`r8_logp_lon6` into each row's diag. Kit GPU protocol (flock, no GPU app, no python, no trainer), checkpoint md5 checked; 132 s of GPU
(08:25-08:27Z), Thor idle again after. Not a sealed read and not a new result.

* **Faithfulness check (`code/hierx_extract.py`, `data/hierx_check.json`):** at both inference seeds the re-rolled plans (knots and poses) and
  goal points equal the sealed roll's rows for all 276 scenes, max abs difference 0.0; posteriors sum to 1 within 2e-4.
* **Strategic (white star):** `g_str` = (cos b, sin b, tanh(d / 100 m)) for the ego position 10 s ahead (`refcv10_str.py`), decoded as
  d = 100 atanh(g2). On the clips: median 56 m, range 31 to 104 m.
* **Tactical:** the refcv8 posteriors the planner consumes, lateral (LANE_KEEP, TURN_L, TURN_R) and longitudinal (FOLLOW, CRUISE, BRAKE_TO,
  CREEP, HOLD, ACCELERATE). Arg-max over the clips: lane keep 226, turn right 35, turn left 15; cruise 183, brake 87, accelerate 6.
* The per-scene values (`data/hierx_local.json`) and the scene list hold NavSim tokens and stay on the dev box; Thor keeps the rows under
  `nt/thor_read/r10s3h_s0/hierx/`.

### 2026-12-21 (evening): every R10-H output on screen (PI: "I dont see the trajectory fan in the video, the detected objects and the generated bev map, the emitted tactical and strategic goals ..., the different tactical behaviors")

A second reel, `TanitAD_navtest_R10H_all_outputs`, same six clips (276 scenes). What R10-H emits was mapped from source first
(`data/R10H_OUTPUT_SPEC.md`, read at code commit a2ebcc5f), then exported by a second short diagnostic GPU pass on Thor
(`code/thor/r10h_hierx2_roll.sh` + `code/thor/r10h_hierx2.py`): EMA 21,837, the sealed roll's bridge argv, inference seed 0 only, 80 s of
GPU (08:44-08:46Z), 1.16 GB peak, Thor idle after. The hook copies the small outputs into each row's diag and writes one npz per scene
(fan, scores, masks, tags; 3D box and 2D agent slots; the BEV map as a uint8 class code). Not a sealed read and not a new result.

* **Checks (`code/hierx2_extract.py`, `data/hierx2_check.json`):** plans and goal points equal the sealed roll, max abs diff 0.0 m; each
  emitted plan equals the fan candidate at `sel_idx` (0.0 m). The selector picked a base anchor in 275 of 276 scenes.
* **Fan:** all 149 candidates (117 v0-conditioned anchors + 32 allocated), coloured by each candidate's lateral tag (lane keep / turn left /
  turn right), opacity by the softmax share of `sel_score_v3`.
* **BEV map:** `map_hires_logits` decoded by the head's own rule, argmax(z - log w), unobserved cells dimmed. ⚠️ **The map head received no
  gradient in R10-H** (zerograd gate, b_zero_state list): these are warm-start weights. Orientation was tested on data, not assumed:
  99.73 % (2,182 / 2,188) of the logged human path (0.5 to 4 s, lift-valid cells) lies on codes the head calls drivable, against 66.0 % if
  mirrored (99.73 % also with no mask).
  Of 148,618,839 camera-reached cells: lane line 68,559 (0.05 %), crosswalk 41,909 (0.03 %), arrow 2,282, edge 944, hatched 0. The map
  is drivable / sidewalk / no-class in practice.
* ⚠️ **CORRECTED the same evening (PI spotted a straight diagonal edge in the map pane):** the camera-coverage mask (0.25 m) was first
  upsampled x5 and cropped, i.e. a quarter of the mask stretched over the whole map; the model's own rule
  (`map_head_hires.lift_valid_to_fine`) is nearest-exact x2.5. 13.9 % of cells were dimmed wrongly, and the first map numbers (99.2 % /
  25.2 % mirrored; lane 4,494 and crosswalk 5,796 of 131,364,025) were computed on the wrong mask. The `lift_fine` helper in both scripts
  now matches the model's function on every cell of all 276 scenes (0 differ), and the reel was re-rendered.
* **Objects:** 3D box slots (`box[..., :2]`, not the stale `box3d[..., :2]`). ⚠️ **No slot reaches the head's own presence rule of 0.5 in
  any of the 276 scenes** (best 0.47, median best 0.14); the reel draws presence >= 0.10 with same-class duplicates within 1.5 m merged,
  and says so on screen. Ego-frame origin offset between the rig and the ego pose not measured.
* **Tactical goals:** `tacv6_goal_logits`, the 22 v7 tokens. Only 6 had labels in training (FOLLOW_LANE, TURN_L, TURN_R, YIELD_FOR_TURN_L,
  YIELD_FOR_TURN_R, STOP_POINT); those are drawn as bars, and the other 16 (all four traffic-light tokens among them) are listed in grey as
  untrained when they fire. Geometric tactical goals `g_tac` at 2 / 4 / 6 s and the TGP 4 s goal are drawn in the model's view.
* **Behaviours:** the v6 decoder's 8-way lateral and 8-way longitudinal posteriors, and the selected candidate's (lat3, lon6) tag.
* **Strategic:** R10-H has no strategic-token head (the v7 strategic tokens exist on the label side only); its strategic output is
  `g_str`, the 10 s position, shown as the white star.
* Per-scene data (`hierx2_local.json`, the npz side files) holds NavSim tokens and stays on the dev box; Thor keeps the run under
  `nt/thor_read/r10s3h_s0/hierx2/`.
* **Files:** `TanitAD_navtest_R10H_all_outputs_1080p.mp4` (84.8 MB) and `_720p.mp4` (18.7 MB), 4:29, on the dev box, sha256 in
  `MANIFEST.json`; the 720p copy was sent to the PI on 2026-12-21. Reproduce: `python -I code/hierx2_extract.py`, then
  `python -I code/ev_driver.py HIER2` (renderer `code/hier2_render.py`).

### 2026-12-21 (night): v2 of the all-outputs reel -- detections at a navtrain-fitted operating point, labelled objects drawn (PI go "Do 1 and 2 and generate a new high quality video")
* **Objects** now use lever 1 (`../2026-12-21-r10h-detector-fit/`, D-R10H-DETFIT-1): centre NMS 2.5 m + the navtrain P = R presence gate
  (3-D box head 0.188, agent head 0.170), fitted on 2,089 navtrain scenes, frozen, admitted on navtest 1,000 under Amendment 1 (box AP@2m
  0.341 -> 0.432, precision 0.40, recall 0.47, 1.11 boxes per detected object). The v1 rule (presence >= 0.10, same-class merge 1.5 m) is gone.
* **Labelled objects** (NavSim `anns`, ego frame, vehicle / pedestrian / bicycle; local file `det_labels.json`, tokens, dev box only) are drawn
  under the boxes: a box on a labelled object is GREEN (a dot at its centre), a box on nothing is RED (a cross), a labelled object no box
  found is ORANGE (scored scope: front 120 deg, 2.5-60 m, |y| <= 16 m; grey outside it). Matching = det_score.py's greedy 2 m rule.
* **Cyan rings:** the agent head the planner reads, at its own fitted point (it reads the raw soft scores; the rings are a display).
* The OPERATIVE panel's objects line counts boxes on a label and labels found, in the scored scope. The closing card's objects fact quotes
  the navtest read and D-EP2B-SCALE-1 (a perfect agent list moved A1 by +0.08 PDMS), so the reel does not imply a driving gain.
* **High quality:** clips encoded x264 CRF 16, preset slow (v1: CRF 20, medium); the 720p phone copy CRF 22 (v1: 25).
  `TanitAD_navtest_R10H_all_outputs_v2_1080p.mp4` (110.0 MB) and `_v2_720p.mp4` (23.8 MB), 4:29, sha256 in `MANIFEST.json`; the 720p
  copy was sent to the PI. v1 files stay on the dev box; v1's intermediate clips (85 MB) were deleted (re-creatable).
* Reproduce: `python code/ev_driver.py HIER2` (`python -I` no longer works on the dev box: numpy is in the user site, which `-I` disables;
  the driver now starts its renderers without `-I`). Needs `data/detfit_display.json` (in this package) and the local label file.
