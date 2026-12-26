# Reel v3: thick, solid-looking markings, and did the refcv9 planner get the wrong map? (MM, 2026-12-06)

**PI, 12-06, on reel v3 (ep103):** *"the map has the effect of seeing roadmarkings always as solid and the roadmarkings are much
thicker especially in mid and far range. Since the new rendered map is better, does this mean that we gave the planner the wrong map
in refcv9?"*

Arm: E3 K2DC02 EMA step 73,280. Tier: **T0 open loop**, 10 Hz heads (v3 dump). Clips ep60 (TURN, 171 frames) and ep103 (STOP, 166).
GT = the SAM3 v3 map file at 0.5 m (lane channel, observed cells). Code: `marking_width_solid.py`, `marking_offset_snap.py` (this folder).

## 1. No: the planner was given the same map, read at 1 m

**MEASURED from source.** The planner reads `map_chan_1m = channels_1m(map_banded)` (`refcv6_perception_branch.py:664`,
`plan_wires_r9.py:80-95`). That is **the same banded head the video draws**, averaged to 1 m (observed-weighted), detached, with
**5 channels**: p(drv), drv_sdf, p(sdw), p(lane), unobs. It enters through `MapChanProj`, a **zero-init** 1x1 conv added to the planner
pool. Edge, crosswalk, arrow and hatch never reach the planner.

The v2 video's map "jumps" were the video's own 2 Hz hold of the head, not a different map. v3 dumps the head at 10 Hz. What the
planner saw at each step was always the current head output.

**The planner's lane channel does carry the markings (MEASURED, `marking_width_solid.json`):**

| clip | mean p(lane) on 1 m cells with a GT marking | off | on-cells reading >= 0.5 | n on |
|---|---|---|---|---|
| ep60 | **0.659** | 0.092 | 71.8 % | 43,487 |
| ep103 | **0.352** | 0.029 | 28.4 % | 1,669 |

At 1 m a 0.5 m line and a 1.4 m line look much the same, so the thickness costs the planner little. The defect the programme has
measured is different: the map is **weakly used**. A GT map injected into the BEV was inert, and the link is a zero-init 576-parameter
projection. That is what R10-BEV and P1 (R10-WPS, landed 096d3ea4) target. **The map was not wrong; it was barely read.**

## 2. Why the markings are thick: half of it is in the labels, by design

**MEASURED from source.** `map_banded.py:75`, `THIN_RADIUS_CELLS = 2`: every lane and edge line is **dilated to 0.5 m at 10 cm**
(`dilate_thin`, :228), then max-pooled onto each band. The docstring at :331 says they *"stay >= 0.5 m wide at every band"*. Painted
lines are about 0.10-0.15 m wide (ESTIMATED from common road standards, not measured here). So the target itself is about 3-5x the
paint, chosen so a thin line survives the 0.5 m far grid and gives focal + Dice a learnable target.

The head then adds its own width at range (`marking_width_solid.json`; median run width across a row, pred vs GT):

| band | ep60 pred / GT | ep60 area ratio pred/GT | ep103 pred / GT | ep103 area ratio |
|---|---|---|---|---|
| near 0-20 m @ 0.10 m | 0.93 / 0.67 m | 1.98 | 0.50 / 0.50 m | 6.05 |
| mid 20-40 m @ 0.25 m | **1.42 / 0.67 m** | 2.82 | 0.75 / 0.50 m | 22.1 |
| far 40-100 m @ 0.50 m | **3.75 / 0.75 m** | 4.05 | 1.00 / 0.50 m | 20.9 |

This matches the PI's reading: thicker, worst at mid and far. HYPOTHESIS for the extra width at range: soft Dice rewards overlap, so
when the lateral position is uncertain, a wide band scores better than a thin one in the wrong place.

## 3. "Always solid"

Row coverage = share of rows (|y| <= 6 m) holding any marking. It is a crude measure: several staggered dashed lines can fill every row.

| band | ep60 pred / GT | ep103 pred / GT |
|---|---|---|
| near | 0.975 / 0.929 | **0.414 / 0.083** |
| mid | 0.913 / 0.978 | **0.676 / 0.044** |
| far | 0.164 / 0.175 | **0.880 / 0.086** |

* On ep60 the labels are as "solid" as the prediction, so the head copied its label.
* On ep103 the head draws continuous lines in rows where the label has almost none. The predicted marking cells there sit a median
  **3.0 / 5.5 / 4.5 m** (near / mid / far) from the nearest GT marking (`marking_offset_snap.json`), so these are not displaced lines
  but lines **where the label has none**.
  ⚠ OPEN: either the head paints a lane prior, or the SAM3 labels miss markings on this clip. Its GT has very few markings. Settling it
  needs a look at the camera frames, not this metric.
* **The label vocabulary has no dashed/solid distinction at all** (code 2 = "lane / road line"). The map cannot tell the planner
  "crossable vs not" whatever its quality. That is a label-ontology gap, not a rendering one.

## 4. Can the head's own offsets thin the lines without retraining? Partly

The head predicts `lane_ox / lane_oy` (metres, cell centre to the nearest line position, L1 within 2 m). Moving each predicted cell by
its offset ("snap"), `marking_offset_snap.json`, ep60:

| band | run width raw -> snap | within 0.5 m of GT, raw -> snap | median offset |
|---|---|---|---|
| near | 0.93 -> **0.53 m** | 75.3 % -> 79.9 % | 0.07 m |
| mid | 1.42 -> **0.81 m** | 43.5 % -> 50.4 % | 0.16 m |
| far | 3.25 -> 2.75 m | 30.1 % -> 33.0 % | 0.10 m |

(The far "raw" here is 3.25 m, not 3.75 m, because this script does not also mask on GT-observed cells.)

Snapping roughly halves the near and mid thickness at no cost, so the renderer should use it. It does not fix the far range. The
offsets are small (0.07-0.16 m), which means the head is not confident where the line is at range.

## 5. What follows (refcv10)

1. **No retro-fix of refcv9 is needed for the map input.** The planner-side lever stays R10-BEV + P1 (supervise what the plan reads).
2. Map head, candidate levers (not yet pre-registered):
   * a. Thinner near-band targets: `THIN_RADIUS_CELLS` 2 -> 1, i.e. 0.3 m.
   * b. Make the offset channels decide the line position (render and `planes_from_banded`).
   * c. A per-band calibration read of p(lane).
   * d. A dashed/solid label, if the label source can supply one.
   * a-c are 0-GPU to prepare. d needs a label probe first.
3. P8 (map temporal consistency) is **dropped** (PI 12-06: the v3 map no longer jumps).
