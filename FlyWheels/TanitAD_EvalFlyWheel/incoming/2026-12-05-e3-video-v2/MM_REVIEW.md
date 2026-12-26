# MM review of the E3 video v2 analysis (MM 4a3d05, 2026-12-05)

Reviewed: `ANALYSIS.md` (Sonnet video agent) against its scripts, two stills, and two MM re-measurements. Every number below has tier **T0** (open loop on logged frames, E3 K2DC02 EMA 73,280). None of them is driving performance.

## 1. Remark 5 (boxes): the head is weak in two separate ways, and the reel's threshold hid even what it finds

The agent wrote "the head finds almost nothing". That is true at the gate the reel uses, but the gate is the cause of most of it. MEASURED by the MM, `analysis/box_gate_sweep.py` -> `analysis/box_gate_sweep.json`:
* Scope: the same 8 reel episodes, 262 frames, and the agent's matching (centre within 2 m).
* NMS: the shipped centre NMS (2.5 m) with a p_floor of 0.005, then the post-NMS gate swept.

| post-NMS gate | recall @ 2 m, visible front (590 GT) | FP / frame | recall @ 2 m, range_all (2,039 GT) | FP / frame |
|---|---|---|---|---|
| 0.2165 (refcv8-fitted, used by the reel) | 0.075 | 2.4 | 0.028 | 3.5 |
| 0.10 | 0.214 | 14.2 | 0.101 | 20.6 |
| 0.05 | 0.424 | 33.4 | 0.221 | 48.7 |
| 0.01 | 0.503 | 56.3 | 0.314 | 88.8 |

* **Weakness 1, localisation:** even at p >= 0.01, half of the visible front objects have no box within 2 m.
* **Weakness 2, ranking:** the presence score barely separates real boxes from false ones. Presence p of NMS-kept slots matched to a GT object, q10 / q50 / q90: **0.039 / 0.085 / 0.235**. Unmatched slots: **0.018 / 0.057 / 0.162** (315 matched vs 15,315 unmatched slots, visible front). So every gate trades recall for clutter, and no gate gives a clean picture.
* **The gate was fitted on refcv8 step 48,852** (`refcv8_det_nms_train.json`). E3's presence scale is lower. That is why the reel showed so few boxes.
* For context, the E3 read on all eval139 windows gives **BOX-1 AP@2 m 0.394 vs bar 0.45, and 2.09 boxes per object** (`e3/e3diag/DIAGNOSIS.md` line 138, INHERITED from the E3 verdict). AP integrates over all thresholds, so it does not contradict the table above.

**Consequence for refcv10:** this is the same finding as `PERCEPTION_REFCV10.md`, now seen by eye. The box slots are trained (about 36 % of trunk updates, refcv7, INHERITED), are not read by the planner, and are not good. P4 (drop or wire the slots, cap the perception share) and P1 / P3 (agent knowledge at the waypoints, with velocity) are the levers. A new box head is not.

## 2. Remark 1 (GT map range): a correction to the MM's earlier statement

* Earlier I told the PI that the GT map was lifted onto LiDAR ground. **That was wrong.** The GT file's own provenance reads `"ground": "ego path (no LiDAR)"` (ANALYSIS.md, Remark 1, file `00213e99adca`).
* The range limit follows from that. Coverage ends before 40 m in 2.1 % of eval frames (0.004 % before 20 m), and every such frame has less than 40 m of logged ego path left, i.e. a clip end.
* Unseen cells are masked in the loss, not trained as negatives (`map_head_hires.py:1166`, `map_banded.py:401-403`). So training is sound for 0-40 m.
* Open: the TRAIN check was a 61-of-4,509 sample (HANDOFF step 4).

## 3. Remark 4 (resolution): the fine head exists and the planner does not read it

* E3 trains a banded map head at 0.1 m (0-20 m), 0.25 m (20-40 m) and 0.5 m (40-100 m) with `w_map_hires 25`.
* The planner reads only `map_chan_1m`, a 1 m, 5-channel side output, through a 576-parameter, zero-init, detached projection (config `plan_wires.map_channels`).
* So the sharp map the PI wants to see exists in the model, but it is neither drawn in the reel nor read by the plan.
* E3 read for context (INHERITED, `DIAGNOSIS.md` line 139): MAP-2 5-20 m 0.707 / 0.698 vs bar 0.90; lane tIoU 0.379.
* Drawing the fine head needs a CPU re-forward (HANDOFF steps 1-2).

## 4. Remark 6 (traffic light): accepted as written, and the lever goes into refcv10

* The agent's mechanism is MEASURED and matches the MM's own ep103 table (`e3video_work/analysis/ep103_tl_table.txt`).
* At standstill the lon head separates GT HOLD from GT ACCELERATE at AUROC 0.33, while the same model's TL_RED goal sigmoid reaches 0.84.
* No light input reaches the lon head (`refc_v3.py:1989-2020`). The lever is P7 in `PERCEPTION_REFCV10.md`.

## 5. Not verified by the MM

* The warp test (remark 2) and the map-coverage scripts (remark 1) were read, not re-run.
* The class-confusion counts were not re-run.
* The stills were checked for ep102 only: 15 GT boxes and no predicted box at the reel gate, which matches max p 0.155 in that window.
