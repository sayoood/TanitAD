# R10-WPS `drv` vs PDM's drivable-area test: parity read

Date 2026-12-06. CPU only, one process, nice 19, shared A5000 pod. Store `r10_wps_navtrain.zip` (md5 ceb7b71e..., verified by re-hash), schema `tanitad.r10_wps/1`.

## 1. Comparison rules (WRITTEN BEFORE the full run)

Honesty note on order: two short smoke runs (55 and 28 tokens, subsets of the sample below) were run to time the script and debug it, and I read their numbers. The rules below
were fixed after those and before the full-sample run; the one thing the smoke runs changed is the addition of the non-gated diagnostics in (4). No threshold was set from them.

**Sample.** NOT the 2,089 pilot cache tokens: they share 0 tokens and 0 logs with the store (section 2). Instead 2,089 store tokens, drawn with a fixed seed (20261206) from the
store's 99,400 tokens / 1,154 logs: logs shuffled, up to 14 tokens per log, until 2,089.

**PDM object.** `PDMDrivableMap.from_simulation(map_api, ego_state, 100)` on the token's log + nuPlan map: the exact call the NAVSIM metric cache makes
(`metric_cache_processor.py:46,60` map_radius = 100 -> `pdm_closed_planner.py:76`), with the ego state built as `navsim_scenario.py:163-179` builds `initial_ego_state`
(Pacifica parameters, rear-axle pose = the t0 frame's `ego_pose`). Control (e) checks this against real cache pkls.

**Predicate.** shapely `contains` (boundary excluded) via `points_in_polygons`, OR-ed over the polygons of types {ROADBLOCK, INTERSECTION, DRIVABLE_AREA, CARPARK_AREA}
(`pdm_scorer.py:248-256`); off-road = not in any of them (`:286`), DAC = 0 if any step is off-road (`:356-358`). Store side = the `drv` bit of the cell containing the point.

**Layer claim (design claim "drv = PDM's layers").** Read from source: `pdm_occupancy_map.py:130-186`. PDM fetches ROADBLOCK, ROADBLOCK_CONNECTOR, INTERSECTION, CARPARK_AREA objects but stores
only (1) ROADBLOCK polygons (type ROADBLOCK), (2) the LANE / LANE_CONNECTOR interior edges of both roadblock kinds (types LANE, LANE_CONNECTOR) and (3) INTERSECTION and CARPARK_AREA polygons.
ROADBLOCK_CONNECTOR polygons themselves are NOT stored, and the DAC index set above does not include LANE / LANE_CONNECTOR. The store (`build_r10_wps_labels.py:49-54`) unions
all four layers' polygons (incl. ROADBLOCK_CONNECTOR). So the claim is tested, not assumed; disagreement attribution (below) reports store-only cells lying in cached LANE / LANE_CONNECTOR polygons.

**Pose / cells.** Cell (i,j) centre in the t0 rear-axle frame = ((i+.5)*0.25, -16+(j+.5)*0.25), x forward, y left (`bev_raster.BEVGrid._cell_centers`, `FrameSpec`). Global = pose + R(heading) * cell.

**Comparable region.** PDM's map holds polygons intersecting a 100 m circle around the ego CENTRE. A cell within 100 m of the centre is fully comparable. Rule: comparable = distance(cell centre, ego centre) <= 100 m; the rest are excluded and counted (the frame's far corner is ~63.6 m away, so 0 are expected; reported anyway).

**Disagreement classes.** For each comparable cell with store != PDM: distance from the cell centre to the boundary of the UNION of PDM's drivable polygons:
`<0.25 m` (one cell: raster edge), `0.25-0.5 m` (edge, truncation slack), `>0.5 m` (a real label difference). Store-only >0.5 m cells are attributed to: inside a cached LANE/LANE_CONNECTOR polygon,
inside a polygon hole (the store rasterises exteriors only; build reports 355 polygons with holes ignored), or other.

**Point sets** (tested with PDM's own `points_in_polygons`; in-grid and in-radius only, the rest counted).
(2a) the human's future rear-axle positions at 0.5, 1, 1.5, 2, 3, 4 s = log frames t0+k (k = 1,2,3,4,6,8) = the store's labelled slots, plus the t0 pose as a sanity row.
(2b) synthetic fan: rays -40..+40 deg in 10 deg steps (9) x radii 5..45 m in 5 m steps from the rear axle, in-frame points only.
NOTE: DAC tests the four ego-box corners; a point test is the analogue of the per-waypoint label, not DAC.

**Controls (must read as stated, else the measurement is INVALID).**
(a) store frame rotated 90 deg (cells placed with heading+pi/2; every 10th token): agreement must fall >= 0.15 absolute below the same tokens' baseline.
(b) store shifted 1 cell along x: pooled agreement must drop, and the >0.5 m disagreement count (every 10th token, distances re-measured) must change <= 5 % relative.
(c) identity: on the first 5 tokens my bbox-prefiltered `contains_xy` mask and PDM's own `points_in_polygons` mask must be exactly equal, and the per-token routine run twice must reproduce itself exactly.
(d) reported, not gated: y-mirror of the store (left/right swap).
(e) the map built here must equal the map inside real cache pkls (tokens, types, geometries; pilot cache, up to 20 tokens), and a radius-50 build must NOT (tests the radius claim).

**(4) Non-gated diagnostics** (added after the smoke runs, to characterise an edge bias): agreement of the store under the 9 one-cell shifts and under a 4-neighbour erosion.

**Verdict rule.** A = pooled agreement over comparable cells, R = (>0.5 m disagreements) / comparable cells, H = agreement on the human future points (2a, slots 0.5-4 s).
* PASS    : A >= 0.990 AND R <= 0.001 AND H >= 0.995 AND all gated controls as stated.
* PARTIAL : not PASS, but A >= 0.970 and H >= 0.980 (usable as a proxy; the disagreement class is named).
* FAIL    : otherwise.   INVALID: any gated control not as stated (no verdict).
Per-token distribution (min, p5, median, mean) is reported, not gated.

## 2. What was found about the inputs (before any agreement number)

* **The 2,089 pilot metric-cache tokens do not overlap the store.** 0 of 2,089 tokens are in the store's 99,400, and the pilot's 30 logs are 0 of the table's 1,154 logs (MEASURED: set intersection on `token_table_nt.json` and the cache directory names). The store holds the trainer's corpus; the pilot cache was cut from other logs. n = 0 on the task as written.
  The full batched cache (`metric_cache_navtrain*`) does hold some store tokens, but it is a running job on the do-not-touch list, so I did not open it.
* **Substitute (stated deviation).** The cache's drivable map is built by `PDMDrivableMap.from_simulation(map_api, ego_state, 100)`, so I built that same object from the NAVSIM log and the nuPlan map for 2,089 store tokens.
  **Control (e) shows it is identical to the real cache object**: on 20 real pilot cache pkls the rebuilt map equals the cached one (tokens, types, geometries) 20/20 at radius 100 and 0/20 at radius 50; all 20 cached maps hold polygons farther than 50 m from the ego centre; the rear-axle pose is equal 20/20.
* **Radius.** The cached map is radius 100 around the ego centre (not the 50 that is `from_simulation`'s default). The frame's far corner is ~63.6 m away, so every one of the 30,720 cells per token is comparable (0 excluded).
* **The cache's `trajectory` is the PDM-Closed planner's output, not the human path** (`metric_cache_processor.py:227-231`). So the human future positions come from the log frames, not from the cache.
* **Layer claim in DESIGN sec. 2 is only partly right.** `pdm_occupancy_map.py:134-139` does list the four layers, but only ROADBLOCK, INTERSECTION, CARPARK_AREA polygons (plus LANE/LANE_CONNECTOR interior edges) are stored (`:159-186`), and the DAC index set (`pdm_scorer.py:251-257`) counts ROADBLOCK, INTERSECTION, DRIVABLE_AREA, CARPARK_AREA only. ROADBLOCK_CONNECTOR polygons are fetched but never counted. The store unions all four. Confirmed in the real cache pkls (types present: 0, 1, 11, 15, 17; never 18).

## 3. Results (MEASURED; `pdm_parity.json`, 2,089 tokens in 157 logs, seed 20261206, wall 228 s; a second full run reproduced the same pooled counts exactly)

Pose: rear axle (`ego_pose`), same as the store build. Predicate: PDM's `points_in_polygons` over the DAC drivable set.

| quantity | value |
|---|---|
| comparable cells | 64,174,080 of 64,174,080 (0 excluded) |
| pooled agreement A | **0.99059** |
| confusion [both drivable, store-only, PDM-only, neither] | 35,146,506 / 598,668 / 5,148 / 28,423,758 |
| per-token agreement min / p5 / median / mean | 0.9677 / 0.9829 / 0.9911 / 0.9906 |
| all disagreements | 603,816 = 0.941 % of cells; 99.1 % are store-only (the store over-claims drivable) |
| by distance to the PDM boundary: <0.25 m / 0.25-0.5 m / >0.5 m | 581,040 / 13,660 / **9,116** |
| >0.5 m rate R | **1.42e-4** of cells (146 of 2,089 tokens, 7.0 %, have any) |
| human future points 0.5 / 1 / 1.5 / 2 / 3 / 4 s (and t0) | agreement **1.0000** at every slot: 2,060 / 2,078 / 2,086 / 2,089 / 2,089 / 2,057 points (and 2,089), 0 disagreements; in-grid only (out of the frame: 29 / 11 / 3 / 0 / 0 / 32) |
| H (pooled over the six slots) | **1.0000** (12,459 points) |
| synthetic fan (9 rays x 9 radii, in-frame) | 0.98853 of 135,785 points: store-only 1,495, PDM-only 63 |

**What the 9,116 real (>0.5 m) differences are.** All store-only. Attribution: 7,742 lie inside a ROADBLOCK_CONNECTOR polygon (post-hoc check, added after the first run, using the map API), 475 inside a cached LANE/LANE_CONNECTOR polygon, 0 in a polygon hole, 899 in none of these (UNEXPLAINED; 0.0014 % of cells).
So ~85-90 % of the real differences are the layer-set difference found in section 2: the store counts connector roadblocks and DAC does not. Holes cost nothing measurable here (0 cells).

**The edge bias.** 96 % of all disagreements are within one cell (0.25 m) of the PDM boundary and are store-only: the store's mask is slightly fatter than PDM's polygons (R10-BEV's `cv2.fillPoly` + truncation convention). Diagnostics (not gated): agreement of the store itself 0.99059; eroded by a 4-neighbour 0.99119; the eight one-cell shifts 0.9814-0.9892. So no sub-cell shift fixes it, erosion helps only a little (it is edge rounding, not a displaced frame).

**Controls.**

| control | rule | result | as stated? |
|---|---|---|---|
| (a) rotate 90 deg, 209 tokens | agreement falls >= 0.15 | 0.5373 vs baseline 0.9904 on the same tokens (fall 0.453) | yes |
| (c) identity, 5 tokens | my mask == PDM's `points_in_polygons`, and a rerun reproduces | exactly equal (30,720 cells each) | yes |
| (e) map equals real cache | rebuilt == cached at r100, != at r50 | 20/20 and 0/20 | yes |
| (d) y-mirror (not gated) | lower | 0.5999 | n/a |
| (b) shift 1 cell, 209 tokens | agreement drops; >0.5 m count changes <= 5 % relative | agreement 0.99059 -> 0.98917 (drops); **>0.5 m count 669 -> 769 (+14.9 %)** | **NO** |

**Control (b) failed the bound I wrote.** My bound was derived wrongly: I argued a shift only creates new disagreements within 0.25 m of a PDM boundary, but a shift also MOVES existing edge disagreements by 0.25 m, and one at 0.3-0.5 m can cross to >0.5 m.
The correct bound (post-hoc, derived after seeing the number, so it is NOT a pre-registered pass) is: new >0.5 m count <= baseline count of disagreements >0.25 m = 669 + 1,230 = 1,899; the observed 769 is inside it, and the 0.25-0.5 m bucket rose 1,230 -> 6,377 as expected. I report the failure as written.

## 4. Verdict, under the rule written in section 1

**INVALID as written** (gated control (b) did not read as stated). I will not convert that into a PASS.
For the record, every gated QUANTITY clears the PASS thresholds: A = 0.99059 (>= 0.990, margin 0.0006), R = 1.42e-4 (<= 0.001), H = 1.0000 (>= 0.995), and controls (a), (c), (e) read as stated; (b) passes only under the post-hoc bound.
**Decision needed from the Master Mind:** accept the corrected bound for (b) (then the label is PASS on these thresholds), or re-run with a pre-registered corrected bound. The numbers will not change.

What the result means for the label: the drivable label matches PDM's drivable-area test at the cell level (99.06 %) and exactly on the human path, but it is **not the same predicate**: it adds ROADBLOCK_CONNECTOR area that DAC scores as off-road (~0.014 % of cells, 7 % of tokens) and it is ~one cell fat at every edge (0.94 % of cells). A head trained on it will call a waypoint on an edge or in a connector-only area drivable where DAC says 0.

## 5. What this does NOT show

* Not DAC itself: DAC tests the four ego-box corners at every proposal step (`pdm_scorer.py:286`); this is a point/cell predicate, the analogue of the per-waypoint label.
* Not the pilot cache and not the full 99,400: a 2,089-token seeded sample (157 logs), PDM map rebuilt from the log (identical to the cache object on 20 real pkls, but those 20 were pilot-cache tokens, not sample tokens).
* The 899 unexplained cells (0.0014 %) are UNVERIFIED as to cause.
* Nothing about the occupancy / distance labels, nor any training or planner effect. NAVSIM v1.1 devkit and nuPlan maps v1.0 only. Peak RSS was not measured (single process, nice 19).
* Whether a ROADBLOCK_CONNECTOR-free store (to match DAC) or the current one is better for the planner is a design decision, not measured here.

## 6. Reproduce

Pod, folder `/workspace/r8ns/navtrain_full/wps_parity/`; `PYTHONPATH` = `wps/tree/stack`, `wps/tree/stack/scripts`, `navsim-thor/src/navsim-v11`, `navsim-thor/src/nuplan-devkit`; `python pdm_parity.py --out pdm_parity.json` (~4 min, md5 of the store is re-hashed unless `--skip-md5`). `pdm_parity_run1.json` is the first full run (identical pooled counts; it lacks only the post-hoc connector split). `run_log_tail.txt` is the log tail.
