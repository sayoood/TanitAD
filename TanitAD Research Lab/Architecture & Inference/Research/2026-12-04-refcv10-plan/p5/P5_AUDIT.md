# P5 AUDIT — NAVSIM labels that count static obstacles (refcv10 plan item P5, part 1)

Tip 39718a2a9b93f7d549362c959550ac019a0f9cad. Evidence classes: MEASURED (this audit, file:line read from the tip or the pod) · INHERITED (the plan's wording).
Paths: `KIT` = `TanitAD Research Lab/Architecture & Inference/Research/2026-10-21-nt-decide/build/trainer/code/` (NOT under `stack/`; the plan's "`stack/.../nt_common.py`" is this kit).
`DK` = pod `/workspace/navsim-thor/src/navsim-v11/navsim` (NAVSIM v1.1 devkit), `NP` = pod `/workspace/navsim-thor/src/nuplan-devkit/nuplan`.

## 1. The mapping, exactly

| hop | file:line | what |
|---|---|---|
| declared map | `KIT/nt_common.py:59-61` | `CLASS_MAP = {"vehicle":"automobile","pedestrian":"person","bicycle":"rider"}`; `IGNORED_CLASSES = ("generic_object","traffic_cone","barrier","czone_sign")` |
| reader 1: FOLLOW / lead evidence | `KIT/nt_labels.py:73-96` (`lead_agents_of_frame`; the `CLASS_MAP.get` at :92) | every class not in the map is `continue`d; output rows `{cx,cy,l,cls}` feed `BV.lead_for_frame` (`nt_labels.py:116`) |
| reader 2: agent / 3-D / VIS-1 join | `KIT/nt_joins.py:139` (`agents_of_frame`, census `dropped_class` at :140-141; doc at :13-15 "truck/bus/trailer get no positives") | the trainer's `--agent-join`, `--join3d`, VIS-1 rows are all built from this one function |
| agent-slot class vocabulary | `stack/tanitad/models/agent_slots.py:50,148,163` = `bev_raster.ALL_CLASSES` (`stack/tanitad/data/bev_raster.py:93-94`, 10 classes, "all dynamic agents") | there is NO slot class for a static obstacle: a `static_obstacle` row cannot be represented without extending that vocabulary |
| (side) other readers of `gt_names` | `rig6.py` road plane (vehicle only), `hc40_lib.py:43` (raises on any name not in its `L.CLS`), `a3_slots.py:216` | not label consumers for training; listed so nobody greps this again |

NAVSIM itself carries all 7 classes: `DK/planning/scenario_builder/navsim_scenario_utils.py:22-30` (`tracked_object_types`: vehicle, pedestrian, bicycle, traffic_cone, barrier, czone_sign, generic_object, ego).

## 2. Who sees static classes today

| consumer | sees statics? | file:line |
|---|---|---|
| agent slots / agent join / box3d / VIS-1 (`nt_joins`) | **NO** (3 classes) | `nt_joins.py:139`, vocab `agent_slots.py:163` |
| FOLLOW / lead label (`nt_labels`) | **NO** | `nt_labels.py:92` |
| R10-BEV semantic labels | **YES** — class 4 `static_object` = czone_sign+barrier+traffic_cone+generic_object | `stack/tanitad/refs/refcv10_bevsem_labels.py:44,54` |
| R10-WPS label store (`occupied`, `distance` per waypoint) | **YES** — all 7 kept, class code stored, "P5's audit is why static obstacles count" | `stack/tanitad/refs/refcv10_wps_labels.py:15,51,170-176` |
| R10-LIGHT (P7(d), red-light store) | n/a — it is a traffic-light label store, not an obstacle label (`build_r10_light_labels.py:2`); it does not read `gt_names`. P7(d) has no static-class dependency. | `stack/scripts/build_r10_light_labels.py:2` |
| PDM scorer / metric cache (the thing being scored) | **YES** — all 7 | §3 |

So the claim "static obstacles are never positives" is **TRUE for the agent-slot/agent-join/box3d/lead labels and FALSE for R10-BEV and R10-WPS**, which already carry them. P5's gap is the agent-level supervision (slots, box3d, lead).

## 3. How PDM scoring (NAVSIM v1.1) treats static objects — the plan's claim, checked

* Detections become `Agent` for `AGENT_TYPES` and `StaticObject` otherwise: `DK/planning/metric_caching/metric_cache_processor.py:176-195`; `NP/common/actor_state/tracked_objects_types.py:53-65` (`AGENT_TYPES` = vehicle, pedestrian, bicycle, ego; `STATIC_OBJECT_TYPES` = czone_sign, barrier, traffic_cone, generic_object).
* They go into the PDM observation as static polygons (`DK/planning/simulation/planner/pdm_planner/observation/pdm_observation.py:130-186`), the 50 nearest (`pdm_object_manager.py:19` `MAX_STATIC_OBJECTS = 50`).
* **NC (no at-fault collision):** `pdm_scorer.py:293-349`. Any intersecting object goes through `get_collision_type`; at-fault front / stopped-track collisions (or lateral while off-lane) set the score to `0.0` for `AGENT_TYPES` and **`0.5` for static objects** (`pdm_scorer.py:340`). So a static hit is a HALF penalty on a multiplicative metric, an agent hit is a full zero.
* **DAC (drivable area compliance):** `pdm_scorer.py:351-358` — `0.0` iff the ego polygon has a corner outside the drivable-area polygons (`:284-286`). **Static objects do not enter DAC at all.** The plan's "NAVSIM's PDM score penalises hitting them: NC and DAC" is half right: NC yes (0.5), DAC only INDIRECTLY (a planner that swerves around a cone and leaves the road loses DAC; a planner that ignores the cone loses NC 0.5).

## 4. Counts (MEASURED on the shared A5000 pod, CPU only, nice 19, one process)

`p5_class_counts.json` (script `p5_count.py`; pod `/workspace/p5static/{p5_count.py,navtest_counts.json,navtrain50_counts.json}`). Tables in section 5.

## 5. Reading of the counts

Sets: **navtest** = the 12,146 official navtest tokens (`navtest_inputs.json.gz`, 147 OpenScene logs, all read, 0 skipped); **navtrain sample** = 50 logs, evenly strided over the 785 navtrain logs that were COMPLETE (mtime > 5 min) and in the `navtrain.yaml` log list at 2026-12-06 (787 files listed, the copy still running), 4,340 navtrain-yaml tokens in them (0 skipped). Unknown class names: none (all 7 present, nothing else). Control: GT future from the logs' ego poses vs `human_future_poses` in the inputs file, max abs difference 0.110 m over all 12,146 tokens (poses frame-to-frame, not a bug; the same GT clock).
Definitions (script docstring): *ahead* = box centre in x 0..30 m, |y| <= 10 m at t0 (t0 ego frame, x forward, ego-footprint centres dropped as `is_ego_footprint`); *path* = GT ego path origin -> poses of frames k = 1..8 (0.5 s each, 4 s), box at t0.

### navtest (12,146 tokens)
| class | annotated (all frames) | objects at t0 | objects ahead | tokens ahead 30x10 | tokens path <= 1 m | tokens path <= 2 m |
|---|---|---|---|---|---|---|
| vehicle | 1,552,341 | 221,410 | 28,394 | 8,318 | 2,017 | 3,079 |
| pedestrian | 1,064,790 | 138,770 | 10,947 | 3,729 | 19 | 91 |
| bicycle | 15,833 | 2,429 | 352 | 320 | 21 | 62 |
| **czone_sign** | 9,784 | 1,856 | 263 | 260 | 1 | 12 |
| **barrier** | 110,507 | 19,839 | 2,716 | 722 | 0 | 30 |
| **traffic_cone** | 378,507 | 64,488 | 7,176 | 2,352 | 1 | 221 |
| **generic_object** | 1,738,139 | 216,741 | 23,769 | 4,127 | 0 | 121 |
| any of the 3 current | | | | 9,067 (74.65 %) | 2,042 | 3,182 |
| any of the 4 static | | | | 5,855 (48.2 %) | 2 | 341 |
| any of 7 | | | | 10,143 (83.51 %) | 2,044 | 3,394 |
| static with NO current class | | | | 1,076 (8.86 %) | 2 | 212 |

### navtrain sample (50 logs, 4,340 tokens)
| class | annotated (all frames) | objects at t0 | objects ahead | tokens ahead | path <= 1 m | path <= 2 m |
|---|---|---|---|---|---|---|
| vehicle | 632,629 | 91,355 | 9,357 | 2,898 | 482 | 787 |
| pedestrian | 508,298 | 70,980 | 7,337 | 1,420 | 6 | 27 |
| bicycle | 4,283 | 602 | 78 | 78 | 0 | 0 |
| czone_sign | 5,402 | 943 | 157 | 138 | 0 | 2 |
| barrier | 23,620 | 4,665 | 728 | 264 | 0 | 7 |
| traffic_cone | 139,151 | 28,499 | 3,579 | 1,095 | 0 | 113 |
| generic_object | 1,232,583 | 157,641 | 19,326 | 2,393 | 0 | 81 |
| any of the 3 current | | | | 3,220 (74.19 %) | 488 | 811 |
| any of 7 | | | | 3,781 (87.12 %) | 488 | 951 |
| static with NO current class | | | | 561 (12.93 %) | 0 | 140 |

(`tokens_path_timematched_1m` — ego centre within 1 m of the box AT THE SAME FRAME — reads 0 for ALL seven classes including vehicles on both sets: the human GT never overlaps anything. It is a floor control, not a signal; the file keeps it.)

### Readings (MEASURED)
1. **Statics are the MAJORITY of annotated objects**: navtest t0 objects ahead, 3 current classes 39,693 vs static 33,924 (+85 %); over all frames statics are 2.24 M of 4.87 M annotations (46 %). `generic_object` alone is 70 % of the static objects ahead, cones 21 %, barriers 8 %, construction signs 0.8 %.
2. **The GT ego path almost never meets a static object**: within 1 m of the path, 2 of 12,146 navtest tokens (0.016 %) and 0 of 4,340 on navtrain; within a 2 m corridor 341 (2.8 %) and 184 (4.2 %). The human GT avoids them; what a static label adds is a "do not go there" signal on the ~2-4 % of tokens where the path passes next to one, and on the 48 % where one is in the forward box. It is not a label that is positive on the path.
3. **Pedestrians and cyclists ALSO sit off the path** (19 and 21 tokens at 1 m); vehicles dominate (2,017). The proposition "NC-relevant objects are on the path" is mostly a vehicle statement.


## 6. What this changes about the plan

* P5 is a label change on the **agent-join / lead** side only; R10-BEV and R10-WPS need nothing (they already carry statics).
* Part 2 must decide the slot vocabulary question (§1 row 3) before any wiring: a new class slot changes the agent head's class count and the `agent_cls_weights_*.json` digests (`agent_slots.py:283-284,318-320,397`), i.e. a parity-relevant, G-DVB-relevant change.
