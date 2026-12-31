# P5_HEAD_SPEC - refcv10 P5 part 2 (tip 0f0e9452, 2026-12-06)

## VERDICT (read this first)
**The separate binary static-obstacle head adds nothing the programme does not already supervise. Part 2 implementation was NOT built (STOP rule of the brief).**
Evidence is code at tip, traced below. Escalation to the Master Mind / PI: the P5 lever is already supplied twice, by R10-BEV (dense) and R10-WPS (per-waypoint, scorer-adjacent). Decision needed: close P5 as "subsumed", or name a P5 arm that is explicitly NOT R10-BEV and not R10-WPS (see "What could still be new").

## 1. How agent-slot / box3d predictions are supervised and where they reach the planner
| hop | what | file:line (tip) |
|---|---|---|
| labels | join rows -> padded target block `agent_box/yaw/cls/valid/label` (3 classes via `nt_common.CLASS_MAP`, statics dropped) | `refc_v3_train.py:4164-4199` (`_agent_item`, `targets_from_join`); `nt_joins.py:139-147` (KIT) drop at `C.CLASS_MAP.get` |
| agent head loss | `--w-agent`, DETR set loss on `out["agent_slots"]` | `refc_v3_train.py:6600-6660` -> `_refc_agents.agent_losses` |
| box3d loss | `--w-box3d`, set loss on `_pout["box_slots"]` (perception branch decoder, stride-16 tokens) | `refc_v3_train.py:7105-7135`; slots made at `refcv6_perception_branch.py:708-725` |
| slot width | class vocabulary = `bev_raster.ALL_CLASSES` (10 dynamic), digests `agent_cls_weights_*.json` | `agent_slots.py:163,283-320,397` (PI: unchanged) |
| to the planner | ONLY box3d slots, top-32 -> `BoxTokens` behind a zero-init gate (`--r9-plan-box-tokens`); source is box3d slots, NOT the agent head | `plan_wires_r9.py:12-14`; `plan_wires_flag.py:95`; `refc.py:5163-5165`; flag `refc_v3_train.py:14058` |
| to the candidate scorer | the learned scorer / `bev_wp` reads the pooled planner BEV `out["perception"]["bev_feats"]` at each candidate's waypoints | `refc.py:1601,1629-1630,4927-4943` |
| NC oracle (r7 scorer) | NC/TTC TARGET built from GT future agent boxes (`r7_agent_fut`, 3 classes) - a label path, not a prediction path | `refc_v3_train.py:4094-4165`, `10806-10807` |

So a new binary static head could reach the scorer only (a) through the trunk gradient it sends into the shared features, or (b) by being turned into tokens (the 11th-class / box-token route the PI ruled out). Option (a) is the mechanism R10-BEV already uses.

## 2. What already supervises statics, on the same features
* **R10-BEV** (`tanitad/refs/refcv10_bevsem.py`, labels `refcv10_bevsem_labels.py:14,46,CLASS_SPEC[4]`): class 4 `static_object` = `czone_sign, barrier, traffic_cone, generic_object` - EXACTLY P5's four classes, `generic_object` included, from the same OpenScene annotations at t0, rasterised as oriented boxes at 0.25 m on the planner frame (x 0..60 m, y +-16 m). Head reads `out["perception"]["bev_feats"]` (the tensor `bev_wp` samples), NOT detached, so CE reaches the BEV projection, lift and trunk (`refcv10_bevsem.py` docstring, `loss_term`). Dense per-cell CE is a strict refinement of any binary "static present" target.
* **R10-WPS** (`refcv10_wps_labels.py:15-23`): per planner waypoint, `occupied` and clipped `distance` to the nearest box over ALL 7 annotated classes (the PDM object set; the file cites P5's audit as the reason statics count), at the waypoint's own time, 8 future frames. This is the scorer-adjacent quantity (NC proxy) P5 wanted, already labelled including statics.
* Both are separate arms from R10-SCR (`refc_v3_train.py:11453`, `:956`), so statics supervision is an existing, planned lever with an attributable arm.

## 3. What a P5 head would specify (for the record), and why it is redundant
Head: 1x1/3x3 conv on `bev_feats` -> 1 logit per 0.5 m cell (or 0.25 m), BCE vs "cell centre inside a static box", ~(96*64*9+64)=55k params if mirrored on R10-BEV's conv; target from the join's `static_obstacle` rows (`cx, cy, yaw, l, w`) via `nt_static_remap.class_map(include_static=True)`. This equals R10-BEV `static_object == 4` (binary collapse of its softmax channel). Placed on `box_slots` memory (stride-16 camera tokens) instead, it supervises the same objects in image space through the same trunk; no new label information exists.
* label information added over R10-BEV: none (same annotations, same frame, same 4 classes, same time).
* only differences: binary vs 7-way softmax (no new signal), and independence from `--map-hires on` / `map_hires_pool` / the nuPlan map needed by R10-BEV (an engineering convenience, not a capability).
* attribution: an arm with both P5 and R10-BEV puts the same objects on the same features twice (a confounded lever, the `--v2` conflation class); an arm with P5 and not R10-BEV is a strictly weaker R10-BEV.
* ceiling (P5_DESIGN, MEASURED): GT path within 2 m of a static in 2.8 % of tokens, within 1 m in 2; static hit costs NC 0.5.

## 4. What could still be new (not built; PI/MM decision)
1. A static-aware **NC/TTC oracle target**: the r7 scorer target (`r7_agent_fut`, `refc_v3_train.py:4094`) is built from the 3-class join, so NC labels ignore statics while PDM does not. That changes a LABEL for the existing scorer, not a head. If wanted, it is the one P5-shaped lever with a distinct path; R10-SCR (online PDM labels) already scores statics through PDM itself.
2. Otherwise close P5 as subsumed by R10-BEV class 4 + R10-WPS `occupied/distance`, and judge the effect inside those arms by slicing NC on the 2 m-corridor token subset (341 navtest tokens) against the same arm's replicate.

Nothing in `stack/` was changed; nothing was added to the gate. No GPU, no build, no join run.
