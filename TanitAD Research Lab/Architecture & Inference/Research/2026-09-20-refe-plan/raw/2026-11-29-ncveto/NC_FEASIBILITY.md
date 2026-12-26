# NC-veto feasibility on C1's navtest picks (descriptive, T1)

**AUTO HEADLINE (n = 12146 tokens, 136 logs):** perfect NC veto (c, control) +0.808 [+0.567, +1.061]. d: +0.756 [+0.535, +0.987] (94% of ceiling, CI 0.89 to 0.98); a: +0.264 [+0.141, +0.390] (33% of ceiling, CI 0.20 to 0.45); b: +0.184 [+0.094, +0.284] (23% of ceiling, CI 0.13 to 0.33); b2: +0.209 [+0.115, +0.314] (26% of ceiling, CI 0.16 to 0.37)

DESCRIPTIVE ONLY, CPU only, no model output used. Tier **T1** (navtest tracked harness, banked C1 table, 12,146 tokens, 136 logs). Estimator for every delta: **paired log-cluster bootstrap, 10,000 draws, seed 20260927** (`Boot` copied from `vetodiag/vetodiag.py`). It answers "another draw of logs", not "another training run" (H-ESTIM-SEED-1). Nothing here decides an adoption.

## 0. What was run (provenance)

- `nc_dump.py` (NAVSIM v1.1 venv, same `PYTHONPATH` as `trk_dump_c1.py`: `F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896`): for every navtest token it re-simulates C1's 64 proposals with the NAVSIM tracker (same call chain as the G0-TRK-C1 dump, which matched NAVSIM DAC 777,344/777,344) and runs NAVSIM's own at-fault-collision loop (copied line for line, only recording events) against six observations. `nc_analyse.py` turns the per-proposal NC masks into vetoes and bootstraps them.
- Controls built into the run: variant **c** (the metric cache's own observation) must equal the banked table's `tr.nc` on all 777,344 proposals; variant **c2** (the same GT boxes rebuilt through my observation-builder `mk_obs`) must equal **c**, which proves the builder used by d / a / b / b2 does not itself change the answer; the veto rule on **c** must reproduce the banked FILTER_ORACLE `F_nc` row (+0.808 [0.567, 1.061], 140 switched, 138 better). The auto block below reports each.
- The v1.1 metric cache holds ONLY a `PDMObservation` (GT boxes interpolated to 10 Hz over 5 s, no sensor data, no visibility). `MetricCache` fields: `file_path, trajectory, ego_state, observation, centerline, route_lane_ids, drivable_area_map` (`navsim-3e8291bf/.../metric_cache.py:20-30`). The newer `devkit` copy at `C:/Users/Admin/navsim-crun/devkit/navsim` is a different NAVSIM version (it additionally carries `current_tracked_objects` etc.); its NC loop is the same up to variable names (diff of the function bodies: renames only), but the table was produced with the F: copy, so all numbers use the F: copy.

## 1. How NAVSIM's NC is defined (from source)

All line numbers: `F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896/navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py` (devkit copy: `C:/Users/Admin/navsim-crun/devkit/navsim/.../pdm_scorer.py:363-420`, same logic).

- `_calculate_no_at_fault_collision`, lines **293-350**: for each of 41 steps (0.1 s, 0 to 4 s) the ego footprint polygon is tested `intersects` against the observation's occupancy map at that step. Skipped: red-light polygons and any track already overlapping ego at t0 (`collided_track_ids`) or already hit earlier without fault.
- Collision type from `pdm_scorer_utils.py:11-65` (`get_collision_type`), in this order: ego speed <= 0.05 m/s => `STOPPED_EGO` (never at fault); object not an `Agent` or |v| <= 0.05 => `STOPPED_TRACK`; object centre behind ego (> 150 deg) => `ACTIVE_REAR`; ego front edge touches the object => `ACTIVE_FRONT`; else `ACTIVE_LATERAL`.
- **At fault** (line ~335-346): `STOPPED_TRACK` or `ACTIVE_FRONT`, or `ACTIVE_LATERAL` while the ego is in multiple lanes or off the drivable area. Score is **0.0 for `AGENT_TYPES` (vehicle, pedestrian, bicycle) and 0.5 for static objects (cones, barriers, czone signs, generic objects)** (line 340). NC is a multiplicative term of PDMS (line 144), so 0 zeroes the whole score; 0.5 halves it.
- Consequence for the veto: the banked ceiling uses `tr.nc > 0`, i.e. it vetoes only the **agent-at-fault zeros**, not the 0.5 static-object penalties. Every checker below follows the same rule (veto iff the checker's NC == 0).
- The observation the harness scores against is the **logged future**: `metric_cache_processor.py:91-?` (`_interpolate_gt_observation`, `scenario.get_tracked_objects_at_iteration` at 2 Hz, interpolated to 10 Hz). Agents do **not react** to the ego (log replay), so a collision in this metric is the ego trajectory intersecting the recorded track of an agent that never saw the ego.

## 2. Why the register called the NC ceiling "not realisable" (and whether it assumed no forecast)

- `Project Steering/GOALS_AND_CLAIMS.md` (branch `refs/heads/agent/arch-inf-20260803`, row `H-VDAC-TRK-1`, 2026-11-28) records only: "NC +0.808 (not realisable)". The reason sits in `vetodiag/FILTER_ORACLE.md`, column "realisable?": **"NO: NC scores the logged future agents"**. That is the entire argument. (Absence probed in two places: the register row and FILTER_ORACLE.md/`filter_oracle.py` docstring, which says "NOT realisable: NC scores the logged FUTURE agents (privileged)".)
- Reading: the label "not realisable" conflates two different facts. (i) The harness's NC is computed from privileged logged future boxes. True, and it is why the ceiling is an oracle. (ii) It does not follow that a checker needs the privileged future: a vision-only checker with perception (agents at t0) plus a forecast (constant velocity or learned) is a realisable object, exactly like the drivable-area case where the PI accepted a vision-predicted drivable field in place of the HD map. The register's argument **did assume a checker without a forecast** in the sense that it treated "needs the future" as "cannot exist", never asking how much of the ceiling a forecast-based checker would reach. This study measures that.
- The earlier NC evidence is about **logit heads**, a different object: C1's own NC logit (AUC 0.763) and SAFE-HEAD heads (AUC 0.766-0.769) were eliminated as vetoes (`VETODIAG.md`, `HEADDIAG.md`); `D-REFE-PICKRULE-NC-1` found no head-only NC veto recovers. Neither tested a geometric collision check against predicted agents.

## 3. Inventory for a vision-only head (Q3)

**Labels on navtrain.** (MEASURED on the 40 HC40 pickles `F:/vdactrk_trk_hc40/navsim_logs/trainval/*.pkl`, 25,404 frames; 2 Hz frames, `timestamp` diff 0.5 s):
- every frame has `anns = {gt_boxes [n,7] (x,y,z,l,w,h,yaw), gt_names, gt_velocity_3d [n,3], instance_tokens, track_tokens}`; names seen: generic_object 1,224,072, vehicle 630,163, pedestrian 521,739, traffic_cone 120,965, barrier 25,861, czone_sign 6,058, bicycle 5,246 (box instances over the 40 logs; the "generic_object" mass is mostly non-agent clutter, which NAVSIM scores 0.5, not 0).
- every frame also lists `occ_gt_final_path` / `flow_gt_final_path` (OpenScene occupancy + flow `.npy`, e.g. `dataset/openscene-v1.0/occupancy/trainval/log-0014-scene-0002/occ_gt/000_occ_final.npy`). **UNVERIFIED whether those arrays are present on this box**: only the path strings were read; I did not find them in the locations probed (`F:/vdactrk_trk_hc40`, `E:/Projects/TanitAD/data/*` top levels), and a broad find was not completed. The boxes + velocities + track tokens (hence future tracks at 2 Hz) are present and are all that a box/occupancy head needs.
- all 8 NAVSIM cameras are in the pickle (`CAM_F0, L0, R0, L1, R1, L2, R2, B0`), so agents at any bearing are in principle observable; **visibility per box is not in the data** (no lidar-point counts used here; UNVERIFIED).
- the drivable-area label store for navtrain already follows the same pattern: `aux_label_store.py` (103,139 keys, SDF raster 160 x 128 over x in [-8,72), y in [-32,32), 0.5 m cells).

**What C1/REFe outputs today.** `refe/model.py` (mirror, `refs/heads/agent/arch-inf-20260803`) has **no agent, box, occupancy or flow output**: its heads are the trajectory head, the PDM-component score head (`score_head`, 6 logits) and the scorer decoder; `git grep -i "occupancy|agent_box|obstacle|tracked_objects"` over `refe/` hits only label/score builders (`build_scorer_targets.py`, `rl_terms_label.py`, `score_proposals.py`, `navtrain_scenarios.py`, ...), never the model. So any agent-aware check needs a **new head**.

**Can the VDAC-TRK head carry an occupancy channel?** `refe/aux_drivable_head.py` (`DrivableAuxHead`, 2,440,450 parameters): 40 x 32 learnable BEV queries (2 m cells, x in [-8,72), y in [-32,32)), 2 x `CrossBlock(256, 8)` over `visual_ctx [B,7680,256]`, per cell a mask logit and a 6 m * tanh signed distance; admissible by construction (no ego, goal, command or map). Structurally it extends to an occupancy channel by (i) a second output per BEV cell (occupancy logit per future time bin, or a per-cell occupancy-time / TTC-like field), trained with BCE against rasterised OpenScene boxes (labels from `anns`; the same `block_stats` pattern works, 2 m cells); (ii) the checker then samples the predicted occupancy over the tracker-simulated footprint, like `feed_scalars` does for the SDF. Two things are NOT free: the existing head has **no temporal axis** (a static-geometry field), whereas NC needs agent positions at 0 to 4 s (so channels per time bin, or a velocity field, must be added); and 2 m cells are coarse for a 1.9 m wide ego against pedestrians (a thin 0.6 m object in a 2 m cell). Both are design points for the pre-registration, not blockers.

## 4. How to read the results block

- (c) = ceiling control. (d) = perception perfect, forecast perfect (isolates "agents that appear after t0 are unseeable"). (a) = perception perfect + constant-velocity forecast (the textbook realisable forecaster). (b) / (b2) = perception of only the stationary agents, no forecast at all.
- The share-of-ceiling ratios are paired-bootstrap ratios (numerator and denominator on the same draws).
- A checker that flags the pick of a token whose pick actually has NC > 0 is a **false flag**: the switch it triggers can only help by luck and often costs EP; the table gives the false-flag count and the net dPDMS (which already includes their cost).
- Perfect detector stand-in: t0 states come from the cache GT, so these are **upper bounds on perception quality**; a real detector adds miss/false-alarm error on top (see `vetodiag/DAC_SENSITIVITY.md` for the analogous DAC finding: misses are costly, false alarms are nearly free).
- Not modelled: the PDM object manager's nearest-k cap (50 vehicles / 25 pedestrians / 10 bicycles) and radius (the cache uses radius 100 m) for variant a, and agent heading changes under CV (boxes translate, heading fixed).


# NC_RESULTS_AUTO (generated by nc_analyse.py; n = 12146 tokens, 136 logs; paired log-cluster bootstrap, 10,000 draws, seed 20260927, 136 logs)

Controls: variant c nc == table tr.nc on 777344 / 777344 proposals; c2 == c on 777344 / 777344.
Ship picks with NC==0: 141; with an nc>0 alternative: 140; vetodiag's zeroed NC set (S138): 138.

## Q2 veto bounds (delta vs C1, x100, tracked execution scored by the harness table)

| checker | switched (better/worse) | dPDMS | dEP | dTTC | dNC | dDAC | recall on ship-NC0 | false flags | share of ceiling |
|---|---|---|---|---|---|---|---|---|---|
| (c) true future, all agents (CONTROL = ceiling) | 140 (138/0) | +0.808 [+0.567, +1.061] | +1.104 [+0.788, +1.433] | +0.379 [+0.225, +0.542] | +1.149 [+0.812, +1.498] | -0.016 [-0.053, +0.000] | 1.000 | 0 | 1 (control) |
| (d) agents present at t0, TRUE future (perfect perception + perfect forecast) | 133 (130/0) | +0.756 [+0.535, +0.987] | +1.038 [+0.745, +1.346] | +0.346 [+0.205, +0.495] | +1.083 [+0.770, +1.413] | -0.016 [-0.053, +0.000] | 0.950 | 0 | 0.936 [0.889, 0.980] |
| (a) agents present at t0, constant-velocity forecast | 377 (84/51) | +0.264 [+0.141, +0.390] | +0.296 [+0.187, +0.414] | +0.255 [+0.091, +0.420] | +0.375 [+0.260, +0.502] | -0.058 [-0.115, -0.009] | 0.426 | 357 | 0.326 [0.203, 0.445] |
| (b) stationary-at-t0 agents (|v|<=0.05), held still | 51 (33/4) | +0.184 [+0.094, +0.284] | +0.217 [+0.117, +0.334] | +0.140 [+0.051, +0.241] | +0.218 [+0.117, +0.336] | +0.000 [+0.000, +0.000] | 0.206 | 23 | 0.227 [0.131, 0.328] |
| (b2) agents |v|<=0.5 at t0, held still (v:=0) | 64 (38/6) | +0.209 [+0.115, +0.314] | +0.254 [+0.143, +0.380] | +0.140 [+0.051, +0.241] | +0.251 [+0.139, +0.377] | +0.008 [+0.000, +0.027] | 0.234 | 32 | 0.259 [0.159, 0.368] |

## Q1 decomposition of the ship picks with NC==0 (n=141); gain = PDMS gain of the perfect NC veto attributed to the category (x100 over N)

**class**
- vehicle: {"n": 125, "gain_x100_over_N": 0.7088142724691437}
- pedestrian: {"n": 6, "gain_x100_over_N": 0.038915657769457275}
- bicycle: {"n": 10, "gain_x100_over_N": 0.06037652999615786}

**collision_type**
- ACTIVE_FRONT: {"n": 90, "gain_x100_over_N": 0.5041046565568827}
- STOPPED_TRACK: {"n": 37, "gain_x100_over_N": 0.2281963947192014}
- ACTIVE_LATERAL(+multi-lane/offroad): {"n": 14, "gain_x100_over_N": 0.07580540895867495}
- ACTIVE_REAR: {"n": 0, "gain_x100_over_N": 0.0}
- STOPPED_EGO: {"n": 0, "gain_x100_over_N": 0.0}

**present_at_t0**
- yes: {"n": 134, "gain_x100_over_N": 0.7642321658188167}
- no (appears later): {"n": 7, "gain_x100_over_N": 0.04387429441594252}

**stopped_track(|v|<=0.05 at first sight)**
- stopped: {"n": 37, "gain_x100_over_N": 0.2281963947192014}
- moving: {"n": 104, "gain_x100_over_N": 0.5799100655155577}

**first_collision_time_s**
- [0,10): {"n": 0, "gain_x100_over_N": 0.0}
- [10,20): {"n": 6, "gain_x100_over_N": 0.03695443554378653}
- [20,30): {"n": 24, "gain_x100_over_N": 0.1389663856018692}
- [30,41): {"n": 111, "gain_x100_over_N": 0.6321856390891032}

**agent_speed_mps_at_first_sight**
- [0,0.05): {"n": 37, "gain_x100_over_N": 0.2281963947192014}
- [0.05,0.5): {"n": 7, "gain_x100_over_N": 0.040479718974696745}
- [0.5,2): {"n": 27, "gain_x100_over_N": 0.14261175331158749}
- [2,5): {"n": 27, "gain_x100_over_N": 0.1603957368570388}
- [5,10): {"n": 29, "gain_x100_over_N": 0.1471741682074875}
- [10,100): {"n": 14, "gain_x100_over_N": 0.08924868816474718}

**dist_ego_centre_to_agent_centre_at_first_sight_m**
- [0,5): {"n": 7, "gain_x100_over_N": 0.042132504161983816}
- [5,10): {"n": 24, "gain_x100_over_N": 0.1259100979848827}
- [10,20): {"n": 49, "gain_x100_over_N": 0.2885227299771047}
- [20,30): {"n": 30, "gain_x100_over_N": 0.16189702885358967}
- [30,50): {"n": 19, "gain_x100_over_N": 0.12278782310907639}
- [50,1000): {"n": 12, "gain_x100_over_N": 0.0668562761481217}

**ego_in_multilane_or_offroad_at_collision**
- yes: 88
- no: 53

**cross_class_t0_motion**
- vehicle|t0|stopped: {"n": 33, "gain_x100_over_N": 0.19869422665289693}
- vehicle|t0|moving: {"n": 87, "gain_x100_over_N": 0.47928159310402046}
- vehicle|later|moving: {"n": 5, "gain_x100_over_N": 0.030838452712226617}
- pedestrian|t0|moving: {"n": 4, "gain_x100_over_N": 0.025879816065741378}
- pedestrian|later|moving: {"n": 2, "gain_x100_over_N": 0.013035841703715903}
- bicycle|t0|stopped: {"n": 4, "gain_x100_over_N": 0.02950216806630441}
- bicycle|t0|moving: {"n": 6, "gain_x100_over_N": 0.030874361929853454}

**bearing_deg_at_first_sight(front |b|<45, side, rear |b|>135)**
- front: 113
- side: 15
- rear: 13

## Flag rate by category (ship NC==0 picks flagged by each checker)

- c: {"by_present_stopped": {"t0_stopped": {"flagged": 37, "of": 37}, "t0_moving": {"flagged": 97, "of": 97}, "appears_later": {"flagged": 7, "of": 7}}, "by_class": {"vehicle": {"flagged": 125, "of": 125}, "pedestrian": {"flagged": 6, "of": 6}, "bicycle": {"flagged": 10, "of": 10}}}
- d: {"by_present_stopped": {"t0_stopped": {"flagged": 37, "of": 37}, "t0_moving": {"flagged": 97, "of": 97}, "appears_later": {"flagged": 0, "of": 7}}, "by_class": {"vehicle": {"flagged": 120, "of": 125}, "pedestrian": {"flagged": 4, "of": 6}, "bicycle": {"flagged": 10, "of": 10}}}
- a: {"by_present_stopped": {"t0_stopped": {"flagged": 29, "of": 37}, "t0_moving": {"flagged": 31, "of": 97}, "appears_later": {"flagged": 0, "of": 7}}, "by_class": {"vehicle": {"flagged": 51, "of": 125}, "pedestrian": {"flagged": 2, "of": 6}, "bicycle": {"flagged": 7, "of": 10}}}
- b: {"by_present_stopped": {"t0_stopped": {"flagged": 29, "of": 37}, "t0_moving": {"flagged": 0, "of": 97}, "appears_later": {"flagged": 0, "of": 7}}, "by_class": {"vehicle": {"flagged": 25, "of": 125}, "pedestrian": {"flagged": 0, "of": 6}, "bicycle": {"flagged": 4, "of": 10}}}
- b2: {"by_present_stopped": {"t0_stopped": {"flagged": 29, "of": 37}, "t0_moving": {"flagged": 4, "of": 97}, "appears_later": {"flagged": 0, "of": 7}}, "by_class": {"vehicle": {"flagged": 27, "of": 125}, "pedestrian": {"flagged": 0, "of": 6}, "bicycle": {"flagged": 6, "of": 10}}}
