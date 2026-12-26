# R10-WPS (refcv10 lever P1): waypoint scene supervision on the `bev_wp` samples. Design and build record (2026-12-06)

Status: BUILT on the dev box, CPU only, nothing trained. PI architecture go 2026-12-06 ("build now, train after the approved S2 arms"). Flags default OFF.
Evidence classes: file:line facts are MEASURED from the mirror tip `b6bd0e4fd0c3` export; the label fidelity numbers are MEASURED on 25 local navtest tokens (not navtrain); every effect is HYPOTHESIS until an arm runs.

## 1. What is supervised (exactly one tensor)

`BEVWaypointSampler.forward` (`stack/tanitad/models/refc_bev_coupling.py`, the `sampled = F.grid_sample(value, ...)` line, ~250) returns, per decoder layer, `sampled` `[B, d_model, N, S]`:
`value_proj(bev_feats)` (1x1 over the pooled planner BEV, 96 -> d_model) bilinearly sampled at the candidate's own waypoints `pos` `[B, N, S, 2]` (t0 ego frame, x forward, y left; `pos` is the
noised path in training, the sampler's actual address). The plan reads `output_proj(sum_s softmax(attention_weights(q)) * sampled)` behind a zero-init gate (X3: gates zeroed = -23.37 PDMS).
Nothing ever told `sampled` what a waypoint IS. R10-WPS puts a head on exactly that tensor, NOT detached, so the loss reaches `value_proj`, the pooled BEV (`bev_pool.proj`), the 0.25 m BEV encoder, the lift and the trunk.

* Where the decoder calls it: `CrossAttnLayer.forward` (`refc.py:1629`, `self.bev_wp(q, waypoints, bev)`), from `_decode` (`refc.py:2841`) and `_decode_ctrl` (`refc.py:2885`), with `bev = perception_out["bev_feats"]` (`refc.py:4943`). A1 runs `--bev-coupling` with `--bev-source map_hires_pool`, `--sampler ddim`, 2 decoder layers in the smoke rig, 117 anchors (+extras through `_r8_split`).
* Tap: the sampler holds `_wps_tap` (None = the tip's sampler, line for line). `refcv10_wps.attach` sets a `Tap` + layer index on every sampler; in TRAINING mode the sampler appends `(layer, sampled, pos)`. `compute_losses_v3` calls `_r10w.begin(model)` before the forward and `_r10w.loss_term(...)` after it, which takes and clears the list. A layer can be tapped more than once per forward (classifier pass, ctrl pass, the `_r8_split` base/extras chunks): all taps of a layer are pooled into that layer's mean.
* Heads: one `WpsHead` per sampler layer, `Linear(d_model, 64) + step embedding [S, 64] + ReLU + Linear(64, 3)`, default non-zero init (zero-grad trap), on `model._perception.r10_wps` (an allowed `state_dict` root). Params per head at d_model 256: 16,448 + 512 + 195 = 17,155 (smoke d_model 32: 2,240 + 512 + 195). Training-only: called by `loss_term` and nowhere else; every eval forward is the OFF forward bit for bit (tested).

## 2. Label definitions

Store: `tanitad.r10_wps/1` (`stack/tanitad/refs/refcv10_wps_labels.py`), one record per NAVSIM token, keyed by the trainer's clip id (= token through `token_table_nt.json`), joined at the t0 window like R10-BEV (`now_row` 9, coverage >= 0.999, a window off the label's instant refuses).
Labels are evaluated ONLINE at the sampled address, because the candidates (and their noise) are the model's and cannot be known at build time. So the store holds the scene, not a per-candidate table:

| item | definition |
|---|---|
| frame | t0 ego, x forward, y LEFT, same cell convention as `bev_raster.BEVGrid` / R10-BEV (`PLANNER_FRAME` x 0..60 m, y +-16 m, 0.25 m -> 240 x 128; the sampler's grid is the same extent at 0.5 m, pinned by test) |
| time per waypoint | slot s is at `V3_HORIZONS[s] * 0.1` s = 0.5, 1, 1.5, 2, 3, 4, 5, 6 s (DERIVED from `refc_v3.V3_HORIZONS`, never typed). Slot s reads OpenScene frame k = t_s / 0.5 s = 1, 2, 3, 4, 6, 8, (10, 12). Slots 6 and 7 (5 s, 6 s) are never labelled (NAVSIM stores 8 future frames = PDM's 4 s horizon) |
| valid | the waypoint lies inside the frame (outside it `grid_sample(padding_mode="zeros")` reads nothing: no feature to supervise) AND slot <= 4 s AND the window has a record. Far slots at speed are mostly invalid: `r10_wps_inside_frac` is logged |
| drivable | the `drv` cell containing the point (hard, nearest cell). `drv` = union of nuPlan ROADBLOCK, ROADBLOCK_CONNECTOR, INTERSECTION, CARPARK_AREA polygons = the layers PDM's drivable-area map is built from (`pdm_occupancy_map.py:134-139`, read on the dev-box devkit). NOT R10-BEV's `road` class (LANE + INTERSECTION) |
| agent footprint | all 7 annotated classes (vehicle, pedestrian, bicycle, czone_sign, barrier, traffic_cone, generic_object; the PDM observation's set, P5: static obstacles count), as oriented boxes (x, y, yaw, length, width) in the t0 frame, transformed from frame k's own ego frame by the two global ego poses. Class codes stored, so an arm can filter |
| distance | `min(d, 10 m)`, d = euclidean distance from the waypoint to the nearest box AT FRAME k(s); 0 inside a box; 10 m when none. Boxes that cannot come within 10 m of any frame cell are dropped at build time (cannot change a label) |
| occupied | `d <= 1.149 m` (NAVSIM ego half-width): an ego-width disc at the waypoint touches an agent box at that waypoint's OWN time. A deliberate proxy: PDM scores the oriented ego box, which needs a heading a per-waypoint label does not carry; and the NAVSIM waypoint is the rear axle |

Privileged data (map, FUTURE agent boxes) is used at label time only (PI 2026-08-03 rulings). Inference gets no new input, no goal input, nothing from the situation classifier. Agents are the log's non-reactive futures, i.e. exactly the PDM observation.
Store format: a deterministic zip (fixed timestamps, `ZIP_STORED`, no zlib, sorted tokens), so the md5 the launch binds is reproducible (tested: same inputs and shuffled inputs give the same bytes; the real-data rebuild gave the same md5 twice).

## 3. Loss, weight, dose

Per decoder layer, over the VALID waypoint cells of the layer's tapped samples: `L = BCE(drivable) + BCE(occupied) + L1(sigmoid(dist_out), min(d, 10)/10)` (each a mean over valid cells; sub-weights 1/1/1 sealed in the frozen config dataclass); `loss = mean over layers`; term = `--w-r10-wps` x loss. No class weights, so the probabilities stay calibrated (a later veto or scorer reads them). Plain weight, no schedule.
Telemetry per step (G-LIVE reads it): `r10_wps` (+ `_drv/_occ/_dist`), `r10_wps_n_windows`, `_n_labelled`, `_n_wp`, `_n_drv_pos`, `_n_occ_pos`, `_drv_auroc`, `_occ_auroc` (last layer, no_grad), `_inside_frac`.
The PERCEPTION_REFCV10 bar "waypoint drivable AUROC >= 0.90" is read from `r10_wps_drv_auroc` on the train batches and must be read again on val with the same definitions.

Dose (NOT built; fixed weight in this build). R10-BEV's controller (`tanitad/train/bev_dose_ctl.py`) is the K2DC design hard-wired to the term name `r10_bev_sem` (flags `--r10-bev-share-*`, `model._w_r10_bev_sem`, rows `dcb_*`, ckpt key, `grad_share.TERMS`), so it cannot be pointed at this term by a flag. Holding R10-WPS's trunk share is a THIRD INSTANCE of the same class (`TermDoseController`), ~250 lines of renaming + 4 trainer hops (probe, read, apply, resume_guard) + a `grad_share.TERMS` entry + its tests: about 1 day, the same shape as the R10-BEV one. Recommended before the arm: the E2 lesson (undosed map term took 0.39-0.81 of the trunk gradient against a 0.05-0.15 design band, +7.4 mm cross-track) applies here; also needs a calibrated initial weight (the R10-BEV S2.2 calibration pattern). `--w-r10-wps` is a flag the profile must name; the value is OPEN (PENDING-CALIBRATION in the arm's profile, as R10-BEV did).

## 4. Flags (all default OFF; mutually required)

`--r10-wps` (switch), `--w-r10-wps` (> 0), `--r10-wps-labels` (store path), `--r10-wps-labels-md5` (md5). `pin_args` refuses both directions (an orphan weight / labels / md5 without the switch; the switch without weight, labels, md5, `--bev-coupling` or `--v2-cache`; with `--r10-bev-sem` / `--online-pdm-scorer`: separate arms, the warm restart admits ONE head set; with a train-only-map freeze). The trainer also refuses the combination at resume.
Warm restart: `refcv10_wps_resume.py` (the R10-BEV resume with prefix `_perception.r10_wps.`): missing keys must be exactly the heads' 5 tensors per layer, the optimiser is re-keyed by position, the EMA shadow gains the heads from the live init.

Pinned registry counts (CHANGED, by +4): `len(REGISTRY)` 361 -> 365 in `tests/test_declared_vs_built.py:323` and `tests/test_r9_e1_bx_arms.py:150` (r10_wps `built`, w_r10_wps `loss`, r10_wps_labels / r10_wps_labels_md5 `elsewhere`). `REFC_WEIGHT_GATES` gained `w_r10_wps`; the launch gate's per-weight G-LIVE table gained `w_r10_wps`; `launch_gate.r10wps_live_reasons` is wired into the gate's reasons (inert without its flags). No launch profile was edited.

## 5. Reachability (built, tested, reachable from the caller)

argv -> `pin_args` -> `attach` (train(), after `_r10b.attach`, before the optimiser) -> `attach_dataset` -> `V3Dataset.__getitem__` -> `item_fields` -> collate -> `begin` -> sampler tap -> `compute_losses_v3` -> `loss_term` -> `loss + term` -> backward; plus the eval-loader twin `refcv7_loader.py` (`tr._r10w.attach`, so the strict load reads the trained `state_dict` into the same build). Every hop is a source needle AND a run in `tests/test_r10_wps.py`; the gradient test asserts non-zero gradient on the heads, on each layer's `value_proj`, on `bev_pool.proj`, the 0.25 m encoder and the trunk from the term alone, with a w = 0 control that reads EXACTLY 0 (a defined gradient) and an unlabelled-batch control that reads exactly 0 on all of them.

## 6. Fidelity on real data (MEASURED, 25 navtest tokens of one local log; navtrain is not on this box)

The builder labels the HUMAN's own future poses (frames 1..8) with the trainer's own definitions: 102 in-grid points, 102 drivable, 0 occupied (`ego_path_drivable_frac` 1.0, `ego_path_occupied_frac` 0.0). Sensitivity of that control (`audit_shift.py`): pairing the ego path with boxes 2 frames (1 s) late gives 10.8 % occupied hits, 2 frames early 2.9 %, aligned or +-1 frame 0: a 1 s time-alignment error is visible, a 0.5 s one is not. A straight fan at 1..15 m/s on a real token: 98.9 % of waypoints inside the grid, 100 % drivable, 11.2 % occupied. Builder cost: 0.21 CPU-s per token (incl. map load), 9.0 KB per token (k_max 112 boxes in one frame).
The drivable mask is NOT yet compared to PDM's own drivable test on the metric cache (the dev-box navtest cache holds the PDM objects; a parity read is queued in HANDOFF).

## 7. Failure modes

1. **The head can only learn what the BEV carries.** One frame, no velocity: occupancy at 2-4 s of a moving agent depends on a velocity the BEV lacks (VAGT's measured single-frame velocity collapse). Expect drivable AUROC to move, occupancy / distance at 3-4 s to stay near the prior. P3's second frame is the dependency for TTC, not this lever.
2. **Noised addresses.** In training the sampler reads the noised path; the labels follow the noise (right: it is what the plan reads), but the label distribution differs from the final fan's. The drivable AUROC on the FINAL fan must be re-read on val.
3. **Trunk gradient capture** (refcv9 E2, refcv7 shares): undosed. Mitigation = the third controller instance (section 3); until then the gradient share must be read from the first smoke (`grad_share`), and the weight chosen small.
4. **Occupancy is a proxy** (disc at the rear axle, no heading), drivable is waypoint-centre only (DAC needs all four corners): the head can score well on the labels and still not predict DAC. The sufficient test is the arm's DAC / NC / TTC read, not the AUROC.
5. **Label coverage**: waypoints beyond 60 m or +-16 m (and 5 s / 6 s slots) are unsupervised and read zeros in the sampler; at speed the far slots carry little (`r10_wps_inside_frac`).
6. **Log-conditioned agents**: the futures are the non-reactive log, as in PDM; they reacted to the human ego, not to a candidate.
7. **Polygon holes** are ignored by the rasteriser (0 of 25 tokens had one; counted in the store header).
8. **Store size and k_max**: ~0.9 GB for 99,824 tokens (ESTIMATED from 9.0 KB per token measured on 25); every item is padded to the store's `k_max` (112 on the sample; ~13 KB per window).
9. **Multiple taps per layer per forward** are pooled (sample-weighted); `compute_losses_v3` replays (gradient-share / fp32 replay closures) run the same hops and are cleared by `begin`.
10. **Eval loader**: the heads are in the checkpoint's `state_dict`; the loader twin builds them. Unverified end to end on a real A1 checkpoint (no checkpoint on this box); R10-BEV has the same exposure.

## CORRECTION 2026-12-06 (supersedes the sec. 2 `drv` claim, line "drivable", and limitation 7) - `drv_def` pdm_dac_cellcentre/2
The sec. 2 claim "`drv` = union of ROADBLOCK, ROADBLOCK_CONNECTOR, INTERSECTION, CARPARK_AREA = the layers PDM's drivable-area map is built from" was WRONG in two ways, MEASURED by `pdm_parity/PDM_PARITY.md` (run 1, 2,089 navtrain tokens, store md5 ceb7b71e...: cell agreement with PDM 0.99059):
1. PDM fetches ROADBLOCK_CONNECTOR objects but never stores their polygon (`pdm_occupancy_map.py:130-176`: it stores the ROADBLOCK polygons, the LANE / LANE_CONNECTOR interior edges, INTERSECTION and CARPARK_AREA); DAC counts {ROADBLOCK, INTERSECTION, DRIVABLE_AREA, CARPARK_AREA} (`pdm_scorer.py:251-257`). About 85 % of the >0.5 m disagreements lay inside connector polygons.
2. The raster (cv2.fillPoly + truncation, R10-BEV's) is about one cell fat at every polygon edge (96 % of the 603,816 disagreeing cells were within 0.25 m of a PDM boundary, store-only); PDM tests a POINT with shapely `contains`.
**New definition (`DRV_DEF` = `pdm_dac_cellcentre/2`, `refcv10_wps_labels.drivable_mask`):** a cell is drivable iff its CENTRE lies strictly inside a ROADBLOCK, INTERSECTION or CARPARK_AREA polygon (holes respected, exteriors AND interiors via an even-odd test); no rasterisation. ROADBLOCK_CONNECTOR polygons and the LANE / LANE_CONNECTOR interior edges are not drivable (the latter are stored by PDM but not counted by DAC).
Limitation 7 is void: holes are handled (355 polygons with holes were being ignored in run 1; they cost ~0 cells there, but the predicate is now PDM's). The store header carries `drv_def`; `WpsStore` REFUSES a store without it (the old store has none), and the launch pins the new md5 (`R10W_LABELS_MD5`). Equivalence to PDM on fresh tokens: `pdm_parity/PDM_PARITY_V2.md`.

Verified and closed 2026-12-06: the scorer's drivable index set is ROADBLOCK, INTERSECTION, DRIVABLE_AREA, CARPARK_AREA (navsim-v11 `pdm_scorer.py`, the `get_indices_of_map_type` call at lines 251-258 of the pod copy; MM cites 252-259); LANE and LANE_CONNECTOR are fetched in the next call and serve only the multiple-lanes / on-route checks, so they are not drivable for DAC. Parity run 2 (`pdm_parity/PDM_PARITY_V2.md`): PASS, agreement 1.0 over 64,174,080 cells of 2,089 fresh tokens, 0 disagreements. Full store v2: md5 a47f58b5a04e81a23cb1480df5814daf, 99,400 of 99,400, 0 failed (`navtrain_full/NAVTRAIN_FULL_V2.md`).
