# Agent label store - report (REFe, 2026-11-29)

Store: `E:/Projects/TanitAD-artifacts/agentlab/label_store/<log>.npz`, 252 logs, 23628 tokens, 1319802 objects, 245.6 MB. Manifest: `agentlab/MANIFEST.json`.

**Overall control verdict: FAILED - STORE VOID, see below** (evidence class for every number below: MEASURED, artifacts in `agentlab/build/ctrl_*.json`).

## Convention (from source)

- NAVSIM `navsim/planning/scenario_builder/navsim_scenario_utils.py:89-123` (`gt_boxes_oriented_box`): box (x,y,heading) is ego-local, global = R(rear_axle.heading) * local + rear_axle.xy. Lines 42-86: velocity is the absolute velocity rotated into the same axes.
- `navsim/common/dataclasses.py:388-396` (`_build_ego_status`): ego pose = nuPlan ego_pose x,y and `Quaternion.yaw_pitch_roll[0]` => origin rear axle, x forward, y left.
- Two findings from the controls (both MEASURED): (1) the OpenScene pickle (and thus the scorer) transforms with the FULL 3-D ego pose, `local = R3(q)^-1 (p - e3)`; a yaw-only transform is off by up to 0.14 m. (2) the ego heading is pyquaternion `yaw_pitch_roll[0]` = atan2(2(wz-xy), 1-2(y^2+z^2)), NOT atan2(2(wz+xy),..); the difference reaches 1.7e-3 rad on a pitched ego. The store uses exactly NAVSIM's forms.

## Store layout (per log npz; objects flattened, `obj_off[n_tokens+1]` indexes them)

`tokens` (hex), `obj_off`, `track` (uint64 = int.from_bytes(track_token_bytes,"little"); hex = `int(x).to_bytes(8,"little").hex()` equals the pickle/NAVSIM track token), `cls` (0 vehicle,1 pedestrian,2 bicycle,3 traffic_cone,4 barrier,5 czone_sign,6 generic_object), `box[N,8]` = x,y,yaw,length,width,height,vx,vy at t0 in the t0 ego frame, `fut[N,8,3]`+`fmask[N,8]` = GT-observed x,y,yaw at +0.5..+4.0 s (t0 ego frame; timestamp-nearest within 25 ms), `sc_fut[N,8,3]`+`sc_mask[N,8]` = what the NAVSIM scorer actually holds (below), `n_obs[N]` = number of observed 2 Hz frames in 0..5 s, `ego_fut[n_tokens,8,3]`+`ego_fmask`. Objects: all tracked, |x|<=80, |y|<=40 at t0.

**Scorer quirk (MEASURED, C-OBS):** `_interpolate_gt_observation` freezes a track observed in only ONE 2 Hz frame at that pose for ALL steps, and linearly interpolates across gaps. `sc_fut/sc_mask` reproduce this exactly; `fmask` stays pure GT-observed. For a scorer-aligned target use `sc_*`; for observed ground truth use `fut/fmask`. Objects with n_obs==1: 58144 of 1319802 (4.41 %).

GT-observed validity per step (+0.5..+4.0 s): 0.956, 0.916, 0.880, 0.846, 0.813, 0.782, 0.752, 0.724

## Controls

### C-PKL (t0 objects vs OpenScene pickle `anns`, 13 HC40 logs with DB)

`lag 0 (the store)`: {"lag": 0, "logs": 13, "frames": 6673, "pkl_objs": 327148, "matched": 327148, "unmatched_pkl": 0, "label_only_in_pkl_extent": 0, "frames_missing_token": 0, "matched_over_1e3": 0, "maxerr": {"x": 4e-06, "y": 4e-06, "yaw": 0.0, "l": 0.0, "w": 0.0, "vx": 1e-06, "vy": 1e-06}, "PASS": true}

`lag 1 (regression arm, must FAIL)`: {"lag": 1, "logs": 13, "frames": 6673, "pkl_objs": 327148, "matched": 325534, "unmatched_pkl": 1614, "label_only_in_pkl_extent": 1290, "frames_missing_token": 0, "matched_over_1e3": 315801, "maxerr": {"x": 2.390321, "y": 3.052004, "yaw": 3.141454, "l": 2.955294, "w": 1.517433, "vx": 7.253184, "vy": 18.250624}, "PASS": false}

### C-OBS (future agent boxes vs navtest metric-cache observation, Hausdorff distance of box polygons, m)

`lag 0 (the store)`: {"lag": 0, "tokens": 75, "logs": 25, "compared_obs": 15568, "compared_filled": 912, "over_1e3_obs": 102, "over_1e3_filled": 0, "max_hausdorff_obs": 3.5927670607719584, "max_hausdorff_filled": 3.935337846349884e-06, "presence_mismatch": 0, "ego_pose_maxerr": 4.440892098500626e-16, "ego_fut_note": "n/a", "cache_objects_not_at_t0": 625, "PASS": false}

`lag 1 (regression arm, must FAIL)`: {"lag": 1, "tokens": 75, "logs": 25, "compared_obs": 15562, "compared_filled": 814, "over_1e3_obs": 15562, "over_1e3_filled": 814, "max_hausdorff_obs": 3.4368688062592088, "max_hausdorff_filled": 5.6781054632781585, "presence_mismatch": 104, "ego_pose_maxerr": 4.440892098500626e-16, "ego_fut_note": "n/a", "cache_objects_not_at_t0": 619, "PASS": false}

Notes: navtest DBs are local (136 of 138 navtest logs have a DB under `splits/test`); the 564-log frame index contains NO navtest log, so C-OBS builds labels for sampled navtest tokens with the same code (`label_lib.build_token`) rather than reading the store. C-PKL uses clip=False so every pickle object is matchable; the store clips at |x|<=80,|y|<=40.
