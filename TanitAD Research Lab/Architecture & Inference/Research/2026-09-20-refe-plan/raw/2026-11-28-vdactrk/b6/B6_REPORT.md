# B6: C1 proposals on the 40 HC40 logs without nuPlan DBs

## Status
- Deliverable 1 (input builder): DONE. Deliverable 2 (G-IN): **PASS**, bit-identical. Deliverable 3 (G-FWD) and 4 (HC40 forward): **PENDING**, detached chain launched, waiting on the commit gate (free commit 1-2 GB vs the required 6 GB; other sessions hold it). See HANDOFF.md.

## What C1 reads (from source, F:/TanitAD_p5cread_tip/.../refe/planner.py; C1 = nav_mode command, per_sample_calib, yaw-trained)
`infer` (planner.py ~L462): ego 7-vector from the EgoState (`_ego_vec`), NAVSIM driving_command one-hot (`_command_for`), the log's camera rig (`_calib_for`), 4 frames (`_image_for` -> `frames.resolve(log, ts)`, cv2 decode); route/map/goal are NOT read in command mode. The DB supplied: EgoState (nuplan_scenario_queries.py:559-600: vx, vy, ax, ay, lidar_pc timestamp, pose; tire 0.0, angular_vel 0.0), the yaw table (ego_pose.angular_rate_z via ego_yaw.py shim, scale 10), frame lookup, camera table. The command came from the W3 export / commands.json (NAVSIM metadata), not the DB.

## Metadata route (build/b6/)
| file | what |
|---|---|
| `b6_lib.py` | records from the OpenScene pickle: vx,vy,ax,ay = `ego_dynamic_state[0:4]`; yaw rate = `can_bus[15]` (== DB angular_rate_z, 538/538 on a probe, then G-IN); ts = `timestamp`; command = `driving_command`; frames = vdt frame index (sha pinned, == metadata cams data_path on 3482/3482); calib = calib_table_564.json; `make_ego` mirrors the nuPlan loader; `MetaFrames` duck-types `FrameResolver`; slim per-log cache (the pickles take ~30 s each to load) |
| `b6_forward.py` | `hc40` / `navtest20` / `assemble`: REFePlanner's own `_image_for`+`infer`, yaw shim attached, `props8 = to_navsim(planner.executed(traj,j))` (seam L296-298), GPU lock per log, commit gate, resumable, per-log DONE with row counts. Output keys: token, props8 [N,64,8,3], s_plan [N,64,6], k_ship, log (+ ego, cmd) |
| `b6_gate_in.py`, `b6_gate_fwd.py` | the gates; `b6_cover.py` coverage; `b6_slim.py` cache build; `run_forward.sh` + `run_forward_{gfwd,hc40}.cmd` launchers (chain = G-FWD, then HC40 only on PASS) |

Coverage (`F:/vdactrk_hc40_c1/cover.log`): 40 logs, 3,482 tokens; 0 missing in metadata, 0 in the frame index, 0 missing jpg files (4 x 3,482 checked), calib present for all 40 logs, all commands 4-vectors.

## G-IN: PASS (`F:/vdactrk_hc40_c1/gate_in/g_in.json`, run1.log)
Arm A, 13 HC40 logs with a DB, 1,046 tokens (all the DB scenario builder yields): ego 7-vector bitwise 1046/1046 (max |d| 0.0), float64 sources, timestamp, pose, raw and scaled yaw 1046/1046, frames 4 paths 1046/1046, command vs commands.json 1043/1043 (3 tokens absent from that file; INFO), calib vs DB 13/13 exact. Arm B, navtest, 1 token per log (136), DB + W3 export vs navtest metadata: every field 136/136 bit-identical. Arm R (record one metadata step later): ego 0/1046, timestamp 0/1046, yaw 0/1046, frames 0/1046, commands 990/1043 -> FAILS as required.
Caveat: navtest calibration is not in calib_table_564.json for navtest logs? Reported in `info_B.calib_logs_in_json`; for G-FWD the DB camera table is used if absent (printed in the forward log).

## Notes / UNVERIFIED
- Package used: `F:/TanitAD_p5cread_tip` (what the banked safehead dumps ran); differs from the s147 export only in `_image_for`'s zip retry (planner.py:603-619), not in compute.
- Ckpt: `F:/safehead_cache/ckpt/C1/model_final.pt`, sha256 f09949e2... checked before the build.
- Pose in the EgoState comes from can_bus (equal to the DB on all 1,182 compared tokens, INFO); C1 does not read it.
- GPU determinism vs the banked seam (run days ago) is UNVERIFIED until G-FWD runs; G-FWD also compares to the DB-route dump `F:/safehead_cache/navtest/<log>.npz` to separate nondeterminism from wiring.

## PENDING
G-FWD verdict (`F:/vdactrk_hc40_c1/gfwd/g_fwd.json`), HC40 forward + `hc40_dump.npz`, then `hc40_mc_run.py` (HANDOFF.md).

## Manifest
Code: `E:/Projects/TanitAD-artifacts/vdactrk/build/b6/` (only copy, not in git). Outputs: `F:/vdactrk_hc40_c1/` (gate_in/, slim/ re-creatable, cover.log, logs/, gfwd/ and perlog/ + hc40_dump.npz when produced). Deleted: own probe*.py scratch only.
