# trajrecon: the exported path was wrong in turns (2026-12-22)

**Finding.** `stack/tanitad/data/trajrecon` subtracted the phone-to-rear-axle offset twice. The filter
moves its state along the heading, which only the rear axle does, so the solved path already had the
rear axle's shape; `to_vehicle_reference` then subtracted the offset again at export. The point at the
5 s horizon was off by `2 L sin(turn/2)`. Straight road is unaffected.

**Fix.** Ported from TrajectoryReconstruction `4b3b184`: the filter state is the rear axle, the phone
offset enters the GNSS position/speed model and the accelerometer. The GNSS bearing is compared with
the vehicle heading; it does not contain the phone's swing (0.02 [-0.25, 0.26], 328 turning fixes,
Galaxy S24 Ultra, measured upstream).

## Evidence

| | source | before | after |
|---|---|---|---|
| synthetic town drive, exported path at 5 s in turns > 45 deg | MEASURED, `stack/tests/test_trajrecon_lever_arm.py` | 2.5 m | < 0.35 m |
| recording 2026-08-08 14-19-54, GNSS hold-out position RMS (n = 82) | MEASURED, `raw/before_after_2026-08-08.json` | 0.70 m | 0.68 m |
| same, heading p95 | MEASURED, same file | 0.97 deg | 0.93 deg |
| three 2026-11-21 drives (not processed in this repo), mean error at 5 s in turns > 20 deg | MEASURED upstream, its `CHANGES.md` | 1.4-1.7 m | - |

The hold-out change on the 2026-08-08 recording is small and carries no interval; it is a check that
nothing got worse, not the proof. The proof is the synthetic drive with known truth and, upstream, an
independent video-only path (0.82 -> 0.23 m in turns).

## What in this repo used the wrong path

| artifact | affected? | size | action |
|---|---|---|---|
| **Training episodes, corpora, checkpoints, registry numbers** | **No.** No episode was ever built from trajrecon; `build_episode` is called only by its tests. The parity corpus is PhysicalAI | - | none |
| `contract.py` (`session_poses`, `build_episode`, `ego_windows`) | **Not by this error.** It reads the filter state directly and never applied the extra shift | poses change by 0.13 m RMS on 2026-08-08 (better position estimate) | none; now pinned by a test. Pass `lever_long` / `lever_lat` in `cfg` when solving |
| `taniteval`, `2026-08-03-obstacle-offline-join`, `2026-08-04-instrument-durability` | **No.** Their ego track is PhysicalAI `egomotion` | - | none |
| Overlay videos and `trajectory.jsonl` of 2026-08-08 14-19-54 (all versions up to v12; not in git) | **Yes, in bends** | 5 s point moves 0.10 m median, 0.56 m max; no turn exceeds 15 deg in 5 s | regenerate before reuse |
| `2026-09-13-bev-semantic-calib` sections 142 and 143 (bend offsets) | **Yes** | left bends +0.05 to +0.15 m, right bends -0.03 to -0.09 m (8 to 30 m range), both further INSIDE | conclusion ("the driver cuts the corner") stands and gets stronger; the numbers do not |
| same, straight-road calibration (v8: yaw -6.40, lateral -0.320, horizon 472) | **No** | 0.001 m median at 8-30 m | none |
| same, `attitude/attitude_track_v12.json` and the predict-vs-outcome tables (sections 154, 155, 158) | **Slightly** | yaw equivalent -0.13 deg median at 30-40 s, at most 0.22 deg within 0-50 s; the PI's 33.5-35.5 s window: 0.001 m at 30 m | refit if v12 is reused |
| same, `attitude_track_v10.json` (straight frames), `v11_cowl` (car-fixed reference) | **No** | - | none |

## Open

* ~~This copy still lacks upstream's accelerometer fix, `--t-start`, exact frame access and the
  `estimate_foe` memory fix.~~ Done the same day, see `TANITAD_INTEGRATION.md`, "In step with upstream".
* Overlay videos rendered before that sync picked frames by index. On the 2026-08-08 recording that is
  the wrong frame in 31 of 40 samples, up to 3 frames (0.1 s) away (`seek_check_2026-08-08.py`): a second
  reason to regenerate them before reuse.
* The bend tables and v12 were not recomputed here: that needs the 2026-08-08 frames and a new render.

## Manifest

| what | where |
|---|---|
| fix | `stack/tanitad/data/trajrecon/{trajectory,validate,pipeline,render_video}.py` |
| test | `stack/tests/test_trajrecon_lever_arm.py` |
| comparison script and numbers | `before_after_2026-08-08.py`, `raw/before_after_2026-08-08.json` (this folder) |
| frame-seek check, camera calibration before/after the sync | `seek_check_2026-08-08.py`, `raw/calibration_{before,after}_sync.json` (this folder) |
