# R10-WPS navtrain store: pod pilot and the frame_interval fix (MM, 2026-12-06)

**Where it ran.** The shared A5000 pod, CPU only, nice 19, 2 workers, `pod_wps_build.sh pilot`. Code: a stack export of e5ded368.
Logs: navtrain, copied from Thor and arriving (sha256-checked when the copy completes). Token table: the trainer's own
`token_table_nt.json` from Thor, **99,400 rows over 1,154 logs**, md5 24005dd615447c0a2ffbf0306a78f79f (identical on both sides).
Pilot rows: the first 200 rows whose log had already arrived.

| run | `frame_interval` | tokens built | failed | ego path drivable / occupied | CPU-s per token |
|---|---|---|---|---|---|
| `wps_pilot_default_interval.build.json` | NAVSIM default (= num_frames = 14) | **16** | **184, "token not in the log"** | 96/96 drivable, 0 occupied | 0.456 |
| `wps_pilot_frame_interval_1.build.json` | **1** | **200** | 0 | **1,200/1,200 drivable, 0 occupied** | 0.042 |

**Cause (MEASURED from the devkit source on the pod).** In `navsim/common/dataclasses.py:482-483`, `SceneFilter.frame_interval`
defaults to `num_frames`. `dataloader.split_list` then cuts each log into back-to-back 14-frame windows. Only a token whose t0 sits at
window index `num_history - 1` becomes a scene. navtest's official tokens happen to sit there, so the P1 agent's 25-token navtest check
passed. The trainer's navtrain tokens sit at any frame.

**Control.** The 16 tokens both runs built are **bit-identical** in drivable mask, boxes and classes at all 8 future frames (k = 1..8).
So the fix adds tokens and changes none.

**The fix** (`stack/scripts/build_r10_bev_labels.py`, `make_loader`, which the R10-BEV and R10-WPS builders share):
- passes `frame_interval=1`;
- REFUSES a devkit whose SceneFilter has no `frame_interval`, rather than silently building a fraction of the tokens.

**Tests and mutation check.** Pinned by `stack/tests/test_r10_loader_frame_interval.py` (3 pass). Run against the unpatched file,
2 of the 3 fail (RED). The landed file reproduces the store md5 of the hand-patched pilot (8e1f5d1d...).

**R10-BEV builds before this fix** would have hit the same defect. The builder exits non-zero on failures unless `--allow-failures`
covers them, so a silent partial store could only come from a large `--allow-failures`.

**Full store, ESTIMATED from this pilot.**
- ~70 CPU-min plus log loading;
- ~1.1 GB (11.4 KB per token);
- it starts once the log copy is verified.
