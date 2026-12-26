# trajrecon in the TanitAD stack — integration notes

This file is **ours**. `README.md` and `AUDIT.md` in this directory are the upstream
project's own documents, copied verbatim; where they disagree with the code, the code
wins and the disagreement is recorded here.

## What this package is for

Ground-truth ego-trajectory reconstruction from smartphone dashcam recordings. It
produces exactly the quantities `tanitad/data/_contract.py` already requires —
`poses [T,4]` (x, y, yaw, v) and both action channels (steer rad, accel m/s²) — from a
Sensor Logger (Android) export. That makes it a real-data source for the episode
contract alongside `comma2k19.py`, with no annotation required.

## Running a recording

`pipeline.py` consumes Sensor Logger `.zip` archives **directly** — no manual
extraction — and is resumable via a registry keyed on an input fingerprint, so an
interrupted run costs at most one recording.

```bash
python -m tanitad.data.trajrecon.pipeline \
    --input-dir  <folder containing the .zip> \
    --output-dir <output folder> \
    --lane-width 3.50
```

Requires the `trajrecon` extra (`pip install -e 'stack[trajrecon]'`) **and ffmpeg AND
ffprobe on PATH**. Neither is a pip dependency. MEASURED 2026-08-08: `imageio-ffmpeg`
supplies ffmpeg **only** and is NOT sufficient — `timesync.probe_video` shells out to
ffprobe. `apt-get install ffmpeg` supplies both.

## Parameter decisions for the 2026-08-08 recording

| parameter | value | evidence class |
|---|---|---|
| `--lane-width` | **3.50** | operator-supplied: PI states the drive is in **France**. French autoroute/main-road standard is 3.50 m; the code default of 3.65 is the US 12-ft figure. |
| `--cam-height` | 1.17 (default) | code default. Also `--plane-calib` is ON by default and measures height from the road-plane homography, so the operator value is a fallback, not the operating assumption. **Report what plane-calib actually measured.** |
| `--lateral-offset` | −0.35 (default) | prior only. Unobservable from motion; `lane_calib` recovers it per recording from the ego-lane centre when markings are usable. |
| `--wheelbase`, `--steering-ratio` | Audi A6 e-tron | upstream defaults. Progressive (variable-ratio) steering, if fitted, makes the wheel angle right in *shape* and approximate in *scale*. |

⚠️ **`--lane-width` is not cosmetic.** `scale_calib` uses the true lane width as the
external metric that separates focal length from camera height (it can only observe the
product `f*h`). Leaving the US 3.65 default on a French recording biases that separation,
and therefore the entire ground projection scale, by roughly 4 %.

⚠️ **README vs code disagree on camera height.** The README's parameter table says
1.25 m; its own limitations section says 1.17 m; `pipeline.py --cam-height` defaults to
**1.17**. Height scales the whole ground projection linearly. The code is the source of
truth.

## Evidence class of the upstream accuracy figures

`README.md` quotes hold-out RMS **2.23 m** position, **1.27 m/s** speed, **0.84°**
heading on the 2025-08-11 session. These are **INHERITED** — they come from the upstream
project's documentation, have NOT been reproduced in this repo, and must not be cited as
a TanitAD result until re-measured here with `validate.py` (k-fold hold-out, not fit
residual).

## Standstill: do not re-introduce a known defect

`estimate_steering` returns a `valid` mask that is False where speed is too low for
steering to be observable (`v_min` 1.5 m/s), and `pipeline.py` carries
`--standstill-speed` (0.15 m/s) and a shortened `--t-future-standstill`. **Any adapter
must propagate that mask rather than emit steer values at standstill.**

This is the same defect class the registry already documents for comma2k19, where
heading derived from the velocity vector is undefined at rest: **26.27 %** of frames in
the `v < 0.5 m/s` bin carried physically impossible yaw rates, and it read as a model
failure (pooled `yaw_rate` R² 0.1046 against those labels vs 0.8108 against repaired
ones, with nothing retrained). Do not rediscover this.

## The exported path and the phone's offset (2026-12-22)

The filter state is the **rear axle**. The phone's mount offset is an input to the solve, not a
correction afterwards:

```python
traj = estimate_trajectory(session, vframe, cfg=dict(lever_long=2.1, lever_lat=-0.35))
```

`pipeline.py` and `render_video.py` pass `--mount-longitudinal` / `--lateral-offset` themselves. To
compare with a GNSS position use `traj.phone_at(t)`, never `E` / `N`. The GNSS bearing is compared
with the heading: measured, it does not contain the phone's sideways swing.

Before this date the export subtracted the offset from a path that already moved like the rear axle,
so the point 5 s ahead was off by `2 L sin(turn/2)` in turns. `contract.py` reads the filter state
directly and never had that error. Impact on artifacts in this repo:
`TanitAD Research Hub/Data Engineering/Implementation/incoming/2026-12-22-trajrecon-lever-arm/`.

## In step with upstream (2026-12-22)

Synced to TrajectoryReconstruction `9aaa9fa`. Change code there first, then copy; a fix made only here
is how the two drifted apart. To check, with the upstream repository next to this one:

```bash
for f in ../TrajectoryReconstruction/trajlib/*.py ../TrajectoryReconstruction/{pipeline,render_video,run_demo}.py; do
  b=$(basename $f); [ $b = __init__.py ] && continue
  diff -q <(tr -d '\r' < $f) <(tr -d '\r' < stack/tanitad/data/trajrecon/$b)
done            # expected: only trajectory.py, one docstring line
```

What the sync brought, beyond the turn fix above:

| change | why it matters | measured with this copy |
|---|---|---|
| accelerometer tier 0: raw specific force in the fixed mount frame | the phone's `Orientation` tilts toward sustained acceleration and cancels most of it | 1000N drive, GNSS hold-out: position RMS 1.30 -> 1.02 m, speed RMS 0.26 -> 0.14 m/s. 2026-08-08 (74 s, n = 82): neutral, position 0.68 -> 0.69 m, speed RMS 0.08 -> 0.11 m/s with p95 0.16 -> 0.14 |
| exact frame access by timestamp, real-time output | on variable-frame-rate video an index seek lands on the wrong frame | 2026-08-08 recording: the old seek returned the wrong frame for 31 of 40 samples (up to 3 frames, about 2 m of driving), the new one for none |
| `--t-start`, `--render-window` | skip a manoeuvre at the start; write only a part | end-to-end run below. The first upstream version seeded a late start from the first fix of the recording: 249 m off here, found by this run and fixed upstream (`9aaa9fa`), now 0.73 m |
| `estimate_foe` nearest-midpoint search | the all-pairs table needed about 8 GB on a 25 min drive | upstream |
| decoder options chosen by asking the ffmpeg binary | the options added upstream in November need ffmpeg 6.1; 4.2.2 decoded 0 frames without an error | `tests/test_trajrecon_frames_vfr.py`, end-to-end run below |

Not copied: upstream's `tools/` (`verify_overlay.py`, `reexport_trajectory.py`, `retime_overlay.py`),
`studies/` and `handover/`.

**End-to-end on 2026-08-08 14-19-54**, this copy, `--lane-width 3.50`: full run with
`--render-window 30 40` and video (ffmpeg 6.1.1), and `--t-start 20 --no-video` with ffmpeg 4.2.2. Both
finish; the video start time is the same (3.3036 s); hold-out position RMS 0.69 and 0.73 m.

⚠️ **The camera self-calibration of that recording changed with the sync. Do not take it as is.**

| | before | after | 2026-09-13 study |
|---|---|---|---|
| `f*h` (px m) | 2870 [2655, 2935], rejected | 2707 [2596, 2877], accepted | 2431 |
| focal (px) | 1478 (default) | 1785 | 1533 |
| height (m) | 1.17 (default) | 1.517 | 1.573 |
| yaw (deg) | -6.82 | -5.66 | -6.40 (v8) |

The measurement moved within its own interval because it now reads the right frames, but that carried
the implied field of view from 53.8 to 56.5 deg, across the 55 deg plausibility limit, so a default was
replaced by a measurement. Height and `f*h` are closer to the study, the focal length is further away.
Both runs report the same verdict. For this recording pass the study's values explicitly (`--focal-px`,
`--cam-height`, `--lock-height`, `--cam-yaw`, `--horizon-row`). The trajectory does not depend on them.

## Transfer provenance

The source was copied from a Google Drive folder that this environment cannot reach
(`drive.google.com` is 403 at the agent proxy), via the Drive connector, which returns
bytes inline as base64.

- `read_file_content` is **unusable** for Python — it strips every level of indentation
  and adds markdown escapes.
- Re-emitting base64 through a model context corrupts silently. Every file is therefore
  verified against Drive's own `fileSize` **and** against the size of the blob git
  actually stored (`git cat-file -s`), plus `ast.parse`.
- **The guard caught real corruption**, twice in ways `ast.parse` alone would have
  missed: `vp_calib.py` arrived 3 bytes over and **parsed as valid Python**;
  `vehicle_frame.py` arrived 1 byte over; `trajectory.py` arrived truncated at 19495 of
  25338 B. None was committed.
- Line endings are **not normalised** (files are a mix of CRLF and LF, faithful to
  source). The repo has no `.gitattributes` and `core.autocrlf` is unset. **Adding a
  normalising rule would change the byte counts and silently invalidate every
  verification recorded here.**

## Not done

The **2026-08-08 recording has not been processed and no results video exists.** The zip
is 180 MB (~240 MB as base64) and no context window holds that; the sensor CSVs alone are
~1 MB each, also past the limit. Rendering requires the data reachable by `curl`, i.e.
the cloud environment's network access set to **Custom** with `drive.google.com`,
`drive.usercontent.google.com` and `*.googleusercontent.com` allowed (keeping the default
package-manager list), plus link-sharing on the file. Environment changes apply to **new
sessions** only.
