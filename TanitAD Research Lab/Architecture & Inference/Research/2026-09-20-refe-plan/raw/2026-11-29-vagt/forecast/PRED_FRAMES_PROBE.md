# Are the t0 − 0.5 s camera frames on disk? (forecast-arm input probe, MM 2026-12-01)

**Why:** D7 (`vagt/card/AMENDMENT_D7_JOINT.md` §6.4) names VAGT's FORECAST-LIMITED arm (t0 and t0 − 0.5 s through the frozen trunk) as the next arm if the joint read is SHORT. The ESTIMATED joint outcome (+1.0..+1.7 vs +1.995 needed, D7 §0) makes SHORT the likely outcome. This probe asks which of that arm's inputs already exist, before anyone writes its card.

All numbers are MEASURED on 2026-12-01 by the scripts in `probe/`. They ran through `mm/commitlog/cgate.py` at a floor of 3,000 MB, read only, CPU.

## 1. The 2 Hz order is real (`probe/pred_probe.py`, part 1)
- **What was tested:** on the 12 verify logs that have both an OpenScene pickle-order meta JSON and a local nuPlan DB, consecutive tokens in pickle order were checked against their lidar_pc timestamps.
- **Result:** 3,539 consecutive gaps:
  - median **0.5000 s**;
  - p05 0.4997 s, p95 0.5004 s;
  - 99.89 % within [0.45, 0.55] s;
  - 0 negative gaps.
- **So:** in pickle order, the previous token is the t0 − 0.5 s frame. `vdf_meta.py:51` writes the JSON in that frame order.

## 2. Trainval keys (POOL50 + HC40, the VDAC-TRK / VAGT training and calibration pools)
VDAC-TRK fetched **only the label keys' own frames**: 53,323 keys × 4 cameras = 213,292 files (`F:/vdactrk_frames/_fetch/plan/PLAN.json`). A key's predecessor is on disk only if that predecessor is itself a key.

| logs | keys | predecessor on disk | share | source |
|---|---|---|---|---|
| 312 no-DB logs (pickle order) | 29,695 | 24,573 | 0.8275 | `pred_probe.py`; also checked physically: the predecessor's CAM_F0 jpg exists for exactly the same 24,573 |
| 252 DB logs (a key within 60 ms of t0 − 0.5 s) | 23,628 | 19,648 | 0.8316 | `pred_probe_db.py` |
| **all 564** | **53,323** | **44,221** | **0.8293** | |
| split: HC40 (40 logs) | 3,482 | 2,860 | 0.8214 | `pred_probe_split.py` |
| split: POOL50 (524 logs) | 49,841 | 41,361 | 0.8299 | `pred_probe_split.py` |

- **Keys come in runs.** Keys are 16.4 % of a log's 2 Hz frames (median), yet 83 % of keys have a key as their predecessor. The missing 17 % are mostly the first frame of a run.
- **Set split:** it is by log membership (`HC40.txt`, `POOL50_logs.txt`; 0 shared logs). The fetch plan's own split (6,505 / 46,818 keys) labels a whole archive "HC40" if any of its logs is HC40 (`vdf_plan.py:152`), so it counts POOL50 keys from shared archives as HC40.
- **Not on disk:** the missing 9,102 keys' predecessors (36,408 files) would have to come from the OpenScene trainval camera archives. Those were **streamed, not stored** (680 GB stream, `PLAN.json` totals). ⇒ Completing trainval coverage is a **download, and needs a PI go**.

## 3. Navtest (the 12,146 read tokens, 136 logs) (`probe/pred_probe_nt.py`)
| what | tokens | share |
|---|---|---|
| t0 CAM_F0 in the frame zip (control) | 12,146 | 1.0000 |
| t0 − 0.5 s frame in the zip, CAM_F0 | 10,040 | 0.8266 |
| t0 − 0.5 s frame in the zip, all 4 cameras | 10,040 | 0.8266 |
| no DB image within 120 ms of t0 − 0.5 s | 0 | |

- **Missing locally:** 2,106 tokens × 4 cameras = **8,424 frames**. The zips `E:/Projects/TanitAD/data/refe_navtest/frames` hold the tokens' own frames only (`build_frames.log`: 48,584 = 12,146 × 4).
- ⭐ **The full navtest camera archives ARE local:** `F:/Archive/devbox-C/navsim/data/openscene-v1.1/openscene_sensor_test_camera/*.tgz`, 32 archives, 120 GB. These are the archives the zips were built from (`build_frames.log`).
- ⇒ **The 8,424 navtest predecessors can be extracted locally, with no download.** Estimated cost (ESTIMATED from `build_frames.log`, about 225–400 s per archive): about 2–3 h of sequential F: reads, CPU only.
- **Timing:** this extraction should not run beside a training arm that reads F:.

## 4. What this means for the forecast arm (input for its card, not a decision)
- **Navtest eval at full coverage:** possible today, by local extraction (§3).
- **Training without a download:**
  - possible on the 83 % of POOL50 keys that have a predecessor (41,361 keys);
  - HC40 calibration likewise on 82 % (2,860 keys).
  - The subset is defined by frame availability, which is not a function of the label. Still, the card must state it as a declared training-pool restriction, and its effect on calibration is unmeasured.
- **Training at full coverage:** needs the trainval predecessor download (§2). This is a PI go.
- **A fallback for missing predecessors** (repeat t0) is a design choice for the card, not for this probe. At navtest it is unnecessary once §3's extraction runs.
