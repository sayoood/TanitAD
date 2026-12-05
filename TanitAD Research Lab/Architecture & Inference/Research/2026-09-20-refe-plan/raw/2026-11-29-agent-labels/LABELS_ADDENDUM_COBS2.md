# Agent label store: C-OBS addendum (MM 2026-11-29)

`LABELS_REPORT.md` records the store's control verdict as **FAILED, store void**, because C-OBS lag 0 read FAIL. That verdict stands as written.
This addendum gives the root cause, a repaired control written after the failure, and what the store may and may not be used for.
Every number below is MEASURED; artifacts are in `build/`.

## What failed
- C-OBS lag 0: 102 of 15,568 observed future agent boxes differ from the navtest metric-cache observation by more than 1e-3 m (max 3.59 m Hausdorff). The 912 interpolated boxes all match (max 3.9e-6 m), and presence matches everywhere (0 mismatches).

## Root cause (`build/diag_obs.py`, `diag_obs2.py`, `diag_obs3.py`; `diag_obs.json`)
- All 102 boxes are in ONE token (`2021.06.03.17.06.58_veh-35_02943_03220` / `bcccfa73a6845d11`), and only at steps 6, 7 and 8 (34 each).
- The nuPlan DB has no lidar gap there. The 20 Hz spacing after the token is 49.9 to 50.0 ms, and time-based and index-based stepping pick the same frames.
- The OpenScene navtest pickle **drops the +3.0 s frame**. Its frames after the token sit at DB lidar offsets +10, +20, +30, +40, +50, **+70**, +80, +90, +100, +110, which is +0.5 to +2.5 s, then **+3.499 s** at frame 6.
- NAVSIM's metric cache (`metric_cache_processor.py`, `_interpolate_gt_observation`) takes the scene's 2 Hz frames as k*0.5 s and never reads their timestamps. So from frame 6 onward the scorer's own agents are half a second late for this token.
- The store follows true time: the lidar_pc nearest to +k*0.5 s. That is physically right, and it is the right target for training a forecaster.

## Repaired control C-OBS-v2 (`build/ctrl_obs_v2.py`; criterion committed in its docstring before the run)
It asks the narrower question: given the SAME frame sequence the scorer used (taken from the pickle), does `label_lib` reproduce the scorer's boxes?
It uses the same 25 logs x 3 tokens (rng seed 0).

| arm | compared obs / filled | over 1e-3 m | max Hausdorff | presence mismatch | verdict |
|---|---|---|---|---|---|
| lag 0 | 15,568 / 912 | **0** / 0 | 3.9e-6 m | 0 | **PASS** |
| lag 1 (regression, must FAIL) | 15,562 / 814 | 15,562 / 814 | 5.68 m | 104 | FAIL, as required |

## Size of the scorer quirk on navtest (`build/ctrl_obs_v2_lag0.json`)
- **45 of 12,146 navtest tokens (0.37 %), in 4 logs**, have at least one of the next ten 2 Hz pickle frames more than 25 ms off its k*0.5 s slot.
- On those tokens the scorer's NC and TTC use a time-shifted agent forecast.
- A checker that predicts true-time futures can disagree with the scorer there. This touches at most 0.37 % of tokens, so the worst case on a navtest PDMS mean is 0.37 points (every affected token flipping between 100 and 0). The realistic effect is smaller and is UNMEASURED.

## What the store may be used for
- **Training targets** (`box`, `fut`/`fmask`: true time): supported by C-PKL (t0 boxes) and C-OBS-v2 (the future builder is exact given the frame sequence).
- **Scorer-aligned targets** (`sc_fut`/`sc_mask`) on the 252 trainval logs: exact wherever OpenScene's 2 Hz sequence is uniform. It may differ on the rare tokens where OpenScene dropped a frame. The store does not flag those tokens, because the trainval pickles are local only for HC40.
- The C-OBS FAIL is not hidden: the store's own verdict file still reads FAIL. Any use of the store cites this addendum.
