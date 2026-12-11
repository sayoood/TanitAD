# B2b: tracked states for C1's 64 proposals on the 40 HC40 logs (PREREG_VDAC_TRK)

Headline: **the metric-cache route is built and its identity gate G0-MC PASSES on navtest (20/20 tokens). One step is blocked on a decision: the 40 HC40 OpenScene metadata pickles must be downloaded (~7.05 GB stream), and no one with the authority to approve a download has approved it. Nothing downloaded; `mc_fetch_meta.py` is ready, NOT run.**

## Route
NAVSIM metric cache (no nuPlan DB) -> `trk_dump_c1.py` main() UNCHANGED -> tracker parts in vdt_dump.py's `--assemble` format. The DB route (G0-TRK-DB PASS, below) is SUPERSEDED by MM redirect (27 of 40 HC40 logs have no local DB, MEASURED by the fetch agent).

## What was built (all in `E:/Projects/TanitAD-artifacts/vdactrk/build/b2b/`)
| file | what |
|---|---|
| `trk_dump_c1.py` | byte copy of `b23/raw/2026-11-28-vdactrk/trk_dump_c1.py`, sha256 `57516314...6ea3` (G0-TRK-C1 PASS file); never edited |
| `mc_build_hc40.py` | calls NAVSIM's `caching.cache_scenarios` (caching.py:27-112) unchanged. cfg = the banked navtest run's own resolved config `F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/metric_cache_navtest/metadata/code/hydra/config.yaml` (overrides.yaml: `train_test_split=navtest`, `worker=sequential`): num_history 4, num_future 10, frame_interval 1, has_route true, force_feature_computation false; map version `nuplan-maps-v1.0` is hard-coded at caching.py:54; maps root `F:/Archive/devbox-C/navsim/data/maps`. Only log_names, tokens, navsim_log_path, cache_path are replaced. `--hc40-only` default refuses logs not in HC40.txt (sha checked) |
| `mc_label_hc40.py` | tracked per-proposal sub-scores, mirrors p5c_prop_score.py:96-105 (`TS.load_cache_parts`, `TS.score_arms`, `ex=[]`); writes jsonl (the table format `load_table` reads) and `<log>.lab.npz` (`tr_*`, vdt_read `--lab-glob` form) |
| `trk_run_mc.py` | runs trk_dump_c1 main() unchanged; only `PROPOSALS`, `TABLE_GLOB`, `MC_ROOTS` module constants are pointed at an adaptor npz, the label jsonl and the new cache; pins the sha |
| `mc_fetch_meta.py` | NOT RUN. streams `openscene_metadata_trainval.tgz` once, keeps the 40 HC40 `<log>.pkl`. Because SceneLoader `pickle.load`s, each member is first read by a STRICT restricted unpickler (builtins/numpy only; any other global RAISES, no stubs) and re-pickled by us; original bytes never written. Strict mode refuses 0 globals on a local navtest log (448,659 B, 152 frames; scratch probe), so it is expected to pass on trainval: UNVERIFIED |
| `hc40_mc_run.py` | the launcher (below) |
| `gate_mc.py` | G0-MC |
| SUPERSEDED: `trk_dump_db.py`, `gate_db.py`, `hc40_trk_run.py` | DB route, kept per the redirect; `trk_dump_db.py` and `hc40_trk_run.py` are not used any more |

## G0-MC result (artifact `F:/vdactrk_trk_hc40/g0mc/verify/g0mc.json`, `.md`; logs `g0mc/run/`)
First 20 sorted navtest tokens (= g0trk_c1 smoke20 set), rebuilt from the local navtest metadata `F:/Archive/devbox-C/navsim/data/openscene/navsim_logs/test`.
- (a) 6 MetricCache fields (trajectory, ego_state, observation, centerline, route_lane_ids, drivable_area_map) vs banked `metric_cache_navtest`: **20/20 tokens, every field bit-identical** (pickle bytes; fallback tolerance 1e-9 from p5c_prop_score.py:12-13, not needed).
- (b) trk_dump_c1 UNCHANGED on the rebuilt entries vs `F:/vdactrk_trk_c1/full` parts: **20/20 tokens bit-identical** (raw_xyh, trk_xyh, origin, vp, d0, d1); marker `n=20 d0_table_mismatch=0`.
- (d) extra: tracked sub-scores (nc, dac, ddc, ttc, c, ep, pdms, 64 proposals) on the rebuilt cache vs the banked propscore table: max |diff| 0.0, 0 errors.
- (c1) regression, one token's scene swapped: 19/19 pairs FAIL (a), as required.
- (c3) regression, ego tire steering angle +1e-6 rad on a rebuilt entry: 3/3 FAIL (a) (field ego_state), as required.
- (c2) the requested "wrong history" arm is INSENSITIVE and is not a gate arm: a cache rebuilt with num_history_frames=3 is identical to the banked one (3/3), because history length does not enter the cache. A wrong-map-version arm was not possible: caching.py:54 hard-codes the version and only `nuplan-maps-v1.0` exists locally. First run of the gate (`verify/g0mc_run1_c2arm.json`) read FAIL only because of that arm; the arm was replaced by c3 and the compare stage rerun with `--reuse` (same caches).
- Cost: ~40-150 s per log to build (map load), 20 logs; MEASURED on a contended box.

## Superseded DB route: G0-TRK-DB PASS (`F:/vdactrk_trk_hc40/g0trkdb/verify/g0trkdb.json`)
20 tokens: states within 1e-4 (worst 4.5e-7 m; not bit-identical), d0 == sh_label tr_dac 1280/1280, regression arm fails 1280/1280. Kept for the record; cannot cover HC40.

## Blockers and decisions
1. **Metadata download (needs approval).** `python mc_fetch_meta.py --out F:/vdactrk_trk_hc40/navsim_logs/trainval`: source HF `OpenDriveLab/OpenScene .../openscene_metadata_trainval.tgz`, ~7.05 GB streamed, nothing stored but 40 small pickles. The fetch agent already streamed this file but kept only token-to-camera JSON, so the pickles do not exist locally (searched `F:/vdactrk_frames/_fetch/meta` is JSON only).
2. Trainval metadata is not yet seen: whether the HC40 tokens are scene tokens of those pickles, and whether the strict unpickler accepts them, are UNVERIFIED until it is fetched.
3. `hc40_dump.npz` (C1 props8 on HC40) does not exist yet.

## Launch commands (NOT run). Detached via WMI (CreateFlags 0x08000200) on a .cmd that runs bash -> python
1. `C:/Users/Admin/navsim-crun/venv/Scripts/python.exe E:/Projects/TanitAD-artifacts/vdactrk/build/b2b/mc_fetch_meta.py --out F:/vdactrk_trk_hc40/navsim_logs/trainval` (after approval; env `PYTHONPATH` not needed)
2. dry check: `... hc40_mc_run.py --hc40-dump <hc40_dump.npz> --work F:/vdactrk_trk_hc40 --dry`
3. run: `... hc40_mc_run.py --hc40-dump <hc40_dump.npz> --work F:/vdactrk_trk_hc40 --workers 2` (navsim venv python; the script sets its own env for children; run it from a launcher with `PYTHONPATH=F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896`)
Per log: cache -> labels -> tracker parts; markers `F:/vdactrk_trk_hc40/done/DONE_{mc,lab,trk}_<log>` with row counts; refuses logs not in HC40.txt, a wrong HC40 sha, a missing metadata pickle; resumable; own cache purged after DONE_trk (`--keep-cache` to keep). Finish marker `F:/vdactrk_trk_hc40/DONE_all` (`rc= tokens_tracked=a/b`).
Outputs for the assembler: `--trk-glob "F:/vdactrk_trk_hc40/trk/*/trk_*of*_part*.npz"` (idx = row in that log's dump file; vdt_dump `load_trk` keys on token/origin/trk_xyh, so it is unaffected); labels `F:/vdactrk_trk_hc40/lab/<log>.lab.npz`.
Cost ESTIMATE: build ~1-2.5 min/log x 40 plus label ~0.7 s/token plus trk ~1 s/token, 2 workers; several hours. Free commit was 2.3-3.3 GB during this work, so the 3.5 GB gate may hold the launcher back: UNVERIFIED on a quiet box.

## Manifest (where each thing lives; single copies marked)
- code (all 10 files above): `E:/Projects/TanitAD-artifacts/vdactrk/build/b2b/` (ONLY copy, not in git; MM lands)
- this report: same folder (ONLY copy)
- gate outputs: `F:/vdactrk_trk_hc40/g0mc/` (verify/, run/, cache_rebuilt 4.8 MB, trk_rebuilt 6.6 MB, labels_rebuilt.jsonl), `F:/vdactrk_trk_hc40/g0trkdb/` (DB route), launch scaffolding `F:/vdactrk_trk_hc40/run/`. ONLY copies; all re-creatable.
- deleted (own temp, by literal path): `F:/vdactrk_trk_hc40/g0mc/cache_wrong` (3 tokens, re-creatable), `F:/vdactrk_trk_hc40/dryw`.
