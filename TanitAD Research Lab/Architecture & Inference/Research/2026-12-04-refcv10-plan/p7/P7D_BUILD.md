# refcv10 P7(d): red-light labels for the TL_RED goal head on the NAVSIM line

Base: mirror tip `4125eb0d` (exported to `p7d_work/tree`, since deleted). Nothing is committed, staged or pushed. Labels only: no model input, no new parameter.

## What was built (all paths repo-relative under `package/`)

| file | status |
|---|---|
| `stack/tanitad/refs/refcv10_light.py` | NEW. Store (md5-bound, deterministic npz), argv pins, `attach_dataset`, `override_goal`, `patch_census`, telemetry, G-DVB check |
| `stack/scripts/build_r10_light_labels.py` | NEW. Builder (two sources, both end in `cap_geom._light_slice`) |
| `stack/scripts/r10_light_mutations.py` | NEW. The deliberate-regression arms (mutate an exported tree, require RED, restore) |
| `stack/tests/test_r10_light_labels.py` + `stack/tests/fixtures/r10_light/` | NEW. 37 tests; fixture = the 2,089 sample tokens' `cap6_*` fields from the capscorecard fixture + a verbatim copy of `cap_geom.py` |
| `stack/scripts/refc_v3_train.py` | EDIT (diff: `patches/refc_v3_train.py.diff`). Flags, pin, G-DVB registration, override line, census patch, telemetry, stamp |
| `stack/scripts/launch_gate.py` | EDIT. `r10light_live_reasons` (G-LIVE), wired into the live reasons |
| `stack/tanitad/eval/refcv7_loader.py` | EDIT. One line: the eval build gets `model._r10_light` from the run's stamp (so G-DVB/G-EVAL see the same build) |
| `stack/tests/test_declared_vs_built.py`, `stack/tests/test_r9_e1_bx_arms.py` | EDIT. The pinned G-DVB registry size 359 -> 361 (two new entries) |

## Design (and the one trap found by reading the trainer)

* Flags `--r10-light-labels <npz>` and `--r10-light-labels-md5 <hex>`: default off, mutually required. Refused: md5 mismatch, `n_pos == 0`, use without `--tac-decoder-v6` (also without `--w-tac-v6 > 0`, `--refcv8 --r8-v9-labels`, `--v2-cache`), store coverage below 99.9 % of the windows, a store whose `now_row` is not the window NOW.
* With the flags on, `V3Dataset.__getitem__` replaces cell 17 (`TRAFFIC_LIGHT_REACT_RED`, index verified from three vocabularies) of `tac_goal_y` / `tac_goal_w` from the store, keyed by clip id (= `navtrain-<token>` through the token table). The other 21 cells are untouched; a G3-excluded clip keeps weight 0.
* ⛔ **The override alone trains nothing.** The goal class mask and `pos_weight` are derived from the v9 release's own census (`v9_goal_census` -> `mask_report`), and `mask_report` masks every class with `pos == 0`. The NAVSIM release has TL_RED pos 0, so the loss would multiply the override by 0. `patch_census` rewrites TL_RED's census entry from the same join BEFORE the mask is derived (call order pinned in a test); G-DVB reads `class_mask[17] == 1`, `pos_weight[17] > 0`, `n_pos > 0`, md5 back off the built model; G-LIVE needs `r10_light_n_sup > 0` and `n_pos > 0` on the smoke.
* Red state is read at the token's own frame t0 (`frame["traffic_lights"]` of that frame), never a later one. The route and map may use the future (labels may use privileged data; inference stays vision-only; PI 2026-08-03). No goal input is added.

## Commands (all CPU, `CUDA_VISIBLE_DEVICES=-1`, venv `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I`)

Fixture build (dev box, measured: 2,089 tokens, 335 positives):
```
python stack/scripts/build_r10_light_labels.py --out OUT/lights.npz --cap-labels stack/tests/fixtures/r10_light/cap_labels_sample_cap6.jsonl.gz
```
Tests (run each file alone, only when `CommitLimit - CommittedBytes` >= 6 GB):
```
cd stack && python -I -m pytest -q -p no:cacheprovider --basetemp=<scratch> tests/test_r10_light_labels.py
python -I stack/scripts/r10_light_mutations.py --tree <export root containing stack/> --log-dir <dir>      # mutates the tree it is given
```

## Thor full build (NOT run; Thor is training)

MEASURED on Thor (read-only `ls`/`pickle` probes): OpenScene navtrain logs `/home/nvidia/r8ns/navtrain/navsim_logs/trainval` (1,310 pkl; a frame carries `traffic_lights` = list of `(lane_connector_id, is_red)` and `map_location`), maps `/home/nvidia/r8ns/navtest/nsdata/maps`, token table `/home/nvidia/r8ns/nt/labels/a1/token_table_nt.json` (99,400 rows; clip id `navtrain-<token>`), venv `/home/nvidia/venvs/navsim-cpu`, devkits `/home/nvidia/navsim-thor/src/{navsim-v11,nuplan-devkit}`.

⛔ **Blocker, MEASURED:** the metric cache (it carries the ego route `centerline` / `route_lane_ids` that `_light_slice` needs) exists on Thor only for the 2,089-token navtrain SAMPLE (`/home/nvidia/r8ns/navtrain/nsexp/r8sel_navtrain/metric_cache_navtrain_sample`, 31 logs; that build took 2,941 s). There is no cache for the 99,400 train tokens. The trainer refuses a store covering less than 99.9 % of the windows, so the sample alone cannot launch an arm. The full labelling therefore needs, first, a metric cache over the full navtrain token list (`navtrain_cache_score.py cache` with the full token list; ESTIMATED ~38 h single process by linear scaling of the sample, ~99.4k/2,089 x 2,941 s; shardable by log) and then:
```
export PYTHONPATH=/home/nvidia/navsim-thor/src/navsim-v11:/home/nvidia/navsim-thor/src/nuplan-devkit OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# cap_geom.py + cap_label.py from FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-04-capscorecard/code at 4125eb0d, copied to $CAP (git archive | ssh tar -x)
nice -n 19 /home/nvidia/venvs/navsim-cpu/bin/python stack/scripts/build_r10_light_labels.py \
  --token-table /home/nvidia/r8ns/nt/labels/a1/token_table_nt.json \
  --metric-cache-dir <FULL navtrain metric cache> \
  --logs-root /home/nvidia/r8ns/navtrain/navsim_logs/trainval \
  --maps-root /home/nvidia/r8ns/navtest/nsdata/maps --cap-code-dir $CAP \
  --out /home/nvidia/r8ns/nt/labels/a1/r10_light_labels.npz
```
then `--r10-light-labels .../r10_light_labels.npz --r10-light-labels-md5 <md5 in the sidecar .json>` in the arm's argv (with `--tac-decoder-v6 --w-tac-v6 <w> --refcv8 --r8-v9-labels ... --window-starts first`). The launch profile (`launch_gate.py` PROFILES) does not yet require the two flags: adding them to a profile changes profile fingerprints (re-run the launch_gate tests then).
The 2,089-token sample store (the dev-box fixture command above) is a labelling check only, not a trainable store.

## Open items for the MM

1. Integration: five modified tracked files (see table) plus four new files; the registry pin 359 -> 361 is in two existing tests.
2. The full metric cache is the long pole (above). Alternative not built: derive the route from the log's `roadblock_ids` + map without the cache.
3. The `r10bev`-style launch profile for an arm using this flag is not written (no PI go for an arm yet).
