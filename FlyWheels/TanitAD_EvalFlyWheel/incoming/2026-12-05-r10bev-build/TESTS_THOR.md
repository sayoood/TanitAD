# R10-BEV tests on the Jetson Thor (CPU only) -- 2026-12-05

Base tree: `/home/nvidia/r8ns/nt/launch_tree_e56b7d72e079` (stack + taniteval of e56b7d72), copied with `cp -a`; overlay = `package/code/stack/` on a second copy (`tree_ov`); the un-overlaid copy is `tree_plain`.
Runner: `tools/run_r10bev_tests_thor.sh <tree> <logdir>` (same list and order as `run_r10bev_tests.sh`, whole files, one `nice -n 19` pytest at a time, `OMP/MKL_NUM_THREADS=2`, `CUDA_VISIBLE_DEVICES=` empty; no commit gate).
Pythons: trainer venv (`tanitad-train`, py3.12, pytest from `/home/nvidia/refcv8_audit/pyt`) for everything except the label test; `navsim-cpu` venv (py3.9, own pytest, cv2 + shapely) for `test_r10_bevsem_labels.py`.
Evidence class: MEASURED on Thor, logs in `logs_thor/`.

## Results (rc / counts)  --  FINAL = `logs_thor/ov/`, UN-OVERLAID = `logs_thor/plain/`, first overlay run = `logs_thor/ov_run1/`
| file | FINAL overlay | un-overlaid | first overlay run |
|---|---|---|---|
| test_r10_bevsem_labels (new) | rc 0, 9 pass | file absent (rc 4) | rc 1: ENV, see (a)-1 |
| test_r10_bevsem (new) | rc 0, 36 pass | file absent (rc 4) | rc 1: 2 failed / 34 pass, (b)-1, (b)-2 |
| test_r10_bev_gate (new) | rc 0, 17 pass | file absent (rc 4) | rc 0 |
| test_declared_vs_built (pin 342 -> 346) | rc 0, 40 pass | rc 0, 40 pass (pin 342) | rc 0 |
| test_nt_x4c | rc 0, 9 pass 1 skip | rc 0, 9 pass 1 skip | rc 0 |
| test_v6_effective_weights | rc 0, 40 pass | rc 0, 40 pass | rc 0 |
| test_refcv8_eval_determinism | rc 0, 13 pass 1 skip | same | rc 0 |
| test_refcv8_warm_start | rc 0, 13 pass | same | rc 0 |
| test_refcv8_trainer_pin | rc 0, 58 pass | same | rc 0 |
| test_refcv8_init_from | rc 0, 5 pass | same | rc 0 |
| test_refcv8_ema_guard | rc 0, 69 pass | same | rc 0 |
| test_refcv8_launch_profile | rc 0, 24 pass | same | rc 0 |
| test_refcv7_eval_loader | rc 0, 10 pass | same | rc 0 |
| test_nt_decide | rc 0, 44 pass | same | rc 0 |
| test_launch_gate_refcv8 | rc 0, 59 pass | same | rc 0 |
| test_launch_gate_pinned_split | rc 0, 57 pass (+1: the new `r10bev` profile) | rc 0, 56 pass | rc 0 |
| test_launch_gate | rc 0, 150 pass 2 skip | same | rc 0 |
| test_map_hires_wiring | rc 0, 58 pass | same | rc 0 |
| test_map_only_ft | rc 0, 39 pass 1 skip | same | rc 0 |

No test failed on the plain tree: **(a) pre-existing failures = 0**. The skips (nt_x4c 1, eval_determinism 1, launch_gate 2, map_only_ft 1) are identical with and without the overlay.

## Classification
(a) environment, not the package's
1. First run of `test_r10_bevsem_labels.py`: the runner put the side-folder pytest (`refcv8_audit/pyt`, needs py3.10+ `typing.TypeAlias`) on PYTHONPATH of the py3.9 NAVSIM venv -> ImportError before collection. Runner fix: that one process runs with `PYTHONPATH=<tree>/stack` only (the venv's own pytest). Not a package defect.

(b) NEW with the package -- both are TEST defects (the product code was right):
1. `tests/test_r10_bevsem.py::test_the_default_parses_off_and_the_four_flags_exist_with_off_defaults` (was line 192): `T.build_parser().parse_args([])` -> `SystemExit 2`, `--arm` and `--out` are required. Fix: `parse_args(["--arm", "hier", "--out", "z"])`, the form `test_declared_vs_built._parse` already uses. Assertions unchanged.
2. `...::test_the_total_loss_contains_exactly_w_times_the_term` (was line 285): `loss(on) - loss(off)` read 4.9370 against 2.5 x term = 4.9249. ROOT CAUSE (measured, `diag`: the BASE model, no lever attached, returns 80.949 / 80.937 / 80.925 on three identical calls): a TRAIN forward updates the buffers `core.lat_log_prior` and `core.lon_log_prior` (an EMA the next `cls` loss reads), so the second call is on a different state. Pre-existing base-model behaviour, not the lever's. Fix: `copy.deepcopy(m.state_dict())` before the `on` call and `m.load_state_dict(sd)` before the `off` call (plus `import copy`). The assertion is untouched: still `rel=1e-5, abs=1e-6`, still exactly `w x term`.
   Both fixes are in `code/stack/tests/test_r10_bevsem.py` AND the root copy `tests/test_r10_bevsem.py` (identical bytes, CRLF kept).
Nothing weakened: the zero control (dose 0 gives an exact 0.0 gradient on the head), the mutation arms and the swapped-axis RED arm all passed unmodified.

## Fixes made (package_v2)
- `code/stack/tests/test_r10_bevsem.py` and `tests/test_r10_bevsem.py`: lines 18-19 `import copy`; ~193 parse_args args; ~280-286 state snapshot/restore (see b-1, b-2).
- `tools/bevsem_devkit_parity.py`: the TransfuserTargetBuilder is bound by signature (v2.0 takes `(trajectory_sampling, config)`, v1.1 takes `(config)` only; the v2.0 call raises TypeError on v1.1), and the JSON records which devkit file ran (`devkit.navsim_file`).
- `tools/run_r10bev_tests_thor.sh` (new), `tools/run_parity_thor.sh` (new), `tools/thor_stubs/torchvision` (env shim, see below).

## Part 4 -- devkit parity + size/cost on REAL navtest tokens (MEASURED, `logs_thor/parity/`)
Where the data is on Thor (all exist; the handoff said UNVERIFIED):
- navtest logs: `/home/nvidia/r8ns/navtest/nsdata/openscene/navsim_logs/test` (147 pkl, 5,301 tokens). NB `/home/nvidia/r8ns/navtest/navsim_logs/test` is a 5-log subset only.
- navtrain logs: `/home/nvidia/r8ns/navtrain/nsdata/openscene/navsim_logs/trainval` (R10B-LABELS can be built on Thor; not counted/run here)
- maps: `/home/nvidia/r8ns/navtest/nsdata/maps` (same tree under `navtrain/nsdata/maps`); nuPlan devkit `/home/nvidia/navsim-thor/src/nuplan-devkit`.
- BOTH devkits exist: `navsim-v2` (the NAVSIM venv's default import) and `navsim-v11` (`r10_code/navsim` symlink). Run with each.
Env shims (no code of the package): `torchvision` is absent from the NAVSIM venv and `navsim.agents.transfuser.transfuser_features` imports it at module level -> a 2-line stub (`tools/thor_stubs/torchvision`, used by the feature builder only, never the target builder); `rasterio` -> `/home/nvidia/navsim-thor/code/stubs`.
| devkit | tokens (of 5,301, evenly spaced) | `devkit_mismatch_tokens` | `nondeterministic_tokens` | ours PLANNER_FRAME cpu s/token | devkit cpu s/token | zlib-9 bytes/token (mean / p95 / max) |
|---|---|---|---|---|---|---|
| v2.0 | 40 | **0** | 0 | 0.0187 | 0.0668 | 1037.65 / 1696.85 / 1825 |
| v1.1 | 40 | **0** | 0 | 0.0192 | 0.0668 | 1037.65 / 1696.85 / 1825 |
- The two runs give identical per-token zlib sizes and identical class shares (40/40 tokens): v1.1 vs v2.0 differs in the constructor signature only. A whitespace-normalised comparison of `_compute_bev_semantic_map` and the class table shows formatting differences only (black line-wrap, trailing commas); `TransfuserConfig` v1.1 has an extra `trajectory_sampling` field. **No label-changing v1.1 vs v2.0 difference found** (the label build can run on either).
- Planner frame raw 240 x 128 = 30,720 B/token; zlib-9 mean 1,038 B/token -> ~104 MB for 99,824 tokens (ESTIMATED from 40 tokens; class shares are navtest, not navtrain). Label build CPU ~0.019 s/token -> ~31 min for 99,824 tokens single-thread, excluding log/scene loading (not measured here: those are `process_time` of the rasteriser calls only).
- A 3-token smoke on the 5-log subset first read mean 662 B / 0.0107 s: 3 tokens are not a basis; use the n=40 rows.

## Cleanup / provenance
`/home/nvidia/r8ns/nt/r10bev_test` (906 MB + logs, created by this agent, re-creatable from `launch_tree_e56b7d72e079` + this package) deleted at the end; nothing else on Thor was written or touched.
