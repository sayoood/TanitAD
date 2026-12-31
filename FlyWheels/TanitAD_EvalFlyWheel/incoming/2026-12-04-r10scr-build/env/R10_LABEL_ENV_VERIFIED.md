# R10-LABEL-ENV, part 1: the labeller runs on Thor (MM, 2026-12-04, ~00:20 Thor local)

**Short version.** The three integration gaps that `R10_LABEL_ENV.md` (4af06441) left UNVERIFIED are closed, **without any code edit**.
The production path now runs end to end on Thor, with known-value controls. The only R10-SCR blocker left from R10-LABEL-ENV is
the **navtrain metric cache (~42 GB), which needs disk**.

## The staged code dir: `--r10-pdm-code-dir /home/nvidia/r8ns/nt/r10_code`

| entry | what | provenance |
|---|---|---|
| `navsim_pdm_targets.py` | REFe labeller | git blob `f778e56e` at 4af06441 (identical at REFe 4645be34), sha256 `43f82515d7743720…` on Thor, matching the export |
| `navsim_dac.py` | REFe DAC helper | git blob `1884fee7` at 4af06441, sha256 `3853bcdc4373a2bf…` on Thor |
| `taniteval/` | a pinned package copy (`git archive 4af06441 taniteval/taniteval`, 134 files, 3.3 MB) | `SOURCE_COMMIT.txt` |
| `navsim` → `/home/nvidia/navsim-thor/src/navsim-v11/navsim` | symlink to the v1.1 package | the worker does `sys.path.insert(0, code_dir)`, so it resolves before the venv's v2 `.pth` (MEASURED: `navsim.__file__` = `/home/nvidia/r8ns/nt/r10_code/navsim/__init__.py`) |
| `rasterio` → `/home/nvidia/navsim-thor/code/stubs/rasterio` | Thor's established import-only stub | it fails loudly on any raster call; NAVSIM scoring reads vector layers only (see the stub's docstring) |

⇒ The "1-line PYTHONPATH fix in `_SubprocPool`" is **not needed**. Production argv: `--r10-label-python /home/nvidia/venvs/navsim-cpu/bin/python --r10-pdm-code-dir /home/nvidia/r8ns/nt/r10_code`.

⛔ **Before the R10 launch:** the staged `taniteval/bench/navsim/bridge.py` must be byte-identical to the launch tree's (`git rev-parse <launch>:taniteval/taniteval/bench/navsim/bridge.py` against `sha1` of the staged file in git-blob form). If it is not, re-export it at the launch commit.

## Results, all MEASURED on Thor, navtrain SAMPLE cache (`/home/nvidia/r8ns/navtrain/nsexp/r8sel_navtrain/metric_cache_navtrain_sample`)

* **The production path** (`probe/r10_worker_probe.py`, `probe/PROBE_2.json`): tanitad-train py3.12 → `refcv10_labeller._SubprocPool` → `refcv10_label_worker.py` under navsim-cpu py3.9.
  * K3: the same knots twice give **bit-identical** labels.
  * K2: a missing cache path comes back `reason = no_parts`, `labels = None`, never a fake label.
  * **Label cost: 149 candidates in 1.50 CPU-s per token**, against the INHERITED 1.17 used in the pace estimate.
  * Worker start plus first set: 1.35 s wall.
  * `PROBE_1.json` is the first attempt: `ModuleNotFoundError: rasterio`, fixed by the stub link.
* **The known-value scan** (`probe/r10_kv_scan.py`, `probe/KV_SCAN.json`) covers 105 tokens (every 20th). It sends the PDM-Closed reference, resampled at A1's 8 knot times, through the labeller's own `_job` (A1's spline, then `score_plans`), and compares it with **PDM-Closed's own** index-0 metrics from the same simulate/score call.

  | metric | result |
  |---|---|
  | NC agreement | **104/105** |
  | DAC agreement | **102/105** |
  | ref EP median | **1.0** |
  | ref EP ≥ 0.95 | 96/105 |

  * A frame, unit or heading error would make these disagree wholesale.
  * The 4 disagreements are 3.6–4.5 m/s cases where the 2 Hz knot spline cuts a curve: 3 DAC, 1 NC. That is a property of A1's knot format, which A1's own eval shares, not of the labeller.
* **Two of my own controls were WRONG, and are recorded as such** (`probe/KV_1.json`):
  1. *"A stationary candidate reads EP = 0."* NAVSIM's LQR tracker starts from the ego's current speed, so a "stop now" plan still rolls forward. EP is relative to max(PDM-Closed, candidate), with a 5 m floor. Stationary EP read 0.23–1.0 on 4 of 6 tokens.
  2. *"Driving 5 m/s sideways reads DAC = 0"* (`PROBE_2`). It read DAC = 1 on that token, because the scene is not known in advance. A hand-made trajectory is not a known value. Only a reference built from the scene's own data is.

## What this changes

* **Pace ESTIMATE:** the label term scales by 1.50/1.17 = 1.28×. R10-SCR goes from the build's ~11.7 s/step to **~12.4 s/step ESTIMATED** (~43 h at 8 workers). Raising `--r10-label-workers` to 10 recovers most of it. The two S2 arms remain at the top of the approved ~70–80 Thor-h envelope.
* **Still open:**
  * the **navtrain metric cache** for the 99,400 pool tokens (~42 GB, ~38.9 CPU-h on Thor). It needs the Thor disk sweep first.
  * the full stack suite;
  * sealing `PREREG_R10SCR`.
