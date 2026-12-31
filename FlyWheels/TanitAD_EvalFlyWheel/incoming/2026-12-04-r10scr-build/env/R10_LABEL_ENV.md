# R10-LABEL-ENV feasibility (READ-ONLY, 2026-12-04 ~23:45 local) -- nothing was changed on any machine
Evidence class: M = MEASURED here (command read on the named host); I = INHERITED (a doc / build note); E = ESTIMATED; U = UNVERIFIED.
Sizes: `du -sm/-sh` (GiB-class) unless "bytes". Probes used: ls, du (nice 19 ionice -c3), cat, grep, find, df, free, nproc, xz/gzip on ONE 0.7 MB file to a pipe. No pgrep -f, no python run, no pip run.

## 0. Headline
1. **No NAVSIM v1.1 metric cache exists for the navtrain training pool anywhere I could reach.** Caches found: navtrain SAMPLE (2,089 tokens) and navtest (12,146 tokens), on Thor and on the pod. Box 2 and the dev box hold none.
2. **Thor already has the whole stack and has BUILT a navtrain cache itself**: `/home/nvidia/venvs/navsim-cpu` (py3.9.25 aarch64) + NAVSIM v1.1 tree + nuplan-devkit + the 1,310 trainval log pickles + 4 nuPlan maps. The 2,089-token sample cache was built on Thor with `worker=sequential` in **2,941.4 s = 1.41 CPU-s per token** (M). Full pool: **~39 CPU-h, ~42 GB**.
3. **The size estimate is low: 421 KB/token measured, not 328 KB** -> **~42 GB, not ~33 GB**. The files are already xz (magic `fd377a58`; re-compressing a file gave 675,812 B vs 675,716 B), so there is no compression headroom.
4. **The real blocker is disk, not environment**: free 17 GB; R10 needs ~42 GB (cache) + ~8 GB (ckpts) + a 12-20 GB floor = ~62-70 GB. Shortfall ~45-53 GB. Environment gaps are three small integration items (section 2).
5. The pool is **99,400 tokens, not 99,824**, for caching purposes: 424 of the 99,824 have no v2ep file and are never trained on (M, `MANIFEST_A1.jsonl` 99,400 lines; I, `TRAINBANK_*TOKENS.json` `n_pool_tokens_with_v2ep` 99,400). Cache only the 99,400: ~41.9 GB, ~38.9 CPU-h.

## 1. Where does a metric cache already exist?
| host | path | what | size | tokens | built by |
|---|---|---|---|---|---|
| Thor | `/home/nvidia/r8ns/navtrain/nsexp/r8sel_navtrain/metric_cache_navtrain_sample` | navtrain SAMPLE (30 logs) | 854M (du -sh) | **2,089** `metric_cache.pkl` (M, find|wc) avg **421,452 B** (M) | Thor-native, 2026-10-21 07:22-08:11 `+0200`; `navtrain_sel/cache/r8sel_cache/r8sel_cache.counts.json`: `rc 0, wall_s 2941.4, n_expected 2089, n_missing 0`, CMD `navsim_v1_thor.py --script metric_caching ... worker=sequential` |
| Thor | `/home/nvidia/r8ns/navtest/nsexp/w3_navtest_v1/metric_cache_navtest` | navtest | 3.1G | 12,146 (M) | W3 (dev box built, shipped; I, RUNBOOK_NAVTRAIN_SELECT section 10) |
| pod | `/workspace/r8ns/navtrain/nsexp/r8sel_navtrain/metric_cache_navtrain_sample` | same sample | 846M | 2,089 (M) | copy |
| pod | `/workspace/r8ns/navtest/nsexp/w3_navtest_v1/metric_cache_navtest` | navtest | 3.0G | 12,146 (M) | copy |
| box 2 | `D:\tanitad\*` (dir listing + `dir /s /b /ad *metric_cache*`) | none | - | 0 | - |
| dev box | `F:\TanitAD-store`, `F:\TanitAD_p6labels`, `C:\Users\Admin` (`dir /s ... *metric_cache*`) | none found; no `D:` drive here | - | 0 | - |

Second-path probes (absence is not found at one path): pod `find /workspace/{refe,v8proof,ruled,r8ns/nt,x2x3kit} -maxdepth 7 -name '*.pkl.xz' -o -name metric_cache.pkl` -> **empty**; `find ... -iname '*metric_cache*' -o -iname '*navtrain*' -maxdepth 9` -> only REFe code/splits/manifests (`refe/build_metric_cache.py`, `splits/navtrain.yaml`, `cache_manifest_navtrain_{train,val}.json` with n=1,600) and the two dirs above. REFe's online labeller computes parts **from the scenario each time and writes no file** (`navsim_pdm_targets.py` docstring); its `index_l2_pod.csv` is 7,760 rows. REFe's P6 parts cache (44,409 parts) lived on the old A40 pod (I, RETRACTION_LOG) and its path is U; it was REFe's own token set, not A1's pool, and in the D9 `.pkl.xz` parts format.
=> **Option (b) "copy an existing cache" has no source.**
NAVSIM version of the Thor cache: built by the v1.1 tree (`/home/nvidia/navsim-thor/src/navsim-v11`, wrapper `navsim_v1_thor.py` asserts `navsim.__file__` is inside `V11_TREE`, lines 49/167; I) -> v1.1.

## 2. Can the labeller run on Thor (aarch64)?
- `uname -m` = aarch64 (M). nproc **14** (M). `free -g`: 122 total, 55 used, 67 available (M, 23:43). `/dev/shm` 62G tmpfs (M).
- **Host env = `/home/nvidia/venvs/navsim-cpu/bin/python`** (py3.9.25 aarch64, uv venv, no system site-packages; `pyvenv.cfg`). `site-packages` (ls; the venv has NO `pip` binary so `pip list` is impossible, versions read from dist-info names): torch 2.0.1, numpy 1.23.4, scipy 1.13.1, shapely 2.0.7, pandas 2.3.3, geopandas 1.0.1, opencv-python 4.9.0.80, hydra-core 1.2.0, omegaconf 2.3.1, pyquaternion 0.9.9, pytorch-lightning 2.2.1, torchmetrics 1.8.2, ujson 5.11.0. `zz_navsim_v2_devkit.pth` -> `/home/nvidia/navsim-thor/src/navsim-v2`; `zz_nuplan_devkit.pth` -> `/home/nvidia/navsim-thor/src/nuplan-devkit`. **navsim v1.1 is NOT the default**: `navsim-thor/src/navsim-v11/navsim` exists and has `COMFORTABLE = 2` (pdm_enums.py:168); the v2 tree returns 0 hits for `COMFORTABLE`. The thor wrapper puts v11 first on PYTHONPATH.
- Trainer env `/home/nvidia/venvs/tanitad-train` (py3.12.3, torch 2.13.0+cu130, numpy 2.5.1): **no** shapely / nuplan / navsim (M, ls | grep). So the labeller MUST go through `--r10-label-python /home/nvidia/venvs/navsim-cpu/bin/python` (the `_SubprocPool` path).
- `taniteval` on Thor: `/home/nvidia/r8ns/nt/launch_tree/taniteval/taniteval/bench/navsim/bridge.py` and `/home/nvidia/r8ns/code/tree/taniteval/...` (M). `navsim_pdm_targets.py` / `navsim_dac.py`: **not on Thor** (find under navsim-thor, r8ns/code, r8ns/nt/launch_tree, r8ns/nt/code -> none); on the pod at `/workspace/refe/l3/pkg_l3/refe/{navsim_pdm_targets,navsim_dac,online_labeller,build_metric_cache}.py` (M) and in git (REFe commit 4645be34, I).
- A1's own training on Thor used **no PDM step**: labels were precomputed (`r8ns/nt/labels/a1/*`, `v2ep_a1` 96G). PDM on Thor so far = scoring only: `score_navtest_thor.py` / `navsim_v1_thor.py` under the navsim-cpu venv (navtest reads, M by the files; I by the runs), plus the one Thor-native cache build above (M).
- **Three integration gaps (UNVERIFIED until a worker is started; need the MM, ~0 GPU):**
  1. `navsim_pdm_targets.py` + `navsim_dac.py` must be shipped to a Thor dir (the argv `--r10-pdm-code-dir`).
  2. `refcv10_label_worker.py` does `sys.path.insert(0, code_dir)` only. The navsim-cpu venv's `.pth` puts **v2** (no COMFORTABLE) first, and `_pdm_init` then raises "this navsim is not v1.1". `_SubprocPool` Popen passes no `env`. Fix without touching the trainer env: add `env={..., "PYTHONPATH": "/home/nvidia/navsim-thor/src/navsim-v11:<taniteval root>"}` to the Popen (a 1-line code edit, needs a test + RED arm), or make `code_dir` a staging dir holding a `navsim` symlink to the v11 tree.
  3. `from taniteval.bench.navsim.bridge import knots_to_navsim` needs the taniteval root on the worker's sys.path (same PYTHONPATH fix) and must import under **py3.9** (U: syntax of bridge.py not checked).
- Memory/CPU (U): each worker imports torch 2.0.1 + navsim + nuplan (~1-1.5 GB RSS E); 8 workers ~10 GB on a 122 GB unified-memory box that also holds the GPU job. Thor load average 1.22 now (M, /proc/loadavg).
- Rasterio: the 10-20 RUNBOOK said Thor's `rasterio` is an import stub; the Thor-native cache build nevertheless finished rc 0, so the metric_caching path does not need it (M, counts.json).

## 3. Thor disk plan (candidates ONLY; nothing deleted; `df -h /`: 937G size, 873G used, **17G avail**, 99 %, M)
A1X-C needs (I, 2026-12-03 RUNBOOK): ~8 GB new (ckpts 1.5 GB each, E), MIN_FREE_G floor 12-20 GB -> **~28 GB free to start**. R10-SCR needs ~42 GB cache + ~8 GB ckpts + floor -> **~62-70 GB**. (R10 runs after A1X-C; A1X-C's ckpts can be trimmed afterwards.)

Do not touch (needed): `r8ns/nt/v2ep_a1` 96G (A1 training data), `nt/labels` 9.0G, `nt/runs/nt-a1-s0/ckpt_12478.pt` + `ckpt_ema_12478.pt` (A1X-C staging source), `r8ns/navtrain` 20G (navsim_logs 14G + maps + frame bank = the cache build input), `r8ns/navtest` 27G (needed by the E3/navtest reads), anything under `r9e3/runs/E3_READ` and `r9e3/runs/r9e3-K2DC02` until the scored read ends (~23:30Z), `Keys`, git.

| tier | path (all under `/home/nvidia/r8ns/` unless noted) | size (M) | why free-able / where banked | owner | check before delete |
|---|---|---|---|---|---|
| 1 | `nt/gate_009d1cbad678_nt-a1-s0.refused_b1stage`, `.refused_pidecision` (and the `.out.refused_*`, `.refused_disk60`, ~1 MB) | 3,418 + 3,418 MiB = **6.7 GiB** | refused A1 gate attempts; smoke/G-LIVE outputs re-creatable by re-running the gate | MM / EvalFlyWheel (A1 launch) | confirm `ev_*.tar` / `devbox_evidence_*` hold the evidence (they exist, ~820K each) |
| 1 | `nt/gate_009d1cbad678_nt-a1-s0/smoke` (keep `PASS_009d1cbad678.json`, `ctx.json`, `evidence`, `logs`) | 3,417 MiB = **3.3 GiB** | G-LIVE smoke scratch; re-creatable | MM | keep the PASS token file |
| 2 | `nt/nt_superseded_20261025.tar.gz` | 11,085,776,437 B = **10.3 GiB** | MM's own "aside compress" of superseded A1 files (`aside_compress.log`: n=108,622, md5 d726a7a4...) | MM | U: is it banked (HF / E: / sha256)? Do not delete the only copy |
| 2 | `nt/runs/nt-a1-s0/ckpt_{0,1560,3120,5000,6239,9359}.pt` + `ckpt_ema_*` (12 files x 403 MB) | **~4.5 GiB** | A1 intermediate snapshots; the 12478 pair stays | MM | U: banked on HF? registry row |
| 3 | `r9e1/runs` | 16,747 MiB = **16.4 GiB** (10 arms ~1.3 GB) | refcv9 E1 arm run dirs | **refcv9 MM** | each arm's ckpt banked + sha256-verified; DEL_THOR_2026-11-07.txt shows a prior sweep of this tree |
| 3 | `r9e2/runs` (K0, K2DC, K2DC02, K2DC02s1, K2M1N20, E2_READ_K2DC) | 25,120 MiB = **24.5 GiB** | refcv9 E2 arms | refcv9 MM | same |
| 3 | `r9e1/read_v2` 7.4, `read` 1.8, `mapcal_fit` 1.8 | **~11 GiB** | read/dump outputs | refcv9 MM | results banked in repo? |
| 3 | `r9e3/runs/D1_READ` 1.5, `r9e3/runs/r9e3-K2DC02-d1` 1.8 | **~3.3 GiB** | finished D1 read + arm | refcv9 MM | after E3 read ends |
| 4 | `mapft` 7.3, `l7cap` 5.8, `banks` 11, `navtrain_sel/wiseft` 4.9, `r9dump` 4.3 | **~33 GiB** | old asides, mtimes 2026-10-21..11-27 | U | ownership + bank U; lowest confidence |
| ? | ~190 other dirs in `/home/nvidia` (gate_*, bx_*, cl_*, refcv*, _thor_backup_*, ...) | not measured (du of `/home/nvidia` exceeded 110 s, killed) | many look like old gate/test folders | U | needs a background du by the MM |

Totals: tier 1 = **10.0 GiB**; tiers 1+2 = **24.8 GiB** (-> 41.8 free: enough for A1X-C); tiers 1-3 = **80 GiB** (-> 97 free: enough for the R10 cache + ckpts + floor). Tier 4 is spare. `/dev/shm` (62G free tmpfs) is NOT a safe home for a 42 GB cache: it is RAM on a unified-memory box (67 GB available with a job running) and is lost at reboot.

## 4. Options
Per-token numbers: cache build 1.41 CPU-s (M, Thor, sequential); label 1.17 CPU-s per token (I, pod x86; Thor not measured); R10 step = 16 tokens x 149 candidates.
| option | cost | risk | verdict |
|---|---|---|---|
| (a) build the full cache on Thor (`navsim_v1_thor.py --script metric_caching`, the exact command that built the sample, train split = the 99,400 pool tokens) | **~38.9 CPU-h** (M-based): 14 procs ~2.8 h, 8 procs ~4.9 h, 4 procs ~9.7 h; **~42 GB disk**; zero downloads (logs + maps already on Thor) | disk (needs tier 1-3 deletes first); the sample build was `worker=sequential`, so a parallel Hydra worker on aarch64 is U; contention with the E3 read / A1X-C loaders if run concurrently (run niced, 4-6 procs, overlapping the multi-hour A1X-C bind+gate, CPU-light) | **RECOMMENDED** |
| (b) copy an existing cache | no source for the train pool (section 1). The pod has only the sample + navtest | - | not possible |
| (c) sidecar labeller on the pod / box 2 | each step must ship the fan (~300 KB, E) and wait for 20.5 CPU-s of labels on shared pod CPU (15.3-core quota, REFe Level 3 + v8proof running); also needs the 42 GB cache on the pod (pod-side build = same 39 CPU-h on shared cores, PI money) | WAN round trip + home uplink saturated by Drive sync; box 2 is fragile (BSODs) and has no NAVSIM; lag-0 is NOT broken logically (labels still for the same fan) but wall time per step becomes uncontrolled | reject |
| (d) PREREG s.7 variant: labels hidden behind the backward | env/cache needs unchanged; saves most of the +2.6 s/step (est. 11.7 -> ~9.5 s/step, under the 9.8 cap); a trainer-step build (touches the gradient-share readers) | new code, new tests, RED arms | do AFTER (a) if the PI will not approve ~12 s/step; independent of the blocker |
| (e1) build only a log-disjoint subset (e.g. 50 % of logs, ~21 GB, ~19.5 CPU-h) | halves disk and CPU | changes the lever (masked tokens, 2 % failure guard would trip), a different arm | reject without PI |
| (e2) slimmer REFe D9 "parts" format instead of the full pkl | ESTIMATED 328 KB/token (~32.6 GB) | needs REFe's `build_metric_cache.py` (2.5-4.9 s/token I = ~70-135 CPU-h) | reject: slower, only ~22 % smaller |
| (e3) cache in `/dev/shm` | no disk needed | RAM on unified memory; lost on reboot | reject |

## 5. Recommendation: option (a), in this order (all CPU, no download, no GPU)
1. MM checks the bank status of tier 2 and tier 3 (HF sha256 / repo), and frees **>= 55 GB** by literal-path deletes (tier 1 + 2, then refcv9 tier 3 with the refcv9 MM's yes). Gate it on `df` reading >= 70 GB free before the build starts.
2. After E3 ends (~23:30Z) build the cache on Thor into a NEW dir (e.g. `/home/nvidia/r8ns/nt/r10_metric_cache`): `nice -n 19 ionice -c3`, 6 procs, one command per log chunk so it is resumable; verify with the same independent `ZZCACHE`-style check (rows == tokens, 0 missing, no backslash rows) and a spot `load_parts` on a few tokens in the navsim-cpu venv (U).
3. In parallel (MM, 0 GPU): ship `navsim_pdm_targets.py` + `navsim_dac.py`; land the 1-line PYTHONPATH fix in `_SubprocPool` (v11 + taniteval before the venv's v2 `.pth`) with a test; set `--r10-label-python /home/nvidia/venvs/navsim-cpu/bin/python`, `--r10-metric-cache <dir>`, `--r10-pdm-code-dir <dir>`; run one worker end-to-end on the 2,089-token sample (this also measures the real Thor label cost, today INHERITED).
4. If the PI will not approve ~11.7 s/step (cap 9.8), build option (d) next.
Time: the cache build (~3-5 h wall) fits inside A1X-C's bind + gate window; R10 stays blocked only on disk + the integration fixes + the PI cost approval + the PREREG seal.
