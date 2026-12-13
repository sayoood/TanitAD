# R10 S3 WP10 prep kit (2026-12-11): strategic label store + R10-F const table, built on Thor the moment R10-WPS finishes

CPU only, no network from this kit's authoring. Files: `thor/r10s3_wp10_chain.sh`, `dev/ship_wp10.sh`, `tests/`.
Outputs feed launch_gate's `R10S3_L8_FLAGS` (`--r10-str-labels` path + `--r10-str-labels-md5`) and `R10S3_CONST_FLAGS` (`--r10-hier-const` path + `--r10-hier-const-md5`), `launch_gate.py:1467-1468`.

## Derived values (source quoted)
| value | derived from |
|---|---|
| `--now-row 9` | `refcv10_str.py:77` DEFAULT_NOW_ROW = trainer raw row of t0 (same as R10-WPS / R10-BEV stores) |
| `--lat-variant a` | `refc_v3_train.py:14241` `--r8-v9-lat-variant` default a; R10-WPS argv carries `--r8-v9-lat-variant a` (config head, l.187) |
| rows source | `--v9-release v9_labels_nt_train.npz --v9-md5 <md5>` (md5-bound `load_v9_release`, `build_r10_hier_const.py:121-126`); `--rows-npz` is the test/extract path and is NOT used |
| `--aux` | `tanitad.r10_hier_aux/1` (`refcv10_hier.py` Q-D, `build_r10_hier_const.py:AUX_KEYS`). **No producer script exists in the repo**; the chain cannot make it |
| store file | `r10_str/1` zip (`refcv10_str.py:69`, `build_r10_str_labels.py` writes `<out>` + `<out>.build.json`), name default `r10_str_navtrain_v1.zip` |
| const file | `r10_hier_const.json` (`launch_gate.py:1595`, MM Q-W8-2), plus `.md5` |
| finished run | `summary.json` has `"done": true` AND `"zerograd_gate"` (`sup_refcv7.sh:246-247`); a done marker without the record is not finished (`:251-255`) |
| builders read | token table, logs dir (strategic); v9 release + aux (const). `s2_labels_nt_train.jsonl.gz` is read by neither builder: existence + md5 only, in the record |

## MM questions (each is a REQUIRED variable or a stated default)
1. `AUX_NPZ`: who builds the `r10_hier_aux/1` file (gt_lat3/gt_lon6 via `r8_before_forward`'s tagger on `traj_tgt`, 2 s goal, normalised constraint targets)? No script exists. Until it does, run with `WITH_HIER=0` (strategic store only; R10-H does not need the const table).
2. `OUT_DIR` (new dir under `/home/nvidia/r8ns/nt/labels/`) and, if not the defaults, `STR_NAME` / `CONST_NAME`.
3. `STR_PYTHON` (navsim-cpu venv) and `HIER_PYTHON` (needs numpy + torch: `refcv10_hier` imports torch). Same venv or not is a Thor fact.
4. `V9_MD5`: R10-WPS's config carries `65bf1f62461913d05732944d51ba13c2` (INHERITED); the chain checks the file against whatever you pass.
5. `WORKERS` (default 6 of 14 cores) and `ALLOW_FAILURES` (default 0 = strict), `MAX_PROJECTED_S` (21600). Q-W4-4 / Q-W4-5: the timing run and the record carry the loader depth outcome (`n_failed`, `masked_by_short_log`) and `n_ok/n_masked`; the minimum valid fraction is yours / WP9's, not enforced here.
6. `TRAINER_PATTERNS` (default `refc_v3_train.py v8f_mini_train.py refcv8_train.py`): add any other trainer you want to block on.

## Exact Thor steps (MM)
```
# dev box
REPO=C:/Users/Admin/tanitad-push bash FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-r10s3-wp10/dev/ship_wp10.sh <commit40> C:/Users/Admin/wp10ship     # ~2 min; prints md5s
scp C:/Users/Admin/wp10ship/wp10_tools_<c12>.tar C:/Users/Admin/wp10ship/wp10_tools_blobs_<c12>.tsv FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-r10s3-wp10/thor/r10s3_wp10_chain.sh nvidia@thor:/home/nvidia/r8ns/wp10/
# Thor, AFTER R10-WPS has finished (extracting is a file copy, but do it once the trainer is gone if in doubt; DRY runs bash + sha1sum only, no Python)
mkdir -p /home/nvidia/r8ns/wp10/tools_<c12> && tar -xf /home/nvidia/r8ns/wp10/wp10_tools_<c12>.tar -C /home/nvidia/r8ns/wp10/tools_<c12>
export TOOLS_TREE=/home/nvidia/r8ns/wp10/tools_<c12> BLOBS=/home/nvidia/r8ns/wp10/wp10_tools_blobs_<c12>.tsv OUT_DIR=/home/nvidia/r8ns/nt/labels/r10_s3 \
       STR_PYTHON=<navsim-cpu python> WITH_HIER=0        # or WITH_HIER=1 HIER_PYTHON=... AUX_NPZ=... V9_MD5=...
bash /home/nvidia/r8ns/wp10/r10s3_wp10_chain.sh DRY                                  # prints every command, builds nothing
# arm (detached; no ssh hold):  watch for ZZWP10-DONE / ZZWP10-REFUSE_ in $OUT_DIR/wp10_chain.status
nohup setsid bash /home/nvidia/r8ns/wp10/r10s3_wp10_chain.sh RUN > /home/nvidia/r8ns/wp10/chain.out 2>&1 < /dev/null &
```
After `ZZWP10-DONE`: copy `launch_values` from `$OUT_DIR/wp10_record.json` into `_R10S3_STR_LABELS_MD5` / `_R10S3_HIER_CONST_MD5`; keep the tools tree (record cites its commit). The chain deletes only its own `.wp10_work.<pid>` dir (and only on success); a refusal keeps it for diagnosis.
Refusal codes: 9 usage/variable, 10 input/output, 11 tools tree not verified, 12 wait timeout, 13 trainer started / run not finished before a build, 14 timing, 15 strategic build, 16 const build, 17 install.
Not covered: a trainer that STARTS during a build is only caught before the next build, not killed. The timing projection is ESTIMATED (first rows span few logs).

## Tests (Git bash; whole file per process)
`python -m pytest -q -p no:cacheprovider --basetemp=C:/Users/Admin/wp10prep/bt_<n> tests/test_r10s3_wp10_chain.py` and `.../tests/test_ship_wp10.py`.
Includes RED arms: a chain whose wait ignores the zerograd record, and one that ignores a running trainer, must be caught by the scenario.

## MM notes (MM 4a3d05, 2026-12-11, before the Thor ship)
* ⛔ **`STR_PYTHON` must be Thor's `/home/nvidia/venvs/tanitad-train/bin/python` (Python 3.12), NOT `navsim-cpu` (Python 3.9):**
  `stack/tanitad/refs/refcv10_str.py:341` declares `@dataclasses.dataclass(frozen=True, slots=True)`; `slots` exists from Python 3.10, so on 3.9 the
  builder dies at import. The builder imports only the standard library, numpy and `tanitad.refs.refcv10_str` (`build_r10_str_labels.py:14-30`).
  Caught by a Python-3.9 grammar + keyword check on the dev box; confirmed on Thor by an import probe before arming.
* **`V9_MD5` = `65bf1f62461913d05732944d51ba13c2`**: MEASURED by `md5sum` on Thor 2026-12-11 (`/home/nvidia/r8ns/nt/labels/a1/v9_labels_nt_train.npz`).
* **`WITH_HIER=0` until a producer exists.** No script produces the `tanitad.r10_hier_aux/1` npz that `build_r10_hier_const.py --aux` requires
  (`build_r10_hier_const.py:7, :37`). R10-H does not need the const table; R10-F does: open item `R10S3-HIER-AUX`.
* `OUT_DIR=/home/nvidia/r8ns/nt/labels/r10_s3`; store name default `r10_str_navtrain_v1.zip`; `WORKERS=6` of 14 cores.

## CORRECTION 2026-12-13 (MM 4a3d05): the `STR_PYTHON` note above is wrong
`tanitad-train` loads `refcv10_str` but has no `navsim`, which the builder imports only when it opens the first log, so the import probe passed. Neither venv works alone.
Use `thor/wp10_env_fix.sh` (`STR_PYTHON=navpy39.sh`, `LOGS_DIR=.../navsim_logs/trainval`, `NUPLAN_MAPS_ROOT`). Evidence: `../2026-12-13-thor-read-trials/TRIAL_REPORT.md`, addendum.
