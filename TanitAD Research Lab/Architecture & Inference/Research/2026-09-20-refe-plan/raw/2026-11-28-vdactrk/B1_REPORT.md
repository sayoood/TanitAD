# B1 report: head trainer + launch-gate profile, with AMENDMENT_2 (PREREG_VDAC_TRK; MM-assigned 2026-11-29)

CPU only, no download, no git write. Sources: `E:/Projects/TanitAD-artifacts/vdactrk/build/b1/refe/`. Pre-edit copies: `build/b1/raw/2026-11-28-vdactrk/before_amend2/` (delete once landed and verified). Files I edited were converted CRLF -> LF (the repo norm).

## B1b (2026-11-29, MM-assigned): frame index for all 564 logs + a correct-environment suite re-run (READ THIS FIRST)
Sources still `build/b1/refe/`; new data under `F:/vdactrk_meta/`; the suite's work tree is `F:/vdactrk_meta/suite/` (re-creatable: clean export of `refs/remotes/origin/agent/arch-inf-20260803` = a2dea1ea + the B1 overlay). The local branch ref in the mirror is still 48f89d16; the suite used a2dea1ea as instructed.

**HEADLINE / DECISION FOR THE MM: the `tanitad` venv has NO `cv2`** (MEASURED: `ModuleNotFoundError: No module named 'cv2'`; python 3.13.5). The trainer's `FrameReader.load` (real G-LIVE smoke and every real run) and `test_vdt.py`'s fixture need cv2. No interpreter on the box has torch + cv2 + pytest together: `driverl-eval` (py 3.11, torch 2.7.1, cv2 4.11) has cv2 and torch but NO pytest; `tanitad` has torch 2.11 + pytest but no cv2. A cp311 cv2 cannot be borrowed into the cp313 venv. I did NOT install anything. Consequences: (a) `test_vdt.py` was run under `driverl-eval` (a plain script, needs no pytest); every other file under `tanitad` (DATA-SCALE's G-SUITE interpreter). (b) The gate's own G-SUITE entry runs `test_vdt.py --fast` with the GATE process's interpreter, so **a gate run under the `tanitad` venv will FAIL its G-SUITE on `import cv2`**, and so would the G-LIVE smoke. Options: run `launch_gate.py` + the smoke under `driverl-eval` (untested here whether `launch_gate.py run` works under py3.11/torch 2.7.1), or have the PI/MM approve `opencv-python-headless` into the tanitad venv (a download; I did not do it).
**Also: C1 is `per_sample_calib: true` (MEASURED from the checkpoint meta)**, so `--calib` is required, and its table must hold the 285 DB-less logs too. `E:/Projects/TanitAD/data/refe_proxy/calib_table_pod_train_grow.json` (sha256 `772c00ab...ab6f`, identical to `_rlfan_work/bank_full/calib_table.json`; copy at `F:/vdactrk_meta/calib_table_564.json`) holds **all 564 wanted logs with 4 cameras x 16 floats** (MEASURED, `build/b1/raw/2026-11-29-vdactrk-b1b/` scripts), and agrees with `refe_m5/calib_table.json` on all 214 overlapping logs. `refe_m5` alone covers only 104 of the 564.

### What changed (file:line, `build/b1/refe/`)
- `vdt_train.py`: parser `--db-root` is now optional (default ""), new `--frame-index`, `--frame-index-sha256` (parser ~L75-82); `VdtConfig` fields + `build_config`; `FileFrameIndex` (bytes sha256 REFUSED, format check, camera check; a missing log or token raises `FrameIndexMiss`, a `RuntimeError` on purpose: not a KeyError / FileNotFoundError, so `present_keys` cannot skip it) and `make_frame_index` (exactly one source; `--frame-index` needs its sha256); `DbFrameIndex.has_log`; `present_keys` uses `has_log`; the build audit gains `frame_source`, `frame_index_sha256`, `frame_index_logs`, `frame_index_logs_missing`, `frame_index_keys_missing`, and a real run REFUSES if any training key / log is missing from the index. Deliberate-regression arms (gate mode only): `vdt_dvb_index_key_dropped`, `vdt_dvb_index_sha_unbound`. `--db-root` still works.
- `vdt_gate.py`: `DATA_FLAGS` gains `--frame-index` (token-bound by sha256); `DVB`: `frame_index: data`, `frame_index_sha256: built`; the registered profiles name `--frame-index` and `--frame-index-sha256 <FRAME_INDEX_SHA256>` and do NOT register `--db-root` (the exact-flag-set refusal rejects it); `check_dvb` judges source == index, argv == built == profile sha256, 0 keys / 0 logs missing, and the data-manifest sha256 of `--frame-index`. `FRAME_INDEX_SHA256` is pinned by the chain (placeholder `@@FRAME_INDEX_SHA256@@` until it ran; if you still see it, the chain did not reach step 3).
- `build_frame_index.py` (new, self-contained; no import from `fetch/`): builds `vdt_frame_index/1` for the label-store keys of the listed logs from OpenScene metadata JSONs and proves parity against the DB rule on every log with a local DB; exit 2 on a missing log/key (no index written), 3 on any parity difference.
- `test_vdt.py`: fixture now builds a synthetic meta + index through the real builder; argv uses `--frame-index`; new `t_frame_index` F1-F11 (lookup == DB rule 48/48, missing key/log refused, sha256 check, source exclusivity, `--db-root` still works, hole -> audit + G-DVB FAIL, `present_keys` does not skip a hole, builder exit codes 0/2/3); the two new arms in the regression list; **W6 fixed**: the earlier agent's mutation re-seeded the generator before the drop_last leftover draw (RandomSampler's trailing `randperm` advances it), so the "replay" never replayed and W6 read FAIL on its first real run (MEASURED, both torch 2.7.1 and 2.11); it now ends the epoch the way `EpochStream` does, then re-seeds.
- `test_s1zsm_gate.py` (copied from the tip, edited): the 3 `refe_vdt_*` names added to the NEW-profile set pin (L141). `test_safehead.py` needed no edit (its pin is `<=`, L369).
- `launch_gate.py`: unchanged this round (`raw/2026-11-28-vdactrk/launch_gate_vdt.diff` stays valid).

### Environment proof (inline, < 4 min)
`test_vdt_dump.py` (B2, whole file, pytest, tanitad venv, `--basetemp F:/vdactrk_meta/suite/tmp/b2_basetemp`): **12 passed in 19.85s** (`F:/vdactrk_meta/suite/logs/inline_test_vdt_dump.log`, rc 0). Note `TANITAD_REFE_PKG` must be a Windows-form path (`F:/...`), not `/f/...`.
A partial `test_vdt.py` under `driverl-eval` (killed by my own 235 s timeout; `F:/vdactrk_meta/suite/logs/test_vdt_probe.log`): 64 PASS lines, every F1-F11 PASS, the one FAIL was W6 (fixed above); not a pass count.

### Frame index (see `F:/vdactrk_meta/FRAME_INDEX_REPORT.json` for the numbers; PENDING until the chain below finishes)
Data: `F:/vdactrk_meta/frame_index_564.json` (+ `frame_index_564.sha256`), built from the 325 JSONs the fetch agent already extracted (`F:/vdactrk_frames/_fetch/meta`: 312 DB-less + 12 verify) plus the 240 remaining logs streamed from `openscene_metadata_trainval.tgz` into `F:/vdactrk_meta/meta/` (one stream, `HF_HUB_DISABLE_XET=1`, restricted unpickler of `fetch/vdf_meta.py`; first two launches were killed by SIGINT because I had not passed the WMI CreateFlags; the third carries them). The index holds exactly the label-store keys of the 564 logs. Parity is run over EVERY log that has a local DB (about 252); the report gives keys / identical / differ / unresolved.

### Suite re-run: PENDING (detached chain, `build/b1/raw/2026-11-29-vdactrk-b1b/run_suite2.sh`, launched via WMI with CreateFlags 0x08000200)
Waits for the metadata stream (`F:/vdactrk_meta/meta2.rc`), builds + proves the index, pins its sha256 into `vdt_gate.py` (build copy and work copy), then runs each file gated on >= 5.5 GB free commit: B2 `test_vdt_dump.py`, `test_vdt.py` (driverl-eval), `test_launch_gate.py` (full), `test_vdac_gate, test_scorer1p6_gate, test_safehead_ds, test_safehead, test_div_gate, test_dose_gate, test_field_p7_profile, test_rep_gate, test_scorerft_profile, test_s1zsm_gate, test_gate_suite_prerun, test_gsuite_tail`.
- Logs: `F:/vdactrk_meta/suite/logs/<file>.log` + `.rc`; progress `F:/vdactrk_meta/suite/logs/chain.log`; the end marker `F:/vdactrk_meta/suite/logs/DONE` (one line per file: rc + its last lines). If the stream or the parity fails the chain stops with `FAILED_STREAM` / `build_index.rc != 0` and no suite runs. A file that did not run is DID-NOT-RUN, not a failure count.
- Pass counts to quote come from those logs only: `test_vdt.py` `<n>/<m> checks passed` + `ZZVDT_PASS`; `test_launch_gate.py` `ZZLG_FULL_PASS <n>`; pytest summary line for `test_vdt_dump.py`.
- Cleanup owed once landed and verified (all mine): `F:/vdactrk_meta/suite/` (work tree + tip export + tmp + b2_basetemp), `F:/vdactrk_meta/meta/` (re-creatable, ~100 MB; keep `frame_index_564.json`, the report, `calib_table_564.json`), `build/b1/raw/2026-11-28-vdactrk/before_amend2/`.

### G-LIVE smoke command (NOT RUN: needs the GPU lock-free CPU slot and the MM's go; frames of archive 144 exist: 6 POOL50 logs, 256 keys, 3 of the 6 logs have no local DB)
Interpreter: one with torch AND cv2 (see the headline). `present_keys` takes the first 3 sorted logs with frames on disk and in the index: `2021.06.14.13.27.42_veh-35_01342_01461` (has DB), `2021.06.14.18.13.35_veh-26_04412_04536` and `2021.07.09.01.37.16_veh-26_01726_01793` (both DB-LESS, so this proves the new path). Run from the landed `refe/` dir (or `F:/vdactrk_meta/suite/w/refe`):
```
cd F:/vdactrk_meta/suite/w/refe
CUDA_VISIBLE_DEVICES=-1 C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe vdt_train.py \
  --ckpt F:/safehead_cache/ckpt/C1/model_final.pt --ckpt-sha256 f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4 \
  --labels E:/Projects/TanitAD-artifacts/aux_drivable/label_store \
  --exclude-logs E:/Projects/TanitAD-artifacts/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.txt --exclude-sha256 d37db6af79d65e180b3bb33fc94eb24b1ec7dde16e7eaca5e019ccf02bcc71b9 \
  --include-logs E:/Projects/TanitAD-artifacts/vdactrk/POOL50_logs.txt --include-sha256 228af37cf052f4387e11e741138c5c09cb8eb9d2fb91f0c2184008a26da9caa1 \
  --navtest-store E:/Projects/TanitAD-artifacts/aux_drivable/label_store_navtest \
  --frames F:/vdactrk_frames \
  --frame-index F:/vdactrk_meta/frame_index_564.json --frame-index-sha256 $(cut -c1-64 F:/vdactrk_meta/frame_index_564.sha256) \
  --calib F:/vdactrk_meta/calib_table_564.json \
  --out F:/vdactrk_gate/glive_smoke20 --seed 0 --max-updates 10000 --batch 8 --accum 1 --epochs 2 --lr 0.0002 --w-aux 0.1 --warmup 50 \
  --aux-tap visual --aux-depth 2 --aux-feed off --backbone vitl16 --workers 0 --smoke-steps 20 --smoke-batch 2
```
(`--db-root` is gone: the registered arms do not take it. `--calib` verified to hold all 564 logs. `F:/vdactrk_gate/glive_smoke20` must not exist or be empty.) Read `done.json`: `probe.live.head_grad_abs > 0`, `probe.live.trunk_grad_abs_max == 0.0`, `probe.zero_w.head_grad_abs == 0.0`, `probe.positive_control.trunk_grad_abs_max > 0`, `trunk_unchanged true`; `smoke.jsonl`: 20 train rows with finite `bce` / `huber`.

### Superseded: the VOID run-1 notes below (kept for the AMENDMENT_2 record)
The box had 1.0 to 4.1 GB free commit all session (rule: >= 5.5 GB before a heavy run), so I started a detached chain that gates itself on 5.5 GB and then runs everything. Only `py_compile` of the four edited files and a model-free sampler smoke (10,000 batches over 49,841 keys reached, 1 epoch rolled over) were run.
- Chain: `build/b1/raw/2026-11-28-vdactrk/run_vdt_suite.sh` (launched by WMI, cmd PID 75588); work tree = tip 48f89d16 `refe/` export + B1 overlay at `.../scratchpad/w/refe` (the 8 pin-edited gate tests + the VDT files + modified `launch_gate.py`).
- Logs: `build/b1/logs/suite1/<test>.log` and `<test>.rc`; `chain.log`; the file `build/b1/logs/suite1/DONE` appears at the very end (rc per test). Order: B2 `test_vdt_dump.py` (pytest, `--basetemp` in the chain's temp), `test_vdt.py`, `test_launch_gate.py` (static + FULL), then `test_vdac_gate, test_scorer1p6_gate, test_safehead_ds, test_safehead, test_div_gate, test_dose_gate, test_field_p7_profile, test_rep_gate, test_scorerft_profile, test_s1zsm_gate, test_gate_suite_prerun, test_gsuite_tail`.
- Pass counts come from the logs: `test_vdt.py` prints `<n>/<m> checks passed` and `ZZVDT_PASS`; `test_launch_gate.py` prints `ZZLG_FULL_PASS <n>`.
- Expected failure to check first: `test_s1zsm_gate.py` (module-level `set(L.PROFILES) - set(TIP_FP) == {...}`) and `test_safehead.py` were NOT in the earlier agent's 8 pin-edited copies and may need the 3 `refe_vdt_*` names added (and `len(L.PROFILES) == 58`), like `test_dose_gate.py` line 175. If they fail only on that, patch the pin, rerun that file, and land the edited file.
- Cleanup owed: the chain's temp dir `.../scratchpad/w/tmp` (test temp files, mine) and the scratch export `.../scratchpad/w`, `.../scratchpad/tip` (re-creatable from the mirror). Not deleted yet, because the chain may still be running.

## AMENDMENT_2 in `refe/vdt_train.py` (task 1)
- Flags `--include-logs` / `--include-sha256` (parser, `VdtConfig`, `build_config`). The list's BYTES must hash to the declared sha256, else `REFUSED` (`read_list`).
- Training keys = store keys whose log is in POOL50. Every other store log (HC40 and the rest) is BLOCKED: `VdtLabelSource` raises on a label of a blocked log, and the HT-SHUF derangement's domain and range are the pool. Audit fields (in `built.json`): `include_logs`, `include_logs_in_store`, `include_logs_in_excluded`, `include_logs_in_navtest`, `pool_logs_outside_include`, `include_logs_missing_from_pool`, `store_keys_blocked`; a real run REFUSES if any is off.
- `EpochStream` replaces the inline `StopIteration` handling: re-iterates the loader (fresh shuffle from the seed's generator, drop_last); every train row carries `epoch`; `done.json` carries `epochs_completed`; `built.json["sampler"]` records `steps_per_epoch`, `batches_available`, `updates_reachable`. The existing refusal (updates x accum > epochs x steps-per-epoch) stays.
- Arithmetic: 49,841 // 8 = 6,230 batches per epoch; `--epochs 2` = 12,460 >= 10,000.
- `refe/vdt_frame_cost.py` still replicates epoch 1 only and refuses > 1 epoch; it is unchanged (POOL50 was already built by `pool50.py`).

## G-DVB entries and regression arms (`refe/vdt_gate.py`)
- `DVB`: `include_logs: data`, `include_sha256: built`; `DATA_FLAGS` gains `--include-logs` (token-bound by sha256). Profiles pin `--include-sha256 228af37c...5` (full value in the file), `--epochs 2` (was 1), `include_logs 524`, `pool_keys 49841`.
- `check_dvb` judges: include sha256 (argv == built == profile), pool == 49,841, the audit fields above (0 outside the list, 0 in HC40, 0 in navtest), sampler reachability, and the data manifest's `--include-logs` sha256.
- New deliberate-regression arms (each must make G-DVB FAIL): `vdt_dvb_include_ignored` (the include list is read but not applied: the pre-amendment pool) and `vdt_dvb_epochs_drift` (the sampler is built for 1 epoch although the argv says 2). `VDT_MUTATE_NOEXCLUDE` now removes the whole pool filter (HC40 and non-POOL50 keys reach the pool).
- `refe/launch_gate.py` needs NO new hunk for AMENDMENT_2 (the G-DVB table lives in `vdt_gate.py`). `raw/2026-11-28-vdactrk/launch_gate_vdt.diff` is regenerated against the tip's file (tip 48f89d16, LF): 3 hunks, the same as before (profile import, refusal hook, runner branch).

## Tests added (`refe/test_vdt.py`; counts PENDING)
- `t_epochs` W1-W10: the arithmetic; a synthetic 49,841-key index at batch 8 reaches update 10,000 (10,000 batches of exactly 8, 1 epoch rolled over); epoch 1 draws 49,840 distinct frames (drop_last drops 1); epoch 2 repeats no frame and is a different permutation; same seed replays, another seed differs; a mutation that replays epoch 1 is caught; a single pass ends at 6,230 (so EpochStream is needed); the REAL `run()` loop crosses an epoch boundary in a smoke (updates 1-9 epoch 0, 10-12 epoch 1); the registered profiles pin POOL50 and `--epochs 2`; an over-long `--max-updates` is refused.
- `t_include` I1-I4: a wrong include sha256 is refused; an include list holding an HC40 log and an unknown log shows in the audit and makes G-DVB FAIL; every parser dest has a DVB entry.
- Existing R/E/G/B/S/X/P tests updated to the 30-key POOL stand-in (5 of 8 logs; 2 are HC40; 1 is in neither); `t_gate` gains the two new arms.

## SUPERSEDED by B1b above: old G-LIVE smoke command (uses --db-root and an unverified --calib)
Needs `F:/vdactrk_frames` to hold the 4 cameras of at least one POOL50 log. CPU, 20 updates, batch 2. `--db-root` and `--calib` paths are UNVERIFIED (the calib table for C1 per-sample calibration was not located; `E:/Projects/TanitAD/data/nuplan_cam_calib.json` is a different file; omit `--calib ""` only if C1's meta has no `per_sample_calib`, else the trainer refuses).
```
cd <landed refe dir>
CUDA_VISIBLE_DEVICES=-1 C:/Users/Admin/venvs/tanitad/Scripts/python.exe vdt_train.py \
  --ckpt F:/safehead_cache/ckpt/C1/model_final.pt --ckpt-sha256 f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4 \
  --labels E:/Projects/TanitAD-artifacts/aux_drivable/label_store \
  --exclude-logs E:/Projects/TanitAD-artifacts/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.txt --exclude-sha256 d37db6af79d65e180b3bb33fc94eb24b1ec7dde16e7eaca5e019ccf02bcc71b9 \
  --include-logs E:/Projects/TanitAD-artifacts/vdactrk/POOL50_logs.txt --include-sha256 228af37cf052f4387e11e741138c5c09cb8eb9d2fb91f0c2184008a26da9caa1 \
  --navtest-store E:/Projects/TanitAD-artifacts/aux_drivable/label_store_navtest \
  --frames F:/vdactrk_frames --db-root E:/Projects/TanitAD/data/nuplan --calib <calib_table.json> \
  --out F:/vdactrk_gate/glive_smoke20 --seed 0 --max-updates 10000 --batch 8 --accum 1 --epochs 2 --lr 0.0002 --w-aux 0.1 --warmup 50 \
  --aux-tap visual --aux-depth 2 --aux-feed off --backbone vitl16 --workers 0 --smoke-steps 20 --smoke-batch 2
```
Read `F:/vdactrk_gate/glive_smoke20/done.json` (`probe.live.head_grad_abs > 0`, `probe.live.trunk_grad_abs_max == 0.0`, `probe.zero_w.head_grad_abs == 0.0`, `probe.positive_control.trunk_grad_abs_max > 0`, `trunk_unchanged true`) and `smoke.jsonl` (20 train rows, finite `bce`/`huber`). For a real C1 the probe scope is `proj` (scene_proj armed, backbone under no_grad). The gate's own G-LIVE runs the same with 3 steps.

## Manifest
- `build/b1/refe/{vdt_train.py, vdt_gate.py, test_vdt.py, launch_gate.py}` (edited; LF); other VDT files and the 8 pin-edited gate-test copies unchanged.
- `build/b1/raw/2026-11-28-vdactrk/{launch_gate_vdt.diff, run_vdt_suite.sh, before_amend2/}`; `build/b1/logs/suite1/` (chain output).
- Every file above exists in ONE place only (E: artifacts dir); nothing is staged or landed.

## Manifest B1b (2026-11-29)
Code (E: artifacts dir only, ONE copy each, not landed): `build/b1/refe/{vdt_train.py, vdt_gate.py, test_vdt.py, build_frame_index.py (new), test_s1zsm_gate.py (new copy, pin edited)}`; `build/b1/raw/2026-11-29-vdactrk-b1b/{run_meta2.sh/.cmd, run_suite2.sh/.cmd}`.
Data (F: only, mine): `F:/vdactrk_meta/{logs564.txt, logs_todo.txt, have.txt, meta/ (240 new per-log JSONs), meta2.log + meta2_run1.log + meta2_run2.log (killed runs), meta2.rc, frame_index_564.json + .sha256, FRAME_INDEX_REPORT.json, build_index.log/.rc, calib_table_564.json (copy of the refe_proxy table), suite/{tip,w,tmp,logs}}`.
Read-only inputs used: `F:/vdactrk_frames/_fetch/meta` (312 + 12 JSONs), the mirror (archive only), `E:/Projects/TanitAD/data/refe_proxy/calib_table_pod_train_grow.json`.
The frame index and the pinned `vdt_gate.py` exist in ONE place (F: and E: respectively) until the MM lands them; the index is re-creatable from the metadata archive.
