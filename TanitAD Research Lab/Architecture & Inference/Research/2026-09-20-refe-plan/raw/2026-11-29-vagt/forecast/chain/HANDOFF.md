# HANDOFF: VAGT-FORECAST (HF-s0, HF-s1, HF-REP) training chain. BUILT + DRY-REHEARSED, NOT launched (build agent, 2026-12-02)

## State
- `chain/run_fcst_chain.sh` (+ `fcst_env.sh`, `run_fcst_chain.cmd`, `fcst_argv_tool.py`, `check_b.py`, `check_c.py`, `train_assert.py`, `zg_assert.py`, `argv/{s0,s1,rep}.json`) in `vagt/forecast/chain/`. Run dir `F:/vagt_fcst_run` (does not exist yet; the .cmd creates `logs/`, `inputs/`).
- `mintable_hf.patch` (`-p1`, cwd = `refe/`): `MINTABLE_HF` = the three names in `vagt_gate.py`, and `tests/test_vagt_gate_forecast.py` l.147 `mintable is True`. Verified on a fresh export of 53750965 (`C:/Users/Admin/fcstchain_verify/tip`): gate_forecast 14 passed 1 skipped, forecast_train 29, forecast_head 12, zg_forecast 11, `test_launch_gate --static --no-banked` ZZLG_STATIC_PASS 1180. The three HF files also pass in the G-SUITE form (driverl-eval + `pyt_drl`). Logs: `patch_verify.log`, `patch_verify2.log`.
- DRY=1 rehearsal passed: `dry/DRYRUN_1_patched_export.log`. Control: check (b) on the UNPATCHED tip reads FAIL (`dry/CONTROL_check_b_unpatched.log`).

## MM steps
1. Land `mintable_hf.patch` (a closure change: land only when no bound token is live). Check the hunk applies to the tip you land on.
2. `mkdir -p /f/vagt_fcst_run/inputs /f/vagt_fcst_run/logs; printf '%s\n' <40-hex of the landed commit> > /f/vagt_fcst_run/inputs/TIP_COMMIT`
3. Decide the commit/worker question below BEFORE launch.
4. Detach through WMI (CreateFlags 0x08000200): `$env:CMDFILE='E:\Projects\TanitAD-artifacts\vagt\forecast\chain\run_fcst_chain.cmd'`, then `vagt/chain/wmi_launch.ps1.txt`.
5. Watch `tail F:/vagt_fcst_run/CHAIN.log; ls F:/vagt_fcst_run/markers`. The same crash and resume rules as the VAGT chain (`chain.running`, delete `CHAIN.FAILED`, a non-empty `train_<arm>/` without DONE is moved aside).

## Stages (markers in `F:/vagt_fcst_run/markers`)
1 START GATE `START_GATE.DONE`: TIP_COMMIT, export (refe, splits, code, eval, stack/tanitad) to `tip/`, (a) the three cards' sha256, (b) three profiles registered + mintable + routed to forecast_train, (c) 15 forecast files identical to `forecast/build` + `vagt_zerograd.py`, (d) data paths + frame-index and HF_POOL_KEYS sha256, stage HC40 / POOL50 / HF_POOL_KEYS into `inputs/`, ship-manifest, argv cross-check (exact flag set, one lever apart: s1 = seed, rep = hist-mode).
2 MINT `MINT_<arm>.DONE`, `MINT.DONE`: `launch_gate.py run` per arm, CPU by default (`MINT_CPU=1` in the .cmd), no GPU lock. 3 `SEQ_WAIT.DONE`: waits for `mm/seq/after_shuf_seq.DONE` (`inputs/SKIP_SEQ_WAIT` overrides).
4 per arm (default order s0, s1, rep; `FCST_ARMS="s0 rep s1"` reorders): memgate, GPU lock, `forecast_train.py` with the token, `train_assert.py` (levers as BUILT, 3,892 updates, trunk_unchanged), then `zg_forecast.py` + `zg_assert.py` (e_time, w_ego.weight, w_ego.bias carry non-zero exp_avg) -> `TRAIN_<arm>.DONE`, `ZG_<arm>.DONE`; end `CHAIN.DONE`.

## Argv
80 tokens per arm, `argv/<arm>.json` carries a `levers` table with each flag's SOURCE. Parent VAGT recipe (batch 8, 2 epochs, lr 2e-4, warmup 50, fut 8, workers 3, all GATE-PIN) + hist-frames 3, hist-ego 1, hist-keys = `HF_POOL_KEYS.txt` (sha 91903bac...). s0: seed 0 / mode true. s1: seed 1. rep: mode repeat.

## DECISION NEEDED: commit budget (workers)
- `--vagt-workers` is an argv lever, bound by the token, pinned `3` in `vagt_gate.REGISTERED` (also for HF), judged `free` in G-DVB. Chain and I changed nothing.
- Parent VAGT arms: free commit started at 14.5 GB and fell to 1.0-7 GB (MEASURED, `mm/commitlog`), about 13.5 GB peak; s/update 3.64 (MEASURED).
- HF host batch is 566 MB (8 x 3 slots x 4 cams x 512x960 f32), parent 189 MB; 3 workers x prefetch 2 holds 3.4 GB (parent 1.1 GB). ESTIMATED HF commit with 3 workers about 18 GB, with 1 worker about 12.6 GB. The chain's memgate need = (9.7 + 2.9 x workers) GB + 10 % = **20,240 MB at workers 3** (`FCST_TRAIN_COMMIT_MB` overrides). A quiet dev box has about 14.5 GB free, so at workers 3 the chain will WAIT at memgate (safe) rather than start.
- Throughput (loader supply: MEASURED 0.030 s/image decode+resize, so 2.9 s per 96-image batch per worker; GPU time ESTIMATED about 3 x 3.64 = 11 s/update, about 12 h per arm, about 36 h for three): 1 worker still outruns the GPU if the GPU estimate holds. Cost of 1-2 workers is small; the cost of 3 is a commit crash class (the 12-01 shuf crash).
- Options: (a) accept the wait; (b) a one-line patch to the HF `required_flags` setting `--vagt-workers` 1 (my suggestion; a closure change, then regenerate argv with `fcst_argv_tool.py gen`); (c) lower the need with `FCST_TRAIN_COMMIT_MB` and risk a mid-run crash (no resume exists: the trainer saves every 1,000 updates but never loads).

## Data paths
All present (probed): C1, frame index (sha ok), calib table, `F:/vdactrk_frames` (567 entries), both label stores, no-DB list + meta, nuPlan DB root, HC40/POOL50 lists, `HF_POOL_KEYS.txt`, `pyt_drl`. Only `mm/seq/after_shuf_seq.DONE` is absent (expected, written by the sequencer). F: has 32 GB free; the export is about 0.35 GB (+ refe tests). `F:/vagt_fcst_run` scratch to delete when verified: `tip`, `tmp`, `gate_*`.

## UNVERIFIED
G-LIVE on real frames with the forecast trainer (CPU mint will be its first real run); the real history-frame paths of `hist_frames` (card sec 13); `train_assert` / `zg_assert` were tested on synthetic reports only.
