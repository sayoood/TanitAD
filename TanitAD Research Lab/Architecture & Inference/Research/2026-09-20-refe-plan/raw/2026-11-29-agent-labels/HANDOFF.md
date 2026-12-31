# agentlab label store - HANDOFF (2026-11-29)

State: all code written and smoke-tested. A detached chain (cmd.exe PID 45412, BelowNormal, CPU only, CUDA_VISIBLE_DEVICES=-1) runs:
1. C-OBS lag0 then lag1 (navsim venv)  -> build/ctrl_obs_lag{0,1}.json, logs build/ctrl_obs{0,1}.log
2. C-PKL lag0 then lag1               -> build/ctrl_pkl_lag{0,1}.json, logs build/ctrl_pkl{0,1}.log
3. writes `agentlab/CONTROLS_DONE`
4. `build_all.py` (252 logs, resumable per log, skips existing npz) -> `agentlab/label_store/<log>.npz`, log build/build.log, writes `agentlab/BUILD_DONE`
5. `finalize.py` -> `agentlab/MANIFEST.json`, `agentlab/LABELS_REPORT.md`, `agentlab/FINALIZE_DONE` (contains verdict=PASS/FAIL)

Check completion: `agentlab/FINALIZE_DONE` exists. Progress: `ls agentlab/label_store | wc -l` (target 252); `tail build/build.log`.
ETA: ~0.2 s/token, 23,628 tokens -> roughly 1-1.5 h. Expected store ~0.45 GB (smoke: 18 KB/token).

If the chain died (check `Get-Process` for PID 45412 and the python children by explicit PID only): rerun from `build/` with
`cmd /c run_chain.cmd` via WMI (CreateFlags 0x08000200, stdin < NUL); build_all skips finished logs; delete any `*.tmp.npz` in label_store first (own temp file).

Pass criteria: C-PKL lag0 and C-OBS lag0 PASS; lag1 regression arms FAIL; finalize verdict PASS. Any lag0 failure voids the store.
Commit-free memory must be >= 5 GB before relaunch.
