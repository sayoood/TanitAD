# HANDOFF A157 (ADD157 ACTCONS-RH x rollout reach), written 2026-12-06 ~08:00Z by the build/launch agent

## State
Chain `a157_chain.py` launched detached on the pod at 2026-12-06T07:53:39Z (pid in `/workspace/v8proof/run_a157/chain.pid`). Render done (10 argv equal to dry_add157, differing token set empty). 10 CPU selfchecks started (3 at a time, nice 10), then smoke, then 10 runs. Nothing else touched (tree_b2, tree_cdb_pin, run_axrk4, add176, ruled, r8ns).

## Verified (MEASURED)
* `a157/tree_a157` = tree_b2 + RH files; 869 files sha-checked against rhacc10k/tree plus the port (0 bad); trainer 72d85ede, act_cons_rh dbe836ce, v8f_mini 388f453a, hjepa 0dd584d6, v8f_mini_data 2cf0b10e, v8f_dagger b20cc058, v8f_dagger_bank 893dd654; leadspeed.py and v8f_wm_aux_export.py deleted. tree_b2 trainer still 7f93bea7.
* Probes in `a157/probe/` (4 .pt + 2 json) equal AM1 section 4. Probe base shas equal the pod RH_s0 (351bb5f2) and RH_s1 (c387f4ce) checkpoints.
* Chain logic tests: `next_arms/test_a157_chain.py` 5 passed (14 broken selfcheck records each stop; PASS-record binding; render equals dry; budget STOP).

## Paths
Pod: chain `/workspace/v8proof/a157/code/a157_chain.py`, log `/workspace/v8proof/run_a157/logs/chain.log` (and `a157/chain_stdout.log`), markers `run_a157/done/`, `run_a157/SMOKE_DONE`, `run_a157/STOP.txt`, `run_a157/A157_CHAIN.DONE`, ledger `run_a157/GPU_LEDGER.json`, selfchecks `run_a157/selfcheck/<run>/PASS.json`, smoke `run_a157/smoke/C1R1_s0/SMOKE_PACE.json`, runs `run_a157/runs/<run>/` (train/ckpt_last.pt, RUN_RECORD.json).
Dev box: `F:/TanitAD-scratch/v8proof/next_arms/` holds `a157_chain.py`, `test_a157_chain.py`, `watch_a157.sh`, `HANDOFF_A157.md`.

## Next step
1. Run `bash F:/TanitAD-scratch/v8proof/next_arms/watch_a157.sh` in the background (one EVENT line, then it exits). For the second watch after SMOKE_DONE use `--skip-smoke`.
2. On SMOKE_DONE: read SMOKE_PACE.json (pace, 10-run projection against the 5.0 GPU-h bar). On STOP: read STOP.txt, fix the cause, delete STOP.txt, relaunch the same command (done-files and ckpt_last.pt resume the work).
   Relaunch: `cd /workspace/v8proof && (nohup setsid ./venv/bin/python -P /workspace/v8proof/a157/code/a157_chain.py >> /workspace/v8proof/a157/chain_stdout.log 2>&1 < /dev/null &)`; check with `ps -eo pid,args | grep '[a]157_chain'`.
3. On DONE: pull the 10 checkpoints, bank on HF, read with the frozen readers (AM1 section 5 step 6).
A selfcheck STOP names the failed condition and the arm.
