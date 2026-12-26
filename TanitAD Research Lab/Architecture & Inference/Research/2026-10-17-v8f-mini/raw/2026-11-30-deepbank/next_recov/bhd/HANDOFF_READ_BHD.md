# HANDOFF_READ_BHD (2026-12-10)
State: the B-hd read is built and tested; nothing was launched except the mutants job. The read driver is NOT started (the MM launches it).
Prereg: `next_recov/l2/PREREG_L2_BHD.md` sha256 7705a553... (matches PREREG_L2_BHD.sha256; P0 checks both).

## What passed (MEASURED)
* `test_bhd_read.py`, whole file: 48 passed (`pytest_run.log`, 335 s, CPU); the last test edit (removing a call that could roll a real BHD checkpoint once one exists) is re-verified by the green control of the mutants run.
* Port check on real banked data: the ported read (`bhd_read.primary("L2B","T6")`) on `next_recov/l2b/out/t1` + `l2b/replay/REC_L2B_s*.npz`
  reproduces `l2b/RESULT_L2B.json` D_B -0.03502560026483726, CI [-0.10753938657225139, 0.036790899015560055], per-seed D
  [0.021782934356834788, -0.09183413488650934] with max abs diff 0.0 (`PORT_CHECK_L2B.json`; test asserts <= 1e-9). Same-breath control:
  swapped sides read the opposite sign.
* r_K on the banked L2B dv_hat runs reproduces the diagnostic 0.0143 / 0.0101 (HEAD-SILENT) in the test.
* Argv rule: 16 rollouts pass (`ARGV_DIFF.json`): T9r = the dose read's T9 argv (rebuilt from T6's banked argv + `dose/ARGV_DIFF.json`) with only
  `--tree` (read_tree_l2b), tag, out/log paths changed; BHD = T9r's argv with only ckpt, tag, paths changed; 8 blind argvs differ in one mode flag.
* Build smoke: `bhd_roll.py T9r_s0 aged --smoke 2` ran through read_tree_l2b with T9_s0's checkpoint, rc 0, 2 dump files (output deleted, logged).
* `diag/dvhat_replay.py` is byte-identical to l2b's (sha256 d4e3b819...).
* Mutants: see `MUTANTS_RESULT_BHD.txt` (48 mutants + green control; job `run_mutants.cmd`, rc in `mutants_run.rc`).
  Mutants that matter to the brief: excess sign, control side swapped to T6, C1 bar loosened, blind reads under any name, head-name thresholds, P0 sha.

## UNVERIFIED / not run
* No T9r or BHD rollout, replay, C1 or dv_hat run exists yet (C1 itself is the first end-to-end number: D_T9r vs the dose read's -0.5472 / -0.5363).
* `bhd_engine.py` (four families) was only run with `--dry`; the frozen readers were never fed the kind names `T9r` / `BHD` (no regex on names was found; a
  failure is recorded in BESIDE_FAMILIES.json and never blocks the name).
* The BHD arms do not exist: `lever3/runs/BHD_s*/ARM_DONE` and `C:/Users/Admin/deepbank/bhd_chain.rc` (must read `RC 0`) are awaited by the driver.
* The blind rollouts (only after HD-LOWERS) were built and argv-tested, never run.

## The one launch command
`C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I F:/TanitAD-scratch/rollhist/deepbank/kit10/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/next_recov/bhd/run_bhd_read.cmd`
(verify the PID; progress `run_bhd_read.out`, `BHD_SEQ.json`; `BHD.done` and `run_bhd_read.rc` at the end). It does at once (no BHD data): P0, argv diff, 4 T9r rollouts
(aged first; F: >= 3 GiB check, else STOP_F_DISK_LOW), 2 T9r replays, C1 (a failed C1 stops with STOP_C1_FAILED). Then it polls every 60 s (cap 72 h) for both
ARM_DONE + checkpoints + bhd_chain.rc `RC 0`; then 4 BHD rollouts, 2 replays, 2 dv_hat replays (--max-windows 20), engine, read. Only if the name is HD-LOWERS: 8 blind
rollouts and a second read. A relaunch skips finished steps, appends to BHD_SEQ.json, and moves a failed BHD.done aside.
Outputs: `RESULT_BHD.json`, `BESIDE_FAMILIES.json`, `BHD_SEQ.json`, `BHD.done`, `C1_T9R.json`, `diag/DVHAT_BHD_s*.json`, `replay/REC_T9r_s*.npz`, `replay/REC_BHD_s*.npz`.
Rough cost: T9r side 4 rollouts + 2 replays, BHD side the same + 2 dv_hat runs; CPU, memory-gated (11 GiB start, 1 GiB kill), one heavy job at a time.

## Open housekeeping
* After `mutants_run.rc` exists: read MUTANTS_RESULT_BHD.txt (last line must say ALL RED, 48 of 48). A NOT CAUGHT mutant = a test gap: close it in test_bhd_read.py, rerun
  `run_bhd_mutants.py <name>`. Do not edit bhd/*.py while the mutants job runs (each mutant copies them).
* Own temp still on disk (delete by literal path, log in DELETIONS.log): `bhd/tmp/tmpbbmvuyom`, `bhd/tmp/tmprb01ujqu`, `bhd/tmp/torchinductor_Admin`, `bhd/tmp/mut` (the job deletes its own), `bhd/__pycache__` if it reappears.
* Integration: nothing is staged or committed (brief rule 1); the MM lands `next_recov/bhd/` with its own lander.
