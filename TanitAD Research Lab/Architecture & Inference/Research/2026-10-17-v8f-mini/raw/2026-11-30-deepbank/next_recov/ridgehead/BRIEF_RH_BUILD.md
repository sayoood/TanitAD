# Brief: build the RH proxy read (PREREG_RIDGEHEAD), CPU only (MM, 2026-12-18)

Read first: `E:/Projects/TanitAD/Project Steering/AGENT_OPERATING_STANDARD.md` (preamble), then
`F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead/PREREG_RIDGEHEAD.md` (FROZEN, sha256 in `PREREG_RIDGEHEAD.sha256`; do not edit it).
Work folder: `F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead/` (call it RH/). Everything you write goes there.

## Goal
The code that turns the frozen prereg into its name: fit, rollouts and read, each implemented as written. You build and test. You do NOT run the full
rollouts or the full read; the MM launches them. Priority order: (1) `fit_rh.py` + its test, (2) `rh_roll.py` + C1 identity smoke, (3) `rh_read.py`
+ tests + mutants, (4) `run_rh.py` driver + `.cmd`. Bank each one as you finish it (a file on disk plus a line in `RH/HANDOFF_RH.md`).

## Inputs that already exist
* Training-clip records: being written now by the MM's `RH/run_rh_rec.py` into `RH/out/rec/BS_s{0,1}_h.npz` and `_code.npz` (keys: `h_own` [n,1024],
  `ci`, `t0`, `dv`, `own_v`, `has`; `_code.npz` also `logged_v`). Its smoke file `RH/out/rec/SMOKE_BS_s0_*` appears first. Target y = -dv.
  If the full records are not there yet, test on the smoke file and on synthetic data. Never start or stop `run_rh_rec.py`.
* Eval references to port, never edit: `next_recov/bsr/bs_roll.py` (rollouts), `bs_read.py` (read, controls, bootstrap, decomposition),
  `bs_engine.py` (four families), `test_bs_read.py`, `run_bs_read_mutants.py`, `diag/dvhat_replay.py` (records dv_hat during a replay).
  The control is BS's banked rollouts `next_recov/bsr/out/t1/I10BS_{RR50E1P30,RR50E1}_s{0,1}` (argv.txt inside); T9r for the beside cell as in bs_read.py.
* The model swap point: `read_tree_l2b/stack/tanitad/models/v8f_mini.py:987` `_along_shift`: `dv = self.along_head(h.float())` ([B, 1]).
  `next_recov/codecarry/codecarry.py` shows how to patch `V8FMini` at import with a `sys.meta_path` finder (no edit of the tree). Use that pattern.

## What to build
1. `fit_rh.py K`: ridge per the prereg's Fit section; writes `RH/out/readout_s{K}.npz` + `fit_s{K}.json` (lambda, fold skills, sha256 of inputs, the
   C3 numbers). Test on synthetic data with a planted linear signal (must recover it) and a null (skill near 0).
2. `rh_roll.py`: BS's rollout argv (from the argv.txt on disk) with only readout file, tag and paths changed; the readout replaces `along_head`'s output
   inside `_along_shift`; records, per eval aged window at the first scored call, h and the dv_hat used (for C2). Mode `--identity` swaps in a wrapper
   that calls BS's own `along_head` (C1). C1 smoke = `--identity` on seed 0, first 10 clips, compared with BS's banked aged dumps: max abs diff 0.0.
   Run the C1 smoke yourself only if free commit memory is >= 10.2 GiB (check with the driver's `free()`), CPU only, `CUDA_VISIBLE_DEVICES=-1`.
3. `rh_read.py`: port of bs_read.py with arm RH, control BS, primary D_R, the four names, controls P0 and C1-C5, beside cells, as the prereg states.
   Tests including a deliberate-regression arm for each control (each mutation must turn the name BLOCKED) and one per name on synthetic dumps.
4. `run_rh.py` + `run_rh.cmd`: detached driver: fit both seeds, 4 rollouts (memory guard as `run_rh_rec.py`: start >= 10.2 GiB free, stop own tree
   below 6 GiB or above its cap), then the read. Skip-done. Writes `RH/out/rh.rc`.

## Rules
* CPU only. No training, no GPU, no new checkpoint. Do not edit any file outside RH/, the frozen prereg, `launch_gate.py`, `stack/`, or any sha-pinned file.
* Stage, never commit, never push. The MM lands.
* Stop only processes you started, by their own PID. Never kill python processes you did not start (other sessions run on this machine).
* Leave no detached process running when you end. Delete your own temp folders by literal path and log each (path, size) in HANDOFF_RH.md.
* Never type `python -` (stdin). Run Python as `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -X utf8 <file>`.
* Use the Write tool for scripts that contain quotes or backslashes; bash heredocs are not literal here.
* If a step cannot be done as the prereg states, stop that step and write exactly why in HANDOFF_RH.md. Do not change the design.

## End with
`RH/HANDOFF_RH.md` (at most 2k tokens): what is built, test results with the command lines, the C1 smoke result (or why not run), the exact launch
command, and a deliverable manifest (every file and where it lives). Reply to the MM in at most 300 words plus file paths.
