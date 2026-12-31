# Brief: build the RC read (PREREG_RIDGEHEAD_C, H-ST-RH-3), CPU only (MM, 2026-12-18)

Read first: `E:/Projects/TanitAD/Project Steering/AGENT_OPERATING_STANDARD.md` (preamble), then
`F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead_c/PREREG_RIDGEHEAD_C.md` (FROZEN, sha256 in `PREREG_RIDGEHEAD_C.sha256`; do not edit).
Work folder: `F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead_c/` (call it RC/). Everything you write goes there.

## Goal
RC = RW's arm with the readout's weights set to zero (a constant c_K = RW's intercept b'_K). Primary D_H = RW - RC on the aged part. Build and
test; do NOT launch the driver (the MM does). Small build: reuse RW's code by import, never edit anything in `ridgehead_w/`.

## Start from (read / import; never edit)
`next_recov/ridgehead_w/`: `rw_roll.py` (its `run(k, age, identity, smoke, out_root, readout, rec_dir)`; module globals `KIND`, `OUT_T1`,
`REPLAY` and `to_rh` use `KIND`), `rw_read.py` (`register_kind`, `name_of`, controls, `BR.delta`), `rw_engine.py`, `run_rw.py` (memory guard,
`free()`, step/skip-done pattern), tests `test_rw_*.py`, `HANDOFF_RW.md`, `RESULT_RW.json`. RW's rollouts (the primary's control) are in
`ridgehead_w/out/t1/I10RGW_*`, its record `ridgehead_w/out/replay/REC_RW_s{K}.npz`.

## What to build
1. `make_rc_readout.py`: writes `RC/out/readout_s{K}.npz` = RW's `ridgehead_w/out/readout_s{K}.npz` with `w` zeroed (every other key copied
   exactly), checking RW's file sha256 against the prereg values first.
2. `rc_roll.py`: a wrapper that imports `rw_roll`, sets the kind to `RGC` (check unused in `statepart.DUMP_ROOT`; make sure argv tags and
   folder names become `I10RGC_...`), and calls its `run` with RC's readout, out root `RC/out/t1` and record dir `RC/out/replay` (NEVER RW's
   folders: RW's dumps and record must stay byte-identical; a test must prove the paths cannot point into ridgehead_w/out).
3. `rc_read.py`: primary D_H = `BR.delta(RW blocks, RC blocks, "ra")` (RW minus RC), names H-READS / H-OFFSET / H-HURTS / UNRESOLVED /
   BLOCKED exactly as the prereg table, controls P0, C1-C5 as written, the beside block (D_C, additivity residual, fresh parts, four families
   RC - BS and RW - RC aged and fresh via an `rc_engine.py` that reuses rw_engine's route, fresh guard for RC - BS). Writes `RC/RESULT_RC.json`.
   Tests: one per name on synthetic dumps, a deliberate-regression arm per control (each gives BLOCKED); tests never write into RC/ itself or
   into ridgehead_w/.
4. `run_rc.py` + `run_rc.cmd`: detached driver: readout files -> 4 rollouts (aged/fresh x s0/s1) -> engine -> read; skip-done; memory guard as
   run_rw.py (start at >= 10.2 GiB free commit, stop own tree below 6 GiB). Writes `RC/out/rc.rc` and `RC/out/run_rc.cmd.rc`. Do not launch.

## Rules
* CPU only. No training, no GPU, no new checkpoint, no fit. Edit nothing outside RC/; never edit ridgehead_w/, ridgehead/, bsr/, stack/,
  `launch_gate.py` or the frozen prereg.
* Stage, never commit, never push. The MM lands.
* Stop only processes you started, by their own PID; never kill another session's python.
* No detached process left running. pytest temp under `C:/Users/Admin/deepbank/rc_bt` (create the parent folder first; pytest does not).
  Delete your own temp by literal path at the end and log each (path, size) in HANDOFF_RC.md.
* Never type `python -` (stdin) in any form. Run Python as `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -X utf8 <file>`.
* Use the Write tool for scripts with quotes or backslashes; bash heredocs are not literal here.
* If a step cannot be done as the prereg states, stop that step and write exactly why in HANDOFF_RC.md. Do not change the design.

## End with
`RC/HANDOFF_RC.md` (at most 1.5k tokens): what is built, test results with command lines, the exact launch command, and a deliverable
manifest. Reply in at most 250 words plus file paths.
