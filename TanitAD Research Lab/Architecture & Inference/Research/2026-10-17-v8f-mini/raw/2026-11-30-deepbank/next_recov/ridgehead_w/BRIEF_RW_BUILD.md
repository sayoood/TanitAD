# Brief: build the RW read (PREREG_RIDGEHEAD_W, H-ST-RH-2), CPU only (MM, 2026-12-18)

Read first: `E:/Projects/TanitAD/Project Steering/AGENT_OPERATING_STANDARD.md` (preamble), then
`F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead_w/PREREG_RIDGEHEAD_W.md` (FROZEN, sha256 in `PREREG_RIDGEHEAD_W.sha256`; do not edit it).
Work folder: `F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead_w/` (call it RW/). Everything you write goes there.

## Goal
RW is H-ST-RH-1's RH arm with two changes: the readout is fitted on aged AND fresh first scored calls of the 141 training clips, and the
primary is the aged part of the excess with a fresh non-inferiority clause. You build and test. You do NOT run the fresh recording, the full
rollouts or the full read; the MM launches the driver. Priority order: (1) fresh recording support + `fit_rw.py` + test, (2) `rw_roll.py`
+ C1 smoke, (3) `rw_read.py` + tests + mutants, (4) `run_rw.py` driver + `run_rw.cmd`. Bank each as you finish it (file on disk plus a line in
`RW/HANDOFF_RW.md`).

## The working build to start from (read, import or copy; NEVER edit anything in ridgehead/)
`next_recov/ridgehead/`: `fit_rh.py`, `rh_roll.py`, `rh_read.py`, `rh_engine.py`, `run_rh.py`, `run_rh.cmd`, `run_rh_rec.py` (the aged
training-clip recording), the tests `test_*.py`, `HANDOFF_RH.md`, `AMEND_A1_RIDGEHEAD.md` (why C1 must run over the FULL aged grid: a 10-clip
smoke changes the last batch's shape and the forward pass with it), `RESULT_RH.json` and `rh_parts.py` (how the aged part `ra` and fresh part
`fa` are paired with `bs_read.delta(bx, by, "ra" | "fa")` after `rh_read.register_kind()`). Prefer importing from ridgehead/ over copying; where
you copy, say so at the top of the file.

## What to build
1. Fresh training rows. The aged rows exist: `ridgehead/out/rec/BS_s{K}_h.npz` and `_code.npz` (1,271 rows, keys `h_own`, `ci`, `t0`, `dv`,
   `own_v`; `_code.npz` has `logged_v`). Build a recording run of BS_sK's own along_head (identity mode, recording only) in the FRESH form
   (`RR50E1` window rule of BS's fresh eval argv in `bsr/out/t1/I10BS_RR50E1_s{K}/argv.txt`) over the 141 training clips of
   `next_recov/trainclip/SELECTION.json` (see how `run_rh_rec.py` / `trainclip/argv/BS_s{K}.txt` select the training clips for the aged form).
   At the first scored call of every fresh window record h (float32 [n,1024]), ci, t0, own_v, logged_v, and the dv_hat used. Write the keys
   to `RW/FIT_ROWS.json`. Target y = logged_v - own_v as recorded.
2. `fit_rw.py K`: the prereg's Fit section (aged + fresh rows, both forms of one clip in the same fold). Writes `RW/out/readout_s{K}.npz`
   + `fit_s{K}.json` (lambda, fold skills, row counts per form, b, sha256 of inputs, the C3 numbers). Tests: planted linear signal recovered;
   null gives skill near 0; a clip's aged and fresh rows always share a fold.
3. `rw_roll.py`: as `rh_roll.py` with kind `RGW` (check it is unused in `statepart.DUMP_ROOT`), and the first-call record (h, dv_hat) on
   BOTH aged and fresh eval windows (C2 needs both). `--identity` mode as in RH. C1 = identity over the FULL aged grid of seed 0, max abs diff
   0.0 against BS's banked aged dumps. Run it yourself only if free commit memory is >= 10.2 GiB (the driver's `free()`), CPU only,
   `CUDA_VISIBLE_DEVICES=-1`; otherwise say so.
4. `rw_read.py`: primary D_A (fam `ra`) and D_F (fam `fa`), the five names exactly as the prereg's table, controls P0 and C1-C5, the beside
   block (incl. H-ST-RH-1's excess `ex_a`, four families via an `rw_engine.py` port of `rh_engine.py`, fresh guard, RW - T9r, readout stats
   per form, b'). Tests: one per name on synthetic dumps (W-LOWERS, W-TRADES, W-NO-EFFECT, W-RAISES, UNRESOLVED) and a deliberate-regression
   arm per control (each mutation must give BLOCKED). Tests must never write into RW/ itself (use a temp world, as `test_rh_read.py` does).
5. `run_rw.py` + `run_rw.cmd`: detached driver: fresh recording s0, s1 -> fits -> C1 -> 4 rollouts -> engine -> read. Skip-done. Memory
   guard as `run_rh.py` (start a step only at >= 10.2 GiB free commit; stop its own tree below 6 GiB). Writes `RW/out/rw.rc` and
   `RW/out/run_rw.cmd.rc`. Do not launch it.

## Rules
* CPU only. No training, no GPU, no new checkpoint. Do not edit any file outside RW/, the frozen prereg, `launch_gate.py`, `stack/`, any
  sha-pinned file, or anything in ridgehead/.
* Stage, never commit, never push. The MM lands.
* Stop only processes you started, by their own PID. Other sessions run python on this machine; never kill one you did not start.
* Leave no detached process running when you end. Test temp goes under `C:/Users/Admin/deepbank/rw_bt` (pytest `--basetemp`). Delete your
  own temp folders by literal path when done and log each (path, size) in HANDOFF_RW.md.
* Never type `python -` (stdin). Run Python as `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -X utf8 <file>`.
* Use the Write tool for scripts that contain quotes or backslashes; bash heredocs are not literal here.
* If a step cannot be done as the prereg states, stop that step and write exactly why in HANDOFF_RW.md. Do not change the design.

## End with
`RW/HANDOFF_RW.md` (at most 2k tokens): what is built, test results with the command lines, the C1 result (or why not run), the exact launch
command, and a deliverable manifest (every file and where it lives). Reply to the MM in at most 300 words plus file paths.
