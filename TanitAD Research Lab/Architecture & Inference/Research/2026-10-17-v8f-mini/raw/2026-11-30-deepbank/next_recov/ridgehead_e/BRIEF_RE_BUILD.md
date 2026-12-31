# Brief: build the RE read (PREREG_RIDGEHEAD_E, H-ST-RH-4), CPU only (MM, 2026-12-18)

Read first: `E:/Projects/TanitAD/Project Steering/AGENT_OPERATING_STANDARD.md` (preamble), then
`F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead_e/PREREG_RIDGEHEAD_E.md` (FROZEN, sha256 in `PREREG_RIDGEHEAD_E.sha256`; do not edit).
Work folder: `F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead_e/` (call it RE/). Everything you write goes there.

## Goal
RE = RW's arm with the readout fitted on EVERY scored call of the training clips (aged and fresh), lambda grid 10^-2 ... 10^6, folds by clip.
Primary D_E = RE - RW aged part, with a fresh clause (RE - BS) and a bar clause (RE - T9r). Build and test; do NOT run the full recording, fits,
rollouts or read: the MM launches the driver. Priority: (1) every-call recording + `fit_re.py` + tests, (2) `re_roll.py` (+ C1 identity if
the rollout path changed), (3) `re_read.py` + `re_engine.py` + tests + mutants, (4) `run_re.py` + `run_re.cmd`. Bank each step in
`RE/HANDOFF_RE.md` as you finish it.

## Start from (read / import; never edit)
`next_recov/ridgehead_w/` (RW, the closest build): `rw_roll.py` (swap point, `wrap_rollout`, the first-call record `ROWS`, forms aged /
fresh / fresh_train, `run(...)` with out_root / readout / rec_dir), `fit_rw.py`, `rw_read.py` (names, controls, `fresh_non_inferior`, the
RW - T9r `clears_bar` rule), `rw_engine.py`, `run_rw.py`, tests, `HANDOFF_RW.md`, `FIT_GRID_FRESH.json`. `next_recov/ridgehead_c/` shows the
import-a-module-and-set-its-kind pattern (`rc_roll.py`). `next_recov/ridgehead/run_rh_rec.py` + `trainclip/argv/BS_s{K}.txt` show the aged
training-clip recording. Prefer importing to copying; where you copy, say so at the top of the file.

## What to build
1. Every-call recording on the training clips (aged training grid, 1,271 windows; fresh `FIT_GRID_FRESH.json`, 2,399 windows), BS_sK's own
   along_head driving (identity). At every scored call record h (float32 [n,1024]), clip, window t0, tick, own_v, logged_v, and the dv_hat
   used. Find from the code which calls are "scored" (the first-call record already identifies the first one; say in HANDOFF_RE.md exactly
   how you identify the rest, with file:line). Write the row counts per form to `RE/FIT_ROWS.json`. If the rollout path needs a new hook,
   C1 (identity over the full aged grid of seed 0, max abs diff 0.0 against BS's banked dumps) must be run on it; run it yourself only if free
   commit memory is >= 10.2 GiB, else say so. Mind the size: estimate rows x 4 KB before recording and keep h on F: under RE/out/rec.
2. `fit_re.py K`: the prereg's Fit section (9 lambdas, 5 folds by clip, rng 0). Tests: planted signal recovered, null near 0, a clip's rows
   never split across folds.
3. `re_roll.py` (kind `RGE`, unused elsewhere), `re_read.py` (names E-CLEARS / E-LOWERS / E-TRADES / E-NO-EFFECT / E-RAISES / UNRESOLVED /
   BLOCKED exactly as the prereg table, controls P0, C1-C5, beside block), `re_engine.py`. Tests: one per name on synthetic dumps, a
   deliberate-regression arm per control (each gives BLOCKED); tests never write into RE/ itself or into another stream's folder.
4. `run_re.py` + `run_re.cmd`: recording s0, s1 -> fits -> 4 rollouts -> engine -> read; skip-done; memory guard as run_rw.py (start at
   >= 10.2 GiB free commit, stop own tree below 6 GiB). Writes `RE/out/re.rc` and `RE/out/run_re.cmd.rc`. Do not launch.

## Rules
* CPU only (CUDA_VISIBLE_DEVICES=-1). No training, no GPU, no new checkpoint. Edit nothing outside RE/; never edit ridgehead_w/, ridgehead_c/,
  ridgehead/, bsr/, stack/, `launch_gate.py` or the frozen prereg; never write into another stream's out/.
* Stage, never commit, never push. The MM lands.
* Stop only processes you started, by their own PID; never kill another session's python.
* No detached process left running. pytest temp under `C:/Users/Admin/deepbank/re_bt` (create the parent first; pytest does not). Delete
  your own temp by literal path at the end and log each (path, size) in HANDOFF_RE.md.
* Never type `python -` (stdin) in any form. Run Python as `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -X utf8 <file>`.
* Use the Write tool for scripts with quotes or backslashes; bash heredocs are not literal here.
* If a step cannot be done as the prereg states, stop that step and write exactly why in HANDOFF_RE.md. Do not change the design.

## End with
`RE/HANDOFF_RE.md` (at most 2k tokens): what is built, test results with command lines, the C1 result (or why not needed / not run), the
exact launch command, a deliverable manifest. Reply in at most 300 words plus file paths.
