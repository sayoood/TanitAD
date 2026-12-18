# HANDOFF_RW (build done; nothing launched, nothing committed)
Dir RW = F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead_w/. Prereg sha 6ebcd450...cb14 verified (P0 true). Nothing outside RW edited; ridgehead/ only imported.

## Built (priority order)
1. make_fresh_grid.py -> FIT_GRID_FRESH.json (+ .check.json). Fresh windows = t 3,7,..,31 + the aged windows; the rule reproduces all 141 eval clips (2,399) exactly; train grid 2,399 windows.
   rw_roll.py form `fresh_train` (BS's fresh argv, 4 inputs swapped to the training clips, identity only; a wrap of the pinned tool's rollout arms the first-call record). 3-clip smoke: 51 rows, dv exactly 0.0, mode identity, n_bad 0 (smoke folder deleted).
   fit_rw.py (aged rows imported from ridgehead/out/rec, fresh rows from out/t1/I10RGW_RR50E1TR_s{K}/rw_first_call.npz; FIT_ROWS.json written before the fit; folds by clip so both forms share a fold).
2. rw_roll.py (kind RGW, unused elsewhere; first-call record on aged AND fresh; --identity). C1 RAN: identity over the FULL aged grid, seed 0, vs BS banked: PASS, max abs diff 0.0, 141 files (C1_RW.json; out/c1full).
3. rw_read.py (D_A fam ra, D_F fam fa, names W-*, P0 + C1-C5, beside block), rw_engine.py (port of rh_engine; --dry ok; not run).
4. run_rw.py + run_rw.cmd (not launched; skips C1 because C1_RW.json passes; skip-done everywhere).

## Tests (temp --basetemp C:/Users/Admin/deepbank/rw_bt, deleted afterwards), all pass
`C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -X utf8 -m pytest -q <file> --basetemp C:/Users/Admin/deepbank/rw_bt -p no:cacheprovider`
test_fit_rw.py 7 passed | test_rw_roll.py 22 passed | test_rw_read.py 25 passed (270 s): every name incl. boundaries, one synthetic dump per name, a mutant per control, each giving BLOCKED.
Not run: rw_engine (needs rollouts), the full fresh training recording, the fits, the 4 rollouts.

## Launch (MM)
`C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I C:/Users/Admin/deepbank/sup/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead_w/run_rw.cmd`
Logs out/run_rw.out; rc out/rw.rc and out/run_rw.cmd.rc; result RESULT_RW.json. Memory guard: start >= 10.2 GiB free commit, stop own tree < 6 GiB.

## Notes
* Fresh first-call rows have y = logged_v - own_v = 0.0 exactly (WindowState at tick 0): recorded as is, not assumed. The readout's b' therefore averages aged targets with fresh zeros.
* Fresh readout stats g / Pearson / skill / r are None on eval (y == 0); mean dv_hat is reported instead.
* One accidental `python -I -X utf8 -` (stdin) call was started and stopped at once by TaskStop; it ran nothing. One broad recursive grep over F: was also stopped.

## Deletions (own temp)
C:/Users/Admin/deepbank/rw_bt 570 MB; RW/out/smoke 3.1 MB; RW/__pycache__ 288 KB; RW/tmp (empty).

## Manifest (all in RW/)
PREREG_RIDGEHEAD_W.md/.sha256 (frozen, untouched), make_fresh_grid.py, FIT_GRID_FRESH.json, FIT_GRID_FRESH.check.json, fit_rw.py, rw_roll.py, rw_read.py, rw_engine.py, run_rw.py, run_rw.cmd, memfree.py, test_fit_rw.py, test_rw_roll.py, test_rw_read.py, RW_ARGV_DIFF.json, C1_RW.json, out/c1full/ (C1 identity run, 141 dumps), out/replay/, HANDOFF_RW.md. Staged: none (no git).
