# HANDOFF_RE (build done; nothing launched beyond one 3-clip smoke; nothing committed)
Dir RE = F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead_e/. Prereg sha c8ac8c0f...411d verified (P0). Nothing outside RE edited; ridgehead_w/, ridgehead/ only imported.

## Built
1. re_roll.py: imports rw_roll.py (sha bfa944b8, unchanged) and replaces five names inside its child (after_rebase, fresh_pending, patch_model, hook_load_pinned, save_first_call). Forms aged_train (RR50E1P30TR, trainclip argv),
   fresh_train, aged (C1 identity), fresh. Output per run: re_calls.npz (every scored call) + rw_first_call.npz (tick 0, rw_roll format). RE eval rollouts (readout mode) run rw_roll.run() with kind RGE and rw_roll's child unchanged.
2. Scored calls: a forward_infer call of the model planner inside the MAIN rollout; v8f_t1_eval.py rollout(): `for n in range(H // m)` -> `plan = planner(batch)` -> `st.commit_plan(pl, m)`; H 30, m 10 => 3 ticks per window, all enter the executed (scored) path.
   Armed by the FINAL model re-base (offset_replay hook, aged; re_roll.after_rebase) or by wrap_rollout (fresh; fresh_pending); re_roll.patch_model.infer records each call and re-arms for the next tick (ticks_left from --replan-steps). Not scored: pre-roll segment calls
   (before the final re-base) and the floor rollout (model.prior, no forward_infer). Row sanity per call: j - t0 == tick*m, finite own / logged speed, one forward_infer per call, batch size == windows; else RR.ST["bad"] (run fails).
   Logged speed: aged lr_track[2j,3] (what pre_offsets reads); fresh the clip cache's v[j] (tick 0: own == logged exactly, as RW).
3. fit_re.py K (9 lambdas 1e-2..1e6, 5 folds by clip rng 0, FIT_ROWS.json before the fit; expected rows aged 3,813 = 1,271x3, fresh 7,197 = 2,399x3).
4. re_read.py (names E-*, P0, C1-C5, beside), re_engine.py (RE-BS, RE-RW, aged and fresh; --dry ok, not run), run_re.py + run_re.cmd (not launched; skip-done; guard 10.2 / 6.0 GiB). RE_ARGV_DIFF.json: all 8 argv pass.

## Tests (pytest --basetemp C:/Users/Admin/deepbank/re_bt -p no:cacheprovider; CUDA_VISIBLE_DEVICES=-1), all pass
`C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -X utf8 -m pytest -q <file> --basetemp C:/Users/Admin/deepbank/re_bt -p no:cacheprovider`
test_fit_re.py 10 passed | test_re_roll.py 28 passed | test_re_read.py 25 passed (231 s): every name incl. boundaries, a world per name, a mutant per control (P0, C1 x3, C2 x3, C3 x3, C4, C5) each BLOCKED, end-to-end read.

## Run status
* Real smoke (fresh_train, seed 0, 3 clips): 51 windows -> 153 rows, n_bad 0, tick 0 h and dv_hat bit-equal to rw_first_call, j-t0 = 0/10/20, h finite.
  NOTE: it ran at 8.2 GiB free commit (< 10.2 guard) by my mistake; it peaked small and finished clean.
* NOT run (free commit stayed 8.0-8.3 GiB): aged_train smoke (real after_rebase path through offset_replay; covered by unit tests only) and C1 (full aged grid, seed 0, identity through re_roll). C1 therefore still to run: run_re.py does it (step 5).
* Not run: full recordings, fits, 4 rollouts, engine, read.

## Launch (MM)
`C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I C:/Users/Admin/deepbank/sup/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead_e/run_re.cmd`
Logs out/run_re.out; rc out/re.rc and out/run_re.cmd.rc; result RESULT_RE.json. Row counts to FIT_ROWS.json (written by fit_re.py before each fit; the prereg's FIT_ROWS.json). If aged_train fails at once, suspect the real aged hook: look at out/t1/I10RGE_RR50E1P30TR_s0/t1.log.

## Deletions (own temp)
C:/Users/Admin/deepbank/re_bt 704 MB; RE/out/smoke 4 MB; RE/__pycache__ 1 MB; RE/tmp 0; C:/Users/Admin/deepbank/re_inspect.py, gen_run_re.py ~1 KB each.
Incidents: one accidental stdin python call (`python -I -X utf8 -` with an empty heredoc) ran nothing; one broad recursive grep over F:/TanitAD-scratch was stopped by task id.

## Manifest (all in RE/)
PREREG_RIDGEHEAD_E.md/.sha256 (frozen, untouched), re_roll.py, fit_re.py, re_read.py, re_engine.py, run_re.py, run_re.cmd, test_fit_re.py, test_re_roll.py, test_re_read.py, RE_ARGV_DIFF.json, HANDOFF_RE.md. Staged: none (no git).
