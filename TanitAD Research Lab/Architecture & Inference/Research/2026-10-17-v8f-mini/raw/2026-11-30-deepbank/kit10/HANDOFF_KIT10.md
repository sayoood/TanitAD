# HANDOFF_KIT10 (written 2026-12-08 ~12:05 UTC)

State: kit10 is BUILT and TESTED (see KIT10_LAUNCH.md for MEASURED results). Two detached CPU jobs are still running; the L2B go does not exist.

## Running detached (started by this agent; nothing else of mine is alive)
| job | what | log / out | expected end |
|---|---|---|---|
| G-SUITE run | `kit10/l2b_suite.py run --workers 2` (cmd `run_l2b_suite.cmd`, started via WMI) over `stack/tests/test_*.py` (771 files) of tree_l2b vs tree_recov_f, one pytest per file and tree, basetemp+TMP on F: (`l2b_suite_tmp/`, deleted per file and logged). Gate: free commit >= 6 GiB and F: >= 15 GB. | `deepbank/l2b_suite.out` (a line per 20 files; final `ZZ L2B SUITE RUN DONE ZZ`), `deepbank/l2b_suite.rc` (`RC 0` when finished), junit in `deepbank/l2b_suite/{new,base}/` | about 12:55-13:30 UTC (120/771 files at 11:58, ~10 files/min uncontended); it stalls (not fails) whenever commit < 6 GiB |
| G-CKPT resume half, then assemble | `run_l2b_records_rest.cmd`: `l2b_records.py resume` (crash at step 30, resume, vs straight, CPU, ~45 min in kit7) then `assemble` | `kit10/records_resume.log/.rc`, `records_assemble.log/.rc` | about 12:50 UTC |
(`assemble` writes `records/geval_l2b.json` and `gckpt_l2b.json` only if eval, ckptproc and resume all pass and name tree_l2b's manifest; `records/eval.json` and `ckptproc.json` already PASS.)

## Exact next steps (when `l2b_suite.rc` reads `RC 0`)
1. Check `records_assemble.rc` = `RC 0` and `records/geval_l2b.json`, `gckpt_l2b.json` exist with `"pass": true`. If `resume` failed (`records/resume.json` problems) read it and rerun only `run_l2b_records_rest.cmd`.
2. Launch the compare detached (it re-runs candidate files alone on both trees before counting them; one-off, can take a while if there are candidates):
   `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I F:/TanitAD-scratch/rollhist/deepbank/kit10/l2b_suite.py compare`
   -> `kit10/records/gsuite_l2b.json`. Required: `pass: true`, `n_regressions 0`, no new-test failures, no missing tests, `regression_arm.reads_as_regression true`, `rc_files` >= 700 on both sides. The ~450 tests that fail on both trees on this OS are base behaviour, not regressions (`n_fail_on_both`). A regression = pass on tree_recov_f, fail/error on tree_l2b after the solo re-run: investigate before anything else; a memory kill / `ios_base::badbit` on one side only is a rerun, not a finding.
3. `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I F:/TanitAD-scratch/rollhist/deepbank/kit10/l2b_records_gate.py` must print `ZZ L2B RECORDS GATE PASS`.
4. Then own-temp cleanup, by literal path, logged in `DELETIONS.log`: `F:/TanitAD-scratch/rollhist/deepbank/l2b_records_work` (checkpoints `L2B_s*_init.pt`, re-creatable by `l2b_records.py eval`), `F:/TanitAD-scratch/rollhist/deepbank/l2b_kit_tmp`, `F:/TanitAD-scratch/rollhist/deepbank/l2b_suite_tmp` (empty). Keep `l2b_suite/` (the junit evidence) and `tree_recov_f` until the MM has banked the kit.
5. Bank kit10 with the MM's lander (F: only, not staged here). Then the go as in KIT10_LAUNCH.md.

## Do not
Do not edit tree_l2b, tree_recov, kit7/8/9. Do not write `records/PI_GO_L2B.json` (MM only). If tree_l2b changes at all, `records_gate` refuses (manifest mismatch) and G-SUITE / G-EVAL / G-CKPT must be re-run.
