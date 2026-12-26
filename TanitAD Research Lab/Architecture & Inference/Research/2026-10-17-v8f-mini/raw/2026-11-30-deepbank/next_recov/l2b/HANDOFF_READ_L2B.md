# HANDOFF_READ_L2B (2026-12-08)
State: read port built and tested (31 passed, whole file). The mutants job (23 mutants x ~2.5 min) was launched detached (PID 56308, run_mutants.cmd).
Next: when `mutants_run.rc` exists, read `MUTANTS_RESULT_L2B.txt` (last line must say ALL RED, 23 of 23 RED). A NOT CAUGHT mutant = a test gap to close in test_l2b_read.py, then rerun `python -I run_l2b_mutants.py <name>`.
Then delete own scratch by literal path and log in deepbank/DELETIONS.log: next_recov/l2b/pt_tmp, next_recov/l2b/tmp, next_recov/l2b/__pycache__, and any next_recov/_lm_* folders.
Not done (needs resources): C1 rollout (free commit < 10 GiB), all L2B/blind rollouts, engine, end-to-end read. The MM launches run_l2b_read.cmd via kit10/launch_wmi.py.
