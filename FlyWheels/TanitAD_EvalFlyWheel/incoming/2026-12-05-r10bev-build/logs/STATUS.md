# R10-BEV build: test status (read first)

**NOTHING WAS EXECUTED.** The brief's gate is "start a python job only when free commit memory >= 10 GB" (`commit_free.py`). Over the ~45 minutes
this build polled it (`commit_gate_poll.log`, one reading per minute) the free commit ranged 3,983 to 9,526 MB and never reached 10,000 MB, so no
python process was started (no pytest, no compile check, no label build, no devkit parity run). Per the token-budget rule the agent did not
wait alive; everything is staged and one script runs it all when the box has room:

    bash tools/run_r10bev_tests.sh C:/Users/Admin/r10bev_run        # gate-checked before EVERY process; exits 3 if < 10 GB

It runs, as whole files, one process at a time: the three new test files, `test_declared_vs_built`, the 15 files R10-SCR's build also ran
(the files the change touches or pins), then `bevsem_devkit_parity.py` on 40 real navtest tokens (fidelity + size + cost). Summary lands in
`<work>/logs/SUMMARY.txt`.

Consequence: every code path here is UNVERIFIED by execution. The tests were written against the repo's own rigs (`test_map_only_ft.py`'s tiny
RefCV3Model, `_refcv8_rig`-free) and the code was reviewed by reading only. Expect first-run defects of the kind a never-executed 800-line change has
(a wrong attribute name in the rig, a `build_optimizer` argument, a CRLF/needle mismatch). Nothing was edited after the last read except by hand.
