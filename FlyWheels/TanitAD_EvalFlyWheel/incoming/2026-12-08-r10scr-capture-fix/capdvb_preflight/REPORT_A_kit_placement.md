# REPORT_A - capture-DVB preflight only under the Thor GPU lock

**Moved.** In each kit the preflight run + marker verdict now sits right AFTER `gpu_take` (still: marker not $?, $CAPDVB_PREFLIGHT, `9>&- 200>&-`, same die message). The script-exists check stays before the lock. Dry-run bind runs NO Python: it prints `DRY: capture-point G-DVB preflight after the lock: <cmd>` then the existing DRY line + `ZZNTBIND-DRYOKZZ`.
- out/stack/scripts/r10scr_prelaunch.sh: dry branch line 145, gpu_take next line, preflight after it
- r10wps_prelaunch.sh: line 126; r10bev_prelaunch.sh: line 109 (same layout)
- A preflight FAIL after gpu_take calls `die` = `exit 10`; exit closes fd 9, so the flock is released (preflight itself runs with 9/200 closed).

**Tests** (out/stack/tests/test_r10{scr,wps,bev}_prelaunch.py): replaced the old bind-preflight test with (a) dry bind must not invoke the fake (log empty) and prints the DRY line; (b) pass/fail/error flow, order asserted in log (logged gpu_take stub first, then preflight); (c) mutant: preflight also called before gpu_take/dry exit -> both placement assertions raise (checks go RED, shown by pytest.raises passing). Missing-script test kept. Note: a real Thor bind needs Thor-only staging paths, so (b) falls through the dry exit in a kit copy with a stubbed gpu_take.

**Counts** (four files, own export of c030884d): before 131 passed, 1 skipped; after 134 passed, 1 skipped, **3 failed**.
**OPEN ISSUE:** the 3 failures are tests/test_capture_dvb_preflight.py::test_KIT_bind_runs_the_preflight...before_the_first_gpu_take_and_before_the_dry_ok[r10scr|r10wps|r10bev] (line 135 asserts pf < gpu_take). That file is owned by another agent (not touched); it needs to assert the new order.

**Manifest** (all in C:/Users/Admin/r10_bindpf/out/stack/): scripts/r10{scr,wps,bev}_prelaunch.sh, tests/test_r10{scr,wps,bev}_prelaunch.py. Line endings preserved. Nothing staged/committed.

**Deletions:** C:/Users/Admin/r10_bindpf/xa (157M), C:/Users/Admin/r10_bindpf/bt_a (1.6G); scratch edit_a.py/edit_tests.py/fix_tests.py/tpl_tests.txt also removed.
