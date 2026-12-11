# HANDOFF_KIT12 (written 2026-12-10 ~10:45 UTC)

State: kit12 is BUILT; its CPU tests are partly measured, the rest is running detached. Nothing trained, minted, took the GPU lock, wrote PI_GO_BS or created `runs/BS_s*`.

## Alive (detached, mine; poll files only, never a model turn)
* G-SUITE run of tree_bs: `python -I kit12/bs_suite.py run --workers 2` (via `kit12/run_bs_suite.cmd`), log `deepbank/bs_suite.out`, junit in `deepbank/bs_suite/new/`, marker `deepbank/bs_suite.rc` on finish. 772 test files; ~165 done at 10:30 UTC (about 5 files/min, expect done around 12:30 UTC).
* `kit12/after_suite.py` (via `run_after_suite.cmd`, log `kit12/after_suite.log`, done marker `kit12/after_suite.rc` = `DONE 8/8`): waits for `bs_suite.rc`, then compare -> tree -> `test_bs_gate.py` -> `test_bs_asup_probe.py` -> 101 mutants -> dry mint green + mutants -> records gate, then deletes its own temp under `kit12/tmp/` (logged in DELETIONS.log). Results: `GSUITE_COMPARE_BS.txt`, `records/gsuite_bs.json`, `TEST_BS_GATE_RESULT.txt`, `MUTANTS_RESULT_BS.txt`, `DRY_PLUMBING_BS_GREEN.txt`, `DRY_PLUMBING_BS_MUTANTS.txt`, `RECORDS_GATE_BS.txt` (must refuse ONLY on the missing prereg and go record).
* `run_gates_now.cmd` (WMI, started 10:33): kit11 shimmed T7/T8/T9 gate tests, kit10 L2B gate test, kit11 BHD gate test against the BS checker -> `SHIM_T{7,8,9}_ON_BS.txt`, `L2BGATE_ON_BS_CHECKER.txt`, `BHDGATE_ON_BS_CHECKER.txt`, `gates_run.rc` on finish. Reference counts from kit11: 16 / 22 / 25 passed (shim T7/T8/T9), 22 (kit10 gate on BHD).

## Exact next step
1. When `kit12/after_suite.rc` exists: read it and the result files above; every row of the PENDING table in `KIT12_LAUNCH.md` gets its MEASURED number; fix anything red and re-run only that step (`python -I kit12/bs_suite.py compare`, `python -m pytest -q -p no:cacheprovider kit12/test_bs_gate.py --basetemp=kit12/tmp/bt_gate`, `python -I kit12/run_bs_mutants.py --tmp kit12/tmp/mut --workers 2 --only NAME`, `python -I kit12/dry_mint_plumbing_bs.py green`).
2. If `test_bs_gate.py` fails only on `test_records_gate_reads_kit12_records_in_place...` before `gsuite_bs.json` exists, that is expected (it asserts the records exist).
3. Then the PI go, prereg + `.sha256` + `records/PI_GO_BS.json` (MM), then the one launch command in KIT12_LAUNCH.md.

MEASURED already (10:45 UTC): shim T7 16 passed, shim T8 22 passed on the BS checker (kit11 reference 16 / 22). Leftover own pytest basetemps `kit12/tmp/{bt_q,bt_asup2,bt_asup3}` were not deleted (the shell refused a variable-path rm): delete by literal path after the tail finishes; `after_suite.py` removes the others.

## Deletions so far (own temp, logged in DELETIONS.log)
`kit12/{patch_checker_bs.py,dscale10k_check_bs.py}` first sed copies (rewritten), `kit12/tmp/tbg.py`. Kept on purpose: `kit12/tmp/` scripts (small), `deepbank/bs_suite/new/` (the junit evidence of G-SUITE, ~2.3k files), `tree_bs/taniteval` + `tree_bs/TanitAD Research Lab` (sha-checked copies the manifest needs).

## Deliverable manifest
All under `F:/TanitAD-scratch/rollhist/deepbank/kit12/` (single copy, F: only, NOT staged, NOT in git: the MM banks it); plus `deepbank/bs_suite/` and `deepbank/bs_suite.out` (G-SUITE junit and log), `deepbank/tree_bs/{taniteval,TanitAD Research Lab}` (copies). Nothing was written under `C:/Users/Admin/lever3/runs/`, `qland`, or any other kit.
