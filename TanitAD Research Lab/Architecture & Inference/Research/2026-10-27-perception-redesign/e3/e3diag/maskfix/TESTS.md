# MAP-5 mask fix: test status

## STATUS: tests WRITTEN, NOT YET RUN. The dev-box commit gate never opened.
Free commit (GB, `Win32_OperatingSystem.FreeVirtualMemory/1MB`), re-checked every 2 min for 30 min (03:02:31 to 03:32:56, 16 readings):
6.80, 8.79, 8.83, 8.80, 9.14, 8.71, 8.81, 8.59, 8.40, 8.57, 8.35, 8.51, 8.44, 8.45, 8.65, 8.83. All below the 10 GB gate, so no
python/pytest process was started and no export tree was made. (Initial reading 6.09, then 7.05.) Log: C:/Users/Admin/maskfix_work/tests.log (RC=GATE_NEVER_OPENED).

## What the MM runs
    bash C:/Users/Admin/maskfix_work/package/run_tests_gated.sh      # same gate; exports patched/unpatched/mutated at e0a76f88, runs all
Writes C:/Users/Admin/maskfix_work/tests.log (RC_patched, RC_unpatched, RC_mutated, RC=done) and pytest_{patched,unpatched,mutated}.txt.
Files run on both patched and unpatched trees: stack/tests/test_map_planes.py, test_r9_e1_eval_mapprim.py, test_r9_map_near20.py
(the only three files importing map_planes at the tip, from `git grep`), and test_text_encoding_is_explicit.py.
Note: on the UNPATCHED tree the new test file is the tip's old one (no map5 tests); only the patched tree has them.
To diff other results, compare pytest_patched.txt vs pytest_unpatched.txt; a failure on both is pre-existing.

## Mutation check (to be confirmed by the run above, "mutated" arm)
Mutated tree = patched tree with the two mask statements deleted (prob loop + `code.masked_fill`); expected RC_mutated != 0, with
test_map5_unobs_logits_cannot_reach_psw_pedge_code and test_map5_pdrv... still green, the identity test red.
Caveat: test_map5_RED_the_unpatched_adapter_fails_the_identity uses a reconstructed unpatched copy inside the test (green regardless of the real
mask); it is the deliberate-regression arm of the probe, while the file-level mutation above is what proves the real function is guarded.

## Not verified
Nothing in the new tests has been executed (no python run of them). The patch itself is a verbatim application of PATCH_map_planes_unobs_mask.diff
(LF line endings, as at the tip).
