# R10 box-harness fix (E1-REC5) - handoff
Staged (NOT committed) in C:/Users/Admin/r10boxfix/repo:
- stack/scripts/g_box_overfit.py (LF): R10_TRAINONLY, R10_FLAGS, R10_STAMP(_WHY), R10_WHY, strip_r10; wired in b3_record_fields, harness_build_argv (r10_flags_not_built), identity_block (stamp key only when non-empty)
- stack/scripts/launch_gate.py (CRLF): E1_R10_TRAINONLY_FLAGS, E1_R10_STAMP(_WHY), box_r10_stamp_reasons; called beside box_aux_stamp_reasons at judge_box_own_record and judge_box_overfit
- stack/tests/test_g_box_overfit_r10_trainonly.py (new, 7 tests)
Thor results (logs/): g_box_overfit*: 129 passed 1 skipped; launch_gate*: 956 passed 3 skipped; new file 7/7.
Smoke (logs/smoke.log, logs/gbo_check.json): real nt-r10bev-s0 argv, --check-build, cpu: dvb_mismatches [] ; record carries r10_heads_not_certified + r10_flags_not_built.
Next: land these 3 files (lander), re-launch the R10-BEV binding box step.
Deleted: Thor /home/nvidia/r8ns/nt/boxfix_work (~455 MB incl. tree, bt, smoke audit copy).
Not covered: --r10-dose-terms (generic dose wire, may name r10_bev_sem/r10_wps) is untouched; unused by the nt-r10bev-s0 argv.
