# HANDOFF WP18 (S3 launch kit) -- all 3 items done; nothing staged/committed (no git in the export)

Manifest (all new, in `C:/Users/Admin/wp18`; blob = `git hash-object --no-filters`):
| path | blob |
|---|---|
| stack/scripts/build_r10s3_argv.py | 46c5ee84 |
| stack/tests/test_build_r10s3_argv.py (30 tests) | 133100aa |
| stack/scripts/r10s3_prelaunch.sh (generated) | 2607a7fd |
| FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-r10s3-launch-kit/gen/mk_r10s3_prelaunch.py | 63b08ad7 |
| stack/tests/test_r10s3_prelaunch.py (81 tests) | fb50f4d8 |
| stack/ops/r10_cal/RUNBOOK_R10S3_LAUNCH.md (100 lines) | 0a3ff260 |
No existing file edited. No argv JSON written into runs.d (admitted set is open).

Tests (cwd stack, `CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=C:/Users/Admin/wp18/stack`, venv python, whole files):
`-m pytest tests/test_r10s3_prelaunch.py` = 81 passed; `tests/test_build_r10s3_argv.py tests/test_r10wps_prelaunch.py tests/test_r10_s3_gate.py tests/test_r10_s3_wiring.py` = 190 passed, 3 skipped.
Generator `--check` silent; each of the 23 edits, removed one at a time, makes `--check` fail (RED).
RED evidence: dropped L8 flag, F with live feed, dosed lever without `--dose` -> refused; open gate value (each of 5) refuses gate+fire, bind runs; another arm's tree; F before H token; md5 pin mismatch; missing fill env.

Deletions: bt_1..bt_4 (~1.1 GB), bt_mut (1.2 GB), scratch.

**Q1 (gate mismatch, needs MM):** PREREG sec. 9.3 = fixed dose, controller OFF. But `_r10s3_s2_delta` makes an admitted r10wps/r10bev REQUIRE its controller flags and S2 weight, so the real gate refuses the dosed argv (pinned in `test_the_real_gate_refuses_a_fixed_dose_argv_by_name_the_pinned_mismatch`). Zero-reason dosed checks run against a shimmed delta. Gate not edited.
Q2: builder drops bev's `--r10-bev-w-bounds` plus the share flags when fixed-dosing; trainer behaviour with the controller off is UNVERIFIED.
Q3: kit refuses all five open values for both arms, including `_R10S3_HIER_CONST_MD5` for R10-H; say if H should ignore it.

UNVERIFIED (Thor only): real bind/gate/fire, store md5 preflights, union warm restart, `launch_tree_r10s3_*` naming convention, `--pi-cost-approval` file. Kit accepts arms s0 only (seed-1 pair needs a regex change). One transient empty-output kit run seen once in an early run (not reproduced in the final runs).
