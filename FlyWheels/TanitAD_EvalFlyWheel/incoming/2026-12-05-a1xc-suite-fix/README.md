# A1X-C launch commit fix (2026-12-05, MM 4a3d05)

The record behind register row `D-A1XC-SUITE-1` and the fix commit cf8a7513.

* `thor_suite_e56b7d72e079/`: the Thor full suite at e56b7d72. It holds the verdict (0 regressions), suite_bound.json, and
  precheck.out, which shows the G-SUITE FAIL: 14 failures OUTSIDE the x4c pin, all of them failing on TIP too.
* `apply_edits.py`, `apply_edits2.py`, `apply_edits3.py`: the byte-exact edits that became cf8a7513.
  - 11 real test defects fixed;
  - 3 ENV ids moved into the new x4c-only pin `stack/ops/launch_gate_thor_env_failures_x4c.json`, built by `mk_x4c_pin.py`.
* `thor_lg_check/`: the Thor check, on a copy of the suite's CAND tree plus the fix overlay, before the land.
  - `run_thor_fix.out`: the 10 affected files.
  - `run_lg_thor.out`: all 108 gate-related test files, compared with `lg_compare.py` against the suite's own CAND junit. Result: NEW = [], and FIXED = the 11.
* Thor suite at cf8a7513 (`/home/nvidia/r8ns/nt/suite_cf8a7513f75e`): precheck PASS, 0 outside the pin.
  - The one raw "regression" is the registered flaky `test_flagship_v4::test_graft_tau_to_zero_makes_the_class_posterior_one_hot`.
  - The gate admits it only with its cited record.
* `a1x_chain_cf85_waitev.sh`, written by `mk_waitev.py`, is the A1X-C chain that ran.
  - It is the tool `a1x_chain.sh` plus ONE block. After bind, it waits up to 6 h for the dev-box evidence's G-SUITE-PINNED PASS before gate.
  - Why: bind (about 2 GPU-h) then runs on the idle GPU while the dev-box half (about 1.75 h CPU) runs.
