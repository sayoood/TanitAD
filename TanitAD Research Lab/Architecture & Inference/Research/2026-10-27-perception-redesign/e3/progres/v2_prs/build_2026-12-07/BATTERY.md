# PR-S + `refcv9-full-pr` land battery (MM, 2026-12-07)

**What was tested.** The tip `78e81b90` (stack + taniteval export, `core.autocrlf=false`) with the 21 staged files overlaid:
the 8 PR-S build files (agent, BUILD_SPEC B1-B3 + T1-T8), the 10 gate-profile files (agent, B4 + T9), and 3 MM files
(the registry pin in `test_r9_e1_bx_arms.py`, and the FDISK test independence fix in `fl_restart.sh` + `test_r9e3_kit_k2dc02_fl.py`).

**How.** `tools/run_battery.sh`: one test file per process (venv python, `-m pytest` WITHOUT `-I`, `CUDA_VISIBLE_DEVICES=-1`,
`;`-separated PYTHONPATH = tree/stack, tree/stack/scripts, tree; `--basetemp` on C:), >= 6 GB free commit memory before each file.
The file set: every test that reads `launch_gate` (`grep -l -E "launch_gate|LG\."`, 118 files) + the PR-S agent's 19 regression
files + the two new files = 131. Every file with a non-zero exit (other than 5 = no tests) was re-run on a PURE tip export.
Raw: `battery_staged.tsv`, `battery_tip.tsv` (file, rc, pytest summary, seconds).

## Result

| | files | non-zero |
|---|---|---|
| staged tree | 131 | 9 |
| the 9 on the pure tip | 9 | 7 (identical counts) |

**The 7 identical on the tip are export-environment failures, not regressions** (MEASURED from the logs):
* `test_r9_e1_t1v_gate` (14), `test_r9_map_f1_land` (21 + 1 error), `test_r9_e1_m3n20` (1 error): `cannot import name 'ci' from 'taniteval'`
  (this harness put the tree root, not `tree/taniteval`, on the path, so `taniteval` resolved as a namespace package);
* `test_v8f_lora` (14): a Research Lab cache-builder file that a stack + taniteval export does not hold;
* `test_ra1_hjepa` (4), `test_secret_scan` (rc 2): files outside stack/taniteval (the known export gaps);
* `test_r10bev_prelaunch` (1): `test_dry_run_fire_prints_stage_manifest_lock_and_supervisor` asserts `'r10bev_prelaunch' not in` the
  output, and this harness named the basetemp after the test file, so the path itself contains the string.

**The 2 that differed from the tip, both fixed before landing:**
1. `test_r9_e1_bx_arms.py::test_every_bx_flag_is_classified_in_the_three_gate_tables_and_nothing_new_is_registered`:
   `assert 376 == 373`. PR-S registers 3 G-DVB levers (`r9_prog_joint`, `r9_prog_ztac_grad`, `r9_prog_scalar_only`), the same +3 the
   PR-S agent applied to `test_declared_vs_built.py`. Pin moved to 376, plus an assert naming the 3 PR-S levers. After: 42 passed.
2. `test_r9e3_kit_k2dc02_fl.py::test_FDISK_fires_below_the_10_GB_floor_and_not_at_it` (the MM's new RED arm, fix 1): read 0 guards at a
   fake 9 GB, because `fl_restart.sh:16` exports `PATH=/usr/bin:/bin` first, so a fake `df` placed on PATH never wins. Fix 2: the kit's
   test hook `R9FL_DF` (the local df command; unset in a real run = plain `df`). Verification: see `VERIFY_FL.md`.

## Why the FDISK fix is in this land

R10-BEV's dev-box pinned half at `1eaeb36a` FAILED 6 tests of `test_r9e3_kit_k2dc02_fl.py` on 2026-12-06 23:35Z with C: at 9 GB free:
`fl_restart.sh`'s local FDISK guard (floor 10) read the real drive holding the test's temp dir. The 2026-12-05 fix had faked only
THORDISK. The re-run at the same commit passed (65/65) only after the MM freed C: to 11 GB. A gate suite that turns on a host's free
disk is a flaky gate; this makes the test independent of it, and the guard keeps a RED arm.
