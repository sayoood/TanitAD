# A1X-C dev-box half at cf8a7513: FAIL, then the FL kit test fix (2026-12-05, MM 4a3d05)

* **The FAIL.** The dev-box half ran at cf8a7513 from 02:39 to 03:47Z. Logs: `a1x_devbox_pinned_cf85.log` and `job_pinned.log`.
  - G-SUITE-PINNED failed on 5 tests, all in `stack/tests/test_r9e3_kit_k2dc02_fl.py` (log and junit beside this file).
  - The shipper shipped nothing: `a1x_ship_evidence_cf85.log`, rc 3.
* **The one cause (MEASURED).** It is the THORDISK guard.
  - The test's fake Thor `df` answered only for the shm marker path. It handed the Thor-root path (`dfroot`, under pytest's temp dir) to the real `df`.
  - So the guard read the dev box's C: (17 GB free) against the kit floors of 22 (`fl_restart.sh:64`) and 18 (`fl_pinned_split.sh:40`).
  - Thor passed the same tests with 35 GB free.
  - The e56b7d72 dev-box run never reached this file: it entered the dev-box pinned list with cf8a7513's x4c pin.
* **The fix.**
  - The fake `df` also answers for `dfroot`, using `R9FL_TEST_THOR_FREE_GB` (default 100).
  - The new `test_THORDISK_fires_below_the_22_GB_floor_and_not_at_it` drives the guard from both sides: at 21 GB, THORDISK fires and is the only guard; at 22 GB, it does not fire.
* **The checks (MEASURED on the dev box, cf8a7513 tree with the fixed test, temp on C: at 17 GB free).**
  - `flfix_devbox_pass.out`: 65 passed (the 64 tests plus the new one).
  - `flfix_mutation1_INVALID_typeerror.out` was a **broken** mutation. Deleting the line also dropped one `%s` from the format string, so `_env` raised a TypeError before any guard ran. It is kept as a record and proves nothing about the fix.
  - `flfix_mutation2.out` is the semantic mutation: the `dfroot` branch is kept, but its path never matches (`%s.NEVER`). The 5 original failures return, and the new test goes RED.
