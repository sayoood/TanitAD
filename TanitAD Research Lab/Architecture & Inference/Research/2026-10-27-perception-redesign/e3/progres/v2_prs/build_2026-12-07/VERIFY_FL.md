# FDISK test independence: verification (MM, 2026-12-07)

**Change.** `stack/ops/r9e3_kit/k2dc02_fl/fl_restart.sh:65`: `FG=$(df -BG ${R9FL_F_DF:-/f} | awk ...)` ->
`FG=$(${R9FL_DF:-df} -BG ${R9FL_F_DF:-/f} | awk ...)`, and the header's test-hook list names `R9FL_DF` (unset in a real run = plain `df`,
so a real run is byte-for-byte the old command). `stack/tests/test_r9e3_kit_k2dc02_fl.py`: `_env` points `R9FL_F_DF` at its own marker
folder `dfroot_f`, the fake `df` answers that path in df's full 6-column form with `R9FL_TEST_F_FREE_GB` (default 100) GB available,
and `R9FL_DF` names the fake; new RED arm `test_FDISK_fires_below_the_10_GB_floor_and_not_at_it` (9 GB -> exactly {FDISK}; 10 -> no FDISK).

**Why fix 1 failed.** Fix 1 put the fake `df` first on PATH. `fl_restart.sh:16` exports `PATH="/usr/bin:/bin:$PATH"`, so `/usr/bin/df`
won and the new RED arm read 0 failing guards at a fake 9 GB (battery, `logs_staged/test_r9e3_kit_k2dc02_fl.log`).

**Verification** (`tools/verify_fl.sh`, tip 78e81b90 + the 21 staged files, dev box, C: at 17 GB free, so the real drive would have
passed FDISK on its own; that is why the mutant can only go RED through the fake):

| run | result |
|---|---|
| whole file, fix 2 | **66 passed** (the 65 existing + the new arm) |
| mutant: the `e["R9FL_DF"] = ...` line dropped (1 line) | **1 failed, 65 passed**: exactly `test_FDISK_fires_below_the_10_GB_floor_and_not_at_it` |
| restore | sha256 equal (`bfd03a61...`), tree copy == staged copy |

The same file at R10-BEV's launch commit 1eaeb36a (without this fix) passed 65/65 in the dev-box pinned re-run once C: had 11 GB free.
