# Why control C3 of PREREG_CODECARRY failed (MM, 2026-12-18, post-hoc, names nothing)

The committed name of the code test is **BLOCKED** on both pairs (BS, BS4), because C3 failed: median |v_a - logged v(NOW)| = **0.602 m/s**
against the bar 0.10 (`RESULT_CODECARRY_{BS,BS4}.json`, identical on all four arms because both terms are data). C0, C1, C2 and P0 pass.
This file records the cause. It changes no name.

## The cause: C3's premise named the wrong time
C3 assumed that the true `v_a_ms` is the logged speed at the code's row (NOW). The label schema defines it as the logged speed **2 s after
NOW**: `FlyWheels/TanitAD_DataFlyWheel/incoming/2026-10-04-v9-labels/V9_SCHEMA.md:52` (`v_a_ms`, `v_end_ms`, `v_lo_ms`, `v_hi_ms` =
v(NOW+2), v(NOW+8), min / max over the band; line 8: seconds relative to NOW). The prereg was written from `_code_gt` in source and
did not check the schema.

## Measured (`C:/Users/Admin/deepbank/aside_chk/c3_diag.py`, `c3_diag2.py`; join `F:/TanitAD-scratch/strat1/read/inputs/join_eval141.npz`)
Label rows are 0.2 s apart. The join's `v_a_ms` at row t0 equals the code test's `v_a` exactly (max |diff| 0.0, n 1,250), so the row and clip
alignment holds. Then, against the logged speed at t0:

| join `v_a_ms` taken at row | median abs diff (m/s) | p90 |
|---|---|---|
| t0 (the premise C3 used) | 0.602 | 2.537 |
| t0 - 5 rows (1 s earlier) | 0.309 | 1.395 |
| **t0 - 10 rows (2 s earlier)** | **0.0072** | **0.029** |
| t0 - 15 rows | 0.318 | 1.361 |
| t0 - 20 rows | 0.605 | 2.533 |

So `v_a_ms` of a row is the logged speed 2.0 s later, to 0.007 m/s. At the schema's time, C3's premise holds with room (bar 0.10).

## What it means for the reading (HYPOTHESIS, not a name)
The true code hands O the logged speed 2 s ahead (and 8 s ahead, and the band's min and max). On a teacher-forced training row, code
minus own speed is the gap plus the logged 2 s speed change: a label from the future, which inference never has. The measured contrast
the prereg was built to read is large on all four arms (G = g(GTALL) - g(OWN): BS4 0.354 [0.324, 0.388] / 0.276 [0.230, 0.330];
BS 0.345 [0.292, 0.402] / 0.220 [0.164, 0.282]; Pearson(GTALL) - Pearson(SHUF) 0.66 to 0.73), but the committed name is BLOCKED and
stays BLOCKED. A clean name needs fresh windows: eval-141 has no unused aged windows, and the training clips change the question
(T's own code fits them better), so this re-read is not run.

Root-cause class: a control premise about a label cell's TIME written from code-reading without the schema (same family as
"a correct formula applied under the wrong units", TRAPS.md).
