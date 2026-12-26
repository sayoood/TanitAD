# ADD192 Amendment 1 — one clip draw for all seeds

**Status: FROZEN 2026-12-14 by the coordinator. What was seen before: the first run's name (`CONDREAD-INVALID`), its controls, and the two all-window rows (known since row PROOF-40). No per-condition or interaction value was printed or opened.**

## What failed

* Control 3: road class exchanged at random between clips gives a separated interaction in 21.5 % of 200 draws (allowed 10 %, nominal 5 %).
* Control 1: the points reproduce (-0.09232, +0.05192); the interval did not, to 1e-4, because the reader orders the clips by index and the original by name, so the draws pair differently.

## Cause of the control 3 failure

`boot_two_level` draws the clips separately for every drawn seed. The six seeds are scored on the SAME 141 clips, so a clip's own effect is shared by all seeds and does not average out over them. Separate draws treat it as if it did, and the interval is too narrow. This is the estimator of row PROOF-40 and of every row that used it.

## Change

1. Every interval of this card uses ONE clip draw per bootstrap replicate, shared by all drawn seeds (seeds and clips crossed). B 2,000, rng 0. Nothing else changes: conditions, rows, names, price rule.
2. Control 1 becomes: the ORIGINAL function, called with the original clip order, reproduces -0.0923 [-0.1678, -0.0246] and +0.0519 to 1e-4.
3. Control 3 stays as written, on the new estimator.
4. Added, named apart: the ADE6 and ten family rows of PROOF-40 (all, critical, bulk; both stages) are re-read with the crossed draw. `HIERREP-HOLDS` if DAG − FLATDAG ADE6 on all windows has its upper bound below 0 and six of six seeds negative; `HIERREP-HOLDS-CRITICAL-ONLY` if only the critical windows do; else `HIERREP-OPEN`.

If control 3 fails again, the card ends as INVALID and the conditions are not quoted.
