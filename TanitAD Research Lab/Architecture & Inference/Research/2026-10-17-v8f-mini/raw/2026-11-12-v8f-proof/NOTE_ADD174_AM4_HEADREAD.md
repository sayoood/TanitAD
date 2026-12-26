# NOTE to ADD174 AM4 — the head's own read: instrument and rule, frozen before any AXRK4 read

**Status:** frozen by the coordinator on 2026-12-06. AXRK4 was training, and no AXRK4 checkpoint had been read. This fixes the instrument named in AM4 section 5 (FAIL-NOTLEARNED branch) and the AM4 section 7 Q3 commitment. AM4 (d7f82757…) and AM5 (199ec1e5…) stand unedited.

## 1. Instrument (files, sha256)
All files are under `next_arms/headread/`:

| file | sha256 |
|---|---|
| `headread.py` | be63218e5aadc516a7d1859bb667cc42fdeed5914d3350fdd74ebcbcd50800c7 |
| `test_headread.py` (14 tests pass) | 9b2e92be3c63068ec159f491b50e81cfb92271e93763d4f01526b207c8d44c43 |
| `HEADREAD_SPEC.md` | 0b2f2bbf71e10c4abdb9163288d2ac9630dd032116cdbf95fc45acb9be99739e |

* **Model and states:** the trained auxiliary head (`wm.aux_heads.*`, unstripped checkpoint), applied to the imagined states that A3 reads. These come from ADD155's pinned extraction, with the same near-bin clips (47 clips, 967 rows, 2,520 near frames).
* **Cells:** L1 k10 and L2 k5.
* **Estimator:** clip-cluster bootstrap, B 2,000.

## 2. The rule (A3's label standard, applied to the head)
* **The head's skill** in a cell is the head's R^2 on imagined states minus the copy baseline's R^2, the same contrast A3 labels.
* **Head IMAGINES** in a cell when the lower bound of that difference is above 0 at both bases.
* **Control (a)** asks whether the head reads the gap on ENCODED true-future states (R^2 lower bound above 0 at both bases). A cell where control (a) is red is INSTRUMENT-LIMITED for the head and cannot carry the branch "the probe reads another direction".
* **Control (b)** is the shuffled-label null. It passes when its lower bound is at or below 0: a head with prediction variance reads below 0 on shuffled labels. This is the wording `HEADREAD_SPEC.md` uses.
* **Controls (c) and (d):** (c) zero weights must read R^2 at or below 0; (d) the clip list must equal A3's, as in the spec.
* **AM4 section 5, as made exact here:**
  * "the probe reads another direction" needs: head IMAGINES in at least one cell where control (a) passes, while A3 (ridge) does not IMAGINE there.
  * Otherwise the branch is "the imagined states do not carry it".

## 3. Beside read on AXRK, x 1 dose (T0, MEASURED, `next_arms/headread/out/AXRK_s*/HEADREAD_AXRK_s*.json`; names nothing)

| cell | head R^2 s0 | head R^2 s1 | imagined minus copy |
|---|---|---|---|
| L1 k10 | 0.297 [0.169, 0.386] | 0.267 [0.054, 0.411] | -0.021 and -0.035, intervals spanning 0: the head COPIES at L1 |
| L2 k5 | 0.430 [0.198, 0.577] | 0.410 [0.216, 0.560] | +0.453 and +0.580, lower bounds above 0 |

* **Control (a):** at L1 it reads 0.445 and 0.417 (pass). At L2 it reads s0 0.053 [-0.234, 0.263] and s1 -0.127 [-0.462, 0.115]: red at both bases, so the L2 cell is INSTRUMENT-LIMITED.
* **Under section 2, AXRK at x 1 shows no IMAGINES in a cell where control (a) passes.**
