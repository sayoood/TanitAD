# PREREG — card ADD164: the lead_gap read binned by distance (row 241, hold 168)

Frozen 2026-11-30 ~00:16Z. That is before any binned label file or probe exists, and after only the bin counts in section 2 were taken (`wua/add164/count_bins.py`, which counts and fits nothing).

* **Tier:** T0, a world-model diagnostic on logged frames, never driving performance.
* **Models:** stage B RH_s0..s2. The seed index k is the stage-B model checkpoint `RH_s<k>`; the probes are deterministic.
* **Training:** none of the world model.

## 0. Why this card

* Row 239 (ADD162 U60) found that removing the eval-141 lead gaps of 60 m or more (611 frames) turns row 221's three NOT-ENCODED lead_gap cells into ENCODED-BEYOND-EGO.
* Row 240 (ADD163) found all five lead_gap cells ENCODED-BEYOND-EGO on 400 pooled training clips, whose labels stop at 60 m.
* Both rows name the same next lever: read lead_gap inside distance bins to measure what each range carries, the far gaps above all.

## 1. Arms

The bins are **near** (gap under 30 m), **mid** (30 m to under 60 m) and **far** (60 m and over).

**Labels.** Each arm's label file is its corpus's banked label file with `lead_gap` set to NaN outside the bin. Every other column is unchanged.

| arm | states (read-only) | labels source | bin |
|---|---|---|---|
| POOL-NEAR | `C:/Users/Admin/wua_work/pool400/ext` (row 240) | `pool400/labels/WUA_LABELS.npz` (ADD161 v9 rule) | near |
| POOL-MID | same | same | mid |
| EVAL-NEAR | `C:/Users/Admin/wua_work/ext` (eval-141, row 221) | `C:/Users/Admin/wua_work/labels/WUA_LABELS.npz` (row 221's, the only eval-141 labels with gaps past 60 m) | near |
| EVAL-MID | same | same | mid |
| EVAL-FAR | same | same | far |

* There is no POOL-FAR arm. The training labels hold no gap of 60 m or more (maximum 59.998 m, section 2).
* **Run.**
  * `wua_a1.py` runs on all targets and `wua_a1_perm.py` runs with `--target lead_gap`.
  * Both run UNEDITED, through a path-only wrapper, for k = 0, 1, 2.
  * Each arm writes to its own folder, `C:/Users/Admin/wua_work/add164/<arm>/`.
* **Threads:** OMP, MKL and OPENBLAS threads are 2 for every probe job.
* **The TOK-GRID PCA is fitted on all probe rows,** not on the bin's rows, so it is the same as the corpus's unbinned run.

## 2. n per bin (MEASURED before the freeze, `C:/Users/Admin/wua_work/add164/BIN_COUNTS.json`)

"Probe frames" are frames with t >= 10 and a finite ego history, which are the rows `wua_a1.py` uses. Clips are clips with at least one probe frame in the bin; folds come from `wua_a1.fold_of`.

| arm | label frames | probe frames | clips | clips per fold |
|---|---|---|---|---|
| POOL-NEAR | 8,603 | 7,711 | 163 | 30 / 30 / 38 / 32 / 33 |
| POOL-MID | 4,671 | 4,179 | 146 | 26 / 29 / 42 / 25 / 24 |
| (pool far) | 0 | 0 | 0 | none; no arm |
| EVAL-NEAR | 2,520 | 2,217 | 51 | 11 / 12 / 11 / 10 / 7 |
| EVAL-MID | 1,466 | 1,328 | 48 | 9 / 11 / 9 / 10 / 9 |
| EVAL-FAR | 611 | 570 | 25 | 6 / 7 / 4 / 3 / 5 |

**Unbinned totals.**

* POOL-400 has 13,274 label frames and 11,890 probe frames.
* eval-141 has 4,597 label frames, 4,115 probe frames and a maximum gap of 94.41 m.

**Every arm clears `wua_a1.py`'s run floor,** which is 50 frames and 10 clips.

**Beside, deciding nothing.**

* On eval-141 the v9 rule's lead_gap equals row 221's within 1.9e-6 on the 3,986 frames where both are finite.
* Row 221 has 611 frames the v9 rule lacks; these are the far frames.
* The v9 rule has 562 frames row 221 lacks.

## 3. Label rule (unchanged)

The rule is `wua_card.lab_enc`:

* If all three lower bounds are above 0, the cell is ENCODED-BEYOND-EGO when the seed mean of dR^2 beyond ego is at least **0.10**, and PARTIAL otherwise.
* Otherwise the cell is NOT-ENCODED.

ADD155 Amendment 3 then applies: a cell is NOT-ENCODED unless the observed value exceeds every one of the 19 permutation draws at every seed.

⚠ **Inside a bin, R^2 is measured against the bin's own lead_gap variance, which is narrower than the unbinned range.** A bin's dR^2 is therefore not comparable in size with the unbinned rows 221, 239 and 240, and the bar of 0.10 is the same number applied to a harder target. It is kept unchanged so that nothing is tuned after the data. The direction of the effect is ESTIMATED: smaller in-bin values than unbinned.

## 4. Names (committed, every outcome accepted)

**Primary, on the five EVAL-FAR cells** (L1, L2, L3, TOK-MEAN and TOK-GRID lead_gap on eval-141, gaps of 60 m and over):

* `FAR-ENCODED` if 3 or more read ENCODED-BEYOND-EGO.
  * Next lever: read the far gaps on training clips. Check whether box 2's lead rows (`lead_train4572.npz`) hold gaps past 60 m. If they do, relabel POOL-400 with the cap raised, with no state extraction, and read a POOL-FAR arm.
* `FAR-PARTIAL` if 1 or 2 do (listed).
  * Next lever: the inverse-gap target (1/gap, which scales with the lead's image size) on all five arms. This is a label transform with no extraction. Then the training far read above.
* `FAR-NOT` if none does.
  * Next lever: the inverse-gap target on all five arms, to test whether the states carry far distance in a compressed form that a linear read of metres misses.

**Secondary, on the ten POOL-NEAR and POOL-MID cells:**

* `BINS-HOLD` if all ten read ENCODED-BEYOND-EGO.
* Otherwise `BINS-SPLIT`, with the cells that do not.

Under `BINS-SPLIT`, the inverse-gap read is added to whatever next lever the primary name sets.

**Beside, deciding nothing:**

* EVAL-NEAR and EVAL-MID labels against POOL-NEAR and POOL-MID.
* Per cell and seed, each bin's dR^2 beyond ego, its interval and its permutation maximum.
* r2_full and r2_ego per bin.

## 5. Controls (a failing one withholds the names)

* **kN1, bin labels.**
  * Each arm's labels differ from their source only in `lead_gap`, only on finite-gap frames outside the bin, and all of those are NaN.
  * The arm's label-frame count equals section 2.
  * The near, mid and far frames of a corpus partition its finite lead_gap frames.
  * `clips`, `clip_idx` and `t` equal the states'.
* **kN2, reproduction.**
  * Every cell and control of each arm's `RESULT_A1_s<k>` whose key does not contain `lead_gap` equals the corpus's unbinned run within 1e-6.
  * The unbinned runs are POOL-400 (row 240, `wua/add163/results/a1/RESULT_A1_s<k>.json`) and eval-141 (row 221, `C:/Users/Admin/wua_work/a1/RESULT_A1_s<k>.json`).
  * Both were run at 2 threads, so this checks that the bins changed nothing but lead_gap.
* **kN3, permutation alignment:** within 1e-6, as in ADD155 Amendment 3, on every arm and seed.
* **kN4, states read-only:** each corpus's `WUA_RH_s<k>.npz` sha256 equals the `npz_sha256` in its banked json, both before and after the chain.
* **A1's c1 shuffled-label control:** misses are reported and do not invalidate (ADD155 Amendment 3).

## 6. Run conditions

* Dev-box CPU only (`CUDA_VISIBLE_DEVICES=-1`). No GPU, no pod and no box 2.
* Every heavy step waits until free commit (`Win32_OperatingSystem.FreeVirtualMemory`) is at least 5.5 GiB, and none starts below it.
* At most **two** probe jobs run at once, started 60 s apart.
* ESTIMATED total time is 6 to 10 h.
