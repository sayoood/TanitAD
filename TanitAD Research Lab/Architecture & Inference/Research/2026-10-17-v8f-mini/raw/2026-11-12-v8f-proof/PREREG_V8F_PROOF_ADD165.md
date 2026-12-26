# PREREG — card ADD165: the inverse-gap target 1/gap read inside the distance bins (row 242, hold 169)

Frozen 2026-11-30, before any inverse-gap label file or probe exists. The only step taken before the freeze is the count in section 2 (`wua/add165/count_inv.py`, which counts and gives ranges and fits nothing). The true file times are recorded in `TIMES_NOTE.md`.

* **Tier:** T0, a world-model diagnostic on logged frames, never driving performance.
* **Models:** stage B RH_s0..s2. The seed index k is the stage-B model checkpoint `RH_s<k>`; the probes are deterministic.
* **Training:** none of the world model.
* **Family:** LONGITUDINAL (the encoding of the lead's distance). STRATEGIC, LATERAL and TACTICAL are outside this card.

## 0. Why this card

* Row 241 (ADD164) read lead_gap in metres inside three distance bins. Under 30 m, all ten cells (pool and eval) read ENCODED-BEYOND-EGO. From 30 m out, all fifteen cells read NOT-ENCODED, and even the ego-only probe's out-of-fold r2 was below 0 in every such bin.
* Its committed next lever, for `FAR-NOT` with `BINS-SPLIT`, is the inverse-gap target 1/gap on all five arms. 1/gap scales with the lead's size in the image, so a state that carries far distance the way a camera does would be read linearly in 1/gap even where it is not in metres.

## 1. Arms

The arms and bins are ADD164's, unchanged. The bins are on the gap in metres: **near** (under 30 m), **mid** (30 m to under 60 m) and **far** (60 m and over).

**Labels.** Each arm's label file is its corpus's banked label file with the `lead_gap` column set to **1/gap** (in 1/m) inside the bin and NaN outside it. Every other column is unchanged. The column keeps the name `lead_gap`, so `wua_a1.py` and `wua_a1_perm.py --target lead_gap` read it unedited. No clipping and no other transform.

| arm | states (read-only) | labels source | bin |
|---|---|---|---|
| POOL-NEAR | `C:/Users/Admin/wua_work/pool400/ext` (row 240) | `pool400/labels/WUA_LABELS.npz` (ADD161 v9 rule) | near |
| POOL-MID | same | same | mid |
| EVAL-NEAR | `C:/Users/Admin/wua_work/ext` (eval-141, row 221) | `C:/Users/Admin/wua_work/labels/WUA_LABELS.npz` (row 221's) | near |
| EVAL-MID | same | same | mid |
| EVAL-FAR | same | same | far |

* There is no POOL-FAR arm: the training labels end at 59.998 m.
* **Run.** `wua_a1.py` on all targets and `wua_a1_perm.py --target lead_gap`, both UNEDITED, through a path-only wrapper, for k = 0, 1, 2. Each arm writes to `C:/Users/Admin/wua_work/add165/<arm>/`.
* **Threads:** OMP, MKL and OPENBLAS threads are 2 for every probe job.
* The TOK-GRID PCA is fitted on all probe rows, as in ADD164 and the unbinned runs.

## 2. n per bin (MEASURED before the freeze, `C:/Users/Admin/wua_work/add165/INV_COUNTS.json`)

Probe frames are frames with t >= 10 and a finite ego history. No gap is 0 or below on either corpus (minimum 0.192 m on POOL-400 and 1.209 m on eval-141), so 1/gap is finite on every in-bin frame. The counts equal ADD164's section 2.

| arm | label frames | probe frames | clips | clips per fold | 1/gap on probe frames: min / median / max (1/m) |
|---|---|---|---|---|---|
| POOL-NEAR | 8,603 | 7,711 | 163 | 30 / 30 / 38 / 32 / 33 | 0.0333 / 0.0633 / 5.2104 |
| POOL-MID | 4,671 | 4,179 | 146 | 26 / 29 / 42 / 25 / 24 | 0.0167 / 0.0240 / 0.0333 |
| EVAL-NEAR | 2,520 | 2,217 | 51 | 11 / 12 / 11 / 10 / 7 | 0.0333 / 0.0636 / 0.8273 |
| EVAL-MID | 1,466 | 1,328 | 48 | 9 / 11 / 9 / 10 / 9 | 0.0167 / 0.0243 / 0.0333 |
| EVAL-FAR | 611 | 570 | 25 | 6 / 7 / 4 / 3 / 5 | 0.0106 / 0.0142 / 0.0166 |

Every arm clears `wua_a1.py`'s run floor of 50 frames and 10 clips.

⚠ **POOL-NEAR's 1/gap has a heavy upper tail.** Its 95th percentile is 0.338 and its maximum 5.21 (a gap of 0.19 m), so a few very close frames carry much of the near-bin variance. That is a property of the target as committed; it is reported and not trimmed.

⚠ **ESTIMATED expectation, deciding nothing.** Over the mid bin (a factor of 2 in gap) and the far bin (a factor of about 1.6), 1/gap is close to an affine map of the gap. A linear read in 1/gap may therefore differ little from ADD164's read in metres there. A large change in either direction would be informative.

## 3. Label rule (unchanged)

The rule is `wua_card.lab_enc`. If all three lower bounds are above 0, a cell is ENCODED-BEYOND-EGO when the seed mean of dR^2 beyond ego is at least **0.10**, and PARTIAL otherwise. Otherwise the cell is NOT-ENCODED. ADD155 Amendment 3 then applies: a cell is NOT-ENCODED unless the observed value exceeds every one of the 19 permutation draws at every seed. As in ADD164, in-bin R^2 is against the bin's own target variance, and the bar of 0.10 is kept unchanged.

## 4. Names (committed, every outcome accepted)

**Primary, on the five EVAL-FAR cells** (L1, L2, L3, TOK-MEAN and TOK-GRID, gaps of 60 m and over, target 1/gap):

* `INV-FAR-ENCODED` if 3 or more read ENCODED-BEYOND-EGO.
* `INV-FAR-PARTIAL` if 1 or 2 do (listed).
* `INV-FAR-NOT` if none does.

**Secondary, on the ten POOL-MID and EVAL-MID cells:**

* `INV-MID-HOLDS` if all ten read ENCODED-BEYOND-EGO.
* `INV-MID-PARTIAL` if 1 to 9 do (listed).
* `INV-MID-NOT` if none does.

**Next lever, committed for each outcome:**

* `INV-FAR-ENCODED` (any secondary): the states carry far distance in a compressed form. Next, read the far gaps on training clips. Check whether box 2's lead rows (`lead_train4572.npz`) hold gaps past 60 m; if they do, relabel POOL-400 with the cap raised (no state extraction) and read a POOL-FAR arm in 1/gap.
* `INV-FAR-PARTIAL` or `INV-FAR-NOT` with `INV-MID-HOLDS` or `INV-MID-PARTIAL`: 1/gap recovers the mid range but not the far range on 25 clips. Next, the same training far read, for more far clips.
* `INV-FAR-PARTIAL` or `INV-FAR-NOT` with `INV-MID-NOT`: no linear read finds the in-bin distance from 30 m out, in either metres or 1/gap. Next, the nonlinear probe that `wua_a1.py --mlp` already builds (one hidden layer of 64 units on the temporal features plus ego, same folds, unedited; it does not run TOK-GRID). Read it on the mid and far bins in metres, on L1, L2, L3 and TOK-MEAN.

**Beside, deciding nothing:**

* Per cell and seed: dR^2 beyond ego in 1/gap minus ADD164's in metres, the interval, and the permutation maximum.
* r2_full and r2_ego per bin in 1/gap.
* The near cells (POOL-NEAR and EVAL-NEAR) in 1/gap.
* **kM, the fold-mean predictor.** For each arm, the out-of-fold r2 of predicting every probe frame by the mean of its training folds, in metres and in 1/gap. This needs labels only. It measures how much of a below-zero r2 comes from fold-to-fold shift of the bin mean alone.

## 5. Controls (a failing one withholds the names)

* **kI1, labels.**
  * Each arm's labels differ from their source only in `lead_gap`.
  * On in-bin frames, the value times the source gap equals 1 within 1e-12. Every other frame of the column is NaN.
  * Each arm's finite pattern of `lead_gap` equals its ADD164 arm's exactly, and its label-frame count equals section 2.
  * `clips`, `clip_idx` and `t` equal the states'.
* **kI2, reproduction.** Every cell and control of each arm's `RESULT_A1_s<k>` whose key does not contain `lead_gap` equals the corpus's unbinned run within 1e-6. The baselines are row 240's (`wua/add163/results/a1/RESULT_A1_s<k>.json`) and row 221's (`C:/Users/Admin/wua_work/a1/RESULT_A1_s<k>.json`).
* **kI3, permutation alignment:** within 1e-6, as in ADD155 Amendment 3, on every arm and seed.
* **kI4, states read-only:** each corpus's `WUA_RH_s<k>.npz` sha256 equals its banked `npz_sha256`, both before and after the chain.
* **A1's c1 shuffled-label control:** misses are reported and do not invalidate (ADD155 Amendment 3).

## 6. Run conditions

* Dev-box CPU only (`CUDA_VISIBLE_DEVICES=-1`). No GPU, no pod and no box 2.
* Every heavy step waits until free commit (`Win32_OperatingSystem.FreeVirtualMemory`) is at least 5.5 GiB, and none starts below it.
* At most **two** probe jobs run at once, started 60 s apart.
* ESTIMATED total time is about 4 h, which is ADD164's measured 3 h 55 min.
