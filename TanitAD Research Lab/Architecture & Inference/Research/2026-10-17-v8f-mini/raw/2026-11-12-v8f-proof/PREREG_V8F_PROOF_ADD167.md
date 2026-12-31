# PREREG — card ADD167: card ADD166's temporal MLP on a per-fold PCA-64 of the temporal state, on the lead gap in metres inside the distance bins (row 244, hold 173)

Frozen 2026-11-30, before any probe of this card has read a lead_gap or speed label. The steps taken before the freeze read no target and no state file. They are two synthetic checks of `wua/add167/mlp167.py` on random arrays: an identity check, in which `fit_batch2` with a fold-independent input equals `mlp166.fit_batch` exactly (max abs diff 0.0), and a planted low-rank signal, which the PCA path recovers (MLP dR^2 +0.235, ridge r2 0.282). The true file times are recorded in `TIMES_NOTE.md`.

* **Tier:** T0, a world-model diagnostic on logged frames, never driving performance.
* **Models:** stage B RH_s0..s2. The seed index k is the stage-B model checkpoint `RH_s<k>`.
* **Training:** none of the world model. The probes train.
* **Family:** LONGITUDINAL (the encoding of the lead's distance). STRATEGIC, LATERAL and TACTICAL are outside this card.
* **Hold:** 173, as allocated.

## 0. Why this card

* Card ADD166 (row 243) read `MLP-INSTRUMENT-LIMITED`. Its temporal MLP on [state t-4..t, EGO] failed both validity controls.
  * Under 30 m it read 0 of 4 cells ENCODED-BEYOND-EGO on each near arm. The linear temporal read on the same rows and folds read +0.196 to +0.302 there.
  * On ego speed, a target inside EGO, it lost 0.059 to 0.956 of r2.
* MEASURED in ADD166's per-fold tuning choices: with 673 to 1,313 inputs, the state models stop at a median best epoch of 0 to 5 in the mid and far bins. The validation loss turns up almost at once.
* ADD166's committed next lever for `MLP-INSTRUMENT-LIMITED` is this card: the same probe with the temporal state reduced by a per-fold PCA to 64 components, so the input is 97 dimensions.

## 1. The probe

The probe is ADD166's, with one change: the input.

* **Inputs.** The temporal state is L1, L2, L3 or TOK-MEAN at frames t-4 to t (640 dimensions for L1 to L3, 1,280 for TOK-MEAN).
  * For each outer fold, it is reduced to its top 64 principal components. The PCA is fitted on all probe frames of that fold's training clips (the rows ADD166 scales on), after z-scoring each state column on those rows. It reads no label.
  * All rows are projected on those components and joined with EGO, the 33-dim ego history (speed, acceleration and yaw rate at t-10 to t). The input is 97 dimensions.
  * The comparison model is the same MLP on [EGO], identical to ADD166's (same rows, seeds and tuning).
* **Everything else is ADD166's:**
  * outer folds `wua_a1.fold_of` (5 by clip);
  * the validation clips are `wua_a1.inner_groups` group 0 of the outer training fold;
  * up to 300 epochs, full batch, AdamW at 3e-3, weight decay 0.01 or 0.3, patience 30;
  * best epoch and weight decay chosen by validation MSE; the test fold is never read; no refit;
  * label-free input scaling; targets z-scored on each model's fitting rows;
  * the observed labels, the 19 permutation draws and the c1 draw are fitted as one batch with identical tuning.
* **Linear baselines beside, on the same rows and folds:**
  * ADD166's linear temporal baseline: `wua_a1.oof_ridge` on the full [state t-4..t, EGO] against ridge on [EGO];
  * ridge on the per-fold [PCA64, EGO] against ridge on [EGO] (`wua_a1.oof_ridge` with `only=f` on each fold's input).
* **Implementation.** `wua/add167/mlp167.py` (torch on the CPU, 2 threads). It imports `wua_a1.py`, `wua_a1_perm.py` and `add166/mlp166.py` unedited. `card167.py` applies the label rule, and `ctl167.py` checks the states.

## 2. Arms and n

The arms are ADD164's metre labels, unchanged (`C:/Users/Admin/wua_work/add164/<ARM>/labels/WUA_LABELS.npz`, the files banked under row 241). Probe frames and clips are ADD164's section 2 (MEASURED there):

| arm | role | states | probe frames | clips | permutation |
|---|---|---|---|---|---|
| POOL-MID | test (mid, 30 to 60 m) | POOL-400 (row 240) | 4,179 | 146 | 19 draws + c1 |
| EVAL-MID | test (mid) | eval-141 (row 221) | 1,328 | 48 | 19 draws + c1 |
| EVAL-FAR | test (far, 60 m and over) | eval-141 | 570 | 25 | 19 draws + c1 |
| POOL-NEAR | positive control (under 30 m) | POOL-400 | 7,711 | 163 | none |
| EVAL-NEAR | positive control | eval-141 | 2,217 | 51 | none |

## 3. Label rule (unchanged)

The rule is `wua_card.lab_enc` with bar **0.10** on the MLP's dR^2 beyond the EGO MLP. A cell is ENCODED-BEYOND-EGO if all three seeds' lower bounds are above 0 and the seed mean is at least 0.10. It is PARTIAL if the lower bounds are above 0 and the mean is below 0.10. Otherwise it is NOT-ENCODED.

On the test arms, ADD155 Amendment 3 then applies: a cell is NOT-ENCODED unless the observed dR^2 exceeds every one of the 19 permutation draws at every seed. The draws are clip derangements with rng 100 to 118, as in `wua_a1_perm.py`. Intervals are the clip bootstrap of `wua_a1.r2_stats` (B 2,000). In-bin R^2 is against the bin's own variance, as in ADD164.

## 4. Names (committed, every outcome accepted)

**Primary, on the four EVAL-FAR cells** (L1, L2, L3, TOK-MEAN):

* `PCA-MLP-FAR-ENCODED` if 2 or more read ENCODED-BEYOND-EGO.
* `PCA-MLP-FAR-PARTIAL` if 1 does.
* `PCA-MLP-FAR-NOT` if none does.

**Secondary, on the eight POOL-MID and EVAL-MID cells:**

* `PCA-MLP-MID-ENCODED` if 4 or more read ENCODED-BEYOND-EGO.
* `PCA-MLP-MID-PARTIAL` if 1 to 3 do (listed).
* `PCA-MLP-MID-NOT` if none does.

**Instrument validity** (section 5, kV1 and kV2). If either fails, the primary name is `PCA-MLP-INSTRUMENT-LIMITED`, and the computed names are reported beside it.

**Next lever, committed for each outcome:**

* **`PCA-MLP-FAR-ENCODED`** (any secondary): the states carry far distance in a form a linear read misses.
  * If the per-fold PCA ridge also reads those cells, the gain is from the reduction, not from nonlinearity; that is reported, and the names stand.
  * Next, the training far read with this probe: check box 2's `lead_train4572.npz` for gaps past 60 m; if they exist, relabel POOL-400 with the cap raised (no extraction) and read a POOL-FAR arm.
* **`PCA-MLP-FAR-PARTIAL` or `PCA-MLP-FAR-NOT` with `PCA-MLP-MID-ENCODED` or `PCA-MLP-MID-PARTIAL`:** the MLP recovers the mid range, and the far range rests on 25 clips. Next, the same training far read, for more far clips.
* **`PCA-MLP-FAR-NOT` with `PCA-MLP-MID-NOT`, instrument valid:** no probe tried finds the distance beyond ego from 30 m out. That covers linear in metres, linear in 1/gap, linear temporal, and a valid temporal MLP. Reading is stopped there.
  * Next, the zero-training check of whether the camera resolves the lead at those distances: the lead's image height in pixels and in token rows per bin, from `obstacle.offline` cuboids and the camera intrinsics on eval-141. It needs its own card.
  * After that, Phase B lever B2 (a privileged lead-gap loss on the states over the full range; labels at training only, vision at inference). B2 needs training and so the PI's go.
* **`PCA-MLP-INSTRUMENT-LIMITED`:** two MLP builds have failed validity on these bins, so a third probe variant is not the cheapest discriminating step. Next is the same zero-training camera-resolution check, under its own card: it decides whether there is anything at 30 m and beyond for any probe to find. The nonlinear read stays open and is reported as open, not as absent.

**Beside, deciding nothing:**

* per cell, both linear baselines' dR^2, intervals and labels (no permutation), and the MLP minus the linear temporal seed mean;
* ADD164's single-frame linear seed mean, and ADD166's full-input MLP seed mean;
* the PCA's explained-variance fraction per fold;
* the near cells;
* the chosen weight decay and epoch per fold;
* kE: the EGO MLP's r2 against ADD166's on each arm and seed (same rows, seeds and tuning), as a reproduction reading.

## 5. Controls

**Withhold the names if they fail:**

* **kL, labels:** every unit's label file sha256 equals the banked `wua/add164/results/<ARM>/labels/WUA_LABELS.npz.json`, and `clips`, `clip_idx` and `t` equal the states'.
* **kR, reproduction:** on every arm and seed, the ridge EGO probe's out-of-fold r2 on the in-bin rows equals ADD164's `RESULT_A1_s<k>` `L1|lead_gap` r2_ego within 1e-6.
* **kP, permutation alignment:** the observed draw's pooled dR^2 equals the cell's dR^2 within 1e-9 on every test cell and seed.
* **c1, shuffled labels:** one clip derangement (rng 7), fitted in the same batch. On every test cell, its label under section 3's base rule must be NOT-ENCODED.
* **kS, states read-only:** each corpus's `WUA_RH_s<k>.npz` sha256 equals its banked `npz_sha256`, before and after the chain.

**Instrument validity (a failure gives `PCA-MLP-INSTRUMENT-LIMITED`), unchanged from ADD166:**

* **kV1, near positive control.** On each of POOL-NEAR and EVAL-NEAR, at least 2 of the 4 MLP cells must read ENCODED-BEYOND-EGO under section 3's base rule.
* **kV2, ego speed.** On the test arms' in-bin rows, with target the ego speed at t (inside EGO), the MLP's seed-mean dR^2 must be at least -0.05 on every cell. The bar is ADD166's and is kept as written; it has no calibration.

## 6. Run conditions

* Dev-box CPU only (`CUDA_VISIBLE_DEVICES=-1`). No GPU, no pod and no box 2.
* OMP, MKL and OPENBLAS threads, and torch threads, are 2.
* Every unit waits until free commit (`Win32_OperatingSystem.FreeVirtualMemory`) is at least 5.5 GiB, and none starts below it. At most **two** units run at once, started 60 s apart. The gate is not lowered: at the freeze another session's training job holds most of the commit, and the chain waits for it.
* The chain first runs `mlp167.py --smoke` on EVAL-FAR and EVAL-NEAR at seed 0. That replaces every label by seeded Gaussian noise and reads no target; a failure stops the chain.
* **ESTIMATED compute about 1 h**: ADD166 took 58 min at 673 to 1,313 inputs, and this input is 97. Gate waits come on top.
* Order: smoke, kS before, then POOL-MID, EVAL-MID, EVAL-FAR, EVAL-NEAR, POOL-NEAR, each for k = 0, 1, 2. Then kS after, then `card167.py`.
