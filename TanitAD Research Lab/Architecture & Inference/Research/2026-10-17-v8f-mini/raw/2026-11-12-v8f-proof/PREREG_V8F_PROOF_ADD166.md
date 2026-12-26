# PREREG — card ADD166: plan A1's small temporal MLP on the lead gap in metres inside the distance bins (row 243, hold 172)

Frozen 2026-11-30, before any probe of this card has read a lead_gap or speed label. The steps taken before the freeze read no target. They are the instrument timing on synthetic noise (a batched MLP throughput test) and the `--smoke` and `--smoke-full` runs of `wua/add166/mlp166.py`, which replace every label by seeded Gaussian noise. The true file times are recorded in `TIMES_NOTE.md`.

* **Tier:** T0, a world-model diagnostic on logged frames, never driving performance.
* **Models:** stage B RH_s0..s2. The seed index k is the stage-B model checkpoint `RH_s<k>`.
* **Training:** none of the world model. The probes train.
* **Family:** LONGITUDINAL (the encoding of the lead's distance). STRATEGIC, LATERAL and TACTICAL are outside this card.
* **Hold:** 172. Hold name 170, as allocated, is already used in `C:/Users/Admin/qland` (`landed_hold_v8proof_170`, row 230, landed 2026-11-28), so this card takes the coordinator's alternative, 172.

## 0. Why this card

* Rows 241 and 242 found no linear read of the lead's distance beyond ego from 30 m out, in metres or in 1/gap, on any of fifteen cells. Even the ego-only probe's out-of-fold r2 was below 0 there.
* Card ADD165's committed next lever for `INV-FAR-NOT` with `INV-MID-NOT` is the nonlinear probe: plan A1's small temporal MLP (`P-MLP` of card ADD155), on the mid and far bins in metres, on L1, L2, L3 and TOK-MEAN.
* **The MLP is not run as built.** ADD155 Amendment 4 found `wua_a1.py --mlp` INSTRUMENT-LIMITED: its early stopping used a random frame split that leaks within clips, and it had no control. On ego `speed`, a target inside EGO, it read dR^2 of -0.005 to -0.028. This card keeps its form and fixes those two defects.

## 1. The probe

The form is plan A1's: one hidden layer of 64 units (ReLU) on [state at t-4..t, EGO], against the same MLP on [EGO].

* **Inputs.** The state is L1, L2, L3 or TOK-MEAN at frames t-4 to t (5 frames, as `wua_a1.py`'s `temporal`). EGO is the 33-dim ego history of `wua_a1.py` (speed, acceleration and yaw rate at t-10 to t). The input dimension is 673 for L1 to L3 and 1,313 for TOK-MEAN.
* **Folds.** The outer folds are `wua_a1.py`'s: 5 by clip, from sha256(clip)[:8] mod 5. Out-of-fold predictions are pooled.
* **Train-only tuning.** Inside each outer training fold, the clips of `wua_a1.inner_groups` group 0 (about one third) are the validation clips, and the other two thirds are the fitting clips.
  * Each model is fitted for up to 300 epochs, full batch, with AdamW at learning rate 3e-3, for weight decay 0.01 and for weight decay 0.3.
  * Training stops for a model after 30 epochs without a gain in validation MSE.
  * Each model keeps its best epoch and its better weight decay by validation MSE on the validation clips.
  * The test fold is never read during tuning.
  * There is no refit on the validation clips.
* **Scaling.** Inputs are scaled on all probe frames of the outer training fold. This step reads no label. Targets are z-scored on each model's fitting rows.
* **Same tuning for every model.** The observed labels, the 19 permutation draws and the c1 draw are fitted as one batch of models with identical tuning. So the permutation reference is tuned exactly as the observed read is.
* **Linear baseline on the same folds.** `wua_a1.oof_ridge` (unedited import, alpha by inner 3-group CV on the training folds) on the same [state t-4..t, EGO] against ridge on [EGO], with the same rows and folds.
* **Implementation.** `wua/add166/mlp166.py` (torch on the CPU, 2 threads). It imports `wua_a1.py` and `wua_a1_perm.py` unedited. `card166.py` applies the label rule, and `ctl166.py` checks the states.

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

* `MLP-FAR-ENCODED` if 2 or more read ENCODED-BEYOND-EGO.
* `MLP-FAR-PARTIAL` if 1 does.
* `MLP-FAR-NOT` if none does.

**Secondary, on the eight POOL-MID and EVAL-MID cells:**

* `MLP-MID-ENCODED` if 4 or more read ENCODED-BEYOND-EGO.
* `MLP-MID-PARTIAL` if 1 to 3 do (listed).
* `MLP-MID-NOT` if none does.

**Instrument validity** (section 5, kV1 and kV2). If either fails, the primary name is `MLP-INSTRUMENT-LIMITED`, and the computed names are reported beside it.

**Next lever, committed for each outcome:**

* **`MLP-FAR-ENCODED`** (any secondary): the states carry far distance in a form a linear read misses.
  * If the linear temporal baseline also reads those cells, the gain is from state history, not from nonlinearity; that is reported, and the names stand.
  * Next, the training far read with this probe: check box 2's `lead_train4572.npz` for gaps past 60 m; if they exist, relabel POOL-400 with the cap raised (no extraction) and read a POOL-FAR arm.
* **`MLP-FAR-PARTIAL` or `MLP-FAR-NOT` with `MLP-MID-ENCODED` or `MLP-MID-PARTIAL`:** the MLP recovers the mid range, and the far range rests on 25 clips. Next, the same training far read, for more far clips.
* **`MLP-FAR-NOT` with `MLP-MID-NOT`, instrument valid:** no probe tried finds the distance beyond ego from 30 m out. That covers linear in metres, linear in 1/gap, linear temporal, and the temporal MLP. Reading is stopped there.
  * Next, the zero-training check of whether the camera resolves the lead at those distances: the lead's image height in pixels and in token rows per bin, from `obstacle.offline` cuboids and the camera intrinsics on eval-141. It needs its own card.
  * After that, Phase B lever B2 (a privileged lead-gap loss on the states over the full range; labels at training only, vision at inference). B2 needs training and so the PI's go.
* **`MLP-INSTRUMENT-LIMITED`:** the same card with the temporal state reduced by a per-fold PCA to 64 components (fitted on the training fold's frames, reading no label), under its own card number.

**Beside, deciding nothing:**

* per cell, the linear temporal baseline's dR^2, interval and label (no permutation), and the MLP minus the linear temporal seed mean;
* ADD164's single-frame linear seed mean;
* the near cells;
* the chosen weight decay and epoch per fold.

## 5. Controls

**Withhold the names if they fail:**

* **kL, labels:** every unit's label file sha256 equals the banked `wua/add164/results/<ARM>/labels/WUA_LABELS.npz.json`, and `clips`, `clip_idx` and `t` equal the states'.
* **kR, reproduction:** on every arm and seed, the ridge EGO probe's out-of-fold r2 on the in-bin rows equals ADD164's `RESULT_A1_s<k>` `L1|lead_gap` r2_ego within 1e-6. This proves the rows and folds are ADD164's.
* **kP, permutation alignment:** the observed draw's pooled dR^2 equals the cell's dR^2 within 1e-9 on every test cell and seed.
* **c1, shuffled labels:** one clip derangement (rng 7, as `wua_a1.py`'s c1), fitted in the same batch. On every test cell, its label under section 3's base rule must be NOT-ENCODED. A shuffled label that reads PARTIAL or ENCODED means the instrument makes signal.
* **kS, states read-only:** each corpus's `WUA_RH_s<k>.npz` sha256 equals its banked `npz_sha256`, before and after the chain.

**Instrument validity (a failure gives `MLP-INSTRUMENT-LIMITED`):**

* **kV1, near positive control.** Under 30 m every linear cell read ENCODED-BEYOND-EGO (row 241, seed means +0.207 to +0.351). On each of POOL-NEAR and EVAL-NEAR, at least 2 of the 4 MLP cells must read ENCODED-BEYOND-EGO under section 3's base rule. A probe that cannot find what a linear read finds cannot support a negative.
* **kV2, ego speed.** On the test arms' in-bin rows, with target the ego speed at t (inside EGO), the MLP's seed-mean dR^2 must be at least -0.05 on every cell. This is a gross-failure check of the instrument's loss to its input dimension.

## 6. Run conditions

* Dev-box CPU only (`CUDA_VISIBLE_DEVICES=-1`). No GPU, no pod and no box 2.
* OMP, MKL and OPENBLAS threads, and torch threads, are 2.
* Every unit waits until free commit (`Win32_OperatingSystem.FreeVirtualMemory`) is at least 5.5 GiB, and none starts below it. At most **two** units run at once, started 60 s apart.
* **ESTIMATED compute about 1.5 h**, from the noise timing: EVAL-MID at full draws and epochs took 237 s for one seed, and POOL-MID scales about 3x. Gate waits come on top; the last chain waited up to 5 h 12 min.
* Order: POOL-MID, EVAL-MID, EVAL-FAR, EVAL-NEAR, POOL-NEAR, each for k = 0, 1, 2. Then kS after, then `card166.py`.
