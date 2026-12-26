# PREREG — card ADD163: the 400-clip pooled training read of lead presence and lead gap (row 240, hold 167)

Frozen 2026-11-29, before any pooled state, label or probe exists. Tier **T0** (world-model diagnostic on logged frames, never driving performance). Stage B RH_s0..s2 (the seed index k is the stage-B model checkpoint `RH_s<k>`; the probes are deterministic). Zero training of the world model.

## 0. Why this card

Row 239 (card ADD162) read lead_gap on two disjoint draws of 200 training clips, TRAIN-200 (positions 1-200) and TRAIN-B (positions 201-400), and the draw moved it:
* L3 and TOK-GRID lead_gap read ENCODED-BEYOND-EGO on TRAIN-200 and NOT-ENCODED on TRAIN-B, each held back by a clip-bootstrap lower bound below 0 at one or two seeds;
* TOK-MEAN lead_gap read NOT-ENCODED on both draws;
* per cell and seed TRAIN-B minus TRAIN-200 on lead_gap was -0.245 to -0.012.

Each draw has about 100 clips with a lead. Pooling the two doubles the clips that carry the lead_gap target without any new extraction, so the intervals narrow (by about 1/sqrt(2) if the clips are exchangeable; ESTIMATED).

## 1. Arm POOL-400

* **States:** the banked extractions of TRAIN-200 (`C:/Users/Admin/wua_work/train/ext/WUA_RH_s<k>.npz` and `_tokgrid.npy`) and TRAIN-B (`C:/Users/Admin/wua_work/trainb/ext/...`), concatenated in that order: every per-frame array is stacked, `clips` is the 200 TRAIN-200 ids followed by the 200 TRAIN-B ids, and TRAIN-B's `clip_idx` is offset by 200. Nothing is re-extracted and nothing is recomputed.
* **Labels:** `C:/Users/Admin/wua_work/train/labels/WUA_LABELS.npz` and `.../trainb/labels/WUA_LABELS.npz` (ADD161's v9 rule, both), concatenated the same way.
* **Output:** `C:/Users/Admin/wua_work/pool400/` (ext, labels, a1).
* **Run:** `wua_a1.py` (all targets) and `wua_a1_perm.py --target lead_gap` and `--target lead_present`, UNEDITED, through a path-only wrapper, k = 0, 1, 2.
* **Threads:** `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=2` for every probe job, row 221's setting, from the start.
* **Folds:** `wua_a1.fold_of` hashes the clip id, so each clip keeps the outer fold it had in its own draw.

## 2. Label rule (unchanged)

`wua_card.lab_enc`: all three lower bounds > 0; ENCODED-BEYOND-EGO if the seed mean of the gain is at least the bar (lead_gap dR^2 0.10, lead_present dAUROC 0.05), else PARTIAL; otherwise NOT-ENCODED. Then ADD155 Amendment 3: NOT-ENCODED unless the observed value exceeds every permutation draw at every seed.

## 3. Name (committed, every outcome accepted)

The named cells are the three lead_gap cells that were NOT-ENCODED on at least one of the two draws: **L3, TOK-MEAN, TOK-GRID**.
* `POOL-RESOLVES` if all three read ENCODED-BEYOND-EGO on POOL-400. Next lever: the lead_gap read binned by distance (under 30 m, 30 to 60 m, 60 m and over), to measure what the far gaps carry.
* `POOL-PARTIAL` if one or two do (listed). Next lever: the same binned read, plus the remaining cells read on a third draw (positions 401-600).
* `POOL-NOT` if none does. Then lead_gap on these clips is weaker than on eval-141, and the next lever is the binned read on the training split.

**Beside, deciding nothing:**
* the other seven cells' labels (lead_gap L1, L2; lead_present on all five);
* per cell and seed, POOL-400 minus TRAIN-200 and POOL-400 minus TRAIN-B;
* the ratio of the pooled interval width to each draw's, per cell and seed;
* POOL-400's labels against EVAL-V9's.

## 4. Controls (a failing one withholds the name)

* **kP1, the states are a concatenation:** for each seed, every array of the pooled extraction equals the TRAIN-200 rows followed by the TRAIN-B rows exactly (bitwise, including the token grid), `clip_idx` exactly the sources' with TRAIN-B offset by 200, and 400 distinct clip ids.
* **kP2, the labels are a concatenation:** the pooled `Y` equals the two sources stacked, NaN where they are NaN. `clips`, `clip_idx` and `t` equal the pooled extraction's, which is the alignment `wua_a1.py` asserts.
* **kP3, permutation alignment:** within 1e-6, as ADD155 Amendment 3, on both targets and all seeds.
* **kP4, folds:** every pooled clip's fold equals its fold in its source draw.
* A1's c1 shuffled-label control misses are reported and do not invalidate (ADD155 Amendment 3).

## 5. Run conditions

* Dev-box CPU only (`CUDA_VISIBLE_DEVICES=-1`). No GPU, no pod, no box 2.
* Every heavy step waits until free commit (`Win32_OperatingSystem.FreeVirtualMemory`) is at least 5.5 GiB, and none is started below it.
* At most **two** probe jobs at once (the pooled set is twice the size of TRAIN-B's), 60 s apart.
* The pooled caches are deleted, by literal path and logged, once row 240 has landed. The sources stay until then.
