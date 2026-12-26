# PREREG V8F-PROOF ADD162 — the next levers of row 237: a second draw of training clips on the two edge cells, and row 221's lead_gap under 60 m

Row 239, hold 166. Coordinator allocation 2026-11-29 (`local_d1b9de00-7d76-4030-8bc5-507afd36195b`). Frozen before any state, label or probe of this card was computed. Tier T0 (world-model diagnostic on logged frames, never driving performance). Stage B RH_s0..s2, zero training, dev-box CPU only.

## 0. What the allocation asked, and what can run

The allocation's lever (1) was "three more probe seeds (s3 to s5) on the two edge cells", taken from row 237's next-lever sentence. **That sentence of row 237 named the seed wrongly.** MEASURED (source): the seed index of `wua_a1.py` selects the extraction `WUA_RH_s<k>.npz` (`wua_a1.py:191`), i.e. the stage-B MODEL `rhacc10k/inputs/RH_s<k>/ckpt_last.pt` (`wua_extract.py:16`, k in 0, 1, 2); the probes themselves are deterministic (ridge / logistic fits, PCA `random_state=0`, `wua_a1.py:110,230`; kT1 reproduced the banked states exactly). Only RH_s0..s2 exist (`rhacc10k/inputs/` lists RH_s0, RH_s1, RH_s2). So the three "seeds" of rows 221 and 237 carry stage-B TRAINING variance, and a fourth seed would need a trained RH_s3 (training, not allocated). Row 237's limits sentence ("three seeds carry probe training variance") is wrong in the same way; row 239 states this.

The executable form of lever (1) that answers its question (is the TRAIN versus EVAL-V9 difference on the two edge cells larger than what another draw of clips gives?) is **arm TRAIN-B**: a second, disjoint draw of 200 training clips, read by the same tools at the same three models. Lever (2) runs as written: **arm U60**.

## 1. Arm U60 (lever 2: does the 60 m cap explain row 221's lead_gap labels?)

* **States:** ADD155's banked eval-141 extraction `C:/Users/Admin/wua_work/ext/WUA_RH_s<k>.npz`, read-only (the states of row 221).
* **Labels:** row 221's `C:/Users/Admin/wua_work/labels/WUA_LABELS.npz` with ONE change: `lead_gap` set to NaN on the frames where it is >= 60 m (611 frames, max 94.4 m). Every other column unchanged.
* **Run:** `wua_a1.py` (all targets, as row 221) and `wua_a1_perm.py --target lead_gap`, unedited, via a path-only wrapper, k = 0, 1, 2.
* **Label rule:** row 221's exactly: `wua_card.lab_enc` (all three lower bounds > 0; ENCODED-BEYOND-EGO if mean dR^2 >= 0.10, else PARTIAL; otherwise NOT-ENCODED) and ADD155 AM3 (NOT-ENCODED unless the observed value exceeds every permutation draw at every seed).
* **Name (committed, both outcomes accepted):** the three cells that changed between row 221 and EVAL-V9 are lead_gap L1, TOK-MEAN, TOK-GRID (NOT-ENCODED under row 221, ENCODED-BEYOND-EGO under EVAL-V9).
  * `CAP-EXPLAINS` if all three read ENCODED-BEYOND-EGO under U60;
  * `CAP-PARTIAL` if one or two do (listed);
  * `CAP-NOT` if none does. Then the cap is not the mechanism and the next lever is the other part of the definition difference (the 562 frames where the v9 rule has a lead at 2 to 43 m and the join marks none).
* **Beside, deciding nothing:** lead_gap L2 and L3 labels under U60; per cell and seed, U60 minus row 221 and U60 minus EVAL-V9 (never pooled).
* **Controls (a failing one withholds the name):**
  * **kU1:** every A1 cell and control whose labels are unchanged (all targets except lead_gap, all five representations, the c1 / c3 controls not on lead_gap) equals row 221's banked `C:/Users/Admin/wua_work/a1/RESULT_A1_s<k>.json` within 1e-6 at every seed.
  * **kU2:** the U60 labels differ from row 221's only in lead_gap, only on frames with gap >= 60 m, exactly 611 frames, all NaN.
  * **kU3:** the permutation alignment, as ADD155 AM3, within 1e-6.

## 2. Arm TRAIN-B (the executable form of lever 1)

* **TRAIN-B:** the clips of box 2's `cache_full/train` with v9 lead rows (`lead_train4572.npz` 25494fd9…, manifest 661f5d45…), ordered by sha256 of the clip id exactly as TRAIN-200, positions 201 to 400. Disjoint from TRAIN-200 by construction; control kB1 asserts 0 shared clips.
* **Run:** the same unedited tools through path-only wrappers:
  * extraction `wua/train/wua_train_extract.py` (clips copied from box 2 in chunks of 25, sha256-checked, deleted after each chunk and logged);
  * labels `wua/train/wua_train_labels.py` (v9 rule);
  * `wua_a1.py` and `wua_a1_perm.py` on `lead_gap` and `lead_present`.
* **Cells and labels:** the ten cells of ADD161 (lead_gap, lead_present x L1, L2, L3, TOK-MEAN, TOK-GRID), labelled by the same rule.
* **Name (committed):** the edge cells are TOK-MEAN lead_gap (TRAIN-200 NOT-ENCODED, EVAL-V9 ENCODED-BEYOND-EGO) and TOK-GRID lead_present (TRAIN-200 ENCODED-BEYOND-EGO, EVAL-V9 NOT-ENCODED).
  * `EDGE-REPLICATES` if TRAIN-B's label equals TRAIN-200's on both edge cells;
  * `EDGE-CLIP-DRAW` if TRAIN-B's label equals EVAL-V9's on both;
  * `EDGE-MIXED` otherwise (each cell listed).
* **Beside, deciding nothing:**
  * the number of the ten cells where TRAIN-B and TRAIN-200 disagree (the clip-draw floor of the label rule at these models, against ADD161's 2 of 10 between TRAIN-200 and EVAL-V9);
  * per cell and seed, TRAIN-B minus TRAIN-200 and TRAIN-B minus EVAL-V9.
* **Controls (a failing one withholds the name):**
  * **kB1:** 0 clips shared with TRAIN-200.
  * **kT1:** rerun through the TRAIN-B wrapper: eval clip 0 reproduces ADD155's states exactly at all three seeds.
  * **kT3:** 200 of 200 copies sha256-equal to box 2.
  * the permutation alignment within 1e-6, and ADD155's A1 controls (c1 misses reported, not invalidating, under ADD155 AM3).

## 3. Run conditions

* **Compute:** dev-box CPU only (`CUDA_VISIBLE_DEVICES=-1`).
* **Commit-memory gate:** before every heavy step (each extraction, each A1 job, each permutation job) a script reads `Win32_OperatingSystem.FreeVirtualMemory`. It starts the step only at >= 5.5 GiB free commit; below that it pauses and re-reads every 60 s, and never starts below. At most three jobs at once, 60 s between launches.
* **Order:** U60 first, then TRAIN-B. Polling is by script.
* **Temporary data:** the TRAIN-B input copies and states are this card's own temporary data; they are kept until the coordinator's delete ruling.
* **Families:** this is an encoding diagnostic of the lead, a LONGITUDINAL input, at T0. LATERAL, TACTICAL and STRATEGIC are outside it and are reported as such.

## 5. Amendment 1 (2026-11-29 ~11:46Z, after kU1 failed and before any data of this amendment)

* **What failed:** kU1 as written. Every A1 value outside lead_gap matches row 221 within 1e-6 on L1, L2, L3 and TOK-MEAN at every seed, but TOK-GRID drifts on 9 / 6 / 3 values (s0 / s1 / s2), max 1.9e-6 / 5.6e-5 / 2.2e-6 (largest: TOK-GRID lon7 s1). So the U60 name stays withheld under section 1, as committed.
* **Diagnosis (from source, before data):** TOK-GRID is the only representation that goes through `PCA(svd_solver="randomized")` (`wua_a1.py:230`), whose BLAS products depend on the thread count. Row 221 ran with `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=2` (`wua/run_reads.sh`, `wua/run_perm.sh`). `run_add162.sh` set OMP and MKL to 3 and left OPENBLAS unset.
* **Arm U60-T2:** U60 again, identical labels (`C:/Users/Admin/wua_work/u60/labels/WUA_LABELS.npz`, kU2 unchanged), identical tools, into a fresh folder `C:/Users/Admin/wua_work/u60r2`, under row 221's thread setting (all three variables = 2). Both `wua_a1.py` (k = 0, 1, 2) and `wua_a1_perm.py --target lead_gap`.
* **Name and controls:** exactly section 1's, with kU1 at the same 1e-6 bar against row 221, read on U60-T2. The name comes from U60-T2 alone. The first U60 run is reported beside, deciding nothing: its lead_gap labels and, per cell and seed, U60 minus U60-T2.
* **If kU1 fails again,** the U60 name stays withheld, and the next lever is a same-environment twin of row 221 (row 221's labels, this run's setting), so U60 is read against its own environment.
* **TRAIN-B is untouched by this amendment.** Its name, EDGE-REPLICATES, and its controls come from section 2 as run.
