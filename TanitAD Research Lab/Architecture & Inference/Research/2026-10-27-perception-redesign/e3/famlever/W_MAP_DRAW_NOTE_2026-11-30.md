# FL1's fixed `--w-map-hires`: a noisy draw, and why it does not need an amendment (MM 4a3d05, 2026-11-30 ~11:30Z, before any E3-final or FAM-1 number)

## 1. What was measured
* E3's map-dose controller weight is very noisy across its firings. MEASURED from a copy of E3's `metrics.jsonl`, taken at step 37,701 (rows carrying `dc_w_eff`):
  * 37 firings, one every 1,000 steps;
  * `dc_w_eff` ranges from **0.312 to 15.211**, a ×49 spread; the median is **2.091**;
  * the latest firing (step 37,000) moved the weight from 0.677 to 1.828.
* FL1 fixes `--w-map-hires` at the weight in force at step 60,500 (PREREG section 3a). So FL1's map weight is ONE draw from this spread.
* Reader rehearsal on that real log copy (`stack/scripts/r9_fam1_read_w_map.py`):
  * `--at 37500` → exit 0, 37 firing rows, the weight in force is 1.8277 (firing at 37,000);
  * `--at 60500` → exit 2, labelled NOT THE SOURCE READING, as designed.

## 2. Why the draw is (nearly) immaterial under FL1, so no amendment
* **Where FL1's op sits** (`stack/tanitad/train/map_trunk_gs.py`, docstring lines 8-17): it is a scale-0 op on the BANDED head's inputs (`fmap_s8` and `feats`).
  * The planner and box BEV read the UNSCALED `feats` (`out["map_hires_bev"]`).
  * The shared `_map_hires.lift` / `.encoder` sit upstream of the op. They receive the map term × 0, plus the planner's and box's gradients unscaled.
* ⇒ Under FL1 the map term's gradient reaches ONLY the parameters downstream of the op (banded head, `refine`, `near`, `near_refine`), and NO other loss reaches those parameters.
* On an exclusive parameter set, a constant loss weight is a pure gradient scale:
  * Adam's update m/√v cancels it (eps 1e-8 is far below these gradients);
  * AdamW's decoupled weight decay does not depend on it.
* **The one residual path** is the global `clip_grad_norm_(…, 10.0)` (`stack/scripts/refc_v3_train.py:12062`).
  * The total gradient norm is ≫ 10 every step (`cd_heads_gn_aux` 434 at step 37,701), so clipping is always active.
  * The weight therefore changes only how the clip factor varies from step to step, the same factor for every parameter. Under Adam that is a second-order effect: a constant factor cancels.
* **Continuity favours the rule as written.** The step-60,500 checkpoint's Adam moments for the head were accumulated under the weight in force. A different weight (for example the window median) would add a transient at the branch.
* ⇒ **The PREREG section 3a rule stands unchanged.**
* ⚠️ This note would be WRONG for any arm WITHOUT the detach. There the weight sets the map term's share in the shared lift/encoder and the trunk, and the controller's variance matters. FL2 keeps the controller (section 3: "the map gradient stays at E3's dose"), so it does not inherit this question.

## 3. Evidence class
* MEASURED: the trajectory, from E3's own log (not a FAM-1 number), and the reader's exit codes.
* The argument in section 2 is from source (file:line above); its scale-invariance step is standard Adam algebra. ESTIMATED: that the clip-modulation effect is small. It is not measured, and no arm depends on it.
