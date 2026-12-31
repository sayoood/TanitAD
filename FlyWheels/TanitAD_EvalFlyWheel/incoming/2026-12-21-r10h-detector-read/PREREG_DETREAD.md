# PREREG -- R10-H detector read on labelled navtest frames (MM 4a3d05, 2026-12-21, written BEFORE any score was computed)

**PI go (2026-12-21, "Yes, run it"):** one short diagnostic GPU read of R10-H's object detector against labelled frames; no training.

**Question.** R10-H's 3-D box head never reaches its own presence gate (0.5) on the 276 reel scenes (best 0.47), and its trainer evals show
4-6 confident slots for 339 targets at every eval from step 12,500 to 21,837. Is the head **UNDER-CONFIDENT** (boxes in the right places and
ranked well, only the absolute presence level is low: a recalibration / gate lever, no training) or **WRONG** (boxes are not where the
objects are: a detector-training lever)?

## Data
* Model: nt-r10s3h-s0 EMA 21,837 (md5 20127f16cb766ab6e79fa2be5ceab728), the sealed navtest bridge argv, inference seed 0, through
  `r10h_hierx2.py` (hook unchanged), Thor CUDA under the kit GPU protocol.
* Scenes: PRIMARY = 1,000 navtest tokens drawn uniformly without replacement from all 12,146 with `numpy.random.default_rng(20261221)`
  over the sorted token list. SECONDARY = the 276 reel scenes (already exported; reported separately, not pooled).
* Labels: the scene's own frame in the NavSim test log (`anns`), converted exactly as the training join (`nt_joins.py agents_of_frame`):
  `gt_boxes` = (cx, cy, cz, l, w, h, yaw) in the ego frame; vehicle -> automobile, pedestrian -> person, bicycle -> rider, every other class
  dropped. Scope (fixed now): front-camera field of view `|atan2(cy, cx)| <= 60 deg` (the join's occ = 0), `2.5 m < cx <= 60 m`,
  `|cy| <= 16 m` (the head's decode range). No visibility / occlusion beyond that is available on navtest; recall is therefore a LOWER bound.
* Predictions: `perception.box_slots` (300 slots): centre = `box[..., :2]`, presence = sigmoid(presence_logit), class = arg-max. Slots whose
  centre falls outside the scope are dropped before matching (same scope as the labels).

## Metrics (class-agnostic unless stated; centre distance in the BEV plane)
1. **AP@2m**: slots sorted by presence over all scenes, greedy one-to-one match within each scene to the nearest unmatched label within
   2.0 m; AP = area under the precision-recall curve (all-point interpolation). Also for vehicles only (label automobile vs any slot).
2. **Presence AUROC**: slot-level, positive = the slot was matched in (1).
3. **Recall ceiling**: share of labels with ANY in-scope slot within 2 m, ignoring presence (do boxes exist at the right places at all?).
4. **Best F1** over presence thresholds, with its threshold, precision and recall; and precision / recall at the head's own gate 0.5.
5. Matched centre error (median, m) and the median (dx, dy) of matched pairs (frame check; reported, NEVER used to shift anything).

## Controls (must read as stated, or the read is VOID)
* **C1 shuffle (must FAIL):** every scene's slots scored against the labels of another scene from a DIFFERENT log (fixed derangement, seed
  20261221). Its AP@2m must be < half the real AP@2m whenever the real AP@2m >= 0.05; else the read cannot separate skill from layout prior.
* **C2 constant presence:** AUROC with presence set constant must be exactly 0.5 (instrument check).
* **C3 identity:** labels scored as predictions (presence 1) must give AP@2m = 1.0 and recall ceiling 1.0 (instrument check).

## Decision rule (both outcomes committed now)
* **UNDER-CONFIDENT** if ALL of: recall ceiling >= 0.60, presence AUROC >= 0.75, AP@2m >= 2 x C1. -> next lever: a presence recalibration /
  gate fitted on a NAVTRAIN split (never on navtest) and its effect on the planner's agent tokens; no training.
* **WRONG** if ANY of: AP@2m < 2 x C1, presence AUROC < 0.60, recall ceiling < 0.30. -> next lever: detector training work (box-head loss /
  matching / supervision), which is blocked by the power pause and needs a PI go.
* **PARTLY** otherwise; reported with every number above.
* Interval: episode(log)-cluster bootstrap over navtest logs, 2,000 draws, seed 20261221, for AP@2m, AUROC and recall ceiling. Tier: a
  perception diagnostic on open-loop frames; not a driving claim. One training seed, one inference seed.
