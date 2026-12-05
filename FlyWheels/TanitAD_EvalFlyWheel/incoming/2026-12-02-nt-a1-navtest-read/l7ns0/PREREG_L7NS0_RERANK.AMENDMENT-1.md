# PREREG_L7NS0_RERANK -- AMENDMENT-1: control C1's identity predictor is A1's actual pick, not the dumped pre-graft score

Master Mind, 2026-12-03 ~19:55Z. Amends `PREREG_L7NS0_RERANK.md` (sealed in ddcd7a63, sha256 in its `.sha256.txt`). **Written and
landed before the full Stage A read.** Sealed by the sha256 in `PREREG_L7NS0_RERANK.AMENDMENT-1.sha256.txt`.

## What changes (only this)
Section 6, **C1 identity**: the predictor `predictions := sel_score` is replaced by **`predictions := one_hot(sel_idx)`** (1.0 at
A1's own pick, 0.0 elsewhere). Pass: pick == `sel_idx` on 2,089 / 2,089 and G == 0.0 exactly, both inference seeds.
C1-MUT is unchanged (`predictions := -sel_score`, pick != `sel_idx` on >= 95 % of tokens, G != 0).
**Unchanged:** the features (section 2, incl. feature 1 = the dumped `sel_score`), the model, folds, pick rule, statistic,
outcomes and bars (sections 3-5), C2-C5, Stage B, beside.

## Why (MEASURED in the build smoke, and traced in code)
* The sealed C1 assumed A1 picks `argmax(sel_score)`. It does not: argmax(`sel_score`) == `sel_idx` on **1,914 / 2,089** (s0)
  and **1,907 / 2,089** (s1), no ties (build agent's smoke; re-measured by the MM from the fans).
* Code: A1's final pick is `refc_v3.py:2151-2165`: `idx = argmax(rank)`, `rank = blended` masked by `reach_keep`, `blended =
  apply_seam_clamp(sel_score + goal_gate * goal score)`; the result is stored as `sel_score_v3`. `fan_dump.py` records the
  model's `sel_score` (the PRE-graft score, `OPTIONAL_KEYS`), not `sel_score_v3`. `refc.py:3300-3344`'s reachability and
  speed-ceiling masks shape only `sel_idx_base`, which `refc_v3` overrides.
* Data agree with a small additive term: on the mismatches A1's pick is ranked 2nd by `sel_score` on 155 / 175 (s0) and 164 / 182
  (s1), never worse than 6th; the score gap to the top is median 0.075 / 0.066 against a per-token score sd of 2.34;
  `reach_keep` is True everywhere. The mismatch sets overlap on 57 tokens only across seeds (the fan itself differs by seed).
* So the sealed C1 tested a false premise about the dump, not the pipeline. The pipeline identity it was meant to prove
  (a predictor that ranks A1's own pick first yields pick == own and G == 0 exactly) is what the one-hot tests.

## Consequences recorded, not acted on
* Feature 1 is the pre-graft score. The re-ranker sees the goal-graft term only through the own-pick features (17-20). A
  future dump that records `sel_score_v3` is a candidate feature for step 2, not for this read.
* **The speed ceiling is not in the final pick.** On R8_LEGAL the bridge feeds the "unknown" speed row (`refcv8_bridge.py`
  lines 16 and 215-225, v_max_valid 0), and the final argmax masks only `reach_keep` (all True). So E-NS-HEAD's oracle and
  this re-ranker range over the same admissible set as A1's own pick: no candidate is excluded by a rule A1 applies.
  (Code reading plus the reach_keep measurement. Not a run with a ceiling fed.)

## Disclosure: what was seen before this amendment
The build agent's smoke (fold 0 only, 500 training tokens per fit, never an outcome) printed G train0_s0 3.3415, train0_s1
1.328, train1_s0 4.8374, train1_s1 2.356 (no intervals: 6 logs < the bootstrap's 8-cluster minimum), C1-MUT, C2, C3, C4
(leak arm 11.26 vs H 11.27 on the fold-0 tokens) and C5 PASS, and the sealed C1 FAIL. This amendment touches only C1's
predictor. It moves no threshold, feature, model setting or outcome rule, and it cannot move G: C1 is computed before
and apart from the cells. The sealed C1 value stays in the verdict as a diagnostic (`C1_as_sealed_<sd>`), reported as FAIL.
