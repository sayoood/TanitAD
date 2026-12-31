# PREREG_L7NS0_RERANK -- L7-NS-0: can a re-ranker over A1's OWN fan outputs recover part of the fan headroom, with no scene input and no A1 training?

Master Mind, 2026-12-03 ~19:30Z. **Sealed before any re-ranker exists or has been fitted** (no re-rank code exists yet). The
only numbers seen on these data are E-NS-HEAD's (H, the own/oracle means, the per-subscore gaps, the families), all banked
in the same commit as this file (`../results/fanhead_pod/`). Sealed by the sha256 in `PREREG_L7NS0_RERANK.sha256.txt`.

## 1. Why (Rule Zero: the E-NS-HEAD verdict's next lever)
E-NS-HEAD (MEASURED, `results/fanhead_pod/verdict/FANHEAD_VERDICT.json`): A1's own fan holds a plan scoring **H 10.09 PDMS**
above A1's pick (HEADROOM; EP 12.0 and TTC 8.6 hold most of it); A1's selection score ranks the fan's PDMS at within-token
Spearman 0.50. The committed step 2 (L7-NS on a navtrain-TRAIN fan bank) needs A1's training frames and a train-token metric
cache, which are on Thor while it trains E3. The cheapest experiment that can run now: a re-ranker whose inputs are only A1's
own fan outputs. If it clears the bar it is a zero-training planner improvement and ships to a navtest read; if not, the
remaining headroom needs scene context, which is the committed step 2.

## 2. Data, inputs, admissibility (fixed)
* Fans: `fan_R8_LEGAL.npz` (inference seed s0) and `fan_R8_LEGAL_s1.npz` (s1) of A1 EMA-12,478 (md5 0dcb5056...) on the
  2,089-token navtrain selection sample, 30 logs (sha256 in the verdict's inputs_sha256). Targets: the per-candidate
  sub-score npz `scores_s{0,1}/<token>.npz` (`pdms`, `nc`, `dac`, `ep`, `ttc`, `c`, `ddc`), already computed by E-NS-HEAD.
* **Features (the complete list; per token t, candidate c; computed from the fan npz ONLY):**
  1. `sel_score[c]`; 2. `refined_logits[c]`; 3. `reach_keep[c]`; 4. rank of `sel_score[c]` within t (0 = top);
  5. `sel_score[c] - max_c sel_score`; 6. the candidate index c;
  7-16. geometry of `anchor_traj[c]` (8 knots, 0.5 s): end x, end y, along-track progress (path length), max |y|,
  mean speed, final-segment speed, max |longitudinal accel| (second difference), end heading (last segment), max |heading
  change| between segments, mean |lateral offset|;
  17-20. relative to A1's own pick `sel_idx`: delta end x, delta end y, delta progress, mean L2 distance over the knots;
  21-23. fan context: own pick's progress, max progress over candidates with `reach_keep`, fraction of `reach_keep`.
  ⛔ No ground truth, no metric-cache field, no score, no ego log state, and nothing from any situation classifier enters
  a feature (A1's fan is a function of A1's inference inputs only). A feature-name list is asserted at run time (control C4).
* Admissibility: every feature is computable at inference from A1's outputs; the goal path is untouched.

## 3. Model, folds, pick (fixed; no tuning, no search)
* Regressor: `sklearn.ensemble.HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
  min_samples_leaf=200, l2_regularization=1.0, random_state=<training seed>)`, target = per-candidate `pdms`, one row per
  (token, candidate), all 149 candidates of every training token.
* Folds: the 30 logs sorted by `log_name`; fold = position mod 5 (6 logs per fold). Each token is held out exactly once.
* Pick: argmax of the predicted pdms over the 149 candidates; ties -> the better `sel_score` rank.
* Cells: training seeds {0, 1} x inference seeds {s0, s1}; a model is fitted and evaluated on the same inference seed's fan.

## 4. The statistic
Per cell: **G = mean over all 2,089 held-out tokens of (PDMS(pick) - PDMS(own)) x 100**, own = `sel_idx`. Interval:
`taniteval/ci.py` log-cluster bootstrap over the 30 logs, B 2000, seed 0, single stage (the E-NS-HEAD reader's call).
Training floor F_train = |G(train 0) - G(train 1)| per inference seed; inference floor F_inf = |G(s0) - G(s1)| per training
seed. Captured share G / H_s reported.

## 5. Outcomes (committed now)
| outcome | rule | next lever |
|---|---|---|
| **PASS** | all 4 cells G >= +1.0 AND every interval's lower bound > 0 AND G > 2 x max(F_train, F_inf) | Stage B: one navtest read (section 7) |
| **WEAK** | all 4 cells G > 0 and at least one lower bound > 0, but not PASS | no navtest read; step 2 (scene-conditioned L7-NS on a train bank) with this re-ranker as its baseline |
| **FAIL** | any cell G <= 0, or no cell's lower bound > 0 | the headroom is not reachable from A1's outputs alone; step 2 as committed |

## 6. Controls -- all must PASS before any outcome is drawn
* **C1 identity:** predictions := `sel_score` -> pick == `sel_idx` on 2,089 / 2,089 and G == 0.0 exactly, both seeds.
  **C1-MUT:** predictions := -`sel_score` -> pick != `sel_idx` on >= 95 % of tokens and G != 0 (must FAIL C1).
* **C2 oracle:** predictions := true `pdms` -> G reproduces E-NS-HEAD's H (9.9736 / 10.1997) within 1e-4.
* **C3 folds:** no log in both the train and the test part of any fold; every token held out exactly once; 30 logs, 5 folds.
* **C4 features:** the feature matrix's column names equal the list in section 2, in order; the builder reads only the fan
  npz (asserted: it is called with the fan arrays alone); a deliberate-leak arm (true `pdms` appended as a feature) must
  give G >= 0.8 x H on the s0 cell -- it proves the pipeline CAN use a feature (if it cannot, a FAIL would be uninformative).
* **C5 counts:** 2,089 tokens, 149 candidates, scores complete and finite for every (token, candidate), both seeds.

## 7. Stage B (only on PASS): one navtest read
Refit on all 30 sample logs (training seeds 0 and 1). Roll A1 EMA-12,478 on navtest (12,146 tokens, inference seeds 0 and
1) with the fan dump (`fan_dump.py`, unchanged), pick, write the seam (`fan_headroom.write_oracle_seam` with the pick
index), score with the harness exactly as X2. Compare paired with A1's own navtest pick (the same roll's `sel_idx`, which
must reproduce X2's own seam bit-exact, K1). **Bar: delta >= +1.0 PDMS with the log-cluster lower bound > 0 at both
inference seeds and both training seeds.** Four families beside. This is the claim; Stage A is a pilot on the sample on
which A1 was chosen.

## 8. Beside (reported, never gating)
Per-subscore gap pick - own; fraction of tokens where pick != own; captured share G / H; an own-score-only baseline (the
same regressor on feature 1 alone); and the **four families** of the pick vs own against the human log for the training-
seed-0 cells (paired log-cluster bootstrap; the families tool as run in E-NS-HEAD), STRATEGIC and distance keeping
UNAVAILABLE with their reasons. E-NS-HEAD measured that the PDMS-oracle moves AWAY from the human on every family, so any
family row that is separated worse is reported to the PI with the PDMS gain beside it.

## 9. What this does not answer
One A1 training seed (H-ESTIM-SEED-1). The interval answers another draw of LOGS. Winner's curse: A1 was chosen on this
sample (favours own, conservative for G). Stage A is not a navtest number.
