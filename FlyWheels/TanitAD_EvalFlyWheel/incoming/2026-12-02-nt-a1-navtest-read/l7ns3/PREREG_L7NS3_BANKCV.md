# PREREG L7-NS-3 — does the train-bank re-ranker transfer across LOGS inside A1's own pool? (a diagnostic that picks the next lever)

Master Mind 4a3d05, 2026-12-04, written and sealed (sha256 in LOOP_STATE and in the result) BEFORE any cross-validated fit exists.
Inputs: L7-NS-2's banked train bank (5,000 tokens, 200 logs x 25, A1 fans + pre-graft q at inference seed s0, dev-box scores), unchanged.

## 1. Why (Rule Zero)
L7-NS-2 FAILED: the 407-feature HGB scorer fitted on the train bank does not transfer to the held-out selection sample
(G -0.46 / +1.00 / -0.19 / +0.50). Two readings remain and they call for different next levers:
* **R-A:** the scorer family cannot re-rank across logs at all, even inside A1's pool. Then every zero-training re-ranker of this
  family is closed and the next lever is the trained selection head (PI go).
* **R-B:** it re-ranks across pool logs, and only the transfer to the sample fails. The sample is a poor evaluation set for a
  re-ranker (A1 was chosen on it, which inflates A1's own PDMS there; 30 logs). Then the deciding test is navtest, not the sample.
The in-sample check of L7-NS-2 cannot tell them apart. A log-level cross-validation inside the bank can, with data already on disk,
CPU only, no A1 training and no new fan.

## 2. Procedure (fixed)
* **Folds:** 5 folds by LOG. A bank log's fold = its rank in `TRAINBANK_TOKENS.json` `log_names` (the sampled order) mod 5. 40 logs
  per fold. A token belongs to its log's fold. Disjointness by log is asserted (control F1).
* **Fit:** for each training seed in (0, 1) and each fold k: `HistGradientBoostingRegressor(random_state=seed, **HGB_PARAMS)` (L7-NS-2,
  unchanged: max_iter 300, lr 0.05, 31 leaves, min_samples_leaf 200, l2 1.0) on the 407 features (L7-NS-2's `build_X32`, unchanged)
  of every candidate of every token NOT in fold k, target = that candidate's PDMS. Predict fold k's tokens.
* **Pick:** L7-NS-0's `pick_from_pred` (argmax; ties -> higher sel_score, then lower index), unchanged.
* **Statistic:** over all 5,000 tokens with their out-of-fold picks, G_cv = mean(PDMS(pick) - PDMS(own)) x 100, own = A1's `sel_idx`.
  Interval: log-cluster bootstrap over the 200 bank logs (B 2000, seed 0, single stage; `fan_headroom.bootstrap_H`).
  F_train = |G_cv(seed 0) - G_cv(seed 1)|. Beside: H on the bank, captured share G / H, picks changed.

## 3. Outcomes (committed before any number)
| outcome | rule | consequence (committed) |
|---|---|---|
| **IN-POOL TRANSFER** | both seeds G_cv >= 1.0, both lower bounds > 0, and min G_cv > 2 x F_train | R-B. Next: L7-NS-3B = ONE navtest read of the full-bank scorer (training seed 0, inference seeds s0 and s1, L7-NS-2 sec. 7's SHIP rule, all four families), sealed before any navtest q / fan of it exists. Pod GPU under SHARING.md. |
| **NO TRANSFER** | both seeds G_cv < 0.5, or any seed's G_cv <= 0 | R-A. The zero-training re-ranker of this family is closed (L7-NS-0..3). The sealed L7-NS-2 sec. 8 SHIFT clause (less-trained-snapshot bank) is NOT run: it changes the fans, not this family's failure to re-rank across logs. Next: the trained selection head (PI go). |
| **PARTIAL** | anything else | Neither reading is established. No navtest read. Next: the trained selection head (PI go); the result is beside it. |

## 4. Controls (all must PASS before an outcome is drawn)
* **F1 fold disjointness:** every bank log in exactly one fold; no token in both the fit and the prediction set of any fold.
* **C1 identity:** pick = own for every token gives G_cv = 0.0 exactly.
* **MUT (deliberate regression):** training seed 0 with the PDMS target permuted across ROWS of the fit set (numpy seed 0) must give
  G_cv < 0 with its upper bound < 0. A pipeline that can report a positive G_cv from a label-free fit is broken.
* **INPUT identity:** md5 of the bank fan, bank q and the bank score directory listing are recorded; the bank token count is 5,000 and
  the log count 200.

## 5. What this does not answer
* In-pool tokens are A1's training tokens. G_cv can be raised by in-pool artifacts that do not hold on new logs. L7-NS-2's in-sample
  check shows no memorization in A1's own pick quality (own PDMS 2.82 LOWER on training tokens), but that does not rule out
  in-pool artifacts in the features. This is why IN-POOL TRANSFER leads to a navtest read, never to a claim.
* One inference seed (the bank has s0 fans only); one A1 training seed (H-ESTIM-SEED-1). The estimator answers "would another draw of
  bank LOGS say this"; it is blind to training, inference and bank-draw variance.
* Tier: T1-family NAVSIM v1.1 PDMS, non-reactive open loop, on navtrain TRAIN tokens. A diagnostic of the scorer, not a driving
  number. **Four families:** UNAVAILABLE here with this reason (n 5,000): the out-of-fold picks are on A1's training tokens and decide
  only the next lever; L7-NS-3B, if reached, reports all four on navtest.

## 6. Forbidden after any cross-validated number exists
Changing the folds, the feature set, the HGB parameters, the bars or the consequences; adding a third training seed or another fold
count and reporting the better one.
