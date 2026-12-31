# PREREG L7-NS-2 — a re-ranker over A1's fan trained on a navtrain-TRAIN fan bank (the committed step 2)

* **Written** 2026-12-04 ~00:45Z by the Master Mind. **Sealed** by the sha256 in `PREREG_L7NS2_TRAINBANK.sha256.txt` beside this file.
* **Written BEFORE any train-bank fan exists.** The only train-token fans that may exist when this is landed are the kit build's
  GPU smoke (at most 20 tokens, never an outcome); they are disclosed in the verdict and excluded from every statistic.
* **Parents:** `PREREG_L7NS0_RERANK.md` + AMENDMENT-1 (outcome table, controls C1-C5), `PREREG_L7NS1_QRERANK.md` + AMENDMENT-1
  (the 407-feature input: 23 sealed fan features + A1's 384-d pre-graft refine query q). L7-NS-1 read WEAK (landed aa93143f):
  G +0.77 / +1.41 / +1.00 / +0.67 on the sample, 5-fold CV with 1,500-1,900 training tokens per fold.

## 1. Why (Rule Zero)
L7-NS-1 showed that q carries usable scene signal (mean G +0.24 -> +0.96 over L7-NS-0) but a sample-sized scorer stays inside the
seed floors and captures 7-14 % of E-NS-HEAD's H 10.09. Its prereg names the reason a non-PASS is not final: the sample bounds
what a SAMPLE-sized scorer can do. This arm removes that bound: it trains on A1's own training tokens and is scored on the
held-out sample. Scoping: `mm/x2pod/l7ns2_scope/STEP2_SCOPING.md` (A1's pool 99,824 tokens / 1,154 logs; frames from A1's own
v2ep files; no train metric cache existed).

## 2. The bank (fixed before any fan is dumped)
* **Tokens:** `pick_trainbank.py` (seed 0): 200 logs drawn uniformly from A1's pool logs with >= 25 v2ep tokens, 25 tokens per
  log evenly spaced in time = **5,000 tokens**. Its FIXED-schema token file and sorted-token sha256 are written before the dump.
  **Check subset** = every token of the first 84 sampled logs (about 2,100 tokens).
* **Disjointness:** no bank log is one of the 38 held-out selection logs (which contain the 2,089-token sample). Asserted.
* **Model and feed:** A1 = `nt-a1-s0` EMA-12,478, the same checkpoint file as E-NS-HEAD / L7-NS-1, through the bridge
  **R8_LEGAL** path (no privileged input beyond what A1 consumes at inference), inference seed **s0** only.
* **Frames:** the t0 PNG decoded from each token's `nt/v2ep_a1/navtrain-<token>.v2ep.pt` into the frame-bank format
  (`v2ep_to_bank.py`), because the sensor shards are gone. **Dumps and fits run on the dev box** (RTX 4060).
* **Scoring:** a metric cache built for the 5,000 tokens with the navsim tool, then the same 149-candidate fan scorer as
  E-NS-HEAD, giving per-candidate PDMS and sub-scores. Metric-cache fields, sub-scores and every label are TARGETS only.

## 3. The in-sample check (both outcomes committed; it decides no outcome, it decides the reading)
A1 trained 2.01 epochs on these tokens, so its fans there may look better than on held-out logs. On the check subset, with the
same instruments as E-NS-HEAD on the sample s0: own PDMS x100 (sample s0: 89.67), H = oracle - own (sample s0: 9.97), mean
within-token Spearman of sel_score vs PDMS (sample s0: 0.499), and the share of tokens whose own pick reaches the oracle value
(sample s0: 0.410). Differences take an unpaired log-cluster bootstrap (B 2000, seed 0).
* **SAME:** |delta own PDMS| <= 1.0, |delta H| <= 1.0 (1.0 = max(2 x F_H 0.226, 1.0)) and |delta Spearman| <= 0.05.
* **SHIFT:** any of them outside its band. The fit and the outcome below are unchanged (the evaluation logs are disjoint, so a
  shift can only cost the train-bank scorer, never inflate it); a SHIFT with WEAK or FAIL names the next lever as a bank from a
  less-trained snapshot or from held-out logs (section 8).

## 4. Model, fit, evaluation, statistic
* Features: exactly L7-NS-1's builder, the 407 names in order (23 sealed + 384 q). Target: per-candidate PDMS (as L7-NS-0/1).
  HistGradientBoostingRegressor with L7-NS-1's fixed parameters (max_iter 300, learning_rate 0.05, max_leaf_nodes 31,
  min_samples_leaf 200, l2_regularization 1.0), random_state = training seed.
* **Fit on all 5,000 bank tokens** (745,000 candidate rows), once per training seed {0, 1}. No cross-validation: the
  evaluation set is disjoint by log.
* **Evaluate on the 2,089-token held-out sample** with its banked fans, scores and q (E-NS-HEAD / L7-NS-1), inference seeds s0 and
  s1: pick = argmax of the prediction (ties -> better sel_score rank). 4 cells (training seed x inference seed).
* G = mean(PDMS(pick) - PDMS(own)) x 100 per cell, interval = log-cluster bootstrap over the sample's 30 logs (B 2000, seed 0)
  via the E-NS-HEAD reader (`fan_headroom.bootstrap_H`); F_train and F_inf as in L7-NS-1.

## 5. Outcomes (L7-NS-1's bar, unchanged)
| outcome | rule | next |
|---|---|---|
| **PASS** | all 4 cells G >= +1.0 AND every lower bound > 0 AND every G > 2 x max(F_train, F_inf) | Stage B (section 7) |
| **WEAK** | all 4 cells G > 0 and at least one lower bound > 0, but not PASS | no navtest read; section 8 |
| **FAIL** | any cell G <= 0, or no cell's lower bound > 0 | section 8 |

## 6. Controls (all must PASS before any outcome is drawn)
* **K1 frames:** for every bank token the bank row equals the decoded v2ep t0 PNG bit for bit; a one-pixel mutation is caught.
* **K2 disjointness:** bank logs ∩ the 38 selection logs = ∅; bank tokens ∩ sample tokens = ∅.
* **K3 determinism:** 50 bank tokens dumped twice give bit-identical fans and q.
* **K4 q identity:** L7-NS-1's Q1 (pre-graft form) on 200 bank tokens, and Q1-MUT fails it.
* **K5 cross-device fan identity on the sample:** the 2,089 sample tokens at s0 dumped on the dev box vs the banked pod fans:
  if sel_idx agrees on >= 99.5 % of tokens and the max candidate-endpoint difference is <= 0.01 m, the banked pod fans and
  scores are the evaluation set; otherwise the dev-box sample fans (both seeds) are re-scored with the sample metric cache and
  BOTH evaluations are reported, the dev-box one deciding (the scorer is then trained and applied on one device).
* **K6 scorer identity:** 50 sample tokens re-scored on the dev box reproduce the banked per-candidate PDMS within 1e-4.
* **K7 coverage:** 5,000 tokens x 149 candidates scored, finite, and every bank token has a metric-cache entry.
* L7-NS-1's **C1** (one_hot(sel_idx) -> G 0.0 exactly), **C1-MUT**, **C4** (feature names in order; the leak arm, the true
  PDMS as a feature, reaches G >= 0.8 x H on the sample s0) and **C5** (sample counts) on the evaluation side.

## 7. Stage B (only on PASS): one navtest read
A1's fan and q dumped on navtest (12,146 tokens, both inference seeds, dev box), scored with the navtest metric cache; the
training-seed-0 scorer picks. **Primary:** paired navtest PDMS x100 of A1 + re-ranker minus A1 own (A1 own navtest 83.28,
X2), log-cluster bootstrap over navtest logs, per inference seed. **SHIP** = both seeds' intervals above 0; the resulting PDMS
is also reported against L_D 84.5. The four families vs the human log are reported beside; separated-worse rows go to the PI
with the PDMS change beside them.

## 8. Beside items (reported, never deciding) and the next lever
* Paired G_2 - G_1 against L7-NS-1's same cell; a q-only ablation; per-subscore gaps; picks changed; captured share G / H.
* **Learning curve (decides the scale of the next lever):** training seed 0 fit on nested log subsets of 25 % / 50 % / 100 % of
  the bank (50 / 100 / 200 logs, the first logs in sampled order), evaluated at s0 and s1. If the mean over s0 and s1 of
  G(100 %) - G(50 %) is > +0.5 PDMS, the next lever is a 20,000-token bank (same rule, 800 logs); otherwise more bank is not the
  lever and the next lever is TRAINING the selection head with the PDMS target (an A1 fine-tune; architecture + compute =
  PI go).
* On SHIFT (section 3) with WEAK or FAIL: the next lever is a bank from held-out logs or a less-trained snapshot before scaling.
* The **four families** of the training-seed-0 picks vs own vs the human log, both seeds, on the pod families tool;
  distance keeping and STRATEGIC UNAVAILABLE with reasons; separated-worse rows go to the PI with the PDMS change beside them.
  L7-NS-1's picks were separated worse on every computable row, so this is reported prominently whatever the outcome.

## 9. What this does not answer
One A1 training seed (H-ESTIM-SEED-1); one bank draw (seed 0); one inference seed on the bank; the interval answers another
draw of sample LOGS only; winner's curse (A1 was chosen on this sample); Stage A is not a navtest number.

## 10. Forbidden after any bank fan exists
Changing the bank, the check bands, the features, the HGB parameters, the outcome table, the learning-curve rule or the
controls; reading navtest before the controls pass or without a PASS.
