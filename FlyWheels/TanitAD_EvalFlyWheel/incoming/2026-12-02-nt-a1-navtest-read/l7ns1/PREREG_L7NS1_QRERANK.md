# PREREG_L7NS1_QRERANK -- L7-NS-1: does A1's own SCENE-CONDITIONED per-candidate query recover the fan headroom that geometry could not?

Master Mind, 2026-12-03 ~19:40Z. **Sealed before any `q` has been dumped** (no q-tap code exists yet). Sealed by the sha256 in
`PREREG_L7NS1_QRERANK.sha256.txt`. Everything not stated here is inherited UNCHANGED from `../l7ns0/PREREG_L7NS0_RERANK.md` +
`AMENDMENT-1` (sealed ddcd7a63 / 2d5e5de8): data, folds, model, pick rule, statistic, outcomes, bars, controls C1-C5, Stage B.

## 1. Why (Rule Zero: the L7-NS-0 FAIL's next lever)
L7-NS-0 (MEASURED, `results/l7ns0/verdict/L7NS0_VERDICT.json`, 75d86ce7): a re-ranker on A1's selection scores + candidate
geometry FAILED (G +0.27 / +0.53 / -0.35 / +0.53, no interval above 0). It bought TTC (+2.3..+3.3) and NC with EP
(-2.6..-3.1): it cannot tell when extra progress is safe, which depends on the other agents. A1 has a per-candidate
representation that carries exactly that: the refine decoder's query `q` [149, d] after its layers cross-attend the BEV map,
the agents and the scene (`stack/tanitad/refs/refc.py:2347-2357`), the tensor A1's own `conf_head` reads to produce
`refined_logits`. This read changes ONE thing vs L7-NS-0, the input, so a difference is attributable to it.

## 2. The input (fixed)
* `q`: the input of the `conf_head` call that produced the fan's `refined_logits` (149 candidates), fp32, one [149, d] block per
  token, from A1 EMA-12,478 (md5 0dcb5056...) on the same 2,089-token sample, inference seeds s0 and s1, through the unchanged
  bridge + `fan_dump.py` extended with a read-only forward hook. Zero training; no weight, flag or forward path changes.
* Features = the 23 sealed L7-NS-0 features, in order, followed by the d components of `q` (`q_000` ... `q_<d-1>`).
  Admissibility: `q` is computed by A1 at inference from its inference inputs (cameras, nav command, ego status as the bridge
  feeds them); no ground truth, metric-cache field, score, or situation-classifier output enters it.

## 3. Model, folds, pick, statistic, outcomes: as L7-NS-0
Same HistGradientBoostingRegressor config, the same 5 log folds, argmax pick (ties -> better sel_score rank), G per cell
(training seeds {0, 1} x inference seeds {s0, s1}), log-cluster bootstrap (30 logs, B 2000, seed 0) via the E-NS-HEAD reader's
call. **PASS** = all 4 cells G >= +1.0 AND every lower bound > 0 AND G > 2 x max(F_train, F_inf) -> Stage B (one navtest read,
as L7-NS-0 sec. 7, with the q tap on navtest). **WEAK** / **FAIL** as L7-NS-0 -> the committed step 2 (a navtrain-TRAIN bank
on Thor after E3), with this read as its baseline.

## 4. Controls -- all must PASS before any outcome is drawn
* C1 (AMENDMENT-1 form), C1-MUT, C2, C3, C4 (+ deliberate-leak arm, on the 23 + d features), C5: exactly as L7-NS-0.
* **Q1 q identity:** A1's `conf_head` applied to the dumped `q` reproduces the dumped `refined_logits` within 1e-5 (max abs) on
  2,089 / 2,089 tokens, both seeds. **Q1-MUT:** `q` with its candidate rows permuted within each token must FAIL Q1.
* **Q2 roll identity:** the q-tapping roll reproduces the E-NS-HEAD fan bit-exact (`sel_idx`, `anchor_traj`, `refined_logits`,
  `sel_score` equal to `fan_R8_LEGAL{,_s1}.npz`, sha256 in its verdict) on all 2,089 tokens; a hook that changed the forward
  would show here.
* **Q3 shape:** `q` is finite, shape (2089, 149, d) per seed, d recorded.

## 5. Beside (reported, never gating)
Per cell: G_1 - G_0 against L7-NS-0's same cell (paired log-cluster bootstrap over the same tokens); a q-only ablation (the same
model on the d `q` columns alone); per-subscore gaps; fraction of picks changed; captured share G / H; the **four families** of
the training-seed-0 picks vs own against the human log (`pod_l7ns0_fam.sh` pattern), STRATEGIC and distance keeping UNAVAILABLE
with their reasons; separated-worse family rows go to the PI with the PDMS change beside them.

## 6. What this does not answer
One A1 training seed (H-ESTIM-SEED-1); the interval answers another draw of LOGS; winner's curse (A1 was chosen on this sample);
Stage A is not a navtest number; 1,500-1,900 training tokens per fold is small for a d-dimensional input, so a FAIL here
bounds what a SAMPLE-sized scorer can do, not what a train-bank scorer can (that is step 2).
