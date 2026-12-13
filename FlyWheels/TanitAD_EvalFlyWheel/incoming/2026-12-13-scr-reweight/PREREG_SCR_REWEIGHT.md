# PREREG SCR-REWEIGHT -- can a <= 8-weight re-weighting of (`blended` + R10-SCR's per-term heads), FITTED on held-out navtrain logs, pick better candidates than `blended` alone?

**Status: SEALED by the Master Mind on 2026-12-13 (`PREREG_SCR_REWEIGHT.sha256.txt`); no run without the PI's go (sec. 11 Q3).** Nothing in this card has met any R10-SCR fan: no dump exists, no per-candidate score exists, no weight has been fitted.
It is binding since `PREREG_SCR_REWEIGHT.sha256.txt` (sha256 of this file) exists; the pod runners refuse without it. Amendments only before data, each logged
at the end; the bars, the feature list, the model classes, the fold design and the outcome rules are not amendable after the first fan is dumped.

## 1. Why (Rule Zero: the named next lever of two NULL / ADVERSE reads, and why a third zero-training try is not a repeat)
* R10-SCR EMA 21,837, same weights, navtest 12,146 tokens, two inference seeds: ranked by A1X-C's `blended` key **84.11 / 84.08**, by its own trained per-term heads **81.89 / 81.86**
  (`FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-10-r10scr-attr/results/read/R10_R10SCR_ATTR_VERDICT.json`, MEASURED). The heads pick safer plans (NC, TTC better) and slower ones (EP -7.7).
* Two FIXED calibrations then failed (`.../2026-12-11-r10scr-selfix/results/read/README.md`, MEASURED): `veto` NULL (+0.006), `ep_geom` ADVERSE (-4.21). That card's sealed next arm was the training-side
  fix (a listwise / pairwise loss for the heads: a training arm, PI go) **or** to keep the heads out of S3. Neither has run.
* **What is untested:** a *fitted* combination. Both failed calibrations had zero free parameters by design; their own card says "a NULL here does not rule out a tuned calibration, which would need its
  own card and a held-out split that is not navtest" (`PREREG_R10SCR_SELFIX.md` sec. 5). This is that card.
* **Prior art says the odds are low and the card says so before the data (INHERITED, `GOALS_AND_CLAIMS.md`):** L7-NS-0 (scores + geometry re-ranker on A1's fan, 5-fold log-disjoint CV on this same
  sample) FAIL, G +0.27 / +0.53 / -0.35 / +0.53, "safety bought with progress, net ~0"; L7-NS-1 (+ the refine query q) WEAK +0.96; L7-NS-2 (train-bank) FAIL; D-REFE-SRULE-1 no reweighting of C1's six
  heads beat the navsim_v1 pick on held-out logs; D-REFE-EP-2 four zero-training rules eliminated at fit. What differs here: the inputs are R10-SCR's *trained, PDM-labelled* heads (the earlier
  rankers had only A1's own selection score and geometry, or REFe's different heads), and the baseline is the stronger `blended` key. The prior that a 7-weight rule clears +1.0 is nevertheless
  small; a NULL here is the expected result and is reported as such, with its next arm (sec. 5).

## 2. Fixed inputs (nothing here is chosen after seeing a fan)
* **Checkpoint:** `nt-r10scr-s0` EMA step **21,837**, md5 `d82a1befde0d9ffe67092ed1aaefc850` (MEASURED on the pod 2026-12-13, `r10_md5_r10scr.txt`), launch commit `3ef9b2a9...`, under the attribution read's
  patched tree (`tree_r10_r10scr_3ef9b2a93ecb_attr`) with `TANITAD_R10_EVAL_RANK=blended`. **No training of any network.**
* **Tokens:** the registered NT-DECIDE selection sample: 2,089 navtrain tokens, **30 logs** (7 drives), inference seeds 0 and 1 (`R8_LEGAL`, `R8_LEGAL_s1`). **navtest is not touched in stage A.**
* **Fans:** all 149 candidates per token per seed, dumped by `code/fan_dump_scr.py` (derived from the validated `fan_dump.py`, edits listed in `code/build_scr_scripts.py`). The dump carries the rank key
  `sel_score_v3` (= `blended` under this rank mode), `r10_term_logits [149,5]` (NC, DAC, TTC, C, EP), the e9 survivor masks and `anchor_traj [149,8,2]`. In-roll invariant I5: the e9-masked argmax of the
  dumped key equals the emitted `sel_idx` on every token.
* **Labels (fit side only):** the true NAVSIM v1.1 PDM score of every candidate, via `fanhead/code/fan_headroom.py score` **unchanged** (sha256 prefix `b7916b4352ac44187f26`, pinned by the runner; this is the
  path whose K2 control read max diff 2.98e-08 against the harness on A1's fan, `.../fanhead_pod/verdict/FANHEAD_VERDICT.json`). Labels are privileged and exist only at label time (PI 2026-08-03).
* **Features (7, fixed, `FEATURES` in `scr_core.py`):** `blended` (the dumped `sel_score_v3`); `logit_nc`, `logit_dac`, `logit_ttc`, `logit_c`, `logit_ep` (the heads' logits); `rel_len` = the candidate's path
  length over the fan's maximum (`refcv10_scorer.ep_geom`, floor 5.0 m = NAVSIM `progress_distance_threshold`, MEASURED in `selfix/results/read/sp/progress_threshold.json`). Every feature is a function of the
  model's own output at inference. **Nothing derived from the future, the GT human path, a PDM label, ego state or the situation classifier.** `assert_feature_whitelist` refuses any other list; a leak arm
  (C5) proves the refusal and proves the fit *could* find a signal if one were let in. (Admissibility, CLAUDE.md goal rule: the rule has no goal input and no classifier output; same information as the
  banked R10-SCR selector, which ranks by the heads.)
* **Per-token standardisation:** features are centred per row and scaled by a std computed on the FIT side only.

## 3. Models and selection rule
* **M1 (decides): linear, 7 weights.** Score `s_c = w . z_c`. Loss = mean over fit rows of the **expected regret** `sum_c softmax(s)_c * 100 * (best_PDMS_in_S - PDMS_c)` over the e9 survivors S, plus
  `1e-2 * ||w||^2`. Start `w = 3 * e_blended`. L-BFGS-B, 200 iterations, deterministic. **`lambda`, the start and the iteration cap are fixed here and not tuned.**
* **M2 (beside only): 7 -> 8 tanh -> 1, 72 parameters**, same loss and ridge, init seeds 0, 1, 2 all reported. M2 can never PASS: if it alone separates it names a NEXT card.
* **Selection rule:** the pick is `argmax` of the learned score over the e9 survivors (the same masks and dead-row rules as `refc_v3.e9_rank`, replicated in numpy and pinned by tests), first maximum on ties.

## 4. Split, and what overlaps with what
* **Primary: leave-one-log-out, 30 folds.** Each fold fits on the rows of the other 29 logs of **both seeds pooled** and picks on the held-out log, for each seed. Standardiser from the fit rows only.
  Every token is evaluated exactly once; fit logs and eval logs overlap in **0** logs in every fold (C3, asserted).
* **Sensitivity (a guard in the outcome rule): leave-one-drive-out, 7 folds** (a drive = log name up to its second `_`; the 30 logs share 7 drives, so leave-one-log-out leaves same-drive neighbours in the fit).
* **Overlap with R10-SCR's training data = 0 of 30 logs, VERIFIED FROM SOURCE (not assumed).** (i) `stack/tanitad/configs/refcv8_nt/nt_heldout.json` (sha256 `4b5b1aee2be780026c3df58ffc7924f8220459e4d9aa603ef801d76d8af95652`)
  lists the 38 selection-scan logs and all 136 navtest logs; I intersected it with the sample's 30 logs (`NAVTRAIN_SAMPLE_TOKENS.json`, status FIXED, 2,089 tokens): **30 of 30 are in it**, and its own counts say
  `overlap_selection_navtest: 0`. (ii) The R10-SCR argv passes it: `stack/ops/runs.d/nt-r10scr-s0.argv.json` lines 211-214 (`--nt-heldout`, `--nt-heldout-sha256 4b5b1aee...`). (iii) The trainer refuses a
  `--v2-cache` clip on any held-out log before a provider is built: `stack/scripts/refc_v3_train.py:10698` at R10-SCR's launch commit 3ef9b2a9 (`:10851` at tip 207a6971; `_nt_guard.refuse_heldout_in_train`) -> `stack/tanitad/train/nt_guard.py:101-110` (`assert_disjoint`, raises `NTGuardError` at :107). The heads' labeller only labels tokens of
  training batches (`refcv10_scorer.scorer_loss`), so **the heads never saw a sample log**. Control C7 re-checks (i) at read time (sha-pinned) and a deliberate-regression arm (a sample log missing from the list)
  must turn it RED.
* **How the "heads were trained on navtrain" worry is handled, and the biases that remain** (stated, not hidden):
  1. The heads' training logs are *other* navtrain logs; on the 30 sample logs the heads are unseen, so their logits behave as they will on navtest. This is why the fit uses the held-out sample and **never**
     a train-bank (L7-NS-2 measured an in-sample SHIFT on A1's train tokens).
  2. The sample is the first 30 logs in name order (7 drives, early 2021 sessions): a **non-random slice**. Weights fitted here may not transfer; leave-drive-out and the navtest confirm exist for this.
  3. **Winner's curse on the checkpoint:** EMA 21,837 was chosen for A1X-C **on this same sample** (registry sec. 21: 90.312 vs 89.567, "Selected EMA 21,837 on the navtrain sample") and R10-SCR is read at that step
     by ruling. `blended`'s own pick is therefore optimistically placed here, which shrinks measured gains: conservative for PASS, not for NULL.
  4. One training seed of R10-SCR (H-ESTIM-SEED-1): no replicate exists.
* **Confirm set (stage C):** navtest, 136 logs, disjoint from the 30 fit logs (`overlap_selection_navtest: 0`, and navtest logs were excluded from all training by the same list). The frozen weights are one fit on all
  30 logs, both seeds, written to a file whose sha256 the MM pins **before any navtest token is read**.

## 5. Estimator, outcomes (numeric), and the next step of EVERY outcome
Estimator: paired log-cluster bootstrap, `taniteval/adapters/navsim_ci.py` (blob `ecffa36c...`, B 2000, seed 0, 30 clusters), on `gain = 100 * (PDMS(fitted pick) - PDMS(blended pick))` per token,
per inference seed. It answers *"would another draw of LOGS say this?"* only; it is blind to training-seed variance and, because the ranker has no sampling, the inference-seed spread is read directly as
`F_inf = |G_s0 - G_s1|`. Drive level cannot rule on 7 drives (floor 8): reported as CANNOT-RULE.

| outcome (sample, stage A, M1) | rule |
|---|---|
| **NULL_NO_HEADROOM** | oracle headroom `H` (best survivor minus the blended pick, two-seed mean) `< 3.0` (E-NS-HEAD's PARTIAL floor): no fit is drawn |
| **PASS** | **all four:** (a) two-seed mean `G >= +1.0`; (b) the log-cluster CI lower bound `> 0` at BOTH seeds; (c) each seed `G >= +0.5`; (d) leave-one-drive-out mean gain `>= +0.5` at BOTH seeds |
| **ADVERSE** | the log-cluster CI upper bound `< 0` at both seeds |
| **NULL** | anything else |

Bar +1.0 = L7-NS-0's bar and the L7 cards' N1; the navtest bar (sec. 7) is the SELFIX card's +0.15 (about 2 x F_inf 0.0709). Reported beside, deciding nothing: per-sub-score gain (NC, DAC, TTC, EP, C), the four metric
families on the picks seam (`seam_SCRPICK_*.npz` through `paired_families_navsim.py`: LONGITUDINAL, LATERAL, TACTICAL as the tool computes them; distance keeping and STRATEGIC UNAVAILABLE on the bridge, n 0),
**every separated-worse row** (CLAUDE.md), in-fold training gain, the fitted weights per fold, M2.

* **PASS ->** not a capability claim. Next: the MM freezes `weights_frozen.json` (`scr_core.py freeze`, CPU, no navtest token), records its sha256 in a card amendment, and asks the PI for **one** navtest confirm
  (sec. 7). Confirm PASS -> a PI decision on admitting the heads plus this rule into S3 (an architecture change, the PI's), and a training-seed replicate before any claim against A1X-C. Confirm NULL / ADVERSE ->
  the fitted rule is eliminated at navtest; the listwise-loss training arm below is the next lever.
* **NULL ->** navtest is **not** opened. The cheapest experiment that could still make this work, and why it is not run here: more *fit* logs. Every other navtrain log is in the heads' training set
  (in-sample for the heads, L7-NS-2's SHIFT) and navtest is the confirm set, so **blocked: no more held-out fit logs exist** (what would unblock it: a new held-out split, i.e. a retrain that withholds more logs).
  Named next arm (carried from the SELFIX card): the heads' **listwise / pairwise ranking loss in place of the pointwise BCE** (a training arm, **PI go**), designed with this read's fitted weights as its
  diagnostic (which of the 7 features the data wanted); else the heads stay out of S3.
* **ADVERSE ->** same as NULL, plus: an out-of-fold gain separated below zero while the in-fold gain is positive is the signature of between-log shift; record the in-fold / out-of-fold gap as the measured size of
  the overfit and carry it to the listwise-loss design (it argues for log-level regularisation in that arm).
* **NULL_NO_HEADROOM ->** the fan itself holds little above `blended`'s pick: the residual lives in the generator (fan design / training length), not the selector; the heads stay out of S3.

## 6. Controls (all must pass or no outcome is drawn; a control not supplied is a failure) and deliberate-regression arms
| id | what must read the known value | deliberate-regression arm (must go RED) |
|---|---|---|
| C1 identity | weights `e_blended` reproduce the dumped (blended) pick **exactly** on 2,089 / 2,089 per seed | the EP-head logit alone as the key must NOT reproduce it; a dump whose `sel_idx` disagrees with its own key fails C1 (and I5 aborts the roll on token 1) |
| C2 oracle ceiling | the true-PDMS key gives gain exactly `H`; blended pick inside S | -- (H < 3.0 forces NULL_NO_HEADROOM) |
| C3 folds | every token evaluated once, 0 fit/eval log overlap, log and drive folds | a fold that leaks one eval token into its fit side fails |
| C4 shuffled label | labels permuted **within each fit row, among its survivors** (a label then says nothing about its candidate), refit, evaluated on real labels: mean gain `<= +0.2`, no shuffle `>= +0.5` (10 shuffles x 2 seeds) | a synthetic world where a candidate SLOT is good on average: the draft's cross-token row shuffle finds it (> +10), the within-row shuffle must not (tested) |
| C4b slot prior (beside, decides nothing) | whole label rows permuted across fit tokens: a candidate slot keeps its average label, so this gain is what a slot / length prior alone buys, with no scene information | -- |
| C5 leak arm | the true PDMS added as an 8th feature: refused by the whitelist guard, and forced through it recovers `>= 90 %` of `H` | a feature list with `true_pdms` makes `assert_feature_whitelist` raise |
| C6 counts | 149 finite candidates, token set == the registered sample, both seeds | -- |
| C7 train-disjoint | all 30 sample logs in `nt_heldout.json`, sha256 == the pinned value | a sample log removed from the list, or a wrong sha, turns it RED |
| K-dump (pod) | SMOKE20: dump ON vs OFF bit-identical (`x3_identity_check.py --tol 0`) and its `--mutate` arm exits 3; in-roll I1-I5 | the `--mutate` arm |
| K2' (scoring path) | `fan_headroom.py` sha256 prefix pinned (the K2-validated path, 2.98e-08 on A1) | an edited `fan_headroom.py` makes the runner refuse (tested) |

**K2' is weaker than A1's K2** (no banked harness CSV exists for R10-SCR on this sample): see open question Q1.

## 7. The navtest confirm: ONE read, needs the PI's go
Refused by construction without **all** of: the sealed card, `$NTD/GO_SCRRW_CONFIRM.txt` (the MM writes it with the PI's go; **no script of this kit writes it**, enforced by a test), `SCR_CONFIRM_PIN.txt` (the MM writes
the sha256 of `weights_frozen.json`), and a stage-A verdict whose outcome is PASS. `scr_core.py pick` and `confirm-read` also refuse without the go file; `pick` refuses a weights file whose sha256 differs from the pin and
a dump whose `e_blended` pick differs from the dumped pick.
* Setting: R10-SCR EMA 21,837, navtest 12,146 tokens, two inference seeds, B_POD, rank key `blended` for the dump, then the frozen rule's pick; comparator = the banked attribution read (`84.1148 / 84.0838`).
* `D_s = 100 * (PDMS(frozen pick) - PDMS(attr))`, paired on 12,146 tokens, log (136) and drive (44) cluster bootstrap.
  **PASS** `mean D >= +0.15` AND separated above 0 at log AND drive level at BOTH seeds. **ADVERSE** separated below 0 at log level at both seeds. **NULL** otherwise.
* Controls: the dump's own (blended) seams scored and equal to the banked attr per-token scores within 5e-4 per seed; K6 self-pair exactly `0 [0, 0]`; the frozen weights `e_blended` reproduce the dumped pick on
  12,146 / 12,146. Beside: sub-scores, the four families, every separated-worse row, CAP slices (as the SELFIX read).

## 8. Multiple-comparison accounting
One decision hypothesis (M1, the registered 7 features, the registered split) with a **conjunction** over two inference seeds and four clauses: the conjunction cannot raise the false-positive rate above the single-seed
rate. M2, leave-drive-out and the shuffles are guards or beside items, not extra chances. Adding a feature, a model class, a fold design or a bar after the first fan is dumped is a **new card counted as a second
family** (Bonferroni 2). The navtest confirm is a second, separate hypothesis tested once, on logs disjoint from the fit. The sample-stage CI is a single 95 % interval per seed; I do not apply a further
correction. **H-ESTIM-SEED-1 applies:** a separated CI from one training seed of R10-SCR is necessary, not sufficient; a PASS here is a statement about THIS checkpoint.

## 9. What a result cannot say
* Open loop (NAVSIM v1.1 PDMS, non-reactive): not driving performance, not T1 closed-loop.
* ONE R10-SCR training seed and one checkpoint step: no claim about the R10-SCR *recipe*, nothing against A1X-C (two runs, one seed each).
* The 30 fit logs are 7 drives of early 2021: a PASS does not say the rule transfers; only the navtest confirm speaks to that, and only for navtest's distribution.
* A NULL does not say no good selector exists: a **trained** listwise head, a larger model or a different feature set are untested, and the sample is small (2,089 tokens, 30 logs).
* The picks may trade progress for safety or the reverse (L7-NS-0 did): families are reported beside; PDMS gain is not imitation gain.
* The ceiling `H` is an oracle with ground truth, never a capability claim.

## 10. Cost (quoted with the file it was measured in)
* **Stage A GPU (dump + SMOKE, both seeds):** ~17.5 min, MEASURED on A1's 2,089-token sample dump: `fanhead_chain.out` `ZZFHCHAIN_LAUNCHED 18:08:03Z` -> `ZZFHCHAIN_GPU_RELEASED 18:25:33Z`
  (`FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-02-nt-a1-navtest-read/results/fanhead_pod/provenance/fanhead_chain.out`). R10-SCR adds the 172k-parameter heads' forward: ESTIMATED the same (the shared A5000 pod).
* **Stage A CPU scoring (149 candidates x 2,089 tokens, 6 workers):** MEASURED **414 s wall per seed, 1.17 cpu-s/token** (`.../fanhead_pod/provenance/score_s0.out`), i.e. ~14 min for both seeds.
* **Stage A fit (dev box CPU, numpy/scipy, no torch):** M1 fit MEASURED 1.06 s and M2 fit 17.0 s on synthetic data of the real shape (`RUNBOOK_SCR.md` sec. 7); the whole `fit-eval` (367 M1 + 90 M2 fits) is ESTIMATED ~7 min + ~25 min of one CPU.
* **Stage C (navtest confirm):** ESTIMATED 2-3.5 h of the shared pod, from the attribution read's MEASURED 1 h 58 min 25 s for SMOKE20 + FULL (2 seeds) + scoring of 2 arms
  (`FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-10-r10scr-attr/results/read/pod_r10_attr_nt.out`: start `19:27:05Z`, `ZZR10NT_ALL_DONE_R10SCR_ATTR 21:25:30Z`); stage C scores 4 arms (2 picks + 2 own seams).
  Needs the PI's go for the pod GPU. No training, no download, no spend.

## 11. Master Mind rulings (2026-12-13, before any R10-SCR fan exists)
* **Q1 (K2'): accepted as written.** The scoring code is the one whose K2 read 2.98e-08 on the same tokens and the same 149-candidate shape, and the runner refuses any other bytes. A second harness path would test NAVSIM again, not this rule.
* **Q2: adopted.** Stage C scores one pick seam before the FULL roll.
* **Q3: no go file is written without the PI's own words.** Stage A's `GO_SCRRW.txt` quotes the PI's answer to the stage-A question; stage C's `GO_SCRRW_CONFIRM.txt` needs a second, separate answer.
* **Q4: this card runs before the ranking-loss training arm** (about 0.3 pod GPU-h against about a day of Thor), and its weights are that arm's design input.
* **Q5: stage C may not start until `confirm-read` also emits the sub-scores, the four families and every separated-worse row.** Stage A's families are read beside on the pick seams (RUNBOOK sec. 4).
* **C4 replaced (MM finding).** The draft permuted whole label rows across tokens. The candidate order is the fixed vocabulary, so each slot kept its average label and a real slot / length prior could have voided the run. The control is now the
  within-row shuffle; the old form stays beside as C4b.

## 12. Rehearsal on A1's banked fan (MM, 2026-12-13, before sealing; it uses NO R10-SCR number and is not evidence about R10-SCR)
The whole `fit-eval` ran on A1's own 2,089-token fan and true scores (`fanhead`, two seeds), with the heads replaced by (i) zeros and (ii) the true sub-scores plus noise (a planted signal). Files: `rehearsal/`.

| read | zero heads | planted heads | what it shows |
|---|---|---|---|
| H (C2), s0 / s1 | 9.9736 / 10.1997 | same | equals the banked A1 ceiling exactly |
| G, s0 / s1 | +0.13 / -0.03 | +8.54 / +8.75 | no signal -> NULL clauses; a real signal -> every PASS clause met |
| C5 leak recovery of H | 0.979 | 0.969 | above the 0.90 bar on real fans |
| C4 (within-row), mean | -33.5 | -29.3 | no label information -> no gain (a fit on noise labels is far worse than `blended`, which is why the bar is one-sided) |
| C4b (the draft's control), mean / max | +0.15 / +0.23 | **+0.33 / +0.64** | the draft's bars (0.2 / 0.5) would have VOIDED the planted true PASS |
| C1 | 1,914 and 1,907 of 2,089: FAIL | same | A1's old dump lacks the ceiling and emission masks, so C1 refuses it; R10-SCR's dump carries them and `dump-check` tests it on 20 tokens before the long roll |

Also fixed before sealing: `fit-eval` crashed under the runbook's own `python -I` (the estimator's package was importable only through the tests' path setup), and the emission mask in the survivor set had no test.

## Amendments
(none)
