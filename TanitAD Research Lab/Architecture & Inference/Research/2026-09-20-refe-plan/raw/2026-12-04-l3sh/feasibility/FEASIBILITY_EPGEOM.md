# FEASIBILITY: L3 EP-GEOM (2026-12-04, read-mostly agent, CPU only, nothing committed)

## 1. Already tested? YES. Under its own name, H-REFE-EPGEOM-1 (2026-11-27), NULL-HELDOUT
Source: GOALS_AND_CLAIMS.md @0beadb02 line 16300; PK/raw/2026-11-27-epgeom/{PREREG_EPGEOM.md sha 4deaa151, FIT_REPORT.json, FROZEN_PARAMS.json, epgeom_*.py, HANDOFF.md}. (PLAN_REFE_9455 sec 2 predates it.)
- Rule tested: q=sig(NC)sig(DAC)sig(TTC)sig(DDC) >= tau; inside the set pick argmax of surrogate arc / x8 / pep(=C1's sig(EP)); empty set -> C1's pick. 3 surrogates x 12 taus fitted on navtrain TRAIN (29 logs, 1,847 tok), checked on 6 held-out logs (425 tok). Scorer: C1 itself.
- Result (MEASURED, T0, FIT_REPORT.json): fitted pep, tau 0.93. Train 93.513 -> 93.632 (+0.119 [-0.336,+0.613]); held-out 93.360 -> 93.196 (-0.164 [-1.417,+0.359]) => NULL-HELDOUT, no navtest read run. Geometry surrogates LOSE to C1's own EP head on train (arc 93.166, x8 93.064 vs 93.513). So "path length among predicted-safe" WAS read on C1, in-sample navtrain only; no navtest number exists (correct).
- Related, different rules: D-REFE-SRULE-1 (agg=(pNC pDAC)^a (5pEP+w pTTC+2pC)/(7+w), TUNE/EVAL navtest logs; C1 EVAL -0.17 [-0.32,-0.01], EP -0.67 separated adverse; NOT ADOPTED; artifact PK/raw/2026-11-20-p5c-next/propscore/S_RULE_READ_A1.json). D-REFE-SRERANK-1 (HistGB re-rankers on 6 heads + 8-pose geometry; A -0.45 [-0.74,-0.14]; B switches 14/6,251, +0.015 [-0.007,+0.050]; NO SIGNAL; S_RERANK_B_READ.json). D-REFE-HEADATTR-1 (regret 6.80 = gate 2.72 + EP 2.63 + TTC 1.38; EP head Spearman 0.413 vs path length 0.828 within token over safe proposals; navtest, snooped; REGRET_DECOMP.json, HEAD_AUC.json). H-REFE-ENSSCORE-1: ENS1 NULL, ENS-MIN adverse on EP (2026-12-01). H-SCORERFT-1/-2: trained rank loss, different lever. L7-NS-0..3 act on A1's fan (a different model), not C1.
- Not yet run: L3-SH (same rule with Level 2 SAFE-HEAD probabilities for q), conditional in the card on L2 ADOPT; epgeom_read.py is not wired to L2 outputs.

## 2. Tables
- NAVTEST (off limits for selection): E:/Projects/TanitAD-artifacts/scorer_gym_20261107/p5c_next/propscore/full_C1_s{0,1}of2.jsonl, 40.4 MB / 39.1 MB, keys token, log, pick, tr{nc,dac,...x64} (harness labels per proposal); no head logits or geometry in them. Logits+props8 for navtest live in E:/Projects/TanitAD/data/refe_navtest/seams/stage2_p5c_c1.proposals.npz (sha b258e50a, 12,146 tok).
- NAVTRAIN (usable): F:/safehead_cache/out/<log>.npz, 35 files, 2,272 tokens, 35 logs (index F:/TanitAD_safehead_tmp/adapted/index.csv: 29 train / 6 heldout logs). Keys: log, token, split, meta, pick, logits [n,64,6] (NC,DAC,EP,TTC,C,DDC), props [n,64,20,3], props8 [n,64,8,3], s [n,64,256], tr_{nc,dac,ddc,ep,ttc,c,pdms} [n,64]. So heads, labels AND geometry sit in one npz. Level 2 pool index (E:/Projects/TanitAD-artifacts/level2/build/index_l2/index_l2.csv, sha 55b07a8e): 7,760 tokens / 107 logs = these 2,272 + 5,488 x150 tokens; fold = sorted-log mod 5; extra columns src, fold, oos, frames.

## 3. Level 2 OOF schema (CODE only: build/l2_train.py oof_arrays L501-577, l2_cv.py load_oof L138; F:/l2_run not touched)
Output dir holds oof_<arm>_step<SSSSS>.npy [N,64,6] float32 (arm s0/s1; steps 0/250/500/1000/2000; step-0 optional), oof_tokens.json, oof_meta.json (tokens_sha256, n). Row order = index_l2 pool order; each token's logits come from the model of its OWN fold (5 folds by log). No labels or geometry inside: take tr_* and props8 from the pool npz. Heads/column order NC,DAC,EP,TTC,C,DDC. EP-GEOM could fit tau directly on it (q from OOF sigmoids, props8 arc, tr_pdms), 7,760 tokens, genuinely out-of-fold for the re-trained scorer (but trunk is C1, trained on navtrain). That is the L3-SH design. OOF does not exist yet.

## 4. CPU sizing (MEASURED, T0, navtrain, IN-SAMPLE for C1; script size.py, output SIZING_navtrain_C1.json)
Rule: q=min(sig NC, sig DAC, sig TTC) >= tau; pick longest arc (origin segment included) in set; empty -> C1 pick. Delta = mean tr_pdms x100 vs C1 pick.
| tau | all 2,272: delta / switch | train 1,847 / 29 logs | held-out 425 / 6 logs |
|---|---|---|---|
| 0.5 | -12.27 / 0.96 | -12.69 | -10.41 |
| 0.7 | -7.82 / 0.94 | -7.73 | -8.22 |
| 0.8 | -5.37 / 0.92 | -5.28 | -5.77 |
| 0.9 | -2.18 / 0.85 | -2.02 | -2.91 |
| 0.95 | -0.85 / 0.75 | -0.79 | -1.12 |
C1 pick 93.51 train / 93.36 held-out; oracle-of-64 99.18 / 99.36; longest-of-all 59.6 / 65.3. Monotone: path length inside a min-of-3 safe set is worse than C1 at every tau, approaching C1 only as the set empties (empty-set share 12 % at 0.95). With DDC in q and pep surrogate the earlier fit got +0.12 train / -0.16 held-out (NULL). Caveat: the safe-set scores are C1's own (trained on these tokens, over-confident), so the real picture can only be worse out of sample.

## Recommendation
EP-GEOM is NOT a new lever: it was pre-registered and fit (NULL-HELDOUT, no navtest read), and the geometric surrogate is dominated by C1's EP head on the only table that could judge it. Re-running on C1's own heads would repeat that null. The one open variant is L3-SH, q from a re-trained SAFE-HEAD (Level 2) on the OOF table (7,760 tok), and only if L2 is CV-eligible: a new card must pin tau/surrogate fit on OOF only, wire epgeom_read to L2 outputs, keep CTRL-ID/RED/JOIN/TAB, and treat navtest as one look. Note the HEADATTR finding that path length ranks EP at 0.83 vs 0.41 Spearman does not carry into the rule, because the safe set is the binding part (EP loss is bound up with safety misclassification); the real EP lever is EP-HEAD (committed next arm).

## Files / deletions
Created: epgeom/{FEASIBILITY_EPGEOM.md,size.py,schema.py,SIZING_navtrain_C1.json}; deleted own epgeom/__pycache__. Nothing else touched.
