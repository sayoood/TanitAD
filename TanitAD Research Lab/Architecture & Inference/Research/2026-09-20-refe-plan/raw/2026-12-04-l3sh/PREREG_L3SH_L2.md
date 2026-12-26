# PREREG_L3SH_L2: the EP-GEOM rule with q from the ADOPTED Level 2 scorer (plan L3 secondary arm L3-SH, `H-REFE-EPGEOM-1`)

**STATUS: FROZEN by the MM, 2026-12-04 16:34Z, sha256 in `PREREG_L3SH_L2.sha256`.** Drafted the same day by a REFe-line drafting agent; reviewed and frozen by the MM **before any Level 2 OOF, CV or navtest number exists**: Level 2 seed 0 is still training, and a search of `F:/l2_run` at freezing found no `oof_*` or `cv_select*` file outside pytest fixtures. The MM re-ran `test_l3sh.py` at freezing: 13/13 PASS, `CODE.sha256` equal. Nothing below is a result.

**MM decisions at freezing (the draft's open choices):** (1) the nested bar stays "point > 0 AND guard" (sec 3.3), the EP-GEOM held-out standard tightened by the guard; (2) the EP-share threshold for EP-HEAD-L2 is **25 %** (sec 5); (3) P2 = 2 * max(F_L2, 0.1158) and the R2 replicate are kept as drafted. (4) The ADOPT branch's next arm is corrected (sec 5): the D7 joint selector is BLOCKED (`H-VTVA-TRK-1`, both parents CAL-NULL), so it is not named as the next arm.

**State at drafting (disclosed):**
- Code written; 13/13 synthetic tests PASS (`test_l3sh.py`, CPU), including the tau = +inf identity, a planted-signal pass, a noise null, a nested-fold-leak mutation and a SAFE_ROWS mutation (section 6). The frozen EP-GEOM tests are unchanged (not re-run here; their files are sha-pinned).
- **No Level 2 OOF, CV, training or navtest number was read** by the drafter (`F:/l2_run` untouched). **No navtest number exists for any L3 rule.**
- Disclosed inherited facts about EP-GEOM (`epgeom_frozen/`): fit on C1's heads, `fit_outcome = NULL-HELDOUT`, navtest untouched (INHERITED from `FROZEN_PARAMS.json`, `FIT_REPORT.json`; the EP-GEOM tuple (pep, 0.93) is NOT carried over: this card re-fits).
- Estimator and bar constants quoted from `PREREG_EPGEOM.md`, `PREREG_LEVEL2.md` (+ Amendments 1-4), `level2/build/l2_cv.py`, `safehead_cvm.py`, `level2/navtest/l2_navtest_read.py`: INHERITED text, read by the drafter, not re-measured.

## 0. What changes from PREREG_EPGEOM, and why (everything not listed is verbatim)
| item | EP-GEOM | here | why |
|---|---|---|---|
| source of `q` | C1's logits | the ADOPTED Level 2 scorer's sigmoid probabilities, rows NC, DAC, TTC, DDC, through the frozen hook `safe_q_from_probs` | the card's own L3-SH definition (EP-GEOM sec 5) |
| surrogate `pep` | C1's sig(EP) | the Level 2 scorer's sig(EP) | same scorer as `q`; one model's outputs |
| tie-break aggregate | C1's `aggregate_v1` | `aggregate_v1` on the Level 2 logits | same reason. DISCLOSED: Level 2's pick is `agg32` argmax, `aggregate_v1` is the frozen lib's float32 form; CTRL-AGG reports their agreement (EP-GEOM measured 1.0000 on C1) and the identity candidate uses the `agg32` pick |
| comparator | C1 | **the adopted Level 2 arm (primary)**, C1 reported | the claim is an increment over the adopted read-out |
| fit data | navtrain cache, train/held-out 29/6 logs | the Level 2 OOF table (7,760 tokens, 107 logs, own-fold logits) | the only table where Level 2's q is out-of-sample |
| held-out | 6 logs, point not below | **nested leave-one-Level-2-fold-out** (sec 3.3) plus the cv5m eligibility | a 36-candidate grid fitted on one table needs a held-out step that cv5m's single-axis rule does not give |
| P2 bar | fixed 0.2316 | `2 * max(F_L2, F_REFe)`, F_L2 = abs(PDMS(L2_s0) - PDMS(L2_s1)), F_REFe = 0.1158 | Level 2's own rule (PREREG_LEVEL2 sec 5); the floor is the same 0.2316 |
| R | Δ > 0 on both log-parity halves | halves **and** R2: the same frozen rule on L2_s1's logits has Δ1 > 0 with no separated-adverse PDMS or sub-score | a second checkpoint exists here (Level 2's dump holds `logits_s1`), EP-GEOM had none; this is STRICTER |
| next arm on non-ADOPT | EP-HEAD | REGRET-L2 then EP-HEAD-L2 (sec 5) | EP-HEAD on frozen features is already NULL-CV (DATASCALE, per PREREG_LEVEL2 sec 0) |

## 1. Question
Level 2 re-fit C1's scorer on tracked labels. **If** it was ADOPTed, does choosing, among proposals its own safety probabilities call confidently safe, the one with the most geometric progress raise tracked PDMS over the adopted Level 2 pick? Parameter-light, table lookup, no new GPU pass. `H-REFE-EPGEOM-1` row 2 `[H]`; the honest prior is low (the C1 version failed its held-out check; L2's q is a different, term-calibrated quantity, so the tau grid's meaning shifts, sec 3.5).

## 2. Trigger (the card runs ONLY if this holds)
Level 2's navtest read outcome is **ADOPT**. Quoted from `PREREG_LEVEL2.md` sec 5, outcome 6:
> **ADOPT:** P1, P2, G and R, plus CTRL-T PASS and all four families present with none separated worse on a binding component. The L2_s0 scorer becomes C1's read-out (a SPEC amendment and a registry row, landed by the MM).

- Mechanical check (`l3sh_fit.py::trigger`): `read_L2.json` first token of `outcome` = `ADOPT` AND `run_stamp` starts with `VALID` (the reader withholds ADOPT under PENDING/REHEARSAL). Anything else (INVALID, NULL-CV, ADVERSE, NULL, SEPARATED-SMALL, PROVISIONAL) = **NOT-TRIGGERED**: this card is inert, no fit is written, and **Level 2's own committed next arm applies** (its sec 5: L2_s2, sec 8.1 DATA-L2, or sec 8.2 Level 3 under a PI decision).
- **Which scorer:** arm **s0** (the decision arm), at the step **S\*** Level 2's `cv_select_s0.json` chose (`chosen_step`, necessarily > 0 and in `eligible_steps`). The fit uses `oof_s0_step<S*>.npy` (own-fold logits); the navtest read uses the full-pool `s0/full` model of the same step (`logits_s0` in the Level 2 dump). `l3sh_lib.load_level2` REFUSES any other step.
- STRATEGIC family: **in full** (PI 2026-11-16, per Level 2 Amendment 4 sec 3). No pause is claimed.

## 3. Fit (Level 2 OOF table only; committed procedure, values are not in this card)
### 3.1 Inputs (verified from code, not inherited)
- Pool = `index_l2.csv` through `l2_common.Pool` (canonical order sorted by (log, token), sha-verified, CTRL-S): **7,760 tokens, 107 logs, folds = sorted log name mod 5** (`safehead_data.cv_folds`).
- OOF = `l2_train.py oof` output `oof_<arm>_step<S:05d>.npy` `[N,64,6] float32`, **each token scored by the fold model that did not train on its log**, same row order as the pool; `l2_cv.load_oof` refuses a token-order sha mismatch. Row order (nc, dac, ep, ttc, c, ddc).
- Labels: tracked `tr_pdms, tr_nc, tr_dac, tr_ttc, tr_ep, tr_c` from the pool npz (rebuilt metric cache; EP label approximate, PREREG_LEVEL2 sec 2). Geometry: `props8 [64,8,3]` from the same npz (present in parent and x150 files, spot-checked on one file each, MEASURED 2026-12-04; the loader fails loudly otherwise). The pick = float32 argmax of `agg32` on the OOF logits (the function `l2_cv` uses) = Level 2's own OOF pick.
### 3.2 Candidates (37)
Id 0 = identity (the Level 2 pick). Then for each surrogate in EP-GEOM order (arc, x8, pep), the 12 taus of EP-GEOM (0.5 ... 0.995) in **descending** order, so cv5m's "ties: earliest" equals EP-GEOM's "ties: higher tau". The rule is `epgeom_lib.select` unchanged (S_tau = q >= tau; empty set -> the Level 2 pick; argmax g inside; ties as in EP-GEOM).
### 3.3 Eligibility and the held-out step
- **cv5m on the candidate axis**, `safehead_cvm.build_table / decide` IMPORTED (never re-implemented): gain(c) = pooled tracked PDMS(c) - PDMS(identity), x100, paired log-cluster bootstrap (`Boot`, 10,000 draws, seed 20260927, 95 % percentile); guard = none of NC, DAC, TTC, EP, C separated worse (CI-hi < 0). **A candidate is eligible iff CI-lo(gain) > 0 and the guard holds**; chosen = eligible with the largest gain, ties earliest. None eligible = **NULL-CV**.
- **Nested held-out (new):** for each Level 2 fold f, the candidate is chosen by the same cv5m rule on the OTHER four folds' logs only and applied to fold f; the five held-out pick vectors are pooled and judged as one step against identity (gain CI, guard). **Nested pass** = nested gain point > 0 AND nested guard holds.
- **Outcomes:** NULL-CV (no eligible candidate) | NULL-NESTED (chosen candidate exists, nested fails) | **PASS-CV** (eligible AND nested pass). Only PASS-CV writes `FROZEN_PARAMS_L3SH.json` (+ `.sha256`, written before any navtest read); the read refuses a sha mismatch, any other outcome, or a code-sha mismatch.
- **Decided by the MM at freezing:** the nested bar is "point > 0, guard holds", the EP-GEOM held-out standard tightened by the guard. A stricter "nested CI-lo > 0" would cost power with 107 logs; MEASURED on synthetic noise the committed form passes about 10 % of pure-noise draws (sec 6), the stricter form would pass fewer.
### 3.4 Tier, evidence, caveats (stated up front)
MEASURED (when run), tier **T0** (single-step open-loop planning labels, tracked PDM, navtrain pool). The OOF logits come from fold models trained on 4/5 of the pool, the navtest read uses the full-pool model: a mild train-size mismatch, disclosed. Pool tokens are mostly train-distribution tokens for C1; Level 2's out-of-sample stratum (823 tokens, 11 logs) is reported descriptively (never deciding) by running the same table on that stratum.
### 3.5 q calibration
Level 2's q is a product of **term-calibrated** (qfl on tracked labels) probabilities, not C1's. The tau grid stays EP-GEOM's (the brief fixes it; changing it after seeing q would be a goalpost). `CTRL-COVER` (descriptive) prints the empty-set rate per tau; a grid whose every tau leaves > 99 % of tokens with an empty set is reported, and its NULL-CV is then read as "the grid does not reach L2's q range", not as evidence about the lever. The named response is a re-gridded card, never an in-place change.

## 4. Navtest read (only if PASS-CV; one look)
- **T1**, NAVSIM v1.1 tracked PDMS by table lookup on the banked C1 64-proposal tables `full_C1_s{0,1}of2.jsonl` (CTRL-TAB: C1's pick reproduces 92.55477798611808 to 1e-6). All 12,146 tokens, 136 logs; the dump must be COMPLETE or the read refuses. Geometry `props8` = the banked proposals npz (Level 2's CTRL-DET makes the dump's 64 proposals bit-equal to it); `q`, `pick` = the Level 2 dump's `logits_s0`, `k_s0`. **No new GPU pass.**
- **Paired log-cluster bootstrap**, 10,000 draws, seed 20260927, 95 % percentile, full_set means (`EL.Boot`, tested equal to `p5c_read.Boot`). It answers "would another draw of LOGS say this?" only. Training variance is read through L2_s1 (R2, F_L2); inference variance is zero (deterministic rule on a deterministic dump, CTRL-DET).
- **Primary comparator: the adopted L2_s0 pick.** Also reported with CIs: Δ vs C1, and the same rule on L2_s1's logits vs L2_s1's pick.
- Measures: **M1** Δ PDMS x100 vs L2_s0 with CI; **M2** sub-score deltas NC, DAC, TTC, EP, C (judged), DDC (reported); **M4** the four families (LONGITUDINAL, LATERAL, TACTICAL, STRATEGIC in full), paired, each with CI and n, by the pinned family instruments on the confirmation seam (rule rows vs L2_s0, and vs C1); **M5** switch rate; goal status vs 94.55.
- **Bars (verbatim EP-GEOM structure, constants per sec 0):** **P1** CI-lo(Δ) > 0. **P2** Δ point >= 2 * max(F_L2, 0.1158). **G** none of NC, DAC, TTC, EP, C separated worse. **R** Δ > 0 on both log-parity halves (sorted logs, even vs odd) AND R2 (sec 0).
## 5. Committed reading (both outcomes written before any number; Rule Zero: each names its next arm)
- **NOT-TRIGGERED:** Level 2 is not ADOPT. Inert. Next = Level 2's own next arm (its sec 5 / 8). This card is not re-opened under another trigger without a new card.
- **NULL-CV / NULL-NESTED (no navtest read):** the progress surrogate does not beat the adopted read-out on the pool, or does not hold out across Level 2 folds. Navtest untouched.
- **ADOPT** = P1 AND P2 AND G AND R AND M4 with no separated-adverse binding family component (the Level 2 Amendment 4 set: every decidable LONGITUDINAL/LATERAL component, TACTICAL turn-active command-adherence delta, STRATEGIC `S_DEC` turn-active delta) AND CTRL-T(c) on the confirmation seam. A SPEC amendment the MM lands; registry row prints BELOW GOAL if the point is below 94.55. Labelled *two-checkpoint (s0, s1), one rule*. **Next:** if Level 3 (`PREREG_LEVEL3.md`) is also adopted, the same frozen rule with q from the Level 3 scorer under its own card; otherwise REGRET-L2 below on the L3-SH picks, to name the term that holds the remaining gap to 94.55. (The D7 joint selector is BLOCKED, `H-VTVA-TRK-1`.)
- **SEPARATED-SMALL** = P1 AND G, P2 or R fails. **NULL** = CI of Δ contains 0. **ADVERSE** = CI-hi(Δ) < 0 or G fails (each separated-adverse sub-score named). **INVALID** = any control fails (numbers descriptive).
- **Committed next arm on EVERY non-ADOPT outcome with a result (NULL-CV, NULL-NESTED, SEPARATED-SMALL, NULL, ADVERSE):**
  1. **REGRET-L2 (CPU, same OOF table, run in the same turn):** the oracle-of-64 decomposition of Level 2's remaining OOF regret into NC / DAC / TTC / EP / C shares, as the PLAN_REFE_9455 sec 1.2 definition. It says whether the EP share is large enough for any EP lever.
  2. **EP-HEAD-L2** (own card, GPU decision): Level 2's pipeline (frozen trunk, per-term qfl) with the EP row's loss weight raised and selected by cv5m, iff the EP share in REGRET-L2 is >= 25 % of the remaining regret (25 %, confirmed by the MM at freezing, before any number). If it is below, the progress lever is closed at this rig and the card says so; the remaining regret then goes to the terms REGRET-L2 names.
  A turn that ends at the verdict without REGRET-L2 is not finished.
- Next arm for ADVERSE additionally: name each separated-adverse sub-score and check whether the OOF table predicted it (the fit's guard did not catch it = a navtrain -> navtest shift defect, Level 2 sec 8.1).

## 6. Controls (any FAIL = INVALID)
**Fit side (`l3sh_lib.fit_controls`):**
- **CTRL-TRIG, CTRL-CODE:** the trigger (sec 2); frozen EP-GEOM files equal their sha256 (`epgeom_lib.py b831f550...`, `epgeom_fit.py 75200d4a...`, `epgeom_read.py d27c0c74...`).
- **CTRL-OOF:** OOF token-order sha equals the pool's; folds = sorted-log mod 5; step = Level 2's chosen+eligible step (load-time refusals, tested).
- **CTRL-ID:** tau = **+inf** and tau = 1.5 reproduce the Level 2 pick bit for bit, for all three surrogates, on every pool token (and on every navtest token in the read). Identity is also candidate 0.
- **CTRL-KNOWN:** candidate 0 reads gain point/lo/hi **exactly 0.0** and every sub-score delta exactly 0.0 (the l2_cv `ctrl_step0_gain_zero_exactly` form).
- **CTRL-SAFEQ:** `q` through the L3-SH hook equals `epgeom_lib.safe_q` on the same logits, bit for bit; a hand value (0.5^4 = 0.0625, EP/C rows excluded) is a unit test.
- **CTRL-RED:** the surrogate misaligned by one proposal index changes >= 1 % of picks for the chosen candidate (enforced only when a candidate is chosen; descriptive on NULL-CV).
- **CTRL-SHUF (deliberate regression):** every token's label set replaced by another token's (Sattolo derangement, seed 20261127, as L2_red); the whole fit must NOT read PASS-CV. One fixed seed, no re-roll. MEASURED on synthetic pure-noise labels (30 draws, 30 logs x 12 tokens, 300 bootstrap draws): the full pipeline read PASS-CV on **3 of 30 (10 %)**, so this control can FAIL a valid fit at roughly that rate (small-n estimate, wide interval; the real pool is larger). Disclosed as the price of a control that bites; an INVALID here is re-read as a fit, not re-rolled.
- **CTRL-AGG, CTRL-COVER:** descriptive (sec 3.5).
**Read side (`l3sh_read.read_core`):** CTRL-ID (navtest), CTRL-RED, CTRL-TAB (92.55477798611808, 1e-6), CTRL-JOIN (dump `k_ship` equals the table's C1 pick on every token), CTRL-PICK (dump `k_s0`/`k_s1` equal the float32 agg32 argmax of their logits), CTRL-CODE, CTRL-T(c) on the confirmation seam (harness CSV at the new picks equals the table at the new picks to 1e-6). **Known-value:** tau = +inf must read Δ exactly 0, CI [0, 0], switch rate 0 (tested; note it then also reads INVALID by CTRL-RED, correctly, since it is not a rule).
**Unit tests (`test_l3sh.py`, 13/13 at drafting):** code sha, hook hand value + bitwise, tau = +inf identity, candidate order, planted-signal PASS-CV with all controls, noise not PASS-CV, nested-fold isolation, determinism, bootstrap equals `p5c_read.Boot`, read on a planted fake navtest (ADOPT-PENDING-SEAM), tau = +inf identity in the read, misjoined-scorer regression (must not adopt), wrong CTRL-TAB value -> INVALID, trigger matrix, loader on a synthetic Level 2 pool (+ refusals).
**Mutations that go RED (run inside the tests):** nested fold isolation removed (`_decide` ignoring the mask: honest nested gain 0.0 vs leaky 4.93 points on the planted fixture); `SAFE_ROWS` including EP (hand value breaks); trigger ignoring the outcome (the refusal disappears). Frozen EP-GEOM mutations (mask ignored, origin segment dropped, empty-set fallback removed) are inherited from `test_epgeom.py`, not re-run here.

## 7. Compute
Fit: CPU, about 1 minute (37 candidates, 12 table decisions) plus loading ~200 MB (pool props + OOF), behind `cgate.py`. Read: CPU seconds plus the confirmation seam's harness scoring / pass-1 / families, about 2-3 h CPU wall (ESTIMATED from `level2/navtest/HANDOFF.md`). **GPU: none.** No download, no pod.

## 8. Registration (when the MM freezes)
`GOALS_AND_CLAIMS.md` `H-REFE-EPGEOM-1`: add "L3-SH on Level 2: card frozen, runs only on a Level 2 ADOPT". Landing: the files under `l3sh/` plus the exported `epgeom_frozen/` (unedited) go to `PK/raw/<date>-l3sh/`.

⛔ Every outcome is reported as written. No bar, grid, candidate order, fold rule or comparator moves after a number is seen.
