# PREREG — card ADD173: the B2 trained lead-distance read with a fixed-share planted control, then power (mid and far)

Allocation (coordinator, 2026-12-02, under the PI's standing go "Act autonmousyl until the aligned goals are achieved"): card ADD173, row 250, hold 179; the power lever of ADD171's card section 7. The coordinator chose option (B), a fixed-share planted control, with three conditions (stated in sections 2, 6 and 7).
Tier T0 (a trained read of frozen-encoder tokens on logged frames; never driving performance). Family LONGITUDINAL only (section 9). The encoder and every driving model are untouched: the only thing trained is the read.

## 1. Question

Card ADD171 (row 248) named all four arms of the trained read INSTRUMENT-LIMITED: every planted control failed. Does the B2 trained read find the lead's distance beyond ego from 30 m out once the planted control can actually carry a cue? Does it gain from more training clips?

## 2. Why the planted control changes (decided before any number of the new control exists)

ADD171's planted control added 0.5 sd x s to the label, where s is a label-free token feature (`train171.plant_signal`). Its recoverable share depended on the chance correlation r between s and the label. Evidence, computed before this card on data ADD169 and ADD171 had already read:
* `wua/add173/results/POWER.json`: on ADD171's own POOL-MID labels, EGO and folds, a synthetic clip-level planted cue of the measured structure gives an oracle (EGO ridge + ridge on the cue) of +0.236 at 146 clips. It clears the planted bar in 20 of 20 draws, and its mean is flat in the clip count (+0.20 to +0.24 over 36 to 146 clips). ADD171's real oracles were +0.084 (deployed frame) and +0.124 (crop), below the synthetic 5 % quantile (+0.161).
* `wua/add173/results/OVERLAP.json` (eval-141, deployed frame): EGO does not predict s (out-of-fold R^2 -0.10 to +0.03), and s anticorrelates with the label (r = -0.06 to -0.11). With a unit-variance cue, planting y + 0.5 sd s leaves a recoverable share of (0.5 + r)^2 / (1.25 + r): 0.20 at r = 0, 0.14 at r = -0.1, 0.09 at r = -0.2 (ESTIMATED).

So ADD171's planted control measured luck in the sign of r, at any clip count. ADD171's names stay as landed in row 248. The re-read under the new control is a new result of this card.

## 3. Inputs, labels, arms

* **Labels (training and scoring only):** `lead_gap` from `obstacle.offline` and ego (label layer). POOL-MID: ADD164's pool400 release (sha 803ed7d6…), 30 to 60 m. EVAL-FAR: eval-141 (sha 72f63e5e…), 60 m and over. Rows by `crop170.build_rows` (unedited): POOL-MID 146 clips, 4,179 rows; EVAL-FAR 25 clips, 570 rows.
* **Arms (stage 1), deployed frame only:**
  * `MID-DEP-8x20`: the 146 clips' cached 8 x 20 tokens from box 2's `cache_full/train`.
  * `FAR-DEP-8x20`: the 25 clips' tokens from the eval cache.
  * Added inference cost: the read only (ESTIMATED negligible, as ADD171). The crop arms are not run. They need a new 4.4 h CPU encode on a saturated dev box, and the deployed frame is what deploys.
* **Inference is vision only:** the read takes tokens alone, and EGO enters only the comparator.

## 4. The read and the statistics: exactly ADD171's

`train171.py` (sha 4caec513), imported unedited:
* token PCA 64, pooled [mean, max, min];
* HistGradientBoosting on the EGO ridge's inner out-of-fold residual, the tree count chosen on an inner 20 % clip split;
* seeds 0 and 1;
* 5 clip-disjoint outer folds;
* `wua_a1.r2_stats` with clip bootstrap B 2,000;
* 19 within-bin clip-permutation draws (rng 100 to 118).

The names' bar is unchanged. `B2F-<arm>-ENCODED` requires, for both seeds: dR^2 over the EGO ridge with its lower bound above 0, dR^2 ≥ 0.10, above all 19 permutation draws, and the paired read minus the EGO-only read with its lower bound above 0. `-PARTIAL` is the same with dR^2 below 0.10. `-NOT` is otherwise. `-INSTRUMENT-LIMITED` replaces the name when planted-B or sanity-B fails.

Tool `wua/add173/train173.py` calls `train171.run_arm` for the cells and controls (its old planted control is reported beside, as a reproduction, deciding nothing), then adds sections 5 and 6.

## 5. Controls

**Unchanged from ADD171:**
* kL (label sha256 and row counts equal ADD164's);
* kR (EGO ridge R^2 equals ADD164's L1 lead_gap cell);
* kM (MID-DEP: 146 of 146 clip files md5-equal to the train manifest);
* kX (the linear PCA256 + EGO read reproduces MID-DEP -0.1485 and FAR-DEP -0.0237 within 0.01);
* c1 (rng 7) and shuffled (rng 5) must read NOT-ENCODED;
* the EGO-read gate.

kA was a crop control and does not apply.

**Beside, deciding nothing:** the read's cells against ADD171's banked cells (same seeds; a different machine may move them, as diag171 showed, so this is reported, not gated).

## 6. The fixed-share planted control (the coordinator's conditions 1 and 3)

For each outer fold f, using its TRAINING rows F only:
1. b_f = cov_F(s, y) / var_F(y);
2. c_f = s - b_f (y - mean_F(y)), defined on every row (a label-layer quantity: it uses the label and is never an input);
3. a_f = 0.5 sd_F(y) / sd_F(c_f);
4. planted label yp_f = y + a_f c_f.

On F, c_f is uncorrelated with y, so the planted term's recoverable share is a_f^2 var_F(c_f) / (var_F(y) + a_f^2 var_F(c_f)) = 0.20 exactly, whatever r is. The tokens carry s = c_f + b_f y, so a read that recovers s recovers the planted term.

Within fold f, every model (the EGO ridge comparator and the read) is trained on yp_f. Fold f's test rows are scored against yp_f. The scored vector is the concatenation of each fold's test rows, and the statistics are those of section 4.

* **planted-B (decides INSTRUMENT-LIMITED):** the read (seed 0) on the planted label from s = `train171.plant_signal` (rng 11, unedited). It passes if dR^2 ≥ 0.10 with the lower bound above 0.
* **sanity-B (must clear, else INSTRUMENT-LIMITED):** the same scheme with power173's synthetic clip-level cue (between-clip share 0.92, rng 1000), read by the ORACLE (EGO ridge + ridge on the cue itself). It passes if dR^2 ≥ 0.10 with the lower bound above 0. It checks that the scheme gives a recoverable 0.20 share at this n. It is an oracle, because a synthetic cue is not in the tokens.
* **null-B (must read about 0, else withhold the arm's name):**
  * The label is deranged across clips first (c1's rng 7), so no real distance signal is left in it.
  * The same scheme then plants a synthetic clip-level cue that is NOT in the tokens (rng 2000).
  * It is read by the READ (seed 0), and must read NOT-ENCODED with its interval containing 0.
  * This checks that the planting machinery manufactures no gain the tokens cannot carry.
* **share check (withhold every name if it fails):** for every fold and every planted label, the training-fold share computed from the arrays equals 0.20 within 1e-6.

## 7. Learning curve of the read and the stop rule (the coordinator's conditions 2 and 3)

* **Learning curve, on MID-DEP:**
  * For each outer fold, the training clips are subsampled to 25, 50, 75 and 100 % (clip draws at rng 300 + draw, 3 draws below 100 %). The outer folds and test rows are the same.
  * The EGO ridge comparator and the read are both trained on the subsample; the read is unchanged and run at seeds 0 and 1.
  * Reported: dR^2 over the EGO ridge on the real label, and on the planted-B label beside it.
  * The top-two slope is dR^2(100 %) - dR^2(75 %), paired on the same test rows (clip bootstrap), with its 95 % interval, per seed.
* **Fit rule:**
  * A power law is fitted only to the four mean points (log of training clips against dR^2 gain), and its exponent is quoted only at R^2 ≥ 0.80, with its window (training clips per fold) and n = 4.
  * Nothing is extrapolated beyond 2 x the largest training size.
* **Stop rule, committed:**
  * If `MID-DEP-8x20` names `B2F-…-NOT` with planted-B, sanity-B and null-B passing, AND the top-two slope interval contains 0 for both seeds, stage 2 is NOT run. The next lever is the front tele camera, a PI decision.
  * In every other case stage 2 runs.

## 8. Stage 2 (only if section 7 allows it): power

* **Mid:**
  * Clips: lead-row train clips in sha256(clip id) order (ADD161's rule, so ADD171's 146 come first), taken until 292 clips (2 x 146) hold at least one POOL-MID row.
  * Rows are capped at 29 per clip, evenly in t.
  * Labels by `wua/train/wua_train_labels.py`'s rule (`leadspeed.token_labels`, unedited), CPU.
  * EGO and the deployed-frame tokens come from box 2's `cache_full/train` (md5 against the manifest).
  * kL2: on the pool400 clips the build reproduces ADD163's lead_gap exactly.
* **Far:**
  * The same order, taking train clips with at least one row of gap ≥ 60 m, up to 50 clips (2 x 25).
  * The cap is lifted by a copy of `token_labels` with only `GAP_MAX_M` changed; the original stays unedited.
  * kF: on eval-141, the cap-lifted rule on `lead_eval139.npz` reproduces eval-141's lead_gap at ≥ 60 m within 1e-6 where both exist.
* **The same read, controls and names** (as `B2F2-<arm>-…`). Both stage-2 sizes are 2 x stage 1, so the learning curve's predictions stay inside the fit rule.

## 9. Outcomes and next levers, committed

| outcome | what it means | next lever |
|---|---|---|
| A DEP arm ENCODED or PARTIAL (stage 1 or 2) | the deployed tokens carry the distance to a trained read | a B2 distance head on stage B's frozen tokens (architecture plus training: the PI's go); first a third-seed replicate (zero training) |
| Stage-1 MID-DEP NOT with controls passing and a flat top-two slope | neither more fit nor more clips is in reach of this read | stop: the front tele camera (the PI) |
| NOT with a rising curve | stage 2 runs | — |
| Stage 2 NOT with controls passing | the read finds nothing at 2 x the clips | the tele camera or encoder fine-tuning with a distance loss (both the PI) |
| INSTRUMENT-LIMITED (planted-B or sanity-B fails) | the instrument cannot carry a 0.20-share cue at this n | stage 2 power (if allowed); on FAR at 25 clips, the far build |

Families: LONGITUDINAL (this card, the lead's distance). LATERAL, TACTICAL and STRATEGIC are outside this card's scope: no lateral, tactical or strategic label or decision enters it. None is paused.

## 10. Compute, gates, cost, order

* **FAR-DEP stage 1:** dev-box CPU, eval cache local. Gate max(5.5 GiB, 2,579 MiB ADD171 peak + 2 GB) = 5,632 MiB, behind the MM's dev-box order.
* **MID-DEP stage 1 and the learning curve:**
  * Where: box 2 after ADD172 releases BOX2_BUSY. The 146 clip files are read there, and nothing is pulled to the dev box.
  * Setup: the same side folder for scikit-learn as ADD171's diagnostic, and safe mode.
  * Gate: max(9,955 MiB, the synthetic-arm peak + 2 GB), two open reads.
  * One job.
* **Stage 2:** box 2, gates from stage 1's measured peaks + 2 GB.
* **Cost:** ZeroGPU 0, the $2 credit $0.
* **Order:** this card frozen with its sha256 sidecar, then:
  1. FAR-DEP stage 1;
  2. MID-DEP stage 1 with the learning curve;
  3. the stop rule;
  4. stage 2 if allowed.
* **Landing:** row 250, hold 179.
