# PREREG_LEVEL2: re-train C1's scorer stack on its frozen trunk's visual context with tracked per-term labels (H-REFE-LEVEL2-1)

**MM, 2026-12-02. Frozen by sha256 (`PREREG_LEVEL2.sha256`) before any Level 2 code runs on real data and before any Level 2 number exists.**
- PI go, 2026-12-01 ~20:35Z, verbatim option: *"Go on Level 2 fully: cache visual_ctx for the training pool and queue the GPU training on the dev box after the forecast heads."* (memory `pi-rulings-1201-ens1r-forecast-l2`).
- Named by `PREREG_DATASCALE.md` §7.5 and `PREREG_SAFEHEAD.md` §8.3.

## 0. What the MM has seen (disclosure; every lever below touched C1's scorer and none was adopted)
| lever | result | register |
|---|---|---|
| SAFE-HEAD / EP-HEAD on frozen `s` (35-185 logs) | **NULL-CV**: every arm chose step 0; learning curve SAFE −1.35 … −1.52 | H-REFE-DATASCALE-1 |
| the same heads as a veto | **ELIMINATED**: zeroed-pick AUC 0.77 vs C1's own 0.76, NC 0.66. "C1's score-head features do not carry the missing information" | D-SAFEVETO-DS-1 |
| re-weighting C1's six heads; learned re-rankers on frozen outputs | not adopted; NO SIGNAL | D-REFE-SRULE-1, D-REFE-SRERANK-1 |
| SCORER-FT T: rank loss through the trunk, 1,000 steps | **−0.9015 [−1.2021, −0.5874]**, NC −0.77, DAC −0.56, TTC −2.11, EP +0.94 | H-SCORERFT-1 |
| SCORER-FT P: pick-level rank loss | **−2.5453 [−3.0485, −2.0851]**, NC −1.27 … | H-SCORERFT-2 |
| ENS1 / ENS-MIN: two-seed head ensembles | **NULL** −0.0187 / **ADVERSE** (EP −0.1852, TTC +0.1976) | H-REFE-ENSSCORE-1 |
| TRK-SCORE: scoring tracked trajectories | ADVERSE on C1 | H-REFE-TRKSCORE-1 |

- **The pattern:** every lever that moved C1's pick toward progress paid in the safety gates, and every lever confined to C1's frozen features found no signal.
- **This card differs from all of them on three axes at once:**
  - the trunk stays FROZEN (SCORER-FT trained through it);
  - the loss is **per-term calibration** (qfl on each term's tracked label), not a ranking loss;
  - the input is the full `visual_ctx` [7,680, 256], not the post-decoder `s` [64, 256].
  - So it asks whether the scorer's own decoder, re-fit to the tracked labels, can extract boundary information that `s` loses.
- **The honest prior is weak.** It is stated, not hidden.
- **Measured target** (2026-12-01, `PK/raw/2026-11-27-ensscore/read/out/read_ENS1.json`, PLAN_REFE_9455 §1.2 definition): C1 makes **1,222** navtest safety misses with a passing proposal available; **952 are unsafe as planned** and 270 are tracker-induced.
- **Navtest is snooped** for this question by every row above.

## 1. Question
With C1's trunk frozen, does re-training `score_q_mlp`, `score_dec` and `score_head` (initialised from C1) on C1's own 64 proposals over 7,760 navtrain tokens, with per-term qfl on the TRACKED labels and selected by a CV rule that cannot open on noise, raise C1's navtest T1 PDMS with no separated-worse sub-score?

**H-REFE-LEVEL2-1:** yes `[H]`, at low prior (§0).

## 2. Data (MEASURED inventory: `PK/raw/2026-12-02-level2/FEASIBILITY_LEVEL2.md`)
- **Pool `index_l2`, sealed before the first token is minted:** the DATA-SCALE cache tokens (`F:/safehead_cache`, read-only) whose four camera frames are local.
  - The parent cache's 2,272 tokens (35 logs), plus the 5,488 x150 tokens that intersect the VDAC-TRK frame index: **7,760 tokens**.
  - Per token, reused as cached: C1's 64 proposals `props` [64, 20, 3], C1's `logits` [64, 6], and the tracked labels `tr_nc, tr_dac, tr_ep, tr_ttc, tr_c, tr_ddc` [64].
  - The build writes the index with a sha256 per source file and refuses duplicates.
  - If the sealed count differs from 7,760, the sealed count is the population. It is disclosed in the build report and cannot be chosen after any number.
- **Folds:** logs sorted by name, fold = index mod 5 (`safehead_data.cv_folds`, unchanged).
- **CTRL-LEAK:** no pool log is a navtest log, and no token is shared.
- **Strata (descriptive, never deciding):** the tokens outside C1's training set (about 823 in 17 logs, P7 session reserve, INHERITED) against the rest. Each CV number is also printed for the out-of-sample stratum.
- **EP label caveat** (DATA-SCALE §2.2): `tr_ep` comes from a rebuilt metric cache and is approximate. Every navtest number is read on the harness-exact table.

## 3. Recipe (every value fixed now)
- **Trainable:** `score_q_mlp`, `score_dec`, `score_head`, initialised from C1 (`f09949e2…`). Everything else is frozen.
  - `visual_ctx` is computed by C1's frozen trunk **on the fly** at every step and detached.
  - **Why not the cache the PI's wording named:** the computed input is identical, a deterministic function of the frozen trunk and the frames, and a 30.5 GB cache does not fit E: safely (`FEASIBILITY_LEVEL2.md` §6).
- **Loss:** quality focal loss, gamma 2.0 (DATA-SCALE's form), on all six rows against the tracked targets.
  - Binary targets for NC, DAC, TTC, C and DDC; the soft target `tr_ep` for EP.
  - Equal row weights; mean over the 64 proposals and the batch.
- **Optimiser:** AdamW (0.9, 0.999), weight decay 0.01, **lr 5e-5** with linear warmup over 50 steps then constant, batch 8 tokens, **2,000 steps**, saved steps **0 / 250 / 500 / 1000 / 2000**.
  - 2,000 × 8 = 16,000 token visits, about 2.06 epochs.
  - lr 5e-5 is ¼ of VAGT's 2e-4, because these weights are a trained decoder, not a fresh head. It is fixed here, untuned and disclosed. A schedule arm is named in §8, never a change here.
- **Arms:**
  - **L2_s0:** seed 0, the decision arm.
  - **L2_s1:** seed 1 (data order); this is R.
  - **L2_red:** seed 0 with every token's label set replaced by another token's, through a fixed Sattolo derangement with seed 20261127. This is CTRL-RED and must select step 0.
- **One trunk pass serves every model:** per batch, the frozen trunk's `visual_ctx` feeds the 5 fold models plus the full-pool model of each arm. Each model updates only on tokens of its own training folds (a mask).
  - This is admissible because the frozen trunk is deterministic. CTRL-PASS checks it.

## 4. Selection and read
- **4.1 `cv5m`, DATA-SCALE §4.3 unchanged:**
  - for each saved step s, every token gets its out-of-fold pick (float32 argmax of agg32 on the fold model's logits);
  - OOF gain(s) = pooled OOF `tr_pdms`(s) − `tr_pdms`(0), × 100, with the paired log-cluster bootstrap over the pool logs (`p5c_read.Boot`, 10,000 draws, seed 20260927);
  - **the OOF guard** on NC, DAC, TTC, EP and C must hold: none separated worse;
  - **a step is eligible iff CI-lo(gain) > 0 and the guard holds**;
  - the chosen step is the eligible step with the largest gain, ties to the earliest;
  - **no eligible step ⇒ NULL-CV**: the arm IS C1, and navtest is not read for a decision.
  - Everything goes to `cv_select.json` before navtest is touched.
- **4.2 Navtest (only if L2_s0 is CV-eligible):**
  - one seam pass of C1 on the 12,146 navtest tokens. C1's own forward regenerates its 64 planned proposals, and CTRL-DET requires them equal to the banked seam bit for bit.
  - The full-pool L2_s0 and L2_s1 scorers each score those 64 proposals; the pick is the argmax of agg32.
  - PDMS by table lookup on the banked C1 64-proposal tables `full_C1_s{0,1}of2.jsonl` (`tr.pdms` at the new pick), then CTRL-T on the pinned harness.
  - Tier T1, paired log-cluster bootstrap over 136 logs, 10,000 draws, seed 20260927.
  - Which variance each interval answers: logs (the bootstrap), training (L2_s1), inference (zero, CTRL-DET).

## 5. Bars and outcomes
- **P1:** CI-lo(Δ0) > 0.
- **P2:** Δ0 ≥ 2·max(F, F_REFe), with F = |PDMS(s0) − PDMS(s1)| and F_REFe = 0.1158.
- **G:** none of NC, DAC, TTC, EP and C on s0 is separated worse. EP is in the guard because the PI asked for progress without safety loss, and ENS-MIN showed conservatism selling EP.
- **R:** Δ1 > 0, with no separated-adverse PDMS or sub-score on s1.
- **Families:** all four families (LONGITUDINAL, LATERAL, TACTICAL, STRATEGIC in full), through the role-mapped chain. Each with its CI and n, or a per-family reason.

**Outcomes, in precedence order; each names its next arm:**
1. **INVALID:** a §6 control FAILs. Fix it under a dated amendment and re-read. No bar moves.
2. **NULL-CV:** no step is eligible for L2_s0.
   - The scorer line on C1's frozen trunk is then exhausted at this pool: Level 1 and Level 2 are both NULL-CV.
   - **Next:** the new-information levers already in flight (VAGT / D7 / H-VAGT-FCAST-1) carry the safety terms. The scorer is re-opened only through **§8.2 Level 3** (a PI decision).
3. **ADVERSE:** CI-hi(Δ0) < 0, or G fails. The verdict names each sub-score.
   - If the CV gain was eligible and did not transfer, the navtrain → navtest shift is the defect: next §8.1.
4. **NULL:** the CI of Δ0 contains 0. Next as in 2.
5. **SEPARATED-SMALL:** P1 and G hold; P2 or R fails. Not adopted. Next: L2_s2, by these bars.
6. **ADOPT:** P1, P2, G and R, plus CTRL-T PASS and all four families present with none separated worse on a binding component.
   - The L2_s0 scorer becomes C1's read-out (a SPEC amendment and a registry row, landed by the MM). Goal status vs 94.55.
   - Next: the composition with the D7 selector, under its own card.

⛔ Every outcome is reported as written. No bar, step grid, lr, pool or fold moves after a number is seen.

## 6. Controls (each can FAIL; any FAIL = INVALID)
- **CTRL-REPRO (first, before any training):** on the first 300 sorted pool tokens, C1's frozen trunk on the local frames, plus the cached `props`, through C1's own `score_trajectories`, must reproduce the cached `logits`.
  - argmax-agg32 agreement on **≥ 99 %** of tokens, and median max-|Δlogit| per token **≤ 0.01**.
  - Otherwise the on-the-fly input is not the input the labels were cached against.
- **CTRL-STEP0:** at step 0 every model's logits equal C1's (identity at init, same tolerance), and OOF gain(0) = 0 exactly by construction.
- **CTRL-PASS:** one shared trunk pass with N models equals N separate runs on a 2-step, 16-token fixture (bit-identical parameters). Deliberate regression: a fold model that updates on its own held-out fold must turn the test RED.
- **CTRL-FROZEN:** the trunk's state sha256 before equals after; the optimiser holds no trunk parameter; ZG: every trainable parameter has non-zero `exp_avg`.
- **CTRL-RED:** L2_red must choose step 0 under `cv5m`. Its no-margin argmax is reported.
- **CTRL-MARGIN, CTRL-CV, CTRL-LEAK, CTRL-INDEX:** as DATA-SCALE §6, on `index_l2`.
- **CTRL-DET, CTRL-T:** as §4.2.
- **Launch gate:** profiles `refe_l2_s0`, `refe_l2_s1`, `refe_l2_red`. Every new trainer flag has a G-DVB entry and a deliberate-regression arm.
  - G-LIVE: every trainable group receives a finite, non-zero gradient, and the trunk exactly 0.0.
  - No token is ever hand-written. The gate patch lands only after the running arms finish (closure change).

## 7. Compute (ESTIMATED; the gate's first real smoke measures s/token, and the run is sized from that)
- Trunk on the fly at about 0.46 s/token (VAGT log). Training: 16,000 token visits, about 2.0 GPU-h, all 18 models in one pass.
- OOF scoring passes at steps 250 / 500 / 1000 / 2000: about 4 × 1.0 GPU-h.
- Navtest seam: C1 forward plus two scorers, about 3.5 GPU-h.
- Total about 10 GPU-h on the dev box, queued after the forecast heads (PI go). No download, no pod.

## 8. Named next arms (specified now; none is computed under this card)
- **8.1 DATA-L2:** a navtest-like training pool: the out-of-sample stratum enlarged by the trainval metadata re-stream (a PI decision on the download).
- **8.2 Level 3:** the same per-term loss through a LoRA copy of C1's trunk, which is what SCORER-FT did with rank losses. A PI decision on the GPU.
- **8.3 SCHEDULE:** the same data with a longer schedule, if the OOF table peaks at step 2000.

## 9. Registration
`Project Steering/GOALS_AND_CLAIMS.md` row **H-REFE-LEVEL2-1 (CARD FROZEN)** goes in the same commit as this card.
