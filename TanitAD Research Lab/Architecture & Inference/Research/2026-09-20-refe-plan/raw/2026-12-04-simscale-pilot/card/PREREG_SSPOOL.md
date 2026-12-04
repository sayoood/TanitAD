# PREREG_SSPOOL: Level 2's scorer recipe on the union pool (real 7,760 + SimScale pilot 20,000) against the same recipe on the real pool alone, trained on the same device (H-REFE-SSPOOL-1)

**Status: REVISED with the MM's rulings R1-R8 (2026-12-04). NOT FROZEN.** Drafted 2026-12-04 ~22:30Z by a drafting agent; revised the same day by a revising agent
to apply R1-R8 (see "MM rulings", `REVISION_NOTES.md`). The MM reviews, edits and freezes it (a sha256 file beside the
frozen copy). Neither agent froze, staged or committed anything.

Evidence tags: **M** MEASURED (artifact named) / **I** INHERITED (another doc, not re-verified) / **E** ESTIMATED / **U** UNVERIFIED / **P** PUBLISHED.
`PK` = `TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan`. `L2` = `PK/raw/2026-12-02-level2/PREREG_LEVEL2.md` (sha256 `fb33a40a…`);
`A1`-`A4` = its Amendments 1-4 (the folder holds no later amendment). Code line numbers are at branch tip `c0bb2698` (`PK/refe/`).

## What exists at this writing (the card is written BEFORE every outcome number it reads)
Checked 2026-12-04 22:15Z (`evidence/strata_inventory.txt`):
- **Level 2:** seed 0 (arms s0 + red) has saved step 2000. The chain is held by the MM (`F:/l2_run/CHAIN.log`, last line 22:02:49Z "HOLD present").
  A name-only search of `F:/l2_run` finds no `oof_*`, `cv_select*`, `read_L2*` or `VERDICT*` file. **No Level 2 OOF, CV or navtest number exists.**
  The drafter opened no metrics file. **Level 2 seed 1 has not started yet.**
- **Pod (I, MM brief 2026-12-04):** Level 3 seed 0 is running on the shared pod A5000 until ~2026-12-07/08. The SimScale C1 dump on the 20,000 scenes is
  running there too. **No L2p (pod comparator) arm exists and none has trained.**
- **Still no OOF, CV or navtest number exists for any arm named in this card** (Level 2, SS or L2p).
- **SimScale:** **no production label exists**; the label step has not started (it waits for Level 2's chain). **No SimScale training step has run.**
  Route tests exist and are disclosed in `BUILD_ROUTE.md`: C1's 64 proposals labelled on 3 scenes (smoke chain); 2 non-C1 trajectories on 24 scenes
  (`evidence/scenes20.json`); the label identity control on 44 real HC40 tokens. The C1 dump on the 20,000 scenes is running on the pod (C1's own
  proposals and logits, no label). The yaw fd-vs-canbus pick agreement is being measured (C1 picks only, no label).
- **Every bar below is copied from Level 2's frozen card.** None was chosen with any of the above in view.

## 0. Why this card, and what it is not
- **Named by** D-REFE-DATALEVERS-1 (option A, the 20-shard pilot) and D-REFE-SIMSCALE-PILOT-1 (PI go, pull done, route built).
- **Prior (P, as quoted in D-REFE-DATALEVERS-1; I):** DriveZero 94.8 -> 95.3 navtest PDMS with SimScale (Table 4). That system trains its own planner on the
  data. Here only C1's scorer stack is re-fit on a frozen trunk, so the transfer of that prior is weak.
- **One lever:** the training pool. Trunk, loss, optimiser, schedule, steps, seeds, folds of the real tokens, selection rule, bars, controls and read
  are Level 2's. The comparator is **L2p_s0**, Level 2's exact recipe on the real pool alone, trained on the same pod device with SS_s0's seed and
  settings (R5), so SS_s0 - L2p_s0 isolates the data and not the device.
- **Level 2's disclosed weak prior carries over** (L2 §0): every scorer lever on C1 so far found no signal or paid in the safety gates.
- **It is not** a planner fine-tune, not a dose sweep, and not option B. Those are §9 next arms.

## 1. Question
With C1's trunk frozen, does Level 2's recipe trained on the union pool (Level 2's 7,760 real tokens plus the SimScale pilot scenes) raise navtest T1 PDMS
over the **same recipe trained on the real pool alone, on the same device** (L2p_s0 at its CV step, or C1 if L2p_s0 is NULL-CV), with no separated-worse sub-score?

**H-REFE-SSPOOL-1:** yes `[H]`, at low prior (§0).

## 2. Data
### 2.1 The union index `index_ss` (sealed before the first SS training step)
- **The 7,760 rows of `index_l2.csv` (sha256 `55b07a8e…`), byte-identical** (CTRL-UNION). Same props, logits, tracked labels, folds, `oos`.
- **Plus one row per SimScale pilot scene with a complete label set**, written by `ss_merge.py` with `src = simscale`: 20,000 scenes in 1,110 base logs
  (M, `route/evidence/ss_index_full20000.json`). Per row: C1's 64 proposals `props` [64,20,3] and `logits` [64,6] from the pod dump at CTRL-REPRO
  setting (b); tracked labels `tr_nc, tr_dac, tr_ep, tr_ttc, tr_c, tr_ddc` [64] from the OpenScene metadata route with two shims (§7).
- `log` = the BASE navtrain log; `frames` = the scene's 4 current-frame jpgs; calibration = the base log's row of `calib_table_564.json`
  (M: equal on 20,000 / 20,000 scenes, rotation <= 1.7e-6 deg).
- **Population rule (L2 §2, unchanged):** a scene whose label run fails is listed in its `lab_<part>.report.json`, never dropped silently. The sealed
  count is the population, disclosed in the build report, and cannot be chosen after any number. All counts below assume 20,000; the sealed count replaces them.

### 2.2 Folds (MM decision 2; Level 2's rule checked)
- **Level 2's rule** (L2 line 39): logs sorted by name, fold = index mod 5 (`safehead_data.cv_folds`), over Level 2's 107 logs.
- **Applied literally to the union's 1,118 logs it MOVES 88 of the 107 real logs (5,972 of 7,760 real tokens) to another fold** (M,
  `evidence/strata_inventory.txt`). SS's OOF would then sit on a different partition from Level 2's. Not admissible.
- **The rule, fixed here:**
  1. the 107 real logs keep their sealed fold (= `cv_folds` over those 107, M: equal);
  2. SimScale rows of the **99** base logs already in the pool inherit that log's fold;
  3. the **1,011** other base logs get `safehead_data.cv_folds(<those 1,011 logs>, 5)`, the same function over the new logs only.
- **BUILD_ROUTE's `ss_index.py` implements exactly this** (M on the full index: 99 / 99 inherited folds equal; 1,011 / 1,011 equal to `cv_folds` over the
  new logs). No correction is needed.
- **Consequence:** a real token's out-of-fold model never trained on any row of its own log, real or synthetic.
- Union rows per fold: **5,368 / 6,311 / 5,066 / 5,019 / 5,996** (real 1,356 / 1,858 / 1,282 / 1,230 / 2,034 + SimScale 4,012 / 4,453 / 3,784 / 3,789 / 3,962).

### 2.3 SimScale rows only ever train
OOF, `cv5m`, CTRL-RED, CTRL-CV and every OOF stratum are computed on the **7,760 real tokens only**: `l2_train.py oof --index index_l2.csv` scores the SS
runs' fold models on the same tokens and folds as Level 2's OOF (CTRL-OOFREAL). No SimScale label is ever read by a selection or a bar.

### 2.4 Leak control
**CTRL-LEAK-SS:** no SimScale base log is a navtest log and no token is shared. M already: 0 of 1,110 base logs against 147 test logs
(`BUILD_ROUTE.md` §0). Re-run against the read's own 136 logs / 12,146 tokens. 0 tokens shared between the real pool and the SimScale rows (M).

### 2.5 OOF strata (MM decision 6; descriptive, never deciding)
Printed for every arm and for the paired SS - comparator OOF delta (M counts, `evidence/strata_inventory.txt`):

| stratum | real tokens | logs |
|---|---|---|
| in-sample for C1 | 6,937 | 96 |
| oos for C1 (P7 session reserve) | 823 | 11 |
| base log also has SimScale rows | 7,556 | 99 |
| base log has no SimScale rows | 204 | 8 |

- All 823 oos tokens are in shared logs. **The 204-token stratum is too small to carry any claim**; it is printed with its n and CI.
- SimScale rows: 1,419 in shared logs, 18,581 in new logs (93 %); 2,061 are oos for C1.
- Whether a SimScale scene is a synthetic view of a token that is itself in the real pool is **U** (`base_token` resolved for 0 scenes on the pod index).

### 2.6 EP label caveat
L2's §2 caveat stands for the real rows (`tr_ep` from a rebuilt metric cache, approximate). SimScale rows take EP from the metric-cache route (§7 d).
Every navtest number is read on the harness-exact table.

## 3. Recipe (Level 2 §3 and A1-A3, unchanged unless stated)
- **Trainable:** `score_q_mlp`, `score_dec`, `score_head`, initialised from C1 (`f09949e2…`). Everything else frozen. `visual_ctx` is computed by C1's
  frozen trunk on the fly from the **images and calibration only** (`l2_train.py:268-279`), detached.
- **Loss:** quality focal loss, gamma 2.0, on all six rows, each against its tracked value as a soft target (A1 §2.1), equal row weights, mean over the
  64 proposals and the batch. **No reweighting and no row mask for SimScale rows**: Level 2's card has none, so none is forced.
- **Optimiser:** AdamW (0.9, 0.999), weight decay 0.01, lr 5e-5, linear warmup 50 steps then constant, batch 8 tokens, **2,000 steps**, saved at
  **0 / 250 / 500 / 1000 / 2000**.
- **Numerics: setting (b)**, trunk fp32 / scorer fp32 / `--tf32 on` / calib table: the setting Level 2's CTRL-REPRO picked (register row "CONTROLS PASS
  under Amendment 3"). Fixed, no sweep. SS must train at Level 2's numerics or SS - L2 carries a second lever (the PREREG_LEVEL3 A1 §2 argument). The setting stays (b) on the pod even where a
  faster passing setting exists (PREREG_LEVEL3 A1 §2: no choice by speed). **Device (R5):** all training and OOF under this card runs on the shared pod
  A5000, and the comparator is trained there too (L2p, below), so SS - L2p carries no device lever. Per PREREG_LEVEL3 A1 §4: CTRL-REPRO at (b) must PASS on
  the pod, on the same 300 tokens and bar, before the first training step there; all units of one seed run on one device model (a resume onto another model
  is refused and the seed restarts); the device model is written into each arm's metadata and the verdict.
- **Matched optimiser steps (MM decision 3), and what that means on the union:**
  - 16,000 token visits over 27,760 rows = **0.58 epochs**: one seeded permutation, no row is seen twice.
  - Expected real-row visits **4,473** against Level 2's 16,000 (**28 %**; 2.06 -> 0.58 passes per real row). About **3,287 real rows (42 %) never
    reach the full-pool model.** About 5.8 of the 8 tokens in a batch are SimScale rows.
  - Matching Level 2's real-row exposure would need ~7,155 steps. That is named, not run (§9; R1 keeps matched steps and Level 2's uniform sampler).
- **Sampler:** Level 2's `batch_plan` unchanged (`l2_train.py:146`): epochs of a seeded permutation over the pool in canonical (log, token) order; a short
  tail is dropped. SimScale rows enter it as ordinary pool rows. Seed k is the same integer as L2_sk; the token order differs because n differs.
- **Arms:**
  - **SS_s0:** seed 0, the decision arm.
  - **SS_s1:** seed 1 (data order); this is R. **Trained only if SS_s0 is CV-eligible** (R7, PREREG_LEVEL3 A1 §3).
  - **L2p_s0 (R5, the comparator):** Level 2's exact recipe (§3) on `index_l2` alone (the 7,760 real rows, 107 logs, Level 2's folds), seed 0 and the same
    settings as SS_s0 (steps, lr, numerics (b), batch, save steps), trained **on the pod**. **L2p_red:** seed 0, Level 2's derangement over the real
    pool, trained with L2p_s0 as one pass, as Level 2's `s0red`; it serves L2p's CTRL-RED so that L2p's CV outcome is read by Level 2's rule.
  - **L2p_s1:** seed 1 on the real pool alone, trained only if SS_s0 is CV-eligible (R7) **and** comp is L2p (§4.2; with comp = C1 there is no trained
    comparator to pair).
  - **SS_red:** seed 0, every row's label set replaced by another row's through the Sattolo derangement with seed 20261127, **over all union rows**
    (real and SimScale label sets mix). CTRL-RED: must select step 0.
  - Shared passes as A1 §2.2: `--arms s0,red` (seed 0, one pass for SS and one for L2p) and `--arms s1` (seed 1, only under R7). Each arm has 5 fold
    models + 1 full-pool model on one trunk pass (CTRL-PASS).
  - **Seed-1 rule (R7):** SS_s0's OOF and `cv5m` are read first. If SS_s0 is NULL-CV, SS_s1 and L2p_s1 are **not trained**; their `cv_select` files read
    "NOT TRAINED (R7)". **No verdict changes**: NULL-CV of SS_s0 is outcome 2 with or without s1. F_SS and R exist only when s1 trained; they are read on
    navtest, which opens only for an eligible SS_s0, so they are never needed otherwise. L2p_s0 and L2p_red train regardless, because the comparator
    rule (§4.2) needs L2p's CV outcome.
- **Operational, as Level 2's relaunch:** `PYTORCH_NO_CUDA_MEMORY_CACHING=1` (no argv or code change); the pod's venv (U: path); a crashed run restarts
  from step 0 (A1 §2.7). The pod GPU protocol (§8) runs units of <= ~1 h and is resumable, which Level 2's "no resume" does not allow as written: see
  `REVISION_NOTES.md` (flagged, not resolved here; the A1 §4 device rule applies to any resume).
- **Comparator arms (R5):** L2p_s0 (L2p_red, L2p_s1) as defined above, **new** arms trained under this card on the pod. Level 2's own L2_s0 / L2_s1 (dev box)
  are reused, never retrained, and appear only in D_dev, F_L2 and CTRL-COMP.

## 4. Selection and read
### 4.1 `cv5m` (L2 §4.1, DATA-SCALE §4.3), unchanged, on the real tokens
- For each saved step s, every real token gets its out-of-fold pick (float32 argmax of agg32 on its own fold model's logits).
- OOF gain(s) = pooled OOF `tr_pdms`(s) - `tr_pdms`(0), x100, paired log-cluster bootstrap over the **107 real pool logs** (`p5c_read.Boot`, 10,000 draws,
  seed 20260927). The OOF guard on NC, DAC, TTC, EP and C must hold (none separated worse).
- A step is eligible iff CI-lo(gain) > 0 and the guard holds. The chosen step is the eligible step with the largest gain, ties to the earliest.
- **No eligible step => NULL-CV:** the arm IS C1, and navtest is not read for a decision.
- `cv_select_ss_{s0,s1,red}.json` are written before navtest is touched.
- **Descriptive beside it, never deciding:** the paired OOF delta SS_s0 - L2p_s0 on the same tokens (each at its chosen step; SS_s1 - L2p_s1 when both
  trained), REGRET-L2 on the SS_s0 and comparator OOF picks, and every stratum of §2.5. **The SS_s0 - L2p_s0 paired OOF table is printed before the navtest
  seam runs (R8) and never decides.** The CV gate itself stays against C1 (R8).

### 4.2 The comparator, fixed by L2p's own CV outcome (R5)
- The rule of Level 2's outcome is re-read on **L2p**, the device-matched arm, using L2p's own `cv5m` on the pod. Level 2's own CV outcome does not enter.
- **L2p_s0 NULL-CV** => comp_0 = comp_1 = **C1** (its banked pick).
- **Otherwise** comp_k = L2p_sk at the step its `cv_select` chose (C1 if that step is 0).
- Level 2's navtest read is **not** the comparator. It is read only for D_dev (§5), F_L2 and CTRL-COMP, and the navtest read waits for it only where
  D_dev takes its navtest form: if Level 2's read is not VALID when SS_s0 is CV-eligible, D_dev takes its pool form (§5) and says so. The SS navtest read
  never runs against an unread L2p comparator (L2p's scorers are scored in the same seam pass).

### 4.3 Navtest (only if SS_s0 is CV-eligible; this card's one look)
- As L2 §4.2 with A4: one seam pass of C1 at the planner's own precision on the 12,146 navtest tokens; CTRL-DET requires its 64 proposals equal to the banked
  seam bit for bit.
- In the same pass, on the same proposals and scoring context: C1's identity copy, the SS_s0 and SS_s1 full-pool scorers, and, when the comparator is
  L2p, the L2p_s0 (and L2p_s1) full-pool scorers at their chosen steps; and, for D_dev and CTRL-COMP, the L2_s0 and L2_s1 full-pool scorers of Level 2 at the
  steps its `cv_select` chose, when Level 2 has a navtest read.
- Pick = float32 argmax of agg32. PDMS by table lookup on the sha-pinned `full_C1_s{0,1}of2.jsonl`, then CTRL-T on the pinned harness.
- **Tier T1.** Paired log-cluster bootstrap over **136 logs, 10,000 draws, seed 20260927.**
- **Which variance each interval answers:** logs (the bootstrap); training (SS_s1, and the comparator's replicate gap F_L2, through F); device and nondeterminism (D_dev, through F); inference (zero:
  argmax, no sampling; CTRL-DET).
- **Snooping, disclosed:** navtest has been read for scorer levers on C1 by every row of L2 §0 and by Level 2's own read.

## 5. Bars and outcomes (Level 2 §5's numbers unchanged; the reference arm is the comparator)
Δk = PDMS(SS_sk) - PDMS(comp_k), paired, x100.
- **P1:** CI-lo(Δ0) > 0.
- **P2:** Δ0 >= 2·max(F, F_REFe), F_REFe = **0.1158**.
  - comp = C1: F = |PDMS(SS_s0) - PDMS(SS_s1)| (Level 2's form, verbatim).
  - comp = L2p (R3, R5): **F = max(F_SS, F_L2, D_dev)**, with
    - F_SS = |PDMS(SS_s0) - PDMS(SS_s1)|;
    - F_L2 = Level 2's dev-box replicate gap |PDMS(L2_s0) - PDMS(L2_s1)| as Level 2's read reports it (a trained comparator carries its own training
      variance, H-ESTIM-SEED-1);
    - **D_dev = |PDMS(L2p_s0) - PDMS(L2_s0)|, the device floor**, on navtest when both were read (L2p_s0 in the SS seam pass at its chosen step, L2_s0 from Level 2's
      read at its chosen step); **else** the OOF-PDMS analogue on the real pool (pooled OOF `tr_pdms` of L2p_s0 and of L2_s0, each at its chosen step, x100). The
      card states which form was used. D_dev is information about **device plus nondeterminism, not seeds**: same recipe, same seed, different device.
    - If L2_s0 or L2p_s0 chose step 0, its form of PDMS is C1's, as everywhere in §4.
- **G:** none of NC, DAC, TTC, EP and C on SS_s0 is separated worse than comp_0.
- **R:** Δ1 > 0, with no separated-adverse PDMS or sub-score of SS_s1 against comp_1: **SS_s1 vs L2p_s1** when comp is L2p, SS_s1 vs C1 when comp is C1.
  R, F_SS and the SS_s1 / L2p_s1 columns exist only when s1 was trained (R7, §3). When SS_s0 is NULL-CV, s1 is not trained, navtest is not read and the
  outcome is NULL-CV with no R, F or P2 to evaluate.
- **Families:** LONGITUDINAL, LATERAL, TACTICAL and **STRATEGIC in full**, SS_s0 against comp_0, by the A4 §3 binding set (every decidable LONGITUDINAL /
  LATERAL component; TACTICAL turn-active command-adherence delta; STRATEGIC `S_DEC` turn-active delta). Each with its CI and n, or a per-family reason.
  SS_s1 gets PDMS and every sub-score (what F and R need), as A4 §3.
- **T, TTC-shim separability (MM decision 5a):** REGRET-L2's decomposition applied to the two navtest picks.
  - For token i and pick k: b_i = the best-of-64 table PDMS; r_i(k) = b_i - pdms_i(k); c_i(k) = the first term in (nc, dac, ddc, ttc, ep, c) on which
    proposal k is worse than the best-of-64 proposal (PLAN_REFE_9455 §1.2, `raw/2026-11-26-refe-next/oracle_decomp.py`, the rule `regret_l2.py` implements).
  - D_ttc,i = r_i(comp_0)·[c_i(comp_0) = ttc] - r_i(SS_s0)·[c_i(SS_s0) = ttc]. The six D_t,i sum exactly to Δ0,i.
  - **T fires iff mean(D_ttc) > 0 AND CI-lo(mean(Δ0,i - D_ttc,i)) <= 0**, on the same bootstrap draws as Δ0. In words: once the TTC-charged part is
    removed, no separated gain is left.
  - The same decomposition on the pool OOF picks (`regret_l2.py` as it is) is printed beside it and feeds §9; it does not decide T. **T binds on navtest
    (R6).** The comparator in both forms is comp_0 (L2p_s0 at its chosen step, or C1).
- **D, deployed-read-out guard (adopted as written, R2):** when comp is a trained comparator (L2p_s0) but Level 2 did **not** ADOPT, the deployed read-out is
  still C1. ADOPT then also requires CI-lo(PDMS(SS_s0) - PDMS(C1)) > 0 and none of NC, DAC, TTC, EP, C separated worse against C1, read in the same pass.
  (Bar D is unchanged by R5; its reference remains C1. The case "Level 2 did ADOPT" is not touched: see `REVISION_NOTES.md`.)

**Outcomes, in precedence order; each names its next arm (§9):**
1. **INVALID:** a §6 control FAILs. Fix it under a dated amendment and re-read. No bar moves.
2. **NULL-CV:** no step is eligible for SS_s0. Navtest is not read.
3. **ADVERSE:** CI-hi(Δ0) < 0, or G fails. The verdict names each sub-score.
4. **NULL:** the CI of Δ0 contains 0.
5. **SEPARATED-SMALL:** P1 and G hold; P2 or R fails. Not adopted.
6. **NOT SEPARABLE FROM THE TTC SHIM:** P1, P2, G and R hold and T fires. Not adopted.
7. **ADOPT:** P1, P2, G, R, T clear, D (when it applies), CTRL-T PASS, and all four families present with none separated worse on a binding component.
   SS_s0 becomes C1's read-out (a SPEC amendment and a registry row, landed by the MM). Goal status vs 94.55.

⛔ Every outcome is reported as written. No bar, step grid, lr, pool, fold, comparator rule, device rule, F rule or T rule moves after a number is seen.

## 6. Controls (each can FAIL; any FAIL = INVALID)
**Level 2's controls, unchanged in bar, run on the SS runs:**
- **CTRL-REPRO** (L2 §6, A1-A3): at setting (b) with caches cleared, on the first 300 sorted **real** pool tokens. Bar: argmax-agg32 agreement >= 99 % and
  median max-|Δlogit| <= 0.01 against the cached logits. Re-run in the SS chain (about 10 GPU-min), because the SS gate patch changes the tree.
  **Run on the pod A5000, before that device's first training step (R5; PREREG_LEVEL3 A1 §4), and its device model recorded.** FAIL = INVALID.
- **CTRL-STEP0:** parameters exactly C1's, logits within 1e-5 (A1 §2.4); OOF gain(0) = 0 exactly.
- **CTRL-PASS:** A3 §2 form (deterministic algorithms, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `spread` fixture), on `index_ss`. The `l2_fold_leak` arm must turn it RED.
  The fixture's source mix (real / SimScale) is reported.
- **CTRL-FROZEN, ZG, CTRL-RED** (SS_red must choose step 0; its no-margin argmax is reported), **CTRL-MARGIN, CTRL-CV** (on `index_l2`, unchanged),
  **CTRL-INDEX, CTRL-DET, CTRL-T**, the A4 §3 identity control (C1's copy reproduces C1's banked pick on all 12,146 tokens).

**New, forced by the union pool or the comparator:**
- **CTRL-UNION:** the 7,760 real rows of `index_ss` are byte-identical to `index_l2.csv` (sha256 `55b07a8e…`); every SimScale row has `src = simscale`;
  no duplicate token. Deliberate regression: one changed real row turns it RED.
- **CTRL-FOLDMAP:** before OOF, each SS run's `built.json` `fold_of_log` equals §2.2's rule on every one of the 1,118 logs (107 real = sealed, 99 inherited,
  1,011 = `cv_folds` over the new logs). Regressions: a union-wide refold, and one SimScale row of a shared log in another fold, each turn it RED.
- **CTRL-REPRO-SS:** on the first 300 sorted SimScale tokens, the **training device's** on-the-fly `visual_ctx` + cached props through C1's `score_trajectories`
  must reproduce the **pod-dumped** logits by Level 2's bar (agreement >= 99 %, median max-|Δlogit| <= 0.01), at setting (b). No sweep: FAIL = INVALID.
  Under R5 the training device is the pod, the same device as the dump; the check is then a determinism check of the dump's own path and is re-read as
  such (see `REVISION_NOTES.md`).
  (The pod's own CTRL-REPRO at (b) read agreement 1.0, median 1.97e-3 against dev-box cached logits, I from `BUILD_ROUTE.md` §3.)
- **CTRL-LEAK-SS:** §2.4.
- **CTRL-LABEL-ID (route identity on the real pool; adopted with the drafter's bars, §7 d, R4):** the **425** real pool tokens (x150, 8 logs, 100 oos) whose
  OpenScene log is local are re-labelled through `ss_label.py` (12-frame slice, both shims, their cached C1 props converted to props8 by the bit-exact
  conversion) and compared with their cached `tr_*` in `index_l2`. Over the 27,200 proposals:
  - NC, DAC, DDC, C: |d| <= 1e-6 on >= 99.5 %;
  - EP: |d| <= 1e-3 on >= 99.5 % (the DB route's measured deviation is max 4.06e-4, D-REFE-WTRANSP-CACHE-1);
  - TTC flips: reported (expected 0.1-0.6 %, `BUILD_ROUTE.md` §2), not barred here (T and §9 handle TTC).
  - FAIL = INVALID; the next step is re-labelling the real pool by the metadata route under an amendment.
- **CTRL-OOFREAL:** the SS OOF `oof_meta.json` `tokens_sha256` equals Level 2's OOF `tokens_sha256` (the same 7,760 tokens in the same order).
- **CTRL-COMP (Level 2's scorers in the SS seam pass):** where D_dev takes its navtest form, the L2_s0 / L2_s1 full-pool scorers re-scored in the SS seam
  pass reproduce Level 2's banked navtest picks (`F:/l2_run/navtest/out/picks.npz`) on all 12,146 tokens, exactly. (U: the dev-box Level 2 scorers run in a
  pod seam pass on another device; "exactly" may not hold across devices: see `REVISION_NOTES.md`. If so, D_dev takes its pool form.)
- **CTRL-L2P:** L2p_s0's and L2p_red's `cv_select` are written before navtest is touched; CTRL-STEP0, CTRL-FROZEN, ZG, CTRL-RED, CTRL-PASS (`l2_fold_leak`
  arm), CTRL-MARGIN and CTRL-INDEX run on the L2p passes as on Level 2's, on `index_l2` (CTRL-UNION and CTRL-FOLDMAP do not apply to L2p).

**Launch gate (`PK/refe/launch_gate.py`, runner "l2", rules in `PK/refe/l2_gate.py`):**
- ⚠️ The MM brief names `stack/scripts/launch_gate.py`; it holds no Level 2 profile (`grep -c refe_l2` = 0). The REFe gate is the `PK/refe/` one.
- **The trainer runs on the pod under its own launch-gate profile (R5; owed build, listed in §8).** The pod is not covered by any `l2` profile.
- **New dicts `refe_ss_s0red`, `refe_ss_s1` and the L2p pair `refe_l2p_s0red`, `refe_l2p_s1`** (no existing profile's fingerprint moves), `card` = this card;
  each also binds the pod device model. Same `REGISTERED` levers as Level 2
  (`l2_gate.py:52-53`): steps 2000, lr 5e-05, warmup 50, wd 0.01, batch 8, gamma 2.0, save steps 0,250,500,1000,2000, red seed 20261127, C1's ckpt sha256.
- **Pinned, not free:** `--trunk-precision fp32 --scorer-precision fp32 --tf32 on --calib table`. Level 2 left them free-but-required
  (`l2_gate.py:51,54`) until CTRL-REPRO chose; SS inherits the choice.
- **Data flags bound by sha256:** `--index` = the sealed `index_ss.csv` (the L2p profiles: `index_l2.csv`, `55b07a8e…`); `--calib-table` = `calib_table_564.json`; `--ckpt` = C1.
- **What must change for the union:** G-DVB's fold check (`l2_gate.py:215-218`) and G-LIVE's `expected_ntok` fold map (`l2_gate.py:282-289`)
  both recompute folds as `cv_folds` over ALL index logs; on `index_ss` both would REFUSE §2.2's folds. For the SS profiles only, both use §2.2's rule.
  **This `l2_gate.py` fold-check change is an owed build (R5), listed in §8 with the pod-side profile.**
  G-DVB's pool count (`l2_gate.py:219`) reads the sealed union count.
- **Deliberate-regression arms:** `ss_fold_refold` (union-wide refold => G-DVB RED), `ss_fold_split` (one SimScale row of a shared log in another fold
  => RED), `ss_union_real_row_changed` (=> CTRL-UNION RED). G-LIVE as Level 2: every trainable group a finite non-zero gradient, the trunk exactly 0.0.
- **No trainer flag is needed:** the trainer reads `fold` from the index (`l2_common.py:187`); the sampler and the derangement take any n. If a flag is
  added anyway, it brings its G-DVB entry and a regression arm.
- No token is ever hand-written. The SS gate patch lands **after Level 2's chain finishes** (closure change; L2 §6, last bullet).

## 7. Disclosed deviations and their committed handling (MM decision 5, plus one found while drafting)
- **(a) TTC label shim.** SimScale scenes hold 4.0 s of future; NAVSIM's TTC look-ahead reads to 5.0 s, so the route extends tracks at constant velocity.
  On 44 real HC40 tokens it flips TTC on **10 of 2,816 proposals** (both directions, 5 / 5); nc, dac, ddc, c, ep are exact (M, `BUILD_ROUTE.md` §2).
  The flip rate on synthetic scenes is U (no 5 s truth exists). **Handling:** clause T (§5). T fires => outcome 6, no adoption, next arm SS_ttcmask.
- **(b) Yaw-rate substitute.** C1's ego slot 4 takes the pose heading difference, because `can_bus[15]` does not follow synthetic poses (corr 0.9947,
  rmse 0.0109 rad/s against the banked table on 264 real tokens; M, `BUILD_ROUTE.md` §3).
  - It changes **which 64 proposals C1 generated** for a SimScale scene. It does **not** enter the scorer's training input: `visual_ctx` is images and
    calibration only (`l2_train.py:273`), and the scorer reads proposals and `visual_ctx`. The labels score exactly the proposals that were dumped.
  - **Handling:** the fd-vs-canbus pick agreement on 200 scenes is reported in the verdict with its n. It does not gate.
- **(c) Same object.** SimScale labels score C1's own 64 proposals per scene, as the real pool's labels do. No pseudo-expert trajectory enters the pool.
- **(d) Label ROUTE differs (not in the MM's list; found while drafting).** The real pool's labels come from the **DB route**
  (`F:/safehead_cache/code/sh_label.py`; `FEASIBILITY_LEVEL2.md` §3, line 28). The SimScale labels come from the **OpenScene metadata / metric-cache
  route** (`ss_label.py`). Their identity control was run against HC40's metadata-route labels, never against the pool's DB-route labels.
  - M elsewhere (D-REFE-WTRANSP-CACHE-1, navtest human seam): the DB route differs from the metric-cache route on 17 / 60 tokens, max |d| EP 4.06e-4,
    PDMS 1.69e-4, binary terms unchanged. On 12,146 navtest tokens the DB route put 3,346 over 1e-6.
  - So the two halves of the union may differ in EP at the 1e-4 level. Whether any binary term differs on navtrain is U.
  - **Handling:** CTRL-LABEL-ID (§6).
- **(e) Synthetic pixels are the treatment, not a deviation.** The 4 jpgs are SimScale's renders of perturbed scenes.
- **(f) Dump device.** SimScale props and logits come from the pod A5000; Level 2's cached ones from an earlier dev-box dump. Proposals are fixed inputs, so
  labels match them exactly. CTRL-REPRO-SS checks the logit path. Under R5 the SS and L2p training device is the pod, the same device as this dump; the
  L2p comparator reads Level 2's cached (dev-box) logits at CTRL-REPRO, and D_dev measures the resulting device difference.

## 8. Compute: where each step runs (R5: all training and OOF on the shared pod A5000)
**Pod GPU protocol (named, R5):** every GPU job takes `flock /workspace/locks/gpu.lock`; it **yields to `PRIORITY_refcv9` and to any running compute
app**; work is cut into **units of <= ~1 h** and is **resumable** at a unit boundary (same device model only, PREREG_LEVEL3 A1 §4). The pod's queue (I, MM
brief): Level 3 seed 0 runs there until ~2026-12-07/08; SS and L2p units go **after it, or interleaved under this protocol** (the MM's call; Level 3's
card is not changed by this one). No SS or L2p unit starts before its labels are sealed (row 3 waits for Level 2's chain), so the first usable pod slot
is set by that, not by Level 3.

| # | step | where | cost | state |
|---|---|---|---|---|
| 1 | C1 dump, 20,000 scenes (`ss_dump.py`, setting b) | pod A5000, pod GPU protocol | 2.8-5.6 GPU-h (E, `BUILD_ROUTE.md` §3) | RUNNING (I, MM brief) |
| 2 | copy props8 parts (123 MB), meta pkls (3.1 GB) to the dev box | pod -> dev box | 3.2 GB | after 1 |
| 3 | labels, `ss_label.py props`, 2 workers | dev box CPU, after Level 2's chain ends | 26-29 CPU-h, 13-15 h wall (E) | not started |
| 4 | CTRL-LABEL-ID, 425 real tokens | dev box CPU | ~35 CPU-min (E, 425 x 4.7-5.3 s) | before sealing |
| 5 | `ss_merge.py`, union index, seal, CTRL-UNION / FOLDMAP / LEAK-SS; then `index_ss` (props, logits, labels) and `index_l2` to the pod | CPU, then dev box -> pod | minutes; the copy's size is U | after 3 |
| 6 | **(removed by R5)** the SimScale frames stay on the pod (the real pool's frames are there too, I from the MM brief: U for the paths the index carries) | - | no 23 GB copy | - |
| 7 | SS + L2p gate profiles: `l2_gate.py` fold-check change, `refe_ss_s0red`, `refe_ss_s1`, `refe_l2p_s0red`, `refe_l2p_s1`, **pod launch-gate profile** | dev box, then shipped to the pod | ~1-2 h (E) | after Level 2's chain |
| 8 | CTRL-REPRO (300 real tokens, at (b), on the pod), CTRL-REPRO-SS, CTRL-PASS | pod GPU, flock | ~0.5 GPU-h (E) | after 7 |
| 9 | train SS `--arms s0,red` | pod A5000, flock, units <= ~1 h | **5.7-10.4 h (E)**: Level 2's 2,000 x 18.7 s/step = 10.4 h on the 4060 (M, Level 2 s0red) x 0.55-1.0 (E, A5000 / 4060 fp32 throughput; **factor unmeasured**) | after 8 |
| 9b | train L2p `--arms s0,red` (12 models, as row 9) | same | **5.7-10.4 h (E)**, same scaling | after 8, any order with 9 |
| 10 | OOF SS and L2p (7,760 real tokens, all saved steps), then `cv5m` and the §4.1 gates | pod GPU, then CPU | Level 2's ~4-5 h (E) x 0.55-1.0 per card = **2.2-5 h each (E)** | after 9 / 9b |
| 11 | **only if SS_s0 is CV-eligible (R7):** train SS `--arms s1` and L2p `--arms s1` (the latter only if comp is L2p) | same | **5.1-9.3 h each (E)**: the dev box's ~9.3 h (E: trunk 14.8 s + 6 scorers ~1.9 s per step) x 0.55-1.0 | after 10 |
| 12 | OOF of the s1 runs | same | folded into row 10's estimate per card (E, **unverified**) | after 11 |
| 13 | navtest seam, if SS_s0 is eligible | **device U**: dev box GPU ~5 h (A4 §4: banked C1 seam 4.9 h, M) or the pod | ~5 h dev box; pod time not estimated | after 12 |
| 14 | harness, pass-1, families, T | dev box CPU | 2-3 h wall (E) | after 13 |

- **Total ESTIMATED pod GPU-h** (rows 8-12; not measured, the 0.55-1.0 factor is an assumption to be replaced by a ~20-step pod smoke before the first unit):
  **~16-32 pod GPU-h if SS_s0 is NULL-CV (no s1)**, **~27-50 with s1**. Plus the pod dump (row 1), the 26-29 CPU-h of labels, and row 13 (~5 h on the
  dev box). No download beyond the pilot already pulled; no frame copy to the dev box.
- **Owed builds before the pod training:** (a) the **pod launch-gate profile** for the trainer, so that the trainer runs there under its own gate (R5),
  together with (b) the **`l2_gate.py` fold-check change** (G-DVB `l2_gate.py:215-218`, G-LIVE `l2_gate.py:282-289`, pool count `:219`, §6) and the four
  profile dicts. Neither exists.
- **Owed builds before the navtest read:** (i) the navtest read parameterised for `ss` arm names, with the L2p and Level 2 scorers in the pass (CTRL-COMP);
  (ii) the family reader with a comparator other than C1; (iii) a navtest input mode for `regret_l2.py` (T), tested with Σ_t D_t = Δ exactly and a
  pick-against-itself zero. If (iii) is not built and tested, T cannot be read and ADOPT is withheld.
- **Disk blocker (M, `df` at 22:15Z), narrowed by R5:** free C: 12 GB, E: 3.9 GB, F: 21 GB (F: keeps a 20 GB floor for pinned runs). The 23 GB frame copy
  (the old row 6) is **removed**. The dev box still holds the labels' inputs (row 2: 3.2 GB; the label work dir), which fit on C:; a `du` on the pod settles
  the frames' real size (`BUILD_ROUTE.md` §4 says "frames 3.9 GB", the register 23 GB) and that the pod has room for the training outputs (5 fold + 1 full
  model per arm at 5 saved steps, for 4 passes), which is **U** and must be checked with a real `dd` write test, never `df`.

## 9. Named next arms (Rule Zero; specified now, none computed under this card)
| outcome | next arm | trigger, read from this card's own evidence |
|---|---|---|
| ADOPT | **PI decision on option B**: the full `pdm_v1.0-0` round, 65,026 scenes, **613 GB** egress (`FEASIBILITY_SIMSCALE.md` row B), with this recipe | ADOPT |
| ADOPT | **Planner fine-tune on the union** (proposals regenerated by C1's planner; a different system, its own card, as PREREG_LEVEL3 §8.3) | ADOPT |
| NOT SEPARABLE FROM THE TTC SHIM | **SS_ttcmask**: this recipe with the qfl TTC row weighted 0 on SimScale rows only; one new trainer flag with its G-DVB entry and regression arm; same comparator, same bars; ~20 dev-box GPU-h | T fires |
| SEPARATED-SMALL | **SS_s2**, by these bars | L2 §5 outcome 5's form |
| INVALID | fix under a dated amendment, re-read | a control FAILs |

**NULL-CV, NULL or ADVERSE: the first rule that matches decides.** ⛔ "More data" is never the answer on a fail.
1. **Dilution.** SS_s0's OOF point gain is largest at step 2000 (the table still rising) => **SS-SCHEDULE**: matched real-row exposure, ~7,155 steps, the
   same saved-step fractions; ~37 h for s0red on the 4060 (E). This is L2 §8.3 in the union's units.
2. **TTC.** Pool REGRET-L2: SS_s0's TTC-charged regret is separated worse than the comparator's (D_ttc CI-hi < 0, log-cluster over 107 logs) => **SS_ttcmask**.
3. **Shift.** SS_s0 was CV-eligible and navtest is NULL or ADVERSE => the navtrain -> navtest shift is the defect (L2 §5 outcome 3) => **DATA-L2**
   (L2 §8.1, a navtest-like pool; a PI download decision).
4. **Remaining regret.** REGRET-L2 on the SS_s0 pick at its chosen step (C1's cached pick if NULL-CV):
   - EP share >= 25 % => **EP-HEAD-L2** on the union pool (the lever and threshold of PREREG_L3SH_L2 §5; its own card, a GPU decision);
   - EP share < 25 % => the remaining regret is safety-dominated and this data lever does not reach it. The safety terms go to the new-information levers
     (VAGT-TRK / D7 / H-VAGT-FCAST-1), as L2 §5 outcome 2. The SimScale line closes at this dose; option B is not requested.
   - Reference only (M, in-sample for C1, `PK/raw/2026-12-04-regretl2/out/regret_C1_pool.json`): C1's own pool EP share 0.435 [0.388, 0.490].

If both this card and Level 3 ADOPT, the choice between them is a separate card (as PREREG_LEVEL3 §5.7 settles L2 vs L3).

## 10. Registration
At freezing, the MM adds to `Project Steering/GOALS_AND_CLAIMS.md`, in the same commit as the frozen card and its sha256:

> **H-REFE-SSPOOL-1 (CARD FROZEN)** | With C1's trunk frozen, does Level 2's scorer recipe (per-term qfl on tracked labels, 2,000 steps, cv5m on the real
> tokens) trained on the union pool (7,760 real + the SimScale pilot's 20,000 C1-labelled scenes) beat the same recipe on the real pool alone, trained on
> the same pod device (L2p_s0 at its CV step, or C1 if L2p_s0 is NULL-CV), on navtest T1 PDMS? | HYPOTHESIS, low prior. Bars = Level 2's (P1,
> P2 = 2 max(F, 0.1158) with F = max(F_SS, F_L2, D_dev) when comp = L2p, G, R, four families) + T (TTC-shim separability, on navtest) + D (deployed
> read-out). Seed 1 trains only if SS_s0 is CV-eligible. Folds: real sealed, 99 shared logs inherit, 1,011 new by cv_folds. Written before any
> SimScale label, SS or L2p training number, or Level 2 OOF / CV / navtest number. | OPEN (frozen; training on the shared pod A5000 after Level 3 seed 0
> (~2026-12-07/08) or interleaved under the pod GPU protocol; labels after Level 2's chain; owed: pod launch-gate profile + `l2_gate.py` fold-check change).

## MM rulings (2026-12-04)
The drafter's eight objections, each ruled by the MM and applied above.
- **R1 (matched steps):** matched optimiser steps and Level 2's uniform sampler stay; §9 rule 1 (the dilution arm, ~7,155 steps) stays as written. A fail is then
  routed by a named arm, not left ambiguous.
- **R2 (bar D):** adopted as written; ADOPT never installs a read-out separated-worse than the deployed C1.
- **R3 (F):** F includes the trained comparator's floor, extended by R5's device floor: F = max(F_SS, F_L2, D_dev), because both sides are now trained.
- **R4 (CTRL-LABEL-ID):** adopted with the drafter's bars (exact on >= 99.5 % per binary term; EP |d| <= 1e-3 on >= 99.5 %; TTC reported, not barred), because
  the pool's labels and SimScale's come from different routes.
- **R5 (device):** all training on the shared pod A5000 (the frames are there; the dev box cannot hold 23 GB); the comparator is the new device-matched L2p_s0
  (Level 2's recipe on the real pool alone, SS_s0's seed and settings), §4.2 is re-read on L2p's own CV outcome, D_dev = |PDMS(L2p_s0) - PDMS(L2_s0)|, and the
  trainer runs on the pod under its own launch-gate profile (owed build, §8), so SS - L2p carries no device lever.
- **R6 (T):** binds on navtest as drafted, because the gain under test is the navtest gain; the pool form is printed beside it.
- **R7 (seed 1):** SS_s1 and L2p_s1 train only if SS_s0 is CV-eligible (PREREG_LEVEL3 A1 §3); no verdict changes when they are not trained.
- **R8 (CV gate):** the gate stays against C1 (mirrored); the paired OOF table SS_s0 - L2p_s0 is printed before the navtest seam runs, descriptive and never deciding.

## MM resolutions of REVISION_NOTES (2026-12-04, before freezing; binding)
- **Q1 resume vs Level 2 A1 §2.7 (no resume):** pod runs may yield and resume ONLY if a pod resume-identity check passes first: N steps straight vs N/2 + checkpoint + resume + N/2, same seed, every trainable tensor and the step-N loss bit-identical (the form Level 3 used on this pod). A FAIL means each run must hold the GPU from step 0 to its end with no yield (a scheduling cost, not a design change). The check is part of the pod launch-gate profile (§8 owed build).
- **Q2 L2p_red:** confirmed. L2p mirrors Level 2's run structure exactly, its RED arm included, so L2p gets its own CTRL-RED and its own CV outcome by Level 2's rule.
- **Q3:** confirmed. L2p_s1 is trained only if SS_s0 is CV-eligible AND the comparator is L2p (not C1).
- **Q4 bar D when Level 2 ADOPTED:** D reads against the read-out DEPLOYED at the time of this card's navtest read: C1, or L2_s0 if Level 2 adopted it. ADOPT then also needs CI-lo(PDMS(SS_s0) - PDMS(deployed)) > 0 and no NC, DAC, TTC, EP or C separated worse against the deployed read-out.
- **Q5 devices of the navtest seam and of CTRL-COMP:** SS_s0 and L2p_s0 are read on the SAME device as each other: the pod if the navtest frames are there when the seam runs, otherwise both on the dev box. "Exact pick" controls bind only to a recomputation on the device that produced the picks; any cross-device recomputation is judged by CTRL-REPRO's bars (pick agreement >= 99 %, median max|dlogit| <= 0.01), never by exactness.
- **Q6:** confirmed. CTRL-REPRO-SS is read as a determinism check on the pod.
- **Q7 index binding with pod paths:** the pod index is sealed by its own sha256, and a check in the form of Level 3's `pre_check.py` must pass before step 0: every row equals the dev-box index row for row except the frame-path root, and every frame file exists. Both shas are recorded.
- **Q8 F with a pod replicate:** F = max(F_SS, F_L2, F_L2p, D_dev), where F_L2p = |PDMS(L2p_s0) - PDMS(L2p_s1)| enters only when L2p_s1 was trained and read.
- **Q9 facts (MEASURED by the MM 2026-12-04):** pod python `/workspace/refe/venv/bin/python` (Level 3's chain); SimScale frames on the pod = **23 GB** (`du -sh /workspace/refe/simscale/img`; the 3.9 GB figure was a sample); pod free disk ~297 GB after the pull (500 GB overlay, 178 GB used before it, +26 GB).

## Deliverable manifest
| artifact | where | copies |
|---|---|---|
| this card | `E:/Projects/TanitAD-artifacts/simscale/card/PREREG_SSPOOL.md` (the pre-ruling draft stays as `PREREG_SSPOOL_DRAFT.md`) | ONE (not staged, per the brief) |
| revision notes | `E:/Projects/TanitAD-artifacts/simscale/card/REVISION_NOTES.md` | ONE |
| change table | `E:/Projects/TanitAD-artifacts/simscale/card/CHANGES_VS_LEVEL2.md` | ONE |
| inventory script + output (folds, strata, CTRL-LABEL-ID population, state checks) | `E:/Projects/TanitAD-artifacts/simscale/card/evidence/strata_inventory.{py,txt}` | ONE; re-creatable from the two sha-pinned indexes |
| drafter scratch (left in place: the brief forbids deletes there) | `C:/Users/Admin/AppData/Local/Temp/claude/4ac3a056b343bb35/e07efd49-d158-4484-85f3-d8888196bc46/scratchpad/` `sspool_gc.md` (5.9 MB register export), `sspool_index_l2.csv`, `sspool_br_remote.md`, `sspool_strata.py` | re-creatable from git; the MM may delete |

Nothing was staged, committed, pushed or deleted. No GPU was used. Reads only, except the files above. (Drafter's note on the scratch row: the revising agent
neither used nor deleted that scratch.)
