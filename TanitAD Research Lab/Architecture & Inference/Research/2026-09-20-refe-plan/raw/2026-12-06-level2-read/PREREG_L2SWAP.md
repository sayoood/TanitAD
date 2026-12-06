# PREREG_L2SWAP: does Level 2's SAFETY read-out carry a gain once its EP read-out is replaced by C1's? (H-REFE-L2SWAP-1)

MM, 2026-12-06 ~04:00Z. Written and sha256-sealed BEFORE any hybrid number is computed. CPU only, zero GPU, no navtest token is read.

## 0. What the MM has seen (disclosure)
- Level 2 (PREREG_LEVEL2, H-REFE-LEVEL2-1) read **NULL-CV** on 2026-12-06 03:41Z (`F:/l2_run/cv_select_{s0,s1,red}.json`): every trained step of s0 and s1 is
  separated WORSE than step 0 on OOF PDMS (s0 −2.68 … −3.62; s1 −2.70 … −4.01). Controls PASS (CTRL-STEP0 agreement 1.000, CTRL-CV, CTRL-RED chose 0).
- The sub-scores move in opposite directions: NC +0.17 … +0.25 and TTC +0.50 … +0.86 (several separated BETTER); EP −7.1 … −10.1 (separated WORSE); switch rate vs C1 0.87 … 0.90.
- The MM has NOT computed any hybrid, any single-row swap, or any per-row attribution. The hypothesis below comes from the sign pattern above only.

## 1. Question
Level 2 retrained all five trainable rows (NC, DAC, EP, TTC, DDC). Is the EP loss carried by its **EP row** (a mis-trained progress read-out), so that the
safety rows alone, on top of C1's own EP / C / DDC logits, produce an OOF gain that clears the same `cv5m` rule?

## 2. Arm (one confirmatory arm; every value fixed now)
- **HYB-SAFE:** logits = L2 arm logits on rows **0, 1, 3** (NC, DAC, TTC); C1's logits (the same arm's on-the-fly step-0 OOF table, `oof_<arm>_step00000.npy`,
  CTRL-STEP0-verified equal to C1's cache) on rows **2, 4, 5** (EP, C, DDC).  Pick = `safehead_data.select` (float32 agg32 argmax), unchanged.
- Steps {250, 500, 1000, 2000}; arms s0 (deciding), s1 (replicate), red (control).  Pool, folds, labels, estimator: `l2_cv.cv_select_from_oof`, IMPORTED unchanged
  (paired log-cluster bootstrap, 10,000 draws, seed 20260927; guard NC/DAC/TTC/EP/C).

## 3. Bars and outcomes (Level 2's section 5, unchanged)
- **P1 (cv5m):** some step of HYB-SAFE s0 is eligible (CI-lo(gain) > 0 and no guarded sub-score separated worse); chosen = largest gain, ties earliest.
- **P2:** gain_s0(chosen) ≥ 2·max(F, 0.1158), F = |gain_s0(chosen) − gain_s1(chosen)|.
- **R:** HYB-SAFE s1 at the chosen step: gain point > 0 and no guarded sub-score separated worse.
- Outcomes, in precedence order:
  1. **INVALID:** a control in section 4 FAILs.
  2. **NULL-CV:** P1 fails. Level 2's safety rows carry no OOF gain on C1's EP either; the frozen-trunk scorer line stays exhausted (Level 2 section 5.2).
  3. **SEPARATED-SMALL:** P1 holds, P2 or R fails. Not a candidate.
  4. **CANDIDATE:** P1, P2, R. The hybrid earns a **navtest read under its own one-look card** (not computed under this card; OOF is NOT navtest).

## 4. Controls (each can FAIL)
- **CTRL-ALL:** rows {0,1,2,3,4,5} from L2 must reproduce the recorded `cv_select_<arm>.json` per-step `gain` points to 1e-9 (the harness is Level 2's).
- **CTRL-NONE:** rows {} from L2 (all C1) must give picks equal to `select(C1 step-0 logits)` on ≥ 99 % of tokens and gain |point| ≤ 0.02 at every step.
- **CTRL-RED:** HYB-SAFE red must choose step 0.

## 5. Exploratory (DESCRIPTIVE ONLY, never deciding, never promoted without its own card)
- Single-row swaps (one of rows 0, 1, 2, 3, 5 from L2, the rest C1) and the complement HYB-EP (row 2 only), per step, s0 and s1: gain point and CI, EP and safety-miss rate.

⛔ No row set, step grid, arm or bar moves after a number is seen.
