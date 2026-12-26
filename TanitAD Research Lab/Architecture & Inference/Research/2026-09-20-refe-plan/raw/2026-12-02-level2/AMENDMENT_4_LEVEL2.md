# PREREG_LEVEL2 AMENDMENT 4: the navtest read stage's precision, code and definitions (MM, 2026-12-03 ~11:47Z)

- **Made before any Level 2 number under Amendment 3.** The repaired chain A (CTRL-REPRO, then CTRL-PASS) started at 11:46Z in the v8proof gap;
  the MM has not read any of its output. No training, OOF, CV or navtest number exists. The only Level 2 numbers that exist are the two
  Amendment 2 control readings (INVALID, banked).
- **No bar moves.** P1, P2 (2 x max(F, 0.1158)), G, R, the outcome precedence of sec 5, the cv5m rule of sec 4.1, every control of sec 6, the
  estimator (paired log-cluster bootstrap over 136 navtest logs, 10,000 draws, seed 20260927) and tier T1 are unchanged.
- **Why now:** the sec 4.2 read stage was owed (Amendment 1 sec 6) and has been built (`level2/navtest/`, 15 tests, two mutations RED, DRY on a
  20-token fixture). Building it exposed one contradiction inside the frozen texts and four undefined terms. They are settled here, before any
  number can inform them.

## 1. The navtest seam runs at the planner's own precision (resolves sec 4.2 vs Amendment 1 sec 2.2)

Sec 4.2 requires C1's forward to regenerate its 64 proposals **bit for bit** against the banked seam (CTRL-DET). That is possible only at the
planner's own numerics: fp32, torch default flags, never autocast (MEASURED: an independent later ENS1 pass reproduced the banked C1 proposals and
logits with max |diff| 0.0). Amendment 1 sec 2.2 says the picked setting is used "for training, OOF and navtest alike"; when the picked setting is
not the planner's own, the two texts cannot both hold.

**Rule:** the navtest seam runs the planner's own forward; the L2 scorers read that pass's scoring context; the scorer head runs at the picked
scorer precision (fp32 in all four settings of Amendment 2). Training and OOF keep the picked setting.

**Why admissible:** CTRL-REPRO's target is the planner route's cached logits. A setting that PASSes it is certified, by the card's own fidelity bar
(agreement >= 99 %, median max-|dlogit| <= 0.01), to reproduce the planner's scoring input. So the training input and the navtest input are
equivalent within the bar the card already accepted. The read records both the picked setting and the seam's TF32 flags.

## 2. Seam code

The planner runs from the ENS / C1r read tip (`F:/TanitAD_p5cread_tip`), the code family that produced the banked seam
`data/refe_navtest/seams/stage2_p5c_c1.{npz,proposals.npz}` (sha256 8df306ff...9995 / b258e50a...5007). The L2 scorer weights come from chain B's
runs at the step each arm's `cv_select` chose. CTRL-DET is the arbiter of planner equivalence; a DET FAIL is INVALID.

## 3. Definitions the card left open

- **Judged route:** table lookup at the pick on the sha-pinned `full_C1_s{0,1}of2.jsonl` (sec 4.2). CTRL-T(c) requires the pinned harness CSV to
  equal the table at the pick (<= 1e-6) for C1, L2_s0 and L2_s1; any mismatch is INVALID. The CSV delta is printed beside it, descriptive.
- **Identity control:** C1's own scorer, run in the same pass, must reproduce C1's banked pick on all 12,146 tokens (binding). Logit agreement
  within 1e-5 is reported, informational.
- **Binding component (sec 5, outcome 6):** the set used by the D7 final reader (`vagt/joint/D7FINAL_REPORT.md`): every LONGITUDINAL and LATERAL
  component with a decidable polarity (`p5c_read.entry_adverse`, executed_tracked); TACTICAL turn-active command-adherence accuracy delta;
  STRATEGIC `S_DEC` turn-active accuracy delta (STRATEGIC in full, PI 2026-11-16).
- **Families scope:** the four families, pass-1 and CTRL-T(b) are computed for L2_s0 vs C1 (the arm ADOPT is decided on). L2_s1 gets PDMS and
  every sub-score (what F and R need).

## 4. Compute note (not a bar)

The banked C1 seam took 17,658 s = 4.9 GPU-h (MEASURED, `stage2_p5c_c1.report.json`); the card's ~3.5 GPU-h for the navtest seam is ESTIMATED low.
Plan 5 GPU-h.
