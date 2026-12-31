# PREREG: LOSSPROBE (REFe MM, 2026-12-12), written before any number of this probe exists

**Question.** Every scorer refit of C1 (SAFE-HEAD, EP-HEAD, DATA-SCALE, Level 2, Level 3, SSPOOL) used the quality-focal loss with gamma 2. C1's own scorer was trained with plain BCE (`refe/train.py:1882, 1918, 1980`; `train.py` has no focal loss). Is the loss the cause of the refits' PDMS fall (EP down, NC / TTC up)?

**What it is.** An offline CPU diagnostic on cached scorer features. No arm, no checkpoint, no adoption, no navtest. T0: out-of-fold PDMS on tracked navtrain labels. A positive result opens a gated arm under its own card; it is never adopted from here.

**Data.** The DATA-SCALE cache: 185 navtrain logs, 11,813 tokens, 64 proposals each, features `s` [64,256] = the exact input of `score_head` (F:/safehead_cache, read-only). Packed as float16 (s_f16.npy sha256 b14a406d..., lab.npz eab4749c...) and fitted on the A5000 pod's CPU, because the dev box has under 1 GB of commit memory left. C-REP covers the float16 rounding.

**Recipe (DATA-SCALE's, unchanged except the loss).** `score_head` linear read-out, init C1, Adam lr 3e-4 (no weight decay), batch 32 tokens, 2,000 steps, seed 0; 5 folds (sorted log name, index mod 5); read at 250 / 500 / 1000 / 2000. Estimator: paired log-cluster bootstrap, 10,000 draws, seed 20260927.

| arm | rows trained | loss |
|---|---|---|
| SH-g2 | NC DAC TTC DDC | focal gamma 2 (the banked `dsh_s0`) |
| SH-g0 | same | BCE (gamma 0) |
| ALL-g2 | NC DAC EP TTC DDC | focal gamma 2 |
| ALL-g0 | same | BCE |
| ALL-lw | same | BCE + listwise: minus the mean over tokens of sum_k softmax(agg / 0.05)_k x tr_pdms_k (weight 1; one setting, no sweep) |
| RED-g0, RED-lw | as ALL-g0, ALL-lw | label rows permuted across training tokens (seed 20261127) |

**Controls (any failure = INVALID, nothing is read).**
- C-ID: step 0 equals C1's cached pick on every token (gain exactly 0).
- C-REP: SH-g2 reproduces the banked `dsh_s0` OOF PDMS at 250 / 500 / 1000 / 2000 (93.2301 / 93.1080 / 93.2012 / 93.3258) within 0.05.
- C-RED: no RED arm is `cv5m`-eligible at any step.

**Committed outcomes.**
- **LOSS CONFIRMED:** at step 2000, SH-g0 minus SH-g2 has CI-lo > 0 AND SH-g0's gain vs C1 is above -0.5. Consequence: the six refit NULLs were confounded by the loss. They say nothing about data or trunk adaptation. The next arm is Level 2's recipe with gamma 0, one changed flag.
- **LOSS PARTIAL:** CI-lo > 0 but SH-g0 at or below -0.5. The loss is one cause among others.
- **LOSS REFUTED:** the CI of SH-g0 minus SH-g2 includes 0 or is below it. The fall comes from something else (labels, or C1 fitted to these logs).
- **POSITIVE LEVER (separate bar):** an arm is `cv5m`-eligible at some step > 0 (gain CI-lo > 0 and no guarded sub-score separated worse). It opens a card; it decides nothing.
