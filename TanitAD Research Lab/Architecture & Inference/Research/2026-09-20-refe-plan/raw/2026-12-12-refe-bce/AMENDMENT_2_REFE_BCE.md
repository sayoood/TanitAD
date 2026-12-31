# AMENDMENT 2 to PREREG_REFE_BCE (H-REFE-BCE-1): the two follow-up arms, committed before the first BCE number

Written by the REFe Master Mind on 2026-12-13, while L2_BCE (AMENDMENT 1) holds its launch token and has not started training. No number of any BCE arm exists. Frozen by the sha256 beside this file. Nothing in the card or in AMENDMENT 1 changes; this file only names what runs next.

## Why the noise scale is the next suspect
The refits differ from C1's own recipe in more than the loss.

| | C1 (P5-C) and SFT-C | every refit (SAFE-HEAD to SSPOOL), L2_BCE |
|---|---|---|
| loss on the score rows | BCE | focal gamma 2; L2_BCE: BCE |
| rows per update | 256 (batch 4 x accum 64) | 8 |
| learning rate | 5e-5, cosine to 0 | 5e-5, constant after a 50-step warm-up |

MEASURED (T1, NAVSIM v1.1, 12,146 tokens, `D-REFE-C1DOSE-PRIOR-1`): SFT-C, which is C1 plus 1,000 updates of its own recipe, reads +0.1167 [-0.0773, +0.3160] against C1. So further training does not hurt C1 by itself. SFT-C also trains the trunk and the generator on far more scenes, so this comparison does not isolate the noise scale. That is the reason for an arm.

## Arms
Each is L2_BCE with the named flags changed (`--out` also differs). Same trainer, sealed index, C1, precision (b), GPU.

| arm | profile | changed | comparator |
|---|---|---|---|
| L2_BCE_S1 | `refe_l2bce_s1` | `--seed 1 --arms s1` | Level 2 s1 (gamma 2), and L2_BCE s0 for the seed floor |
| L2_BCE_LR (s0, red) | `refe_l2bcelr_s0red` | `--lr 5e-06` (from 5e-05) | L2_BCE s0 |

Why 5e-6: under Adam, the learning rate that keeps the update noise constant scales with the square root of the batch. From 256 rows to 8 rows that is 5e-5 x sqrt(8/256) = 8.8e-6 at C1's peak, and 4.4e-6 averaged over its cosine. 5e-6 lies in that range. The rule is a HYPOTHESIS here, not a measurement on this model. One value, no sweep. Batch 256 itself would cost about 32 times the training hours on this GPU.

## Triggers
1. Outcome 1 (an L2_BCE step is `cv5m`-eligible): the navtest read opens as the card says, and L2_BCE_S1 is trained. L2_BCE_LR does not run before that read.
2. Outcome 3 (gain at step 2000 at or below -0.5): L2_BCE_LR runs.
3. Outcome 2: L2_BCE_LR runs only if L2_BCE is still separated worse than C1 at step 2000 (CI-hi < 0). The card's reading of outcome 2, including "the next lever is the proposal set", is unchanged.

## Reads of L2_BCE_LR
Same estimator as the card (T0, out-of-fold navtrain, 107 logs, `cv5m`, paired log-cluster bootstrap, 10,000 draws, seed 20260927). Same controls; any failure = INVALID. One training seed: the interval answers another draw of logs, not another training run.

- **A.** A step is `cv5m`-eligible: the card's outcome 1 applies to this arm, and its seed 1 is trained before any ADOPT.
- **B.** Not eligible, gain at step 2000 above -0.5, and LR minus L2_BCE at step 2000 has CI-lo > 0 and a point of at least 0.4 (the seed floor of AMENDMENT 1): STEP SIZE CONFIRMED as a further cause. The scorer is then at C1's level on these labels and proposals, and the next lever is outside the scorer.
- **C.** Gain at step 2000 at or below -0.5: the step size is NOT sufficient. The remaining differences are the frozen trunk, the pool (7,760 tokens) and the tracked label source. The next arm is chosen among them under its own card.
- **D.** Anything else: no step-size effect shown.

A lower rate also moves the weights less, so a reading near 0 can mean "stayed at C1" and not "learned". The read therefore reports the switch rate against C1 at every step. A switch rate below 0.10 at step 2000 is reported as "did not move", and B may then not be claimed.

The L2_BCE_S1 read: the card's ADOPT rule, unchanged.

## Cost (ESTIMATED from Level 2 on this GPU)
L2_BCE_LR: 11.3 h training, up to 5.5 h scoring. L2_BCE_S1: about the same or less. Dev box only, no download, no spend.
