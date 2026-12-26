# PREREG: does O's read h hold the speed gap when O sees T's own code? (CPU probe, MM, 2026-12-14)

Frozen before any recorded h. It follows PREREG_CODECARRY and uses the same replays (`<arm>_h.npz`, recorded beside the registered conditions). It changes no other name.

## Question
The along head is a small MLP on h. If the head's training skill rests on the true code, the next arm would supervise it only where O reads T's own code. That can only work
if h, under T's own code, holds the gap on clips the probe was not fitted on.

## Data and fit (`hprobe.py`, numpy only)
First scored call of each aged window, arms BS and BS4, seeds 0 and 1, all windows (1,271, 141 episodes). Target y = dv_tgt = logged speed minus own speed at NOW.
* Ten outer folds by EPISODE (rng 0). Inside each training part, the ridge strength and, for the RBF form, the width are chosen by five inner folds by episode. Nothing is tuned on scored rows.
* Two forms: ridge on standardised h; kernel ridge (RBF). The score is the better inner-fold form per outer fold, applied to the held-out fold.
* Feature sets: HOWN = h under T's own code; HGT = h under the true code; SPEED = own speed and its square; OWNVA = own speed and T's own five speed cells.
* Out-of-fold skill = 1 - mean smooth_l1(pred, y) / mean smooth_l1(0, y); slope g; Pearson. 95 % intervals: episode-cluster bootstrap, B 2000, rng 0, paired between sets (the fit is held fixed).

## Names (per arm pair, seeds 0 and 1), E = skill(HOWN) - skill(SPEED)
| name | condition |
|---|---|
| H-HOLDS | skill(HOWN) >= 0.20 AND E >= 0.10 with its interval above 0, on both seeds |
| H-NOT-SHOWN | skill(HOWN) < 0.05 on both seeds |
| H-PART | otherwise |

## Controls (a failure makes the name BLOCKED)
* P1 the targets of whole episodes permuted before the fit (20 permutations, rng 1): mean out-of-fold skill of HOWN <= 0.03.
* P2 a planted target, y' = own speed x 0.3 + a fixed random direction of h (unit variance): out-of-fold Pearson of HOWN >= 0.80 (the probe can find what is there).
* P3 rows: ci, t0, dv equal `<arm>_code.npz`; no NaN in h.

## Meaning (committed)
* H-HOLDS: the gap is in h under the code that drives; supervising the head on own-code rows can reach it. The PI card proposes that arm first.
* H-NOT-SHOWN: with 141 episodes a probe does not find it. That is not proof of absence (few clips, two probe forms). The card then puts an input that carries the gap (for example a speed read from vision)
  before or together with the mask.
* H-PART: both on the card, with the numbers.

## Stated guess (HYPOTHESIS)
H-PART on both pairs: skill(HOWN) 0.05 to 0.20; SPEED 0.00 to 0.10.
