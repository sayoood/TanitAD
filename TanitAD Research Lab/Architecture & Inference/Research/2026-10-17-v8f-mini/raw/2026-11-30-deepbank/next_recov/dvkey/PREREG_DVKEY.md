# PREREG: does the along head say the right gap at the scored call? (diagnostic beside H-ST-BS-1 and H-ST-BS4-1, MM, 2026-12-13)

Frozen before any keyed number. CPU replays only, no training, no name of another pre-registration changes.

## Why (MEASURED)
* `r` of PREREG_L2_BS pools |dv_hat| over EVERY model call. One aged window makes six calls: three in the pre-roll (the first at a gap of
  exactly 0) and three in the scored roll-out (replan every 10 of 30 steps). So r 0.143 / 0.036 is not the share of the gap said at the
  scored call. The registered head name HEAD-PARTIAL stays as registered.
* `bs4r/HEADFIT_BS_s0|s1.json`: on training rows (45 / 52 base windows, about 1,040 swapped rows per seed, eval mode) the head reads slope
  g_fit 0.657 / 0.641, Pearson 0.734 / 0.802, skill 0.488 / 0.549 (controls 0.0 and 1.0 exact).
Question: at the first scored call of each aged window, what share of that window's gap does the head say, and does it match the window?

## Measurement (`dvkey.py`)
The banked aged argv of an arm is replayed (as `offset_replay.py`). After the final pre-roll re-base of the model kind, the NEXT head call
is recorded in the order of the windows just re-based. Per window: dv_tgt = -(own speed - logged speed at NOW), dv_hat. Arms: BS_s0, BS_s1,
BHD_s0, BHD_s1; BS4_s0, BS4_s1 when trained. All 1,271 aged windows.
* `g_eval` = sum(dv_hat dv_tgt) / sum(dv_tgt^2); Pearson; skill = 1 - mean smooth_l1(dv_hat, dv_tgt) / mean smooth_l1(0, dv_tgt);
  `r_key` = median |dv_hat| / median |dv_tgt| at this call. 95 % intervals: episode-cluster bootstrap, B 2000, rng 0 (episode question only).

## Names (per arm pair, seeds 0 and 1)
| name | condition |
|---|---|
| HEAD-CARRIES | g_eval >= 0.25 AND Pearson >= 0.30 on both seeds |
| HEAD-LOST | g_eval < 0.10 on both seeds |
| HEAD-PART | otherwise |

## Controls (a failure makes the name BLOCKED)
* K0 the recorded (ci, t0, dv) arrays equal the arm's banked replay record `REC_<arm>.npz`, dv to 1e-6, n 1,271.
* K1 the kinematic base path (`base`, 30 x 2, built from the own speed) the model was given in that call equals the window's own `base`
  row to 1e-5 m for every window, and differs from the next window's for most (it proves the pairing; the model gets no raw speed key).
* K2 dv_tgt permuted between episodes reads |Pearson| < 0.10.
* K3 dv_hat := dv_tgt reads g 1.0 and skill 1.0 exactly; dv_hat := 0 reads 0.0 exactly.

## Meaning (committed)
* HEAD-CARRIES: the head says a useful share where it counts. Then the small D_S is not a silent head: look at what the plan does with the shift.
* HEAD-LOST: the training fit does not carry over to evaluation windows. Then neither a larger W nor a new input is the first lever; the first
  lever is what makes the head generalise (more base windows for the term, or regularisation).
* HEAD-PART: both readings stay open; report g_eval beside g_fit.
It never changes the name of H-ST-BS-1 or H-ST-BS4-1. If it disagrees with the next step that PREREG_L2_BS4's table commits, both go on the PI card.

## Stated guess (HYPOTHESIS)
HEAD-PART: g_eval 0.1 to 0.3 on s0 and 0.05 to 0.2 on s1, so part of the training fit is lost and r understated the head.
