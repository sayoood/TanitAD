# HAct test: what the card left open, fixed before training

Written 2026-12-24, before any HAct model was trained and before the features existed. The sealed card `PREREG_HACT.md` is unchanged. This file fills in the values it does not name, and says how the reader applies its table.

## 1. Trainer (`stack/scripts/hact_train.py`)

| choice | value | reason |
|---|---|---|
| steps | 25,163 scenes with a present frame, batch 32: 786 steps per pass, 7,860 in all | 10 passes from the card; an incomplete last batch is left out |
| learning rate | 2e-4 (card), linear warm-up over 200 steps, then constant | plain |
| weight decay, clipping | 0.01, gradient norm 1.0 | plain |
| averaged weights | decay 0.999, ramped by (step+1)/(step+10) | read at the end, as the card says |
| precision | bf16 autocast, weights in fp32 | |
| loss weights | lead 0.3, imagined future 1.0 at every level, the rest `HActConfig` defaults | defaults of the frozen design |
| arm B | `future = copy`: the world model and the route model are frozen and unused; every other loss stays | the card's "same network, losses, labels and data" |
| arm X | arm B with one fixed random deal of the true sub-scores among the kept plans of each scene | one deal per scene, the same in every pass |
| base score | the planner's own key, scaled to mean 0 and spread 1 over **all plans it keeps** in the scene | training sees 32 plans and inference 149; scaling over the plans at hand would differ between the two |

Every option must be written on the command line. None has a default. The launch gate compares each with a literal and with what the built model does.

## 2. Reader (`stack/scripts/hact_read.py`)

* A pick is the best kept plan by base score plus the sum of the level residuals, in double precision.
* On R1 a scene's value is the mean over the base's two inference seeds. An arm's value is the mean of its two training seeds, on one shared draw of logs.
* **Order of the table:** K1 to K4 first, then trade, then open, then bars 1 and 2.
  * Trade needs bar 1 or bar 2 to pass. If both fail, the result is HACT-FAIL and the worse sub-scores are listed with it.
  * If K5 fails, bar 2 says nothing about imagination in either direction. The result then names bars 1 and 3 only.
* "Mean at least +1.0" is read on the mean of the two seeds.

## 3. Facts found while building the data

| fact | consequence |
|---|---|
| The card's "drives" are OpenScene logs. R1's 30 logs come from 7 recordings; none of them is in train | intervals are also given over recordings |
| 84 of the 90 R2 logs come from recordings that also have logs in train | R2 is unseen as a log, not as a recording. A minus B on R1 is reported beside bar 2 |
| 73 train scenes and 40 R2 scenes have no image file | left out for all arms |
| The image is a stitch of three front cameras, 416 x 1024. The card says "one front camera" | stated with the result |
| Some image files hold one frame only | that later frame counts as missing |

## 4. Controls that could be read before training

| control | reading (MEASURED, R1, both inference seeds) |
|---|---|
| K2 | **pass**: plans, picks and all sub-scores equal the stage-2 dump made by other code (largest difference 0.0) |
| K3 | **pass**: best of the 149 plans 99.65, base pick 91.37, room 8.29 points. The base's pick is already the best plan in 40 % of the scenes |

The room is smaller than the "about 10" in the card, because that number belongs to an earlier version of the base.
