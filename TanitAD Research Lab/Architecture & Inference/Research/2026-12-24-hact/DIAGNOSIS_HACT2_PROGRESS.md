# Why HAct 2 drives less far than it could

2026-12-27. MEASURED, exploratory, stored picks only: NAVSIM v1.1 PDMS, open loop, other traffic does not react, D (8,424 scenes, 75 logs, trained on by no HAct arm), one training seed per arm, paired bootstrap over logs, B 2,000. navtest was not used. Raw: `read/H2_PROGRESS_1.txt`, `_2.txt`, `_4.txt`; scripts `thor/prog1.py`, `prog2.py`, `prog4.py`.

**Occasion:** on navtest Tf0's collision, road and distance terms are level with the published reference and its progress is 3.9 points lower (`RESULTS_HACT2_NAVTEST.md`).

**Answer: the scorer is not timid, it does not know which of the longer plans are safe.** Its beliefs are right on average, and given them its picks are close to the best ones. More than half of what it misses (3.2 of 5.8 points) would come from knowing what goes wrong, and most of that shows up as progress.

## 1. What the truth about one thing would bring (Tf0, 94.17 on D)

| known exactly | PDMS | gain | progress term |
|---|---|---|---|
| how far each plan gets, and how far the reference driver | 94.88 | +0.71 [+0.50, +0.94] | +1.16 |
| collisions | 94.81 | +0.64 [+0.36, +0.96] | +0.95 |
| the road | 95.19 | +1.01 [+0.64, +1.44] | +1.18 |
| distance kept | 96.09 | +1.92 [+1.38, +2.55] | +1.47 |
| collisions and distance kept | 96.43 | +2.26 [+1.68, +2.91] | +2.22 |
| collisions, distance kept and the road | 97.40 | **+3.23 [+2.64, +3.89]** | **+3.46** |

Bf0 reads the same within 0.1 in every row.

**Put right:** `RESULTS_HACT2I.md` and `RESULTS_HACT2_FULL0.md` (section 4) give 96.00 for "progress". NAVSIM sets the progress of every plan that collides or leaves the road to 0 (453,814 of 453,814 such plans on D), so that truth also told which plans are unsafe. Without it the value is 94.88. Progress by itself is the smallest but one of the levers, not the second largest.

## 2. Is it too careful?

No. Of the plans 1 to 3 m longer than the pick it believes 78.5 % keep their distance; 77.0 % do. For 3 to 6 m longer it is 69.6 and 68.7 %, for 6 to 12 m 53.0 and 52.3 %. Believed value and true value lie within 0.02 for all plans up to 12 m longer, and where they differ the belief is the higher one.

In 39 % of the scenes the pick is safe but slow (2.38 points in all). There the best plan is 7.6 m longer, and the model believes in it less than in its own pick on every count: road 0.92 against 1.00, no collision 0.93 against 1.00, distance 0.81 against 0.99. Raising one of these to the pick's level lets the best plan win in only 1 to 7 % of these scenes. In hindsight it was safe; from the pictures it was not clear.

So another rule over the same beliefs will not bring progress, and neither will a push towards longer plans. Sharper beliefs will.

## 3. Where others are, or what they will do?

The room each plan leaves to the nearest road user was worked out from the recorded boxes, along the drive the car really makes, and given to a small network beside Bf0's own beliefs (fitted on four fifths of the logs, read on the fifth left out). These are measuring sticks; a car has none of them.

| added to Bf0's beliefs | PDMS on D | against the same fit without it | log loss, distance |
|---|---|---|---|
| nothing | 94.11 | | 0.256 |
| road users as they stand now, not moving | 94.15 | +0.05 [-0.02, +0.11] | 0.251 |
| as they stand now, speed kept | 94.40 | **+0.29 [+0.14, +0.47]** | 0.236 |
| as they really moved | 95.23 | **+1.13 [+0.71, +1.59]** | 0.141 |

* Knowing the present exactly and carrying it on in a straight line brings a quarter of what knowing the future brings.
* The speed is taken from the boxes now and 0.5 s later, so the third row knows a little of the future.
* The network is small and the room is a plain distance: the last row stays 1.2 points below the full truth about collisions and distance. The rows say what this measuring stick can use, not the most that can be had.
* PUBLISHED: a policy that is given the true road users and the map reaches 95.8 on navtest (DriveRL, arXiv 2609.06055, table 4). So a learned reader makes more of the present than a straight line does.

## 4. What follows

1. More scenes, and scenes in which others react: running (`PREREG_HACT2K.md`, `PREREG_HACT2J.md`). PUBLISHED: DrivoR's progress term is 91.6 with 134,000 simulated scenes, against 89.1 (training split) or 90.0 (training and validation split) without them; the paper does not say from which of the two the runs with simulated scenes start. In points: +0.9 or +1.5 for 134,000 scenes, +0.3 or +0.9 for 65,000. Our cards name the larger gains only.
2. New lever, drafted in `DRAFT_CARD_HACT2L.md`: today the model learns from how a scene happened to end, 0 or 1. A teacher that is told where road users are can say how likely each end was. The car's model then learns from that.
