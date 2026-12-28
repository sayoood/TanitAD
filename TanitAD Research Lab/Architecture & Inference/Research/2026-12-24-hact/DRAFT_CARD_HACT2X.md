# Draft card: six cameras, all around the car (H-HACT2-23)

DRAFT, 2026-12-28. Not sealed, nothing built, nothing trained. PI, 2026-12-28: "Can we extend the camera setup for HAct 2 to at least 4 cameras". Keeping the pictures and the training each need the PI's go.

## 1. What HAct 2 sees today

One picture, 120 degrees, cut from three cameras of the car (front, front left, front right). Directions and widths MEASURED from the recordings; every camera sees 64 degrees.

| camera | looks at | sees | today |
|---|---:|---|---|
| front F0 | 0 | -32 to 32 | used |
| front left / right L0, R0 | 55 / -55 | 23 to 87 on each side | used up to 60, the rest is cut away |
| side L1, R1 | 112 / -112 | 80 to 144 | not used |
| back side L2, R2 | 141 / -141 | 109 to 173 | not used |
| rear B0 | 180 | 148 to 212 | not used |

Published: DrivoR uses four (front, front left, front right, back; arXiv 2601.05083 section 4), iPad four (front, left, right, back), Drive-JEPA one front camera and still 93.7 (arXiv 2601.22032 section 4 and Table 8). In NAVSIM's own ablation more width than 140 degrees did not raise the score (arXiv 2406.15349 section 4.2).

## 2. What more cameras can bring

MEASURED on D (8,424 scenes, picks of Tf0, `thor/cam_size.py`; the road user nearest to the car when the collision or the distance check fails, by where it stood at the decision; bootstrap over logs):

| road user stood | scenes | points of the mean score |
|---|---:|---|
| inside today's 120 degrees | 202 | 1.43 [0.93, 2.03] |
| 60 to 87 degrees, seen by the three front cameras at full width | 13 | 0.10 [0.04, 0.17] |
| 87 to 144 degrees, L1 and R1 | 12 | 0.09 [0.01, 0.21] |
| behind, B0 | 15 | 0.11 [0.03, 0.19] |
| **all not seen today** | **40** | **0.30 [0.13, 0.50]** |

So 0.30 points is the most these failures can give back on this benchmark. Cameras are not the way to 95. They are needed for driving: 47 % of the road users within 30 m stand outside the picture, lane changes need the blind spot, and NAVSIM hardly tests either.

## 3. The change

* **Cameras:** F0, L0, R0 at full width, L1, R1, B0: six cameras, closed to 4 degrees per seam. In training a random set of them, from one to six, so one set of weights serves any car. Jf0's form already takes any number of cameras with their calibration; it has never seen one to the side or the rear.
* **Ground map:** today 2 to 94 m ahead and 23 m to each side. New: 30 m behind to 94 m ahead.
* **Labels:** road users all around are in the recorded boxes already.
* **Recipe (2026-12-28, after `RESULTS_HACT2P.md`):** Tf0's recipe + the levels up to 30 s + the camera sets, WITHOUT our augmented set. The joint arm Jf0 passed the camera mark but cost 0.32 points with all three additions together; leaving one out here answers half of what costs them.
* **Own motion hidden (new option, needs the PI's go; card H-HACT2-22, "What follows a fail"):** in half of the training scenes acceleration and yaw rate are hidden, in a quarter the speed too, by a "not given" value the model learns, never by a 0, which would claim a car that neither brakes nor turns. HAct 2 loses 1.8 points without the two today, 57 % of it where the driver brakes (`RESULTS_HACT2W.md`).
* **The planner** keeps its fixed 120 degree picture. With HAct 2's own plans (card H-HACT2-20) it drops out and the whole system takes any cameras.

## 4. Data

The pictures come with the approved download: every one of its 200 archives holds all eight cameras, and we throw five away. Kept at the detail HAct 2 uses (544 x 306, JPEG quality 85) one picture is 35.5 KB (MEASURED, 80 pictures). The scenes we have (train, D, R1) and the 63,135 further moments need 191,341 pictures per camera, now and 0.5 s before (`thor/open_around.py`; every scene was found), so 6.8 GB per camera. L1, R1, B0 and the outer half of L0 and R0: about 27 GB. Free on the Thor 33 GB, of which the download itself needs 18; `work2/px` (17.6 GB, can be made again) is free once the own-spaces run is over. `thor/open_cut2.py` keeps them in the same pass and leaves the front pictures as they are, bit for bit (`thor/cut2_test.py`, 6 of 6). The archives already through (12 of 200 now, about 5 more every hour) are fetched again at the end.

Navtest needs the same cameras of the test recordings, a download of its own (32 archives, 128 GB streamed). It is asked for if D says yes.

## 5. Bars (D; twin = the same recipe with today's picture)

1. **Costs nothing:** score against the twin, lower end at least -0.2; no collision, on the road, distance not separated worse.
2. **Sees around:** average precision for road users outside the 120 degrees at least 80 % of that inside, at the same distance; the map 2 s ahead better there than "nothing moves".
3. **Any car:** the same weights with one, three, four and six cameras: each loses at most 0.5 points against six.
4. **One fails:** any single camera missing: above the planner's own pick.
5. **Drives by the picture:** marks 3 and 5 of card H-HACT2-22 read again: without acceleration and yaw rate the picks lose at most 1.0 point (lower end), the 4 s goal follows a false speed by at most half.
6. Reported: the 40 scenes of section 2, lane changes, four families on R1, every separated-worse row.

## 6. Expectation, written now

Score 0.0 to +0.3. Marks 2 and 3 pass, mark 4 passes except perhaps without F0.

## 7. Cost

ESTIMATED: the encoder looks at 2.7 times as many patches, a step takes about twice Jf0's 6.5 s, a run about 20 hours on the Thor.
