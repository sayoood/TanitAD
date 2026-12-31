# Card H-HACT2-23: six cameras all around the car, and the car's own motion hidden in part of the training (arm Vf0)

PI, 2026-12-28: "Can we extend the camera setup for HAct 2 to at least 4 cameras, can we also proove and assure that our system is not mimicing the ego data and just predicting ego motion data as trajectory", and on the proposal of a six-camera run without our own data set, with the own motion hidden in part of the training: "Yes, build it". Sealed before any code of it is written. The draft was `DRAFT_CARD_HACT2X.md`; what differs is named in section 6.

## 1. The arm

**Vf0 = the recipe of the adopted run Tf0 (same parent `8c01f5a718fb17e8`, same 82,977 recorded scenes in the same order, 2 passes, seed 0, same rates) and four additions.** Its twin is Tf0. The four are not told apart by this run.

| new | what | option |
|---|---|---|
| cameras | F0, L0, R0 (as today's 120 degree picture), the outer 33 degrees of L0 and R0, L1, R1 (64 degrees each, looking 112 degrees to the side) and B0 (rear), now and 0.5 s ago. Every camera is a tile of its own with its own calibration | `around` 0.7 |
| ground map | 20 more rows behind the car, to 33 m; the front rows stay where they are | `back` 20 |
| own motion hidden | in half of the training scenes acceleration and yaw rate, in half of those the speed too, are replaced by learned "not given" values, never by 0; where the car stood 0.5 s ago is then not given either | `hide` 0.5 |
| levels | the goals to 30 s and the named manoeuvres of the joint arm Jf0, from navtrain only | `w_far` 0.05, `w_man` 0.05 |

**What a training step sees:** 40 % of the steps all six cameras; 30 % a random part of them (each camera with a chance of 0.6, at least one of F0, L0, R0); 30 % today's picture, half of these cut as in Jf0 (`cams` 0.5). If a step takes over 14 s on the Thor, all six fall to 25 % and today's picture rises to 45 %.

**What it learns beside and behind:** where road users are now and later (0.5 to 6 s), only in the directions a camera of the step looks, at half the price of the front. Later pictures are targets for the front only: none are kept for the side cameras.

**Not hidden:** the planner's plans start at the car's speed, and its ranking knows the motion (its ranking is hidden in half of the scenes, as in Tf0). HAct 2's goals and maps see neither.

## 2. How it is judged

D = 8,424 navtrain scenes of 75 recordings no arm trained on, NAVSIM v1.1 PDMS, open loop. Paired bootstrap over recordings, B 2,000, 95 %: another draw of drives, not another training run; one training seed.

| | question | passes if |
|---|---|---|
| **1 costs nothing** | score with six cameras against Tf0 | at least -0.2, lower end at least -0.5; no collision, on the road, distance kept not separated worse |
| **2 sees around** | average precision of "a road user stands here now", cells beside and behind (over 60 degrees off the front, seen by a camera, 3 to 30 m) against cells in front at the same distances (3-10, 10-20, 20-30 m, mean of the three) | at least 80 % of the front's; and the map imagined for 2 s beats "nothing moves" there (lower end of the difference above 0) |
| **3 any car** | same weights with today's picture (F0 and the inner parts), with three cameras at full width, with four (F0, L0, R0, B0) | each loses at most 0.5 points against six |
| **4 one fails** | each of the six cameras missing once | every case above the planner's own pick, lower end above 0 |
| **5 drives by the picture** | marks 3 and 5 of card H-HACT2-22 again, same 1,168 scenes: twin's picture, acceleration and yaw rate not given, false speed | without the two at most 1.0 point lost (lower end at least -1.0); the 4 s goal follows a false speed by at most half (upper end at most 0.5) |

**SIX CAMERAS WORK** if 1, 2, 3 and 4 pass. **DOES NOT LEAN ON THE DRIVER'S ACTION** if 5 passes. **ADOPT** (Vf0 replaces Tf0 as the model to go on from) if 1, 2 and 3 pass. Whatever fails is reported as failed.

Reported beside it, no marks: the exchange of pictures (goal's weight on the picture's driver, 0.53 in Tf0); stops picked (61.9 % in Tf0, planner 72.5 %); the 40 scenes in which a road user outside today's picture was hit or came too close (at most 0.30 points in all); the levels against the blind table and lane changes (0 of 94 in Jf0); how far the last 30 m behind are seen; the four families on R1 with every separated-worse row and every row on room to the road user ahead.

## 3. Checks before the run may start

* The side tiles are proven on recorded boxes: road users projected into the new tiles stand on road users (picture sheet looked at by eye; and the encoder's numbers at boxes against numbers beside them tell road users apart about as well as in the front picture).
* With `around` 0, `back` 0, `hide` 0 the model, the loss and the first steps are bit for bit those of today's code (processor).
* The launch check has an entry and a deliberate fault for each new option; every new weight gets a gradient; a hidden motion changes nothing that is computed from the goals when the true motion is changed (exactly 0).
* No scene of D or R1 is in the training pictures' scene list.

## 4. Expectation, written now

1: between -0.4 and +0.3. Jf0's additions cost 0.32; without the augmented set part of it should come back. 2: passes to the side, less sure behind (80 to 95 %). 3: today's picture loses 0.1 to 0.4. 4: passes; F0 missing costs most, 2 to 4 points. 5: the loss without the two falls from 1.8 to 0.3 to 0.8; the goal follows a false speed by 0.3 to 0.6, so this part may fail.

## 5. If it fails

1 fails: with today's picture and with six cameras the same weights tell whether the side pictures or the training cost it; next the same arm without the hidden motion. 2 fails: the later pictures of the side cameras are missing as targets, and the archives hold them. 3 fails: more steps with parts of the set. 5 fails: hide the speed more often.

## 6. What differs from the draft, before any number

Mark 1 has the form of card H-HACT2-15 (the draft asked a lower end of -0.2 alone, which an arm equal to its twin would miss half of the time). The augmented set is left out, because Jf0 lost 0.32 points with it and this run then tells half of why. The hidden motion and mark 5 are new.

## 7. What it cannot show

The planner that offers the 149 plans still reads one fixed 120 degree picture. Navtest needs the side pictures of its recordings (a download of its own) or is read with today's picture only; both need the PI's go. Simulated cars around it do not react.
