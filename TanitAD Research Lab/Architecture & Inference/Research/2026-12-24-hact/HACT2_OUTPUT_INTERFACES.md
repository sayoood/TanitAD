# What HAct 2 puts out, level by level

Asked by the PI on 2026-12-27 after seeing the first pictures of the evidence film. Source: `stack/tanitad/models/hact2.py`, `HAct2.score`, as adopted (Tf0, MODEL_REGISTRY section 32). Numbers: MEASURED, open loop (NAVSIM, other traffic replays its log), one training seed.

## 1. What goes in

| input | shape | what it is |
|---|---|---|
| pictures | 2 x 1,664 patches x 96 | camera now and 0.5 s ago, through DINOv3 ViT-L to block 14 |
| camera | 2 x 12 | where the camera sits and looks |
| own motion | 3 | measured speed, acceleration, yaw rate |
| turn command | 4 | left, straight, right, none. It is an INPUT, not an output |
| plans | 149 x 12 x 2 | the planner's plans, metres every 0.5 s up to 6 s. 117 of them carry a planner score and can be picked; the other 32 cannot |
| planner's ranking | 149 | its score, standardised |

No map, no other sensor, no situation class.

## 2. What comes out

All places are metres in the car's frame at the present moment (x ahead, y left).

| level | clock | goal | imagined map | says about every plan | taught up to |
|---|---|---|---|---|---|
| **Strategic** | 2 s | x, y, speed, stop at **6 s** | coarse, 20 x 12 cells, at 2, 4, 6 (8) s; not decoded to road users | expected progress; belief over how far a good driver gets in 4 s (40 bins of 2 m) | 6 s |
| **Tactical** | 1 s | x, y, speed, stop at **4 s** | 40 x 24 cells at 1, 2, 3, 4, 5, 6 s: vehicle, person or bicycle, fixed thing | chance at 2.5, 3, 3.5, 4 s of leaving the road, a crash, coming too close, the wrong way (5 and 6 s are put out, not taught) | map 6 s, dangers 4 s |
| **Operative** | 0.5 s | x, y, speed, stop at **2 s** | same map at 0.5, 1, 1.5, 2 s | the same four dangers at 0.5, 1, 1.5, 2 s; comfort | 2 s |
| **All** | | | | one score per plan; the best one is the pick | |

* Names in the code: `goal` [O, T, S], each B x 4 (stop is a logit); `fut` [O, T, S] maps, read with `occ`; `haz` [O: B x K x 4 x 4, T: B x K x 6 x 4] logits; `ok` B x K x 4; `p_ref` B x 40; `ep`, `prog`, `score` B x K.
* Goals go down (S to T to O), detached. Summaries of every plan go up (O to T to S).
* **How to read the map:** training counts "someone is here" three times. The head's number q stands for the chance q / (3 - 2 q). Outside the camera's 120 degrees (abs(y) >= 1.8 x) the map is not taught and means nothing. The first pictures of the film had both of these mistakes; the PI saw it.

## 3. Are the times right?

Yes. Average precision of every imagined map against the true places at every second (334 moments of 8 recordings, cells inside the camera's view, road users): at each true second the best map is the one made for that second.

| true places after | present map | map for that second | its neighbours |
|---|---:|---:|---|
| 1 s | 0.433 | O 0.505, T 0.498 | 0.476, 0.499 |
| 2 s | 0.383 | O 0.440, T 0.440 | 0.431, 0.431 |
| 3 s | 0.310 | T 0.380 | 0.368, 0.370 |
| 4 s | 0.295 | T 0.359 | 0.350, 0.349 |
| 6 s | 0.280 | T 0.335 | 0.333 |

It is a blurred picture, not a sharp one: 0.58 now, 0.44 after 2 s, 0.34 after 6 s. Freed from the training weight the chance is close to honest (said 0.14, true 0.16; said 0.59, true 0.48; said 0.86, true 0.79) and too sure in the middle for later seconds (after 4 s: said 0.59, true 0.39).

## 4. How good are the goals?

Yes, the model puts them out, and they are close to where the recorded driver went. 271 scenes, two from each of the 136 navtest recordings (one could not give two), intervals over recordings, B 2,000:

| goal | off by | median | straight on at the present speed | speed off by (present speed) | right side of turns over 2 m | driven |
|---|---:|---:|---:|---:|---:|---:|
| strategic, 6 s | 3.21 m [2.86, 3.58] | 2.44 m | 14.96 m [13.94, 15.91] | 0.88 m/s (3.51) | 121 of 124 | 29.7 m |
| tactical, 4 s | 1.53 m [1.38, 1.67] | 1.24 m | 7.22 m [6.72, 7.69] | 0.64 m/s (2.60) | 98 of 98 | 20.0 m |
| operative, 2 s | 0.46 m [0.42, 0.50] | 0.36 m | 1.88 m [1.75, 2.02] | 0.32 m/s (1.27) | 24 of 24 | 10.0 m |

On the eight recordings of the film (334 moments): 2.63, 1.22 and 0.39 m; all 11 stops seen. The driver's place is a label here, never an input. The turn command is an input, so the right side of a turn is partly given.

## 5. Do the goals steer?

Among each other yes, the pick no. One level's goal was exchanged for that of another scene at the moment it is handed down:

| foreign goal | next lower goal follows by | length of the pick follows by | other pick in | score |
|---|---:|---:|---:|---:|
| strategic (moved 19.5 m on average) | tactical 0.59 [0.57, 0.61] | 0.05 [0.04, 0.07] | 63 % | -4.68 [-7.32, -2.36] |
| tactical (12.9 m) | operative 0.43 [0.42, 0.44] | 0.06 [0.04, 0.08] | 59 % | -5.37 [-8.34, -2.68] |
| operative (7.0 m) | | 0.04 [0.01, 0.06] | 24 % | +0.17 [-1.19, +1.68] |

(271 scenes, true goals: 91.57.) A goal that does not belong to the scene spoils the judgement of the plans, so the levels do use it. But the car does not go where the goal says: for every metre the goal moves, the picked plan moves 5 cm.

The reason is in the score: it is made of dangers, progress, turn command and the planner's ranking. The price for the distance to the goal (`p_hum`) is 0 in the adopted run.

## 6. What is missing against the PI's definition (2026-11-08)

| level | definition | HAct 2 today |
|---|---|---|
| operative | up to 2 s | met |
| tactical | up to 6 s, with our tactical vocabulary | time met (goal at 4 s, map to 6 s); **no named manoeuvre comes out** |
| strategic | **6 to 30 s**, checkpoints, detected strategic information, goals derived from it | **not met: it ends at 6 s**, puts out one point, reads no lights or route signs into a named output, and gets the turn command from outside. Its fourth step (8 s) is computed, but neither taught nor read |

The recordings can teach it: 82 % of our training scenes go on for at least 30 s, 97 % for 10 s, 89 % for 20 s (every 12th recording, 2,101 scenes, `thor/video_far.py`), and every frame stores the route's road blocks and the traffic lights as labels. No download is needed. New outputs and losses are a change of the architecture and need the PI's yes.

## 7. What the next run adds (arm Jf0, card `PREREG_HACT2P.md`; built and tested, not trained when this was written)

The PI said yes on 2026-12-27. The outputs are read off the goals the levels already hand down (`HAct2.tell`), so they cost next to nothing and add no input.

| level | field | shape | meaning |
|---|---|---|---|
| strategic | `far_xy`, `far_v` | [4, 2], [4] | place (m) and speed (m/s) after 10, 15, 20, 30 s, car frame of now |
| strategic | `far_s` | [4] | its own doubt about each place (log scale) |
| strategic | `next`, `next_t`, `next_m` | [4], 1, 1 | what comes next in 6 to 30 s: follow, turn left, turn right, stop; in how many seconds; how far, as log(1 + metres) |
| strategic | `light`, `light_m` | [4], 1 | the light ahead: none, red, green, yellow; how far, as log(1 + metres) |
| tactical | `lat` | [5] | keep, turn left, turn right, change left, change right |
| tactical | `lon` | [7] | hold, creep, stop, follow, decelerate, accelerate, keep |
| tactical | `six` | [4] | place, speed and stop at 6 s |

What goes in changes, too: the pictures may come as any number of tiles, each with its own camera (`cells`, `ok`, `rig`, `scene`, `frame`, `pose`). The pick gets a price per metre by which a plan ends farther from the tactical goal than 1 m + 10 % of the way (`p_goal`, set after training by the card's rule).

Limits: the planner that offers the 149 plans still reads one fixed 120 degree picture; the training scenes hold no yellow light and few lane changes (1.1 %); our augmented set names no light and no lane change.
