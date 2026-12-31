# Card H-HACT2-28: one HAct 2 that has every part (arm Uf0)

PI, 2026-12-29: "I thought that we seperated the latents for the different abstraction levels, I thought also that we knwo consider up to 30 seconds in the strategic layer and that we are able t output tactical behavior... Did we implement the camera setup agnostic crequiremenst (number of cameras, mounting position, resolution, etc...)?", and to the question whether separate latent spaces per level and learning from its own plans go into the six-camera training on the Thor: **"Yes, join them all"**. Go for ONE training. Uf0 takes the place of Vf0 (card H-HACT2-23), which is not started. The draft was `DRAFT_CARD_HACT2AC.md`; what differs is named in section 7. Sealed before the first training step of the arm.

## 1. The arm

**Uf0 = the recipe of Vf0 plus `w_spread` 0.002 plus `k_free` 48.** Parent `8c01f5a718fb17e8`, the same 82,977 recorded scenes, 2 passes, seed 0. Our own data set is not in it.

| part | option | trained before in | its number there |
|---|---|---|---|
| a latent space of its own per level (96, 64, 32 numbers per place) | `w_spread` 0.002 | Ft0 | -0.05 [-0.26, +0.17] |
| strategic places to 30 s, what comes next, named manoeuvres | `w_far`, `w_man` 0.05 | Jf0, three things new at once | -0.32 [-0.56, -0.05] |
| the front picture as any set of cameras | `cams` 0.5 | Jf0 | the same number |
| six real cameras now and 0.5 s ago, rows behind the car | `around` 0.7, `back` 20 | never | |
| own motion hidden in half of the scenes | `hide` 0.5 | never | |
| 48 plans of its own making per scene beside the planner's 48 | `k_free` 48, the files Tp0 learned from | Tp0 | +0.27 [+0.09, +0.49] |

If a step takes over 14 s on the Thor, the other mix of cameras of card H-HACT2-23 is used (`around` 0.55).

**Stop line** (that of card H-HACT2-17): from step 1,000 on, mean of the last 10 log lines: a level whose numbers spread less than 0.5, or whose imagined state is worse than "nothing changes", stops the run. It then counts as COLLAPSED, is kept for the diagnosis, and no driving number is read from it.

## 2. How it is judged

D = 8,424 scenes of 75 recordings, R1 = 2,089 scenes of 30, none trained on. Tier: open loop, NAVSIM v1.1 PDMS, other traffic does not react. Paired bootstrap over recordings, B 2,000, seed 0, 95 %: another draw of drives, not another training run; one training seed.

**The twin is Tp0**, the best driver so far. **Alone** = form P of card H-HACT2-25: its own 298 plans, price on its own doubt chosen on R1 for each run by itself from the same list, no planner.

| | question | passes if |
|---|---|---|
| **1 DRIVES AS WELL** | alone with six cameras against Tp0 alone, D | at least -0.2, lower end at least -0.5; no collision, on the road, time to collision not separated worse |
| **2 LEVELS SAY MORE** | strategic places at 10, 20, 30 s; what comes next; named manoeuvres, six cameras, against the table that knows only speed and turn command | rows B, C and D of card H-HACT2-15, as written there |
| **3 OWN SPACES HOLD** | no level collapses, every fourth scene of D | row B of card H-HACT2-17, as written there |
| **4 ANY CAMERAS** | the same weights with today's picture, three at full width, four, and each of the six missing once | marks 3 and 4 of card H-HACT2-23, as written there |
| **5 SEES AROUND** | road users beside and behind | mark 2 of card H-HACT2-23, as written there |
| **6 DRIVES BY THE PICTURE** | without acceleration and yaw rate; with a false speed | mark 5 of card H-HACT2-23, as written there |

Marks 4, 5 and 6 are read as in that card: the planner's plans with its ranking, `thor/six_read.py`.

* **ONE MODEL WITH EVERYTHING** if 1, 2, 3 and 4 pass: Uf0 replaces Tp0 as the model to go on from.
* **BETTER** if besides the lower end of mark 1 is above 0.
* Whatever fails is reported as failed, and which part is then missing.

Reported beside, no marks: alone with today's picture against Tp0 alone (what the side cameras bring or cost); with the planner's plans against Tp0 and against Tf0 (mark 1 of card H-HACT2-23); whether upper levels keep what lasts (row C of card H-HACT2-17); lane changes (0 of 94 in Jf0); every term, turn command, city, speed, distance from the human; stops picked; the four families on R1 with every separated-worse row and every row on room to the road user ahead.

**Another resolution, another mounting** (asked by the PI, never tested): (a) every front picture at half the resolution, brought back to scale; (b) the front camera turned 3 degrees down and 2 degrees about its own axis, picture and calibration both; (c) the same turned picture with the old calibration, which must lose, or (b) says nothing. No mark, since training never saw (a) and (c). What recorded pictures cannot show: a camera at another height or place, because what stands above the road would look different.

## 3. Checks before the run may start

* Tests of all parts beside each other (`stack/tests/test_hact2_every.py`): every part does its work in one step with side pictures, with some of them and with none; a restart is bit for bit the same; the launch check measures each option off the built model while the others are on and sees each planted fault; every new weight gets a gradient.
* The launch check has a profile of its own (`h2-Uf0`), scores own plans of 40 scenes per pack again, projects side pictures again, and must catch its planted faults.
* The reading programs run on a model of this shape before the training starts.

## 4. Expectation, written now

1: between -0.6 and +0.1. The own plans should bring back 0.27; the levels, cameras and spaces cost up to 0.32 where they were trained. Chance that it passes: about two in five. 2: passes, the lane changes stay near 0. 3: passes. 4: today's picture loses 0.1 to 0.4; the front camera missing costs most. 5: passes beside, less sure behind. 6: may fail on the false speed.

## 5. If it fails

* **1 fails:** alone with today's picture tells whether the side pictures or the training cost it. If only the training: the same recipe with a third pass, because there are now six things to learn in the time of one. If a part has to go, the next run leaves out the two that were new together in Jf0 (30 s view and names), started from Uf0's reading of which term lost. Each needs the PI's go.
* **3 or the stop line:** `w_spread` 0.002 was set without side pictures; the next setting is chosen in the small test of card H-HACT2-17.
* **2 fails** where Jf0 passed: the levels' weights are too small beside six terms.
* **4 fails:** more steps with parts of the set.

## 6. What it cannot show

With six things new against Tf0 and five against Tp0, a loss cannot be traced to its part; the PI was told so before the go. The planner that offers the 149 plans still reads one 120 degree picture; the marks "alone" do not use it. Navtest can be read with today's picture only (its side pictures would be a download of its own), and any navtest reading needs the PI's go.

## 7. What differs from the draft, before any number

* The deliberate marks for the levels, spaces and cameras are those of the cards they come from; the draft's lower camera position is replaced by a turned camera, because a lower place cannot be made from a recorded picture.
* A loss of time: 9.0 s per step were measured for Vf0's recipe (rehearsal of 2026-12-28), so about 13 hours for 5,186 steps; the two additions make it longer. ESTIMATED 13 to 16 hours.
