# Result of card H-HACT2-22: HAct 2 is no copy of its own motion on recorded scenes, but it leans on the driver's braking; marks 3 and 5 fail

Read 2026-12-28 on the processor. Model Tf0 with the planner's plans, D = 8,424 scenes of 75 logs that no arm trained on, official NAVSIM v1.1 scorer (it repeats the stored points of every adopted pick). Paired bootstrap over logs, B 2,000, 95 %: another draw of drives, not another training run; one training seed. Tier: open loop, other traffic does not react. All numbers MEASURED (`read/EGO_FIRST_RUN.txt`).

**The echo** is a network that sees speed, acceleration, yaw rate and turn command and nothing else, taught the driven path on HAct 2's own 82,977 training scenes. After 4 s it is 2.44 m from the driver; keeping speed and direction 7.03 m.

## Reads 1, 2 and 4

| | HAct 2 | echo | keeping on | planner alone |
|---|---|---|---|---|
| score, all of D | 94.17 [93.33, 94.92] | 69.43 [66.15, 72.45] | 22.75 [20.69, 24.74] | 87.74 [86.11, 89.30] |
| no collision / on the road / distance / progress | 99.2 / 99.2 / 97.1 / 90.4 | 93.8 / 80.2 / 85.5 / 66.0 | | |
| off the echo against the driver: ahead | 0.61 [0.57, 0.65] | 0.08 (the plan nearest to it) | | 0.65 |
| off the echo against the driver: side | 0.78 [0.75, 0.81] | 0.27 (the plan nearest to it) | | 0.84 |
| starts picked (661) | 100 % | 98.5 % | | 100 % |
| stops picked (349) | 61.9 % [57.0, 67.0] | 59.6 % | | 72.5 % |

| mark | asked | read | |
|---|---|---|---|
| 1 beats the echo | lower end at least +15 | **+24.74 [+22.17, +27.51]** | PASS |
| 2 same motion, other scene | correlation, lower ends at least 0.5 | 0.57 ahead, 0.75 side | PASS |
| 4 when keeping on is wrong (7,038 scenes) | lower end at least +15, starts and stops at least 60 % | **+23.41 [+20.61, +26.42]**; 100 % and 61.9 % | PASS |

* Published for scale: an ego-only network has 65.6 on navtest (arXiv 2406.15349, Table 1), HAct 2 92.12.
* **Without the planner** the picture is the same (beside the card, no marks; Bf0 with its own plans, `thor/ego_alone.py`): +25.13 [+22.33, +28.19] over the echo; correlation 0.46 ahead, 0.65 to the side. So it is not only the planner's plans that see.
* **Starts and stops prove nothing here:** the echo finds them as well, because a driver who starts or brakes shows it in his acceleration. Read 4 passes on the score. HAct 2 finds fewer stops than the planner alone (61.9 against 72.5 %): a weakness of its own.
* The control "plan nearest to the echo" is not at 0 to the side (0.27): the planner's plans follow the road, and the nearest of them does too.

## Reads 3 and 5: the first run does not count

The control asked for 98 % repeated picks and read 84 %. Cause: Tf0 learned with an encoder it adjusted itself, and the run gave it the numbers of the published encoder; the program did not call the check that refuses this (`same_eyes`). `thor/ego_copy2.py` calls it. Running since 10:03Z (`thor/ego_run2.sh`): the same exchanges with Bf0, the sister model that learned with the published encoder, and with Tf0 after its own encoder has looked at the pictures. Marks unchanged. The two exchanges with "any scene", which are there for scale, are read with Bf0 only. The numbers of the first run stand in `read/EGO_FIRST_RUN.txt` and are not used.

## Reads 3 and 5 with Bf0 (control fine: 99.4 % of the picks repeat)

1,168 scenes, 75 logs (`read/EGO_BF0.txt`). Bf0 is Tf0's sister: same data, same losses, the published encoder; 94.14 on D. Marks 1, 2 and 4 pass with it as well (+24.71 [+22.10, +27.59] over the echo; stops 64.2 %).

| what the model is given | points | other pick |
|---|---|---:|
| as it is | 93.63 | |
| the picture of a twin (another recording, same motion, same command) | **-20.23 [-23.41, -17.24]** | 72 % |
| the picture of any scene | -37.26 [-39.83, -34.81] | 85 % |
| the motion of any scene | -6.45 [-7.83, -5.08] | 62 % |
| acceleration and yaw rate set to 0 | **-1.79 [-2.71, -0.85]** | 25 % |
| speed told 20 % too high | -0.68 [-1.31, -0.07] | 22 % |
| speed told 20 % too low | -0.26 [-0.66, +0.14] | 28 % |

| 4 s goal off the echo follows | as it is, its own driver | twin's picture: the driver of the PICTURE | twin's picture: the driver whose MOTION it got |
|---|---|---|---|
| ahead | 0.48 [0.41, 0.54] | 0.51 [0.46, 0.56] | 0.05 [0.01, 0.09] |
| side | 0.73 [0.68, 0.78] | 0.78 [0.72, 0.84] | 0.01 [-0.03, 0.05] |

* **Mark 3 FAILS as written:** the weight of the picture's driver ahead has its lower end at 0.46, asked was 0.5. The other three parts of the mark pass. The number 0.5 was set without knowing what the model reaches with its own picture: that is 0.48. How far a driver goes in 4 s is only half foreseeable, whatever one looks at. What the read says: with equal motion the goal goes where the driver of the picture went, as fully as it does with the right picture, and not where the driver of the motion went. The mark stays failed; it is not set anew.
* **Mark 5 FAILS:** without acceleration and yaw rate the picks lose 1.79 points (at most 1.0 was allowed, lower end). HAct 2 leans on what the driver is doing at the moment. A false speed moves the 4 s goal by 74 % [72, 76] and 77 % [75, 79] of what carrying it on would give (at most 50 %), but the pick by only 8 % [6, 11] and 17 % [13, 20]. With the planner's plans this costs little. For HAct 2 on its own plans it matters more, because they are drawn through these goals.
* For scale: a wrong picture costs 37 points, a wrong motion 6.

## Reads 3 and 5 with the adopted model Tf0 (control fine: 98.8 % of the picks repeat)

The same 1,168 scenes, now with Tf0's own encoder over every picture (`read/EGO_TF0.txt`). This is the reading the card asks for.

| what the model is given | points | other pick |
|---|---|---:|
| as it is | 93.75 | |
| the picture of a twin | **-20.23 [-23.24, -17.32]** | 72 % |
| acceleration and yaw rate set to 0 | **-1.77 [-2.60, -0.97]** | 24 % |
| speed told 20 % too high | -0.84 [-1.40, -0.26] | 23 % |
| speed told 20 % too low | -0.35 [-0.90, +0.16] | 29 % |

| 4 s goal off the echo follows | as it is, its own driver | twin's picture: the driver of the PICTURE | twin's picture: the driver whose MOTION it got |
|---|---|---|---|
| ahead | 0.48 [0.42, 0.55] | 0.53 [0.48, 0.58] | 0.05 [0.00, 0.09] |
| side | 0.75 [0.70, 0.80] | 0.79 [0.73, 0.85] | 0.01 [-0.03, 0.05] |

| mark | asked | read | |
|---|---|---|---|
| 3 the picture decides | picture's driver, lower ends at least 0.5; motion's driver, upper ends at most 0.2; picks lose points | **0.48** ahead, 0.73 side; 0.09 and 0.05; -20.23 | **FAIL** (ahead) |
| 5 not led by the driver's hands and feet | without the two at least -1.0 at the lower end; goals follow a false speed by at most 0.5 | **-2.60**; **0.76 and 0.79** at the upper ends | **FAIL** (both parts) |

Both models say the same, each with the numbers of its own encoder.

**Where the 1.8 points go** (`thor/ego_lean.py`, `read/EGO_LEAN.txt`; written after the result was known, no mark hangs on it):

* 57 % of the loss comes from the 30 % of scenes in which the driver is braking (347 scenes, -3.38 [-5.20, -1.68]). Where the car neither brakes, speeds up nor turns it loses 0.63.
* The part of the score that falls is the distance to others (97.3 to 94.1), then no collision (98.8 to 98.2). Thirteen scenes lose more than 50 points.
* HYPOTHESIS: HAct 2 takes the driver's braking as a sign that something is ahead, instead of seeing all of it in the picture. It fits the weak stops of read 4 (61.9 %).

**What follows (card, "What follows a fail"):** hide the motion in a share of the training scenes, acceleration and yaw rate always, speed in half. That is a new option of the trainer and a training, so it needs the PI's go; it fits into the six-camera run (`DRAFT_CARD_HACT2X.md`).

## Verdict

**The card's NOT AN ECHO is not reached, because mark 3 fails in one of its parts; DOES NOT LEAN ON THE DRIVER'S ACTION is not reached either.** What stands: HAct 2 is no copy of its own motion (+24.74 points over the best copy, and -20.23 with another picture at equal motion), and it leans on the driver's braking by 1.8 points.

The strict test on 5,462 simulated scenes, where the car stands beside any recorded drive, is card H-HACT2-24 (`PREREG_HACT2Y.md`), sealed 09:54Z, running.
