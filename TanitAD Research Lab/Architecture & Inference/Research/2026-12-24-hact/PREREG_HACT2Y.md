# Card H-HACT2-24: the car stands where no driver ever was (reading, no training)

PI, 2026-12-28: "can we also proove and assure that our system is not mimicing the ego data and just predicting ego motion data as trajectory". The strict half of card H-HACT2-22. Sealed 2026-12-28 before any simulated scene was given to HAct 2.

## Why these scenes

On recordings, speed, acceleration and yaw rate are the recorded driver's, so they say something about the right answer. NAVSIM v2 has 5,462 simulated follow-up scenes: the car was moved to where a planner's drive would have taken it (beside the recorded path, turned, faster or slower), and the picture was made anew from there. Carrying the motion on is then often wrong, and no recorded driver stands behind it.

## What drives

* **HAct 2 alone:** Tf0 with its own plans, the form P of card H-HACT2-20 (298 plans through its own goals and fixed shapes, price 1.2 on its doubt, no planner, no ranking). Nothing is trained or tuned here. One picture per scene is stored, so the picture of 0.5 s ago is missing; HAct 2 learned with 18 % such scenes.
* **The echo:** the network of card H-HACT2-22 (speed, acceleration, yaw rate, command -> path).
* **Holding the motion:** the stored official rows of the arm `PRIOR_ha0p`.
* **The planner alone** (`R8_LEGAL`), stored official rows, for scale.

## Read

Official NAVSIM v2 scorer on the second-stage scenes (score per scene; the mean here is over scenes, NOT the leaderboard's EPDMS, which weighs both stages). Paired bootstrap over recordings, B 2,000, 95 %: another draw of drives, not another training run; one training seed. Tier: simulated start, open loop for 4 s.

| | passes if |
|---|---|
| **1 beats the echo** | HAct 2 alone minus the echo: lower end at least +10 points |
| **2 beats holding the motion** | HAct 2 alone minus `PRIOR_ha0p`: lower end at least +10 points |
| **3 the picture decides** | on 1,000 scenes, the picture of another simulated scene with the same command and nearly the same motion: the score falls, upper end below 0 |

**DRIVES BY WHAT IT SEES, ALSO OFF THE RECORDED PATH** if 1, 2 and 3 pass. Whatever fails is reported as failed.

Controls: the scorer repeats the stored rows of `PRIOR_ha0p` on 200 scenes; the encoder's numbers made on the processor repeat those of 20 navtest pictures made on the graphics card (largest difference reported); every scene has an official row.

Reported: every term, the planner beside it, scenes by how far the car stands from the recorded path if the records tell it.

## Expectation, written now

The echo 25 to 35 points (holding the motion has 33), HAct 2 alone 45 to 55, the planner near that. 1, 2 and 3 pass. Reason it may fail: made pictures are a world HAct 2 has not seen, and simulated scenes brought it nothing in training.

## What follows a fail

1 or 2 fails: hide the motion in a share of the training scenes and train with starts beside the path (moved ground map, `shift` and `turn`, options that exist). 3 fails: HAct 2 does not read made pictures; then this set says nothing about copying, and the card is reported as undecided on that point.
