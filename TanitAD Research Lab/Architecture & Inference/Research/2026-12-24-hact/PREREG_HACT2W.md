# Card H-HACT2-22: does HAct 2 drive by what it sees, or does it carry its own motion on? (reading, no training)

PI, 2026-12-28: "can we also proove and assure that our system is not mimicing the ego data and just predicting ego motion data as trajectory". Sealed before any number below was read.

## What is asked

HAct 2 reads the car's measured speed, acceleration and yaw rate and the turn command. In recordings these say a lot about what the driver does next. A model that only carries them on would look good wherever the driver keeps on. NAVSIM leaves out many scenes in which keeping on is enough, but that is an argument, not a proof.

Model: Tf0, the adopted scorer, with the planner's 149 plans, on D (8,424 scenes, 75 logs, no arm trained on them). Its own goals (places at 2, 4, 6 s, read off the picture, no planner in them) are read beside its picks.

**The echo** = a network that sees speed, acceleration, yaw rate and turn command and nothing else, taught the driven path on the same 82,977 training scenes. It is the best copy of ego motion we can make, and it goes through every read below as the control that must fail.

## Reads and marks

"Off the echo" = place after 4 s minus the echo's place after 4 s, ahead and to the side.

| | read | scenes | passes if |
|---|---|---|---|
| **1 beats the echo** | official score of the picks minus that of the echo's drive | all of D | lower end at least +15 points |
| **2 same motion, other scene** | off the echo: the pick against the driver, correlation | all of D | ahead and to the side, lower end each at least 0.5 |
| **3 the picture decides** | the model gets the pictures of another recording with nearly the same speed, acceleration, yaw rate and the same command; everything else stays | 1,200 of D, 16 per log | its 4 s goal follows the driver of the picture (weight, lower end at least 0.5, ahead and to the side) and not the driver of its own motion (weight, upper end at most 0.2); the picks lose points (upper end below 0) |
| **4 when keeping on is wrong** | the driver ends 3 m or more from where keeping speed and direction leads: score minus the echo's; leaves from standstill; stops | D | score lower end at least +15; at least 60 % of the starts and 60 % of the stops are picked |
| **5 not led by the driver's hands and feet** | acceleration and yaw rate set to 0; speed told 20 % too high or too low | the 1,200 | without the two, picks lose at most 1.0 point (lower end at least -1.0); the 4 s goal follows a false speed by at most half of what carrying it on would give (upper end at most 0.5) |

**NOT AN ECHO** if 1, 2, 3 and 4 pass. **DOES NOT LEAN ON THE DRIVER'S ACTION** if 5 passes. Whatever fails is reported as failed.

Weights in read 3: least squares of the 4 s goal off the echo on both drivers' places off the echo. Start = under 0.5 m/s now, 3 m or more driven in 4 s; picked if the pick drives 2 m or more. Stop = over 3 m/s now, under 0.5 m/s after 4 s; picked if the pick is under 1 m/s then. Paired bootstrap over logs, B 2,000, 95 %: another draw of drives, not another training run; one training seed. Tier: open loop, other traffic does not react.

Controls: the echo must fail reads 2 and 4 (correlation near 0 by its making); the model run on the processor repeats the stored picks (at least 98 %); for scale, both inputs are also exchanged with a scene of any motion: once the picture alone, once the motion alone.

## Expectation, written now

1 passes by 25 to 35 points. 2 passes ahead and to the side (0.7 to 0.9), helped by the planner's plans, which come from the same picture. 3: goals follow the picture by 0.6 to 0.9; the picks lose 5 to 15 points. 4 passes on the score, starts are the weak place (a driver who has begun to roll shows it in his acceleration). 5: under 1 point lost; the speed is followed by 0.3 to 0.6, so this mark may fail.

## What it cannot show

Speed, acceleration and yaw rate still come from a recorded drive. The strict test puts the car where the recorded driver never was, with the picture seen from there: the 5,462 simulated follow-up scenes of NAVSIM v2 (on the Thor) do that. It needs the graphics card and so the PI's go.

## What follows a fail

3 or 4 fails: hide the motion in a share of the training scenes (acceleration and yaw rate always, speed in half), as one more option of the next run. 5 fails: the same, for the two inputs that failed; the speed stays, a car must know it.
