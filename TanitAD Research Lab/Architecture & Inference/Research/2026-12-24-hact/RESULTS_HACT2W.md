# Result, first part, of card H-HACT2-22: HAct 2 is not a copy of its own motion on recorded scenes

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

**Verdict so far: open.** NOT AN ECHO needs read 3 as well; DOES NOT LEAN ON THE DRIVER'S ACTION needs read 5. The strict test on 5,462 simulated scenes, where the car stands beside any recorded drive, is card H-HACT2-24 (`PREREG_HACT2Y.md`), sealed 09:54Z.
