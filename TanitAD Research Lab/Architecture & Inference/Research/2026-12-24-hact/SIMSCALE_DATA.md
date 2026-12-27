# Simulated scenes (SimScale) for HAct 2: how they are made ready, and what was checked

PI, 2026-12-26, on the question whether the simulated scenes may be downloaded: *"The Thor does not have enough space for it, you can download to my google drive [account name left out] which has 20 TB and use it chunkwiese on the Thor"*.

## Why
The closest published system trains on real scenes plus these simulated ones: DrivoR (arXiv 2601.05083, table 1, PUBLISHED, banked) 93.1 on the training split, 94.0 with 65,000 and 94.6 with 134,000 simulated scenes. The same table has 93.7 for the real scenes of the training and validation split together, and the paper does not say from which of the two the runs with simulated scenes start: the gain is +0.3 or +0.9 for 65,000 and +0.9 or +1.5 for 134,000. SimScale is arXiv 2511.23369; data `OpenDriveLab/SimScale` on Hugging Face (apache-2.0). The first part (`synthetic_reaction_pdm_v1.0-0`) holds 65,026 scenes in 66 picture archives, 609 GB; the second 55,000 scenes, 518 GB. (MEASURED from the published file list, `sim_list.json`.)

## What a scene is
A real nuPlan / NAVSIM training scene whose car was moved to another place and whose road users react; 4 past and 8 future frames at 2 Hz, 8 cameras, the same record format as NAVSIM. Our tools read it without a change to the landed training code.

## Rules
1. **Held-out drives stay out.** 7,205 of the 65,026 scenes come from a drive (date + vehicle) that has scenes in D or R1. They are dropped before anything else. 57,821 stay; for 52,422 of them the real scene is in our training sets. (MEASURED, `sim_over.py`, `split_pdm0.json`.)
2. **Only the pictures we read.** Three front cameras at the four past moments: 12 of 32 pictures. The archive is cut while it streams and its published sha256 is checked over the full stream; a cut archive is 3.5 GB instead of 9.4 GB.
3. **The fifth second.** NAVSIM's scorer looks up to 1 s past the 4 s it scores (time to collision); these scenes end at 4 s. Two frames are added in which every road user goes on at the speed of its last half second. The official scorer is not changed.
4. **What stays on Thor per scene**: the planner's 149 plans, their true scores and the scorer's extras in the format of the other training sets, and two stitched pictures (0.5 s ago, now) as JPEG, quality 95. Everything else is deleted archive by archive.

## Checks (all MEASURED on Thor, CPU unless said)
| check | result |
|---|---|
| cutter on a known small archive: every kept picture byte for byte, three short answers fetched again, planted wrong checksum refused | pass (`t_sim_cut.py`) |
| copy loop of the Google notebook on a stand-in: one archive refused, second run fetches only that one, third run nothing | pass (`t_nb.py`) |
| first full archive | 1,000 scenes, 12,000 of 12,000 pictures, 0 incomplete, 0 broken, 877 s |
| rule 3 on 160 real scenes that have the recorded fifth second (23,840 plans, same plans scored twice) | 0.47 % of plan scores change (0.23 % up, 0.24 % down), mean PDMS 0.5329 both ways; the best plan by the rule's scores gives away 0.0077 by the recorded ones (`fifth_check.py`, `FIFTH_CHECK.txt`) |
| 24 scenes end to end (planner on the GPU beside the running training) | 24 of 24 scored and packed; 17 s of planner time; training stayed at 4.48 s per step |
| stitched pictures next to the real ones of the same scene | same layout, seams and borders; two differences a network could notice: the car's own bonnet reflection is missing, and there are no brightness steps between the cameras |

**First look at the scores (24 scenes, one planner, no interval, a hint and nothing more):** the best of the 149 plans averages 0.93 (0.99 on the 23 real scenes they come from) and the planner's own pick 0.58. Simulated scenes are harder, and leave more to choose.

## Where the data comes from
* **Now:** `sim_chain.sh` fetches archive after archive from Hugging Face; at most two are on Thor at a time. Line: 10.7 MB/s, so 13 to 15 minutes per archive, about 16 hours for the first part (ESTIMATED).
* **Through the PI's Google Drive:** `sim/SimScale_to_Drive.ipynb` (also in the Drive folder `TanitAD_SimScale`) copies the cut archives of both parts from Hugging Face to the Drive on Google's side, about 400 GB, nothing over the home line. It needs one run and one permission by the PI. Thor then needs a Drive client (rclone) and a read permission; `sim_chain.sh` uses the Drive copy as soon as both are there. Over the home line a cut archive takes about 5.5 minutes instead of 14.

## The first archive (888 scenes), MEASURED
* **How the current best model does there without having trained on such scenes** (Mf0, one seed, NAVSIM v1.1 PDMS, open loop, bootstrap over 119 drives = date + car; `sim/ZERO_SHOT_MF0.txt`, the same reader gives the known 93.73 on D):

| | planner's pick | Mf0 | best of the 149 plans |
|---|---|---|---|
| simulated, 888 scenes | 66.10 | **79.57** | 95.14 |
| D, 8,424 scenes | 87.74 | 93.73 | 99.16 |

  Mf0 minus planner: +13.47 [+11.07, +16.02]. The planner's pick collides in 14 % of the simulated scenes (1.6 % on D), Mf0's in 9 %; distance kept 83.2 for Mf0 (96.1 on D). The room to learn is three times that of D and lies where Mf0 is weak: distance and collisions. The real versions of most of these scenes are in Mf0's training set, so this is no test on unseen places.
* **Labels:** the launch gate's label check passes on the joined pack; 40 scenes scored again from scratch give the same numbers (largest difference 0.0); 98.9 % of the recorded collisions have a road user at the car at that time; every planted fault is caught.
* **The imagined map** beats "nothing moves" by 4 to 13 % at 0.5 to 2 s and 9 to 16 % at 1 to 4 s (D: 14 to 40 %).
* **Cost for a training that runs at the same time:** while the planner works on an archive (5 to 6 minutes), a training step takes 7.7 to 9.3 s instead of 4.5 s, so about 3 to 4 minutes are lost per archive (MEASURED on Tf0, steps 1900 to 2050). The 24-scene trial was too short to show this.
* **Pace:** 12 minutes of work per archive after the scoring caches were split over four processes (32 minutes before); the download sets the pace.

## In the training code (`hact2_data.py join`, `hact2_train.py`, `hact2_gate.py`)
The archives become one more pack. Two traps found while building it: (1) the two added frames hold the car's own pose of 4 s, so its path and the road users after 4 s are marked "not recorded" in the join; (2) a simulated scene carries the name of the real moment it starts from, so the join puts the round in front of the name (`pdm0-...`), otherwise 'the same scene twice' would have hidden in the training set. The join refuses held-out drives, double scenes and exchanged pictures (tests). 75 tests of HAct 2 pass.

## What is different from recorded scenes (2026-12-27, MEASURED on the published records; `RESULTS_HACT2K.md`, section 2)
* **The pictures are of another kind:** a linear classifier tells them from recorded ones without error (area under the curve 1.000 on other drives, control 0.475).
* **Other cars follow a rule (IDM)** from 4 s before the present moment on: they drive half as fast as the real ones at that time, stand 6.2 m from the recorded place (middle value) and slow down from 4.1 to 1.7 m/s in the 4 s that are scored. Real cars keep their speed.
* **No people on foot, no bicycles.**

## Training on them
The first arm (Xf0, 17,818 scenes) learned them (+6.66 on held-back ones) and is not better on recorded drives (+0.04 [-0.10, +0.19] on D). The full arm (Zf0, 56,907 scenes, encoder learns) is `PREREG_HACT2J.md`.

## Files
Thor `/home/nvidia/hact/sim/` (packed scenes in `keep/`, deletions in `DELETIONS.log`); scripts in `sim/` next to this file.
