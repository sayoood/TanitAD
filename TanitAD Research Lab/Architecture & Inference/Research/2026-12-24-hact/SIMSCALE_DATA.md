# Simulated scenes (SimScale) for HAct 2: how they are made ready, and what was checked

PI, 2026-12-26, on the question whether the simulated scenes may be downloaded: *"The Thor does not have enough space for it, you can download to my google drive [account name left out] which has 20 TB and use it chunkwiese on the Thor"*.

## Why
The closest published system trains on real scenes plus these simulated ones: DrivoR (arXiv 2601.05083, table 1, PUBLISHED, banked) 93.1 on the training split, 94.0 with 65,000 and 94.6 with 134,000 simulated scenes. SimScale is arXiv 2511.23369; data `OpenDriveLab/SimScale` on Hugging Face (apache-2.0). The first part (`synthetic_reaction_pdm_v1.0-0`) holds 65,026 scenes in 66 picture archives, 609 GB; the second 55,000 scenes, 518 GB. (MEASURED from the published file list, `sim_list.json`.)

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

## What this is not
No model has been trained on these scenes yet. The training arm gets its own card before launch; whether it starts from the encoder run or from the frozen encoder depends on the read of H-HACT2-9.

## Files
Thor `/home/nvidia/hact/sim/` (packed scenes in `keep/`, deletions in `DELETIONS.log`); scripts in `sim/` next to this file.
