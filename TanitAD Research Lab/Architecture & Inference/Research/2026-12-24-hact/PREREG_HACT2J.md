# Test card: simulated scenes beside the recorded ones (H-HACT2-10)

Frozen 2026-12-26 while Tf0 was training (step 2,150 of 5,186, unread) and before any arm had trained on a simulated scene. PI go for the retraining: "Analyze all weaknisses, improve them then retrain. Our declared goal is defintely a world model and hirarchacy driven 95 + score" (2026-12-25); for the data: "you can download to my google drive [account name left out] which has 20 TB and use it chunkwiese on the Thor" (2026-12-26). The sha256 is in `PREREG_HACT2J.md.sha256`.

## 1. Why this lever

* **What more scenes brought** (MEASURED, D, one seed): 83,000 in place of 25,000 recorded scenes gave +0.87 [+0.43, +1.27], most of it in distance kept, where five changes of the design had brought nothing.
* **Where the best model is weak, these scenes are rich** (MEASURED, first archive, 888 scenes, `sim/ZERO_SHOT_MF0.txt`): the planner's pick collides in 14 % of them (1.6 % on D). Mf0, which never trained on such, gets 79.57 where 95.14 is possible; what it loses is distance and collisions.
* **PUBLISHED, read in the paper** (DrivoR, arXiv 2601.05083, table 1, navtest): training split 93.1; with 65,000 simulated scenes 94.0; with 134,000 94.6. DriveZero (arXiv 2609.06055, table 4): 94.8, with 237,000 more 95.3.

## 2. The change

The first part of SimScale (reactive road users, planner as the expert): 57,821 scenes after every scene of a drive that has scenes in D or R1 is left out (`SIMSCALE_DATA.md`); 914 of them are held back (section 4), so **56,907** are trained on (fewer if some fail in the preparation; the number is reported). They are one more pack: the same planner's 149 plans, the same official scorer, the same losses, no weight of their own. They hold no picture later than t0 and no record later than 4 s, so they teach the picks, the reasons and the imagined map up to 4 s, but not the foreseen picture.

## 3. Arms (seed 0). Which one runs is fixed by the read of `PREREG_HACT2I.md`

| arm | runs if | recipe | its twin, already there |
|---|---|---|---|
| **Zf0** | Tf0 meets bar 2 of that card | exactly Tf0's: same start, two passes, same rates, the encoder learns; scenes 82,977 + 56,907 | Tf0 |
| **Af0** | Tf0 does not | exactly Bf0's: same start, two passes, encoder as published; needs the numbers per patch of 113,814 pictures first (36 GB on Thor, about 3 h of GPU) | Bf0 |

Steps: two passes over 139,884 scenes are 8,742 (Tf0 and Bf0: 5,186). A twin with more passes over the recorded scenes is not run at first; without it a gain is "these scenes and the longer training they bring", and it is said so.

## 4. Bars (D, 8,424 scenes, 75 drives; twin = Tf0 for Zf0, Bf0 for Af0)

1. **Claim** "simulated scenes make better picks": new arm minus twin at least **+0.3** PDMS, interval above 0.
2. **Recipe:** new arm minus the best form that `PREREG_HACT2I.md` left (its final form) at least **+0.2**, interval above 0; NC, DAC and distance kept not separated worse than the twin; R1 not separated worse than the twin.
3. **Final form if bar 2 holds:** the new arm and its twin decide together (mean of their scores, nothing tuned) if that is at least +0.2 better than the new arm alone, interval above 0; else the new arm alone. The careful rule as in `PREREG_HACT2E.md`.
4. **Navtest:** if bars 2 and bar 3 of `PREREG_HACT2.md` hold for that form, it is read once there against bar 4 of that card. The form that `PREREG_HACT2I.md` leaves may have been read there before; then both values are reported with the count of reads, and nothing is chosen by navtest.
5. **If bar 1 fails:** the arm's picks on held-back simulated scenes tell which case it is. (a) It did not learn them either (gain over Mf0 there below 2 points): the training is too short, two passes more. (b) It learned them and D did not move: the gap between simulated and recorded pictures is the next thing to work on, first by telling the model which kind it looks at during training.
6. Reported whatever it says: every separated-worse row, the four families on R1, levels removed, points left on the training scenes, D by city.

**Held back from training for point 5:** the last two archives of the part, `pdm0_064` and `pdm0_065` (895 + 19 scenes); they are used for nothing else. Other moments of the same drives are trained on, so they show whether simulated scenes were learned, not how the model does in new places.

## 5. Expectation, written now

New arm minus twin +0.3 to +0.9, most of it in distance kept and collisions; navtest for the final form 93 to 95. Reasons it may be less: the rendered pictures lack the car's own reflection and the brightness steps between cameras, so a network can tell them apart; and most of them show places the recorded scenes already show.

## 6. Interval

Paired bootstrap over logs, B 2,000: another draw of drives, not another training run. One training seed per arm. NAVSIM v1.1 PDMS, open loop, other traffic does not react.
