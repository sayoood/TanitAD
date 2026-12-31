# Test card: training against learning scenes by heart (H-HACT2-7)

Frozen 2026-12-26, before any training of the arms below, while Ea0 of `PREREG_HACT2F.md` was training and unread. PI go, 2026-12-25: "Analyze all weaknisses, improve them then retrain. Our declared goal is defintely a world model and hirarchacy driven 95 + score". The sha256 is in `PREREG_HACT2G.md.sha256`.

## 1. What was found (MEASURED; `read/H2_READ_S5D.txt`, `read/H2_BY_HEART.txt`, `read/H2_VIEWS_MA0.txt`)

* **The real drive did not help:** Da0 minus Ma0 -0.04 PDMS [-0.30, +0.24] on D, distance kept +0.06 [-0.29, +0.45]. Bars 1 and 2 of `PREREG_HACT2F.md` are not met; +0.7 to +1.5 was expected there. That the true boxes explain the verdicts better on the driven path says what the labels follow, not what the model lacks.
* **What limits the picks is new drives.** The same arms on 4,011 scenes of 56 logs they were trained on, and on D:

| | points left against the best plan | distance kept | believed | log loss of the distance belief, all plans | road users' map, off by (2 s) |
|---|---|---|---|---|---|
| Ma0, training scenes | 3.09 | 99.15 | 98.90 | 0.153 | 0.113 |
| Ma0, D | 6.28 | 95.00 | 98.93 | 0.322 | 0.139 |
| Da0, training scenes | 3.03 | 99.10 | 98.96 | 0.149 | |
| Da0, D | 6.32 | 95.06 | 99.04 | 0.319 | |

  The planner alone leaves 12.1 points on the training scenes and 11.4 on D: the sets are about equally hard. Half of what Ma0 leaves on D is not left on scenes it knows. On new drives it believes in its picks as firmly as on known ones.
* **It leans on the exact place of its map.** The same scene with the ground map moved by 1.7 m costs Ma0 0.34 points [0.03, 0.64], turned by 4 degrees 1.03 [0.48, 1.61], seen in a mirror 1.94 [1.38, 2.64], though nothing in the world has changed.

## 2. The change (training only; no weight added, 292 M in all as before; at inference nothing changes)

* **Mirror:** half of the training scenes are seen in a mirror along the car's middle line: the patches of the picture, the camera, road users, plans, driven path, turning, turn command. What a plan is worth stays.
* **Moved map:** every training scene's ground map lies turned by up to 10 degrees and moved by up to 2 m each way; picture and scores stay, all places move with the map.
* **Dropout 0.1** in the attention blocks, the goals and the plan reading.

Checked: on 1,200 scenes of D, Ma0, which never saw such scenes, still picks 90.67 (mirrored), 89.31 and 87.98 (turned by 10 degrees), 92.25 (moved by 2 m) against 92.23; with a planted fault (picture not mirrored, map turned the wrong way for the picture) 52.67 and 57.45. The older arms are the same bit for bit in the new code.

This is the known remedy for detection on ground maps (BEVDet, arXiv 2112.11790, reports that augmenting the ground map was needed against overfitting; INHERITED, not re-read here).

## 3. Arms (25,163 scenes, 10 passes, seed 0)

* **Ra0** = Ma0 with all three. Parent Ma0.
* Only if Ra0 misses bar 1: **Sa0** (mirror and moved map without dropout), if the points left on the training scenes show that dropout held the learning back (Ra0 leaves more than 5.5 there); otherwise nothing more is trained small.

## 4. Bars on D

1. **Ra0 minus Ma0 at least +0.5 PDMS, interval above 0** (one seed is enough by the first card's rule: twice the distance of PL's two seeds is 0.44).
2. Read beside it and reported whatever it says: distance kept, NC, DAC, EP, direction, turn command with every separated-worse row; the points left on the training scenes; R1; the four families; levels removed, present map in place of the imagined one, a random other future.
3. **Recipe of the full runs:** R if bar 1 holds; else S if Sa0 was trained and clears the same bar against Ma0; else what `PREREG_HACT2F.md` bar 3 gives. If that card adopts Da0 or Ea0, this card stops and is written anew on that recipe before any arm of it is trained.
4. **Several layouts at inference** ("o, m, a, b": as it is, mirrored, moved ahead and left, moved back and right; mean of the scores, one set of weights): used in every form of the full arms if on D the mean of the four on the adopted small arm (Ra0 or Sa0) is at least +0.2 above that arm as it is, interval above 0. For Ma0 it is not (+0.03 with two moved, -0.22 with the mirror; section 1).

## 5. Order of work, changed by this card before any full run was read

Ea0 is finished and read as sealed. Then Ra0. The full runs (seeds 0 and 1) wait for it. Then, unchanged: `PREREG_HACT2D.md` (joint pick or single), `PREREG_HACT2E.md` (careful rule or built-in), bar 3 of `PREREG_HACT2.md`, navtest once if it holds, against bar 4 there as written.

## 6. Expectation, written now

Ra0 minus Ma0: +0.4 to +1.2 PDMS, distance kept +0.5 to +1.5; 4 to 5 points left on the training scenes instead of 3.1. Four layouts on Ra0: 0 to +0.3. With three times the scenes the same change is worth less, because more scenes work against the same fault. Navtest 91.5 to 93.5 as before; 95 is not expected from this step.

## 7. Interval

Paired bootstrap over logs, B 2,000: another draw of drives, not another training run. NAVSIM v1.1 PDMS, open loop, other traffic does not react.
