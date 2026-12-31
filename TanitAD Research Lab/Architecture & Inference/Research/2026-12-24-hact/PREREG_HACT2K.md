# Test card: the first twenty archives of simulated scenes (H-HACT2-11)

Frozen 2026-12-26, before any arm has trained on a simulated scene; the other archives are still being made. It does not change `PREREG_HACT2J.md`: the arm with all archives runs as sealed there, whatever this one says. PI go for the retraining (2026-12-25) and for the data (2026-12-26) as quoted there. The sha256 is in `PREREG_HACT2K.md.sha256`.

## 1. Why now

* **More work on the recorded scenes brings nothing on new drives** (MEASURED, `RESULTS_HACT2I.md`, D, one seed): after 3 passes 93.91, after 8 passes 93.73, while scenes trained on rise from 94.48 to 96.28; a learning encoder +0.03 [-0.16, +0.22]; two runs together +0.04 [-0.08, +0.17]. Of what was tried only more scenes moved D (+0.87 for 83,000 in place of 25,000).
* The machine is free until all archives are ready. One fifth to one third of them says early whether simulated scenes are learned at all and whether that carries over, and it takes the whole path (join, scoring caches, pictures, gate, training, read) once before the long run needs it.

## 2. The arm (seed 0)

**Xf0** = Bf0 (same start, two passes, same rates, encoder as published) with the archives `pdm0_000` to `pdm0_019` as a third pack: 17,818 simulated scenes beside 82,977 recorded ones, 100,795 in all, 6,300 steps (Bf0: 5,186). Twin: **Bf0**, already there and read (D 94.14).

Held back from this arm: `pdm0_020` and `pdm0_021` (1,752 scenes), other moments, often of drives that are trained on.

## 3. Bars (D, 8,424 scenes, 75 drives)

1. **Claim** "a first part of the simulated scenes already makes better picks": Xf0 minus Bf0 at least **+0.15** PDMS, interval above 0.
2. What follows, fixed now:
   * **met:** the second part of the simulated scenes (55,000 more) is made as soon as the first is done;
   * **not met, and on the held-back simulated scenes Xf0 gains 2 points or more over Bf0:** they are learned there and D does not move. Then the gap between simulated and recorded pictures is worked on while the full arm trains (first: telling the model during training which kind it looks at), and the second part waits for the read of the full arm;
   * **not met, and the gain there is below 2 points:** they are not learned in two passes; the full arm's plan for that case (`PREREG_HACT2J.md`, section 4, point 5a) is prepared.
3. Reported whatever it says: Xf0 minus Mf0, Tf0 and PL, R1, D by speed and city, every separated-worse row, points left on trained scenes.

Xf0 is not a candidate for navtest and is not joined with other arms for it.

## 4. Expectation, written now

Xf0 minus Bf0 +0.1 to +0.4; on the held-back simulated scenes +5 to +10. The interval on D is about 0.2 to each side for two runs from one start, so a true gain of +0.15 would show only about one time in three: a miss of bar 1 is weak evidence against the full arm, and it is said so.

## 5. Interval

Paired bootstrap over logs, B 2,000: another draw of drives, not another training run. One training seed per arm. The arm also trains 1,114 steps longer than its twin. NAVSIM v1.1 PDMS, open loop, other traffic does not react.
