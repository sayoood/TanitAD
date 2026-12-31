# Test card: a teacher that is told where road users are, and the car's model that learns from it (H-HACT2-12)

Frozen 2026-12-27, before any of its arms has trained. PI, 2026-12-27, on the question whether to add the teacher arm's code and its two launch-check options to the repo and to train it on Thor before the long run: *"Yes, teacher first"*. The bars are those of `DRAFT_CARD_HACT2L.md`, written before the read of `RESULTS_HACT2K.md`; nothing in them has changed. `PREREG_HACT2J.md` stays as sealed and runs after this. The sha256 is in `PREREG_HACT2L.md.sha256`.

## 1. Why

`DIAGNOSIS_HACT2_PROGRESS.md`: beliefs are right on average but not sharp; +3.2 points lie in knowing which plans go wrong. Today's labels say how a scene ended, once. The same picture can end either way, so the model learns noise, and after three passes it learns it by heart (`RESULTS_HACT2I.md`). PUBLISHED: DriveZero (arXiv 2609.06055) teaches its camera model with a policy that sees the true road users and the map, and reaches 94.8 without any human drive; its teacher reaches 95.8.

## 2. The arms (each goes on from the same start as Bf0, two passes, encoder as published)

* **Of0, Of1: the teachers.** Bf0's model, also told for every ground cell where the nearest road user stands, how it is turned, how large it is and how fast it moves. Each trains on one half of the training drives (whole recordings, about 41,500 scenes). They are never a car: the reader refuses them unless asked.
* **The beliefs.** Every training scene is judged by the teacher that never saw its drive.
* **If0: the student.** Bf0's model, data, order and steps. Of the two labels that only say how it ended (when a plan fails, how far the reference gets) 0.8 is replaced by the teacher's belief. At inference it gets what Bf0 gets: pictures, command, measured motion.

Goal and situation: the teacher's extra input is the recorded boxes. No goal and no output of a situation classifier is involved, and nothing of the teacher is present at inference.

## 3. Bars (D, 8,424 scenes, 75 logs)

1. **Teacher:** the mean of Of0 and Of1 minus Bf0 at least +0.5, interval above 0. If not met, knowing the present exactly does not help this model, no student is trained, and the lever is closed; what is left is others' intentions, that is more scenes.
2. **Student, claim:** If0 minus Bf0 at least +0.3, interval above 0.
3. **Student, recipe:** at least +0.2, interval above 0; collisions, road, distance and R1 not separated worse. Then the next full run learns this way.
4. Reported whatever it says: four families, every separated-worse row, points left on trained scenes, how well the teachers' beliefs fit on the other half and on D.

`PREREG_HACT2J.md` stays as sealed. No navtest read from this card.

## 4. Cost

MEASURED step time 0.86 s: teachers about 40 min each, beliefs about 15 min (ESTIMATED), student about 75 min. With launch checks and reads about 4 h in all. It goes before the long run Zf0; the second seed Tf1 is laid aside at a saved step and finished later.

## 5. Expectation, written now

Teachers +0.7 to +2; student +0.1 to +0.5. Reasons it may fail: the start has seen all labels for three passes, so the teachers are not wholly strangers to the other half; the ground cells are about 2 m wide, coarse for a check that is decided within 0.5 m.

## 6. Interval and scope

Paired bootstrap over logs, B 2,000: another draw of drives, not another training run. One training seed per arm. NAVSIM v1.1 PDMS, open loop, other traffic does not react. The teachers train 2 passes over half of the drives, Bf0 2 passes over all of them: that is to the teachers' disadvantage and is not corrected for. The two teachers are scored one by one and the scores averaged; their beliefs are not joined. D is held out from every training set here, and it has been read many times for design choices, so its level is not a claim about navtest.

If bar 1 is met and the student misses bar 2, the next step is looked at with the teachers' own fit (too vague a label, or a student that cannot see what the teacher is told); the weight 0.8 is not tuned on D.
