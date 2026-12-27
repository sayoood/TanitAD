# Draft card: a teacher that is told where road users are, and the car's model that learns from it (H-HACT2-12)

DRAFT, 2026-12-27. Not sealed, nothing trained. The code is written and has not been run; its tests on Thor need the PI's OK, because they include changes to the launch gate (two new options need their own checks there).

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

MEASURED step time 0.86 s: teachers about 40 min each, beliefs about 15 min (ESTIMATED), student about 75 min. It fits into the hours in which the simulated scenes are still being made, in place of the second seed Tf1 (about 7 h).

## 5. Expectation, written now

Teachers +0.7 to +2; student +0.1 to +0.5. Reasons it may fail: the start has seen all labels for three passes, so the teachers are not wholly strangers to the other half; the ground cells are about 2 m wide, coarse for a check that is decided within 0.5 m.
