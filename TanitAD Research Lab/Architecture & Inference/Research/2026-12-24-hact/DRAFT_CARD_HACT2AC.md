# Draft card H-HACT2-28: one model that has everything (arm Uf0)

Draft of 2026-12-29. **Approved the same evening ("Yes, join them all"); the sealed card is `PREREG_HACT2AC.md`.** It answers the PI's question of 2026-12-29: "I thought that we seperated the latents for the different abstraction levels, I thought also that we knwo consider up to 30 seconds in the strategic layer and that we are able t output tactical behavior... Did we implement the camera setup agnostic crequiremenst". Each part exists and was trained, but in different runs:

| part | run | score on D against its twin | in the best driver Tp0 | in Vf0 (approved, starts when its pictures are there) |
|---|---|---|---|---|
| a latent space of its own per level (`w_spread` 0.002) | Ft0 | -0.05 [-0.26, +0.17] | no | no |
| strategic view to 30 s, named manoeuvres (`w_far`, `w_man` 0.05) | Jf0, with our own data and the cuts | -0.32 [-0.56, -0.05] for the three together | no | yes |
| a set of cameras (`cams` 0.5) | Jf0 | the same number | no | yes |
| six real cameras, rows behind the car, own motion hidden (`around` 0.7, `back` 20, `hide` 0.5) | none yet | | no | yes |
| learning from its own plans (`k_free` 48) | Tp0 | +0.27 [+0.09, +0.49] | yes | no |

## The arm

**Uf0 = Vf0's recipe of card H-HACT2-23 plus `w_spread` 0.002 and `k_free` 48** with the free plans Tp0 learned from. Same scenes, same start, 2 passes, no own data set. No line of the trainer forbids the options together (read in `hact2.py` and `hact2_train.py`), but no step has ever run with all of them: that is the first thing to test.

## Marks (to be sealed before the start)

1. **Drives as well as the best:** P on D with six cameras, Uf0 minus Tp0: at least -0.2, lower end at least -0.5; no collision, on the road and time to collision not separated worse.
2. **Levels:** marks B, C, D of card H-HACT2-15 (places at 10, 20, 30 s; what comes next; named manoeuvres), against the same table without a picture.
3. **Spaces:** marks B and C of card H-HACT2-17 (no collapse; upper levels keep what lasts).
4. **Cameras:** marks 2, 3 and 4 of card H-HACT2-23 (sees around; any car; one camera fails).
5. **Own motion:** mark 5 of card H-HACT2-23.
6. New, because it was never tested: **another resolution and another mounting place.** Pictures at half the scale, and pictures drawn again from a camera 0.5 m lower and 0.5 m to the side as far as the ground allows it: reported, no mark, since training never saw them.

## For and against

* For: one model instead of three, and the only one that meets the PI's definition of the levels, is free of the camera set and has the gain of Tp0.
* Against: with everything new at once a loss cannot be traced to its part. Vf0 alone answers the camera question more cleanly. ESTIMATED time: 13 to 15 hours on the Thor, against 13 for Vf0; the two do not fit in one night.
* If mark 1 fails: Vf0 as approved is the next run, and the difference between both says what the two added parts did.

## Needed before a start

The PI's go; a launch profile of its own (`h2-Uf0`) with a deliberate fault for the two added options; one real step on the processor; the full test suite from the frozen tree.
