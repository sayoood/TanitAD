# Draft card: the further moments outside Las Vegas (H-HACT2-21)

DRAFT, 2026-12-28, brought up to date 2026-12-29. Not sealed, nothing trained. Sealed when the data is there and the base is fixed; the training needs the PI's go.

## 1. Why

More moments of known recordings teach (`RESULTS_HACT2N.md`: +0.55 [+0.20, +0.91] on D for 3.3 times as many). We train on 65 % Las Vegas, navtest has 33 %. Tf0 stands at 89.7 to 90.9 on navtest outside Las Vegas and at 95.4 there.

## 2. The change

63,135 moments of 417 recordings (Boston, Pittsburgh, Singapore; `thor/open_pick.py`, sha256 136dfcae1a0c3869), none of a held-back drive, as one more pack beside the 82,977 scenes: the same planner's 149 plans, the same official scorer, the same losses. Fewer if some fail in the preparation; the number is reported.

Not the same as our scenes: the official list leaves out moments that are easy for a car that keeps its speed, or in which the human's own drive scores badly.

**Checked 2026-12-29 on the finished archives cam_126 and cam_127 (683 moments).** Their records hold the driven path and the road users up to 8 s: the path equals the recording's own poses to the millimetre at every step of 0.5 s (cam_127, `thor/open_late_check.py`). The join was written for simulated scenes, whose records end after 4 s, and would have marked everything later as not recorded, the 4 to 6 s of the tactical level included, without a word. `hact2_data.py join --real` keeps it, gives a moment its own name so that one that is a training scene already is found, and refuses mixed archives, a forgotten or wrongly given `--real`, and records that do not go on after 4 s. Rehearsal: 683 scenes, 99.6 % of the path from 4 to 8 s there, the same fields as the training pack, no moment shared with our packs. These moments bring no later pictures: they teach goals, choice, path and road users, not the prediction of the next picture.

## 3. The arm and its twin

**Va0**: the recipe of the form that is adopted when the data is ready, two passes, seed 0. Since 2026-12-29 that is Tp0 (trained on 48 of its own plans a scene as well, `RESULTS_HACT2O.md`), so the new moments need the official judgement of their own plans too: goals from Tf0 (encoder numbers, graphics card), then the scorer on the processor. If the navtest reading of Tp0 (card H-HACT2-27) puts its adoption back, the recipe is Tf0's. Twin: that form. Two passes over more scenes are a longer training; Zf0 shows that a longer training on scenes that do not carry over brings +0.05 (`RESULTS_HACT2J.md`).

## 4. Bars (D, 8,424 scenes, 75 logs)

1. **Claim** "further moments make better picks": Va0 minus twin at least +0.25, interval above 0.
2. **Recipe:** at least +0.15, interval above 0; no collision, on the road, distance kept and direction not separated worse, R1 not separated worse.
3. **Navtest** if bar 2 holds: read once, reported whatever it says, nothing chosen by it.
4. If bar 1 fails and the picks on the new moments are learned: the choice of the moments (the easy ones) is the next suspect; read by group of the choice (A, B, C).
5. Reported: D by city, four families on R1, every separated-worse row.

## 5. Expectation, written now

D +0.2 to +0.5, navtest +0.3 to +0.8.

## 6. Order and cost

After the download (1.24 TB streamed, about 28 GB kept, not about 20 GB as first written; the finished pieces lie on the dev box, `F:/TanitAD-scratch/hact_open_keep`, and come back to the Thor when the six cameras are read and the px and p1 numbers, 31 GB, are gone). About 3 hours of training on the Thor, ESTIMATED from Zf0.
