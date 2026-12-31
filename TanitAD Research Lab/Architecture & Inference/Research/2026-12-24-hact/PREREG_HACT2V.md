# Card: 63,135 further moments outside Las Vegas (H-HACT2-21)

Sealed 2026-12-30, before the joined run Uf0 (card H-HACT2-28) is read and before anything is trained on these moments. The training needs the PI's go. It takes the place of `DRAFT_CARD_HACT2V.md`.

## 1. Why

More moments of known recordings teach: +0.55 [+0.20, +0.91] on D for 3.3 times as many (`RESULTS_HACT2N.md`). We train on 65 % Las Vegas, navtest has 33 %. Best run Tp0 stands at 93.47 on navtest, driving alone; the goal is 95, the best published 95.3.

## 2. The data, MEASURED 2026-12-30 (`thor/new_look.py`)

One more pack beside the 82,977 scenes: 63,135 moments of 417 recordings (Boston 29,991, Singapore 15,376, Pittsburgh 17,768), front pictures only. All chosen moments came through, 0 of 178 archives missing. None is a scene we train on, none belongs to a drive of D or R1. 376 of the recordings give scenes to our training already, 41 are new. The same planner's 149 plans, the same official scorer.

| | new moments | scenes so far |
|---|---:|---:|
| driven path known to 4 / 6 / 8 s | 100 / 99.4 / 98.4 % | 99.7 / 99.0 / 97.9 % |
| place after 30 s known | 87.0 % | 88.3 % |
| best of the 149 plans, mean score | 0.927 | 0.991 |
| the planner's own pick | 0.781 | 0.879 |
| speed, 10 / 50 / 90 % | 0.0 / 5.6 / 9.9 m/s | 0.7 / 4.4 / 9.2 m/s |
| standing | 13.4 % | 8.3 % |
| turn command unknown | 6.7 % | 0 % |
| lane changes | 689 (1.09 %) | 938 (1.13 %) |

**They are not drawn like our scenes.** The official list leaves out moments that are easy for a car that keeps its speed, moments in which the human's own drive scores badly, and moments without a turn command. That is why the best plan is worse here. They hold no later pictures: they teach goals, choice, path and road users, not the prediction of the next picture.

## 3. The arm and its twin: decided by a rule, before Uf0 is read

* **If Uf0 passes mark 1 of its card (it drives alone at least as well as Tp0 less 0.2, lower end at least -0.5, no collision, on the road and time to collision not separated worse): arm Nu0** = Uf0's recipe and these moments. Twin Uf0. Steps with all six cameras see a new moment with its front picture only.
* **Otherwise: arm Np0** = Tp0's recipe and these moments. Twin Tp0.

Two passes, seed 0, 9,132 steps. No option differs from the twin's (`hact2_gate.py`, profiles h2-Nu0 and h2-Np0). Both recipes learn from 48 of HAct 2's own plans per scene, so the new moments get theirs in the same way as the others did: the same maker 8c01f5a718fb17e8, the same shapes and push, NAVSIM's scorer. Two passes over more scenes are also 1.76 times as many steps; Zf0 shows that longer training on scenes that do not carry over brings +0.05 (`RESULTS_HACT2J.md`).

## 4. Marks (D, 8,424 scenes, 75 recordings; form P, driving alone, its price on doubt chosen on R1; paired bootstrap over recordings)

1. **CLAIM** "further recorded moments make better picks": arm minus twin at least +0.25, interval above 0.
2. **ADOPT**: at least +0.15, interval above 0; no collision, on the road, time to collision and direction not separated worse; R1 not separated worse.
3. **NOTHING LOST** (Nu0 only): no mark of card H-HACT2-28 that Uf0 passed is failed.
4. If mark 1 fails while the picks on the new moments themselves are learned, the choice of the moments is the next suspect: read by kind (A turning or changing speed, B a little, C keeping on or standing) and by city.

Beside, no marks: form B, every term, D by city, the four families on R1, every separated-worse row, room to the road user ahead. Navtest is read only on a go of its own, once, if mark 2 holds. One training seed: the interval speaks of other drives, not of another training run; between two seeds of Tf0's recipe lie 0.09 (P) and 0.23 (B).

## 5. Expectation, written now

D +0.2 to +0.5; navtest +0.3 to +0.8. Mark 1 one chance in two, mark 2 three in five.

## 6. Order and cost

1. Their own plans: encoder numbers and goals, about 1.5 h of the graphics card (ESTIMATED from the two sets before: 57,814 scenes took 1,052 s after the encoder); in parts, because the numbers of all pictures do not fit on the disk.
2. Scoring records and scores, processor only, beside a running training: about 0.9 s per record and core (MEASURED on cam_199), 63,135 records in parts, then 149 plans each: 5 to 7 h.
3. Launch check on the landed commit, then the training: 21 h (Nu0, 8.5 s per step MEASURED on Uf0) or 12 h (Np0, 4.77 s, MEASURED on Tp0).
4. The pictures (21 GB) lie on the dev box, `F:/TanitAD-scratch/hact_open_keep`, checksums beside them. They come back when Uf0's training has ended and the stored numbers `work2/px/cells.npy` (17.6 GB, re-creatable) are gone.

The launch check changes for this arm, each with its test: a list of side pictures may say that its scenes have front pictures only, and is refused when it names any, or when no list of the run names one; pictures whose numbers are not kept are bound by file; the encoder at its start is compared on pictures whose numbers are kept.
