# DRAFT, not sealed: the joined HAct 2 goes on learning (H-HACT2-29, arm Wf0)

Written 2026-12-30, after `RESULTS_HACT2AC.md`, before Np0 is trained. Needs the PI's go. No number of Np0 was known.

## 1. Why

Uf0 has every part the PI asked for, but drives 0.14 below Tp0 and 0.41 below with the same picture. It learned six things in the time Tp0 had for one. Its levels, own spaces and view around the car work. What a longer training must bring back: the road (-0.31), direction (-0.28), comfort (-0.19).

## 2. The arm

Uf0's recipe, no option changed, **started from Uf0's own final weights** (not from their common ancestor 8c01f5a718fb17e8), so nothing already learned is learned again. Two passes, seed 1 (another order of scenes than the first two passes).

| rule, decided by Np0 | data | steps | time on the Thor (8.5 s per step, MEASURED on Uf0) |
|---|---|---:|---:|
| Np0 passes ADOPT (mark 2 of H-HACT2-21) | 82,977 scenes and the 63,135 new moments | 9,132 | about 21 h |
| otherwise | 82,977 scenes | 5,186 | about 12 h |

New moments have a front picture only, own plans and scores are there (`work2/free/free_2.npz`).

## 3. Marks (to be sealed before the first step)

The six of card H-HACT2-28, read by the same programs. Mark 1 against the best driver at that time (Np0 if adopted, else Tp0). ONE MODEL WITH EVERYTHING and BETTER as there. Beside: against Uf0 (what the further training brought), `every_lens.py`.

## 4. Expectation, written now

Against Uf0, alone: +0.2 to +0.6. Mark 1: a little better than even. Mark 4 without the front camera: gains 0.5 to 2 and may pass. Mark 6, false speed: likely to fail again; nothing in the recipe tells the goal to doubt the speed. If it does, the next lever is a wrong speed given on purpose in part of the training (a new option, own card).

## 5. To build before the launch (processor only)

A launch profile of its own (`h2-Wf0`) that allows Uf0's weights as the start and nothing else to differ; its test and planted fault; landing; the check itself.
