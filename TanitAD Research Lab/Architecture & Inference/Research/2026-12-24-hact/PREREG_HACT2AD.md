# Card: the joined HAct 2 goes on learning (H-HACT2-29, arm Ug1)

Sealed 2026-12-31, after `RESULTS_HACT2AC.md` and `RESULTS_HACT2V.md`, before the launch check and before any step. The training needs the PI's go. It takes the place of `DRAFT_CARD_HACT2AD.md`, whose rule for the data is now settled.

## 1. Why

Uf0 has every part the PI asked for, but drives alone 0.14 below Tp0, and 0.41 below with the same picture. It learned six things in the time Tp0 had for one. Its levels, own spaces and view around the car work. What a longer training must bring back: the road (-0.31), direction (-0.28), comfort (-0.19).

## 2. The arm

Uf0's recipe, no option changed, **started from Uf0's own final weights** (sha256 f83981f0d2b2ac8d..., not from their common ancestor 8c01f5a718fb17e8). Two passes, seed 1 (another order of scenes than the first two passes).

**Data, by the draft's rule (written before Np0 was trained): the new moments join only if Np0 passes ADOPT. It did not** (+0.29 [-0.10, +0.69], asked an interval above 0). So: the 82,977 scenes Uf0 learned from, 5,186 steps, profile `h2-Ug1-known`, about 12 h at 8.5 s per step (MEASURED on Uf0). No other data is chosen after the fact, although Np0's value points upward.

Best driver for mark 1: **Tp0**, because Np0 is not adopted. Np0's own number stands beside it.

## 3. Marks (D, 8,424 scenes, 75 recordings; paired bootstrap over recordings, 95 %; the same programs as for Uf0)

1. **DRIVES AS WELL**: alone with six cameras against Tp0 alone: at least -0.2, lower end at least -0.5; no collision, on the road and time to collision not separated worse.
2. **LEVELS SAY MORE**: places at 10, 20 and 30 s, what comes next and the named manoeuvres better than the blind table, every interval above 0.
3. **OWN SPACES HOLD**: no level collapses, every level foresees better than "nothing changes". Stop line of card H-HACT2-17 while it trains.
4. **ANY CAMERAS**: other sets lose at most 0.5 against six; with every single camera missing still above the planner.
5. **SEES AROUND**: beside and behind at least 0.8 of the front; 2 s imagined better than "nothing moves".
6. **DRIVES BY THE PICTURE**: without acceleration and yaw rate at most 1.0 lost; the 4 s goal follows a false speed by at most 0.5.

ONE MODEL WITH EVERYTHING = marks 1 to 4. BETTER = that, and mark 1's interval above 0. **ADOPT** as the model to go on from: ONE MODEL WITH EVERYTHING.

Beside, no marks: against Uf0 (what the further training brought), form B, every term, the four families on R1, room to the road user ahead, every separated-worse row, another resolution and a turned camera (`thor/every_lens.py`). Navtest only on a go of its own, once, and only if mark 1 holds.

## 4. Expectation, written now

Against Uf0, alone: +0.2 to +0.6. Mark 1: a little better than even. Mark 4 without the front camera: gains 0.5 to 2 and may pass. Mark 6, false speed: likely to fail again; nothing in the recipe tells the goal to doubt the speed. Against it speaks: Zf0's longer training brought Tf0's recipe only +0.05; for it speaks that Uf0 had six tasks in the same time.

If mark 1 fails again and the front picture alone is still separated worse, the parts themselves cost, not the time: the next arm then takes the parts apart. If only mark 6 fails, the next lever is a wrong speed given on purpose in part of the training (a new option, own card).

## 5. What it cannot show

One training seed: the interval speaks of other drives, not of another training run. Open loop. Longer training and another order of scenes are one lever here.

## 6. Order

Go file, launch check, training, readings, marks: `thor/chain_ug.sh`, judge `thor/goes_on_read.py` (rehearsed 2026-12-31 on Uf0's readings: the same marks as `every_read.py`; it refuses another driver's and another arm's readings). Launch check and its tests: commit 38197e5b6b4f, test record PASS.
