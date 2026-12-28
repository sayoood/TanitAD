# Draft card: the further moments outside Las Vegas (H-HACT2-21)

DRAFT, 2026-12-28. Not sealed, nothing trained. Sealed when the data is there and the base is fixed; the training needs the PI's go.

## 1. Why

More moments of known recordings teach (`RESULTS_HACT2N.md`: +0.55 [+0.20, +0.91] on D for 3.3 times as many). We train on 65 % Las Vegas, navtest has 33 %. Tf0 stands at 89.7 to 90.9 on navtest outside Las Vegas and at 95.4 there.

## 2. The change

63,135 moments of 417 recordings (Boston, Pittsburgh, Singapore; `thor/open_pick.py`, sha256 136dfcae1a0c3869), none of a held-back drive, as one more pack beside the 82,977 scenes: the same planner's 149 plans, the same official scorer, the same losses. Fewer if some fail in the preparation; the number is reported.

Not the same as our scenes: the official list leaves out moments that are easy for a car that keeps its speed, or in which the human's own drive scores badly.

## 3. The arm and its twin

**Va0**: the recipe of the form that is adopted when the data is ready (Tf0, or what the joint arm and the own-spaces arm leave), two passes, seed 0. Twin: that form. Two passes over more scenes are a longer training; Zf0 shows that a longer training on scenes that do not carry over brings +0.05 (`RESULTS_HACT2J.md`).

## 4. Bars (D, 8,424 scenes, 75 logs)

1. **Claim** "further moments make better picks": Va0 minus twin at least +0.25, interval above 0.
2. **Recipe:** at least +0.15, interval above 0; no collision, on the road, distance kept and direction not separated worse, R1 not separated worse.
3. **Navtest** if bar 2 holds: read once, reported whatever it says, nothing chosen by it.
4. If bar 1 fails and the picks on the new moments are learned: the choice of the moments (the easy ones) is the next suspect; read by group of the choice (A, B, C).
5. Reported: D by city, four families on R1, every separated-worse row.

## 5. Expectation, written now

D +0.2 to +0.5, navtest +0.3 to +0.8.

## 6. Order and cost

After the download (1.24 TB streamed, about 20 GB kept), the joint arm and the own-spaces arm. About 3 hours of training on the Thor, ESTIMATED from Zf0.
