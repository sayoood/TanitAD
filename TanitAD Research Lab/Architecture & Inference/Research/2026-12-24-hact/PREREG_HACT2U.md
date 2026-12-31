# Card H-HACT2-20: HAct 2 on navtest without the planner's ranking, once (no training)

Sealed 2026-12-28, before any navtest scene was scored with these forms.

## The forms (rule and numbers fixed on R1; model Tf0, the adopted scorer; nothing is trained)

pick = the plan with the highest score - 4.5 x (c x doubt + e x d); doubt and d as in the cards H-HACT2-18 and -19. The planner's ranking is not used by either.

| | plans | c | e | why it is here |
|---|---|---|---|---|
| **P, no planner** | the 298 plans through HAct 2's own goals and fixed driven shapes | 1.2 | 0 | owed by card H-HACT2-18 (CARE IS BACK on D, `RESULTS_HACT2S.md`) |
| **B, all plans** | those 298 and the planner's 149 | 1.2 | 0.006 | best score on R1; on D +0.43 [+0.03, +0.84] beside the marks of card H-HACT2-19 (`RESULTS_HACT2T.md`), so it needs a test of its own |

Reference: Tf0 as adopted, its official rows of 2026-12-27 (92.12, `RESULTS_HACT2_NAVTEST.md`). Reference and B are the mean over the planner's two inference seeds; P has no planner in it and so no seed.

## The read

12,146 scenes, 136 logs, official NAVSIM v1.1 devkit on the picked paths. Paired bootstrap over logs, B 2,000, 95 %: another draw of drives, not another training run; one training seed. Tier: open loop, other traffic does not react.

| | passes if |
|---|---|
| **P HOLDS** | PDMS against Tf0: lower end at least -0.5; no collision, time to collision not separated worse |
| **B IS BETTER** | PDMS against Tf0: lower end above 0; no collision, on the road, time to collision not separated worse |

Controls: the program repeats the stored picks of Tf0 for both seeds (at least 99 %; the numbers per patch are made anew); every scene has an official row; a rehearsal of the reader on arms already read gives their known numbers.

Reported whatever comes out: every term, traffic direction, turn command (against Tf0 and against the planner), by city, command and speed, distance from the human at 2, 4 and 6 s, the four families for both seeds with every separated-worse row and every row on room to the road user ahead whose interval leaves out 0.

If the long run Zf0 takes Tf0's place by its own card before this read, the same two forms are read with Zf0 as well, beside and without marks.

This read is, with the one Zf0 may earn, the third or fourth time a HAct scorer is read on navtest. No number of either form was or will be chosen by it.

## Expectation, written now

P between -0.5 and +0.8, B between 0 and +0.8 (D: +0.35 and +0.43). Reason it may fail: R1 is all Las Vegas, and D shares its cities with the training set.

## What follows

A pass is put to the PI as a change of the architecture: P for cars with other cameras (no fixed 120 degree picture, 104 M weights fewer), B for the front camera. No pass: the adopted form stays. Either way the lever left on such plans is training on them, which needs the PI's go.
