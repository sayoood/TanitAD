# Draft test card: does HAct's gain hold on navtest? (H-HACT-NAVTEST-1)

DRAFT, 2026-12-25. Not sealed, nothing run. Follows PATH-PASS (`RESULTS_HACT_PATH.md`). Needs the PI's go. It will be sealed with its sha256 before any navtest image is read by HAct.

## 1. Question

HAct PL picks better plans than the planner on held-out drives: +2.64 [+1.87, +3.65] on R1. R1 is all Las Vegas, on streets HAct has seen. navtest has 12,146 scenes from 136 logs in all four cities; no log is in any training set. HAct has never read it. The planner alone has read it once: 85.19 / 85.04 (inference seeds 0 / 1, MEASURED 2026-12-23).

## 2. What is read

No training. The finished weights PL0 and PL1 choose among the planner's 149 plans, for both inference seeds of the planner. P0, P1, B0, B1 are read beside. One read, no choice of arm, weights or settings afterwards.

## 3. Bars (paired bootstrap over logs, B 2,000; mean over two training and two inference seeds)

1. PL minus planner: at least **+1.0** PDMS, interval above 0.
2. None of NC, DAC, TTC, EP separated worse than the planner.

Controls. K1: the planner's own picks score the banked navtest values scene by scene, both seeds. K2: no token or log shared with training, R1 or R2. K3: untrained PL changes no pick. K4: the present image is dated by the car's turning, as on R1. K5: path cells of another drive must lose (interval below 0).

Reported beside: four families with every separated-worse row, PL minus P, PL minus B, each city, and the gain by distance to HAct's nearest training scene (under 2 m, 2 to 10, 10 to 60, over 60).

## 4. What follows, decided now

| result | next |
|---|---|
| 1 and 2 pass | **NAVTEST-PASS.** PL becomes the programme's plan scorer; then arm A on top of PL: does imagination help a scorer that sees? |
| 1 passes, 2 fails | not adopted; the term that fell gets its own arm |
| 1 fails, gain above 0 | the gain is real but short: train on all navtrain scenes (HAct used 25,163) |
| interval of 1 reaches 0 | the gain does not carry to new streets; the table by distance says whether familiarity made it |
| K1 to K5 fails | no verdict |

Expectation, written now: bar 1 passes, with +2 to +4. For it: the planner is weaker on navtest (85 against 91 on R1), and on R2 the gain was largest where the planner is weak. Against it: more unknown streets.

## 5. Cost on Thor

| step | time | basis |
|---|---|---|
| the planner's 149 plans and their true scores, two inference seeds | about 70 min | MEASURED 5.8 scenes per second on R2 |
| image features, 24,292 frames | about 20 min | MEASURED 50 ms per frame |
| HAct's choice, read, second program | about 25 min | MEASURED on R1 and R2 |
| **total** | **about 2 h, once** | ESTIMATED from the rows above |

Disk about 11 GB (76 GB free), deleted after the read. No cloud cost, nothing on the dev box.
