# Test card: does HAct's gain hold on navtest? (H-HACT-NAVTEST-1)

Frozen 2026-12-25, after `RESULTS_HACT_PATH.md` (PATH-PASS) and before HAct reads any navtest image and before any plan of the planner on navtest is scored for it. PI go, 2026-12-25: "Yes, run navtest", to "Run the navtest benchmark for HAct PL on Thor (about 2 hours, no training)?". The sha256 is in `PREREG_HACT_NAVTEST.md.sha256`. Reader: `hact_read.py navtest`.

Changed against the draft the PI saw: the official scorer also scores PL's own picks (control K6), tolerances are numbers, every outcome has a name, and the counts of section 2 are measured. The bars are the draft's.

## 1. Question

HAct PL picks better plans than the planner on held-out drives: +2.64 [+1.87, +3.65] on R1 (MEASURED). R1 is all Las Vegas, on streets HAct has seen. Does the gain hold on the public benchmark set, in four cities, on drives neither model has seen?

## 2. What is read

navtest, NAVSIM v1.1: 12,146 scenes, 136 logs, 44 recordings (Las Vegas 4,064, Boston 3,731, Pittsburgh 2,437, Singapore 1,914). MEASURED on the lists, before any image: HAct's training set, R1, R2 and the planner's pool of 99,824 scenes share **no scene, no log and no recording** with it. HAct has never read it. The planner alone has read it once: 85.19 / 85.04 (inference seeds 0 / 1, MEASURED 2026-12-23).

No training. The finished weights PL0 (`4c5a0c93`) and PL1 (`a46b5780`) choose among the planner's 149 plans, for both inference seeds of the planner. P0, P1, B0, B1 are read beside. One read; no choice of arm, weights or settings afterwards. The 96 directions of the patches stay the ones computed on training frames.

Tier: PDMS, open loop, other traffic does not react.

## 3. Bars (paired bootstrap over logs, B 2,000, seed 0; mean over two training and two inference seeds on one draw)

1. **Gain:** PL minus planner at least **+1.0** PDMS, interval above 0.
2. **No trade:** none of NC, DAC, TTC, EP separated worse than the planner.

The interval answers: another draw of logs. Two training seeds are too few for an interval over training runs; both are shown.

Controls:

- **K1, same planner:** its own picks score the banked navtest values in every scene, both seeds (largest difference 0.01 points).
- **K2, no overlap:** no token, log or recording shared with training, R1 or R2.
- **K3, silent start:** untrained PL changes no pick.
- **K4, no future image:** the last image matches the car's turning in the half second before the decision better than in the half second after.
- **K5, seen along the path:** PL with the path's cells of another drive must lose to PL (interval below 0).
- **K6, official scorer:** the NAVSIM devkit scores PL's picks, all four seed pairs, and agrees with the looked-up scores in every scene (largest difference 0.01 points). The quoted PDMS of PL is the devkit's.

Reported beside: four families against the planner with every separated-worse row, PL minus P, PL minus B, P and B minus planner, every seed, each city, the gain by distance to HAct's nearest training scene (under 2 m, 2 to 10, 10 to 60, over 60), each level removed, PL with the path's cells averaged to 8 x 20, share of scenes with score 0.

## 4. What follows, decided now

| result | next |
|---|---|
| 1 and 2 pass | **NAVTEST-PASS.** PL becomes the programme's plan scorer; then arm A on top of PL: does imagination help a scorer that sees? |
| 1 passes, 2 fails | **NAVTEST-TRADE.** Not adopted; the term that fell gets its own arm |
| gain under +1.0, interval above 0 | **NAVTEST-SHORT.** The gain is real but short: train on all navtrain scenes (HAct used 25,163) |
| interval reaches 0 or lies below it | **NAVTEST-NO-CARRY.** The gain does not carry to new streets; the table by distance says whether familiarity made it |
| any of K1 to K6 fails | **NAVTEST-NO-VERDICT.** Find out why |

Any next training needs the PI's go.

Expectation, written now: bar 1 passes, with +2 to +4. For it: the planner is weaker on navtest (85 against 91 on R1), and on R2 the gain was largest where the planner is weak. Against it: more unknown streets. The families that were worse on R1 (speed, path, curvature, turning rate, time gap against the human's) are expected to be worse again.

## 5. Cost on Thor

| step | time | basis |
|---|---|---|
| the planner's 149 plans and their true scores, two inference seeds | about 70 min | MEASURED 5.8 scenes per second on R2 |
| image features, 24,292 frames | about 20 min | MEASURED 50 ms per frame |
| HAct's choice, read, second program | about 25 min | MEASURED on R1 and R2 |
| official scorer on four sets of picks (CPU, partly beside the read) | about 30 min | MEASURED 6.6 min per set |
| **total** | **about 2.5 h, once** | ESTIMATED from the rows above |

Disk about 11 GB (79 GB free), deleted after the read. No cloud cost, nothing on the dev box. The run gives the machine back if the approved veto-RL training needs it.
