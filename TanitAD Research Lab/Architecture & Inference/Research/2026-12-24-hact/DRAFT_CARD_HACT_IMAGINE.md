# Draft test card: does imagination help a scorer that sees? (H-HACT-IMAGINE-1)

DRAFT, 2026-12-25. Not sealed, nothing run. Follows NAVTEST-PASS (`RESULTS_HACT_NAVTEST.md`). Needs the PI's go.

## 1. Question

HAct PL reads the present image along each plan's path and adds 4.63 points on navtest. It imagines nothing. The first test of imagination (arm A minus B: +0.16 [-0.13, +0.48] on R2) was made on a scorer that hardly saw. Does an imagined future, one per plan and level, add something on top of PL?

## 2. Arm

**AL** = PL plus the imagined future of arm A (H-JEPA order: operative, tactical, strategic, each level rolled on its own clock, checked against the real later frames). One lever against PL: `--future imagined`. Training seeds 0 and 1, encoder and planner frozen, same 25,163 scenes. The weight of the imagination loss is set like PL's other terms: measured on the finished runs A0 and A1 so that it pulls on the shared layers as hard as planning does, and written into the card before sealing.

## 3. Bars (paired bootstrap over logs, B 2,000, two seeds on one draw)

1. AL minus PL on R2 at least +0.5 PDMS, interval above 0.
2. No term separated worse than PL on R1.
3. The imagined states beat "nothing changes" at every level, and plans scored with another plan's future lose (interval below 0). Without this, bar 1 says nothing about imagination.

Beside: four families, following of the turn command, driving direction, value of each level.

| result | next |
|---|---|
| all pass | imagination earns its place: one navtest read of AL, then all navtrain scenes with AL |
| 1 fails, 3 passes | the world model predicts, but a scorer that sees does not need it for this score: PL goes to all navtrain scenes, and imagination is tested where others react |
| 3 fails | the world model does not predict what matters: its target is changed before any further run |

Expectation: a small gain, 0 to +0.5. PDMS replays the other cars, so little of the future depends on the plan.

## 4. Cost on Thor

| step | time | basis |
|---|---|---|
| two runs | about 3.1 h | MEASURED 0.70 s per step for arm A, 7,860 steps |
| gate twice | about 0.4 h | MEASURED 4 to 9 min each |
| weight, scoring, read | about 0.9 h | MEASURED on P and PL |
| **total** | **about 4.5 h, once** | ESTIMATED from the rows above |

The features exist (17 GB on Thor). No cloud cost, nothing on the dev box.

## 5. The other candidate

PL on all navtrain scenes: up to +2.9 points on navtest if the difference between training and new scenes closed fully (ESTIMATED), about 10 h and 50 GB. It is better run once, with the arm that is ahead after this test.
