# DRAFT, not sealed: does HAct pick better plans when each plan is read along its own path at full detail? (H-HACT-PATH-1)

Drafted 2026-12-24 after VIEW-FAIL (`RESULTS_HACT_VIEW.md`). Needs the PI's go; it is sealed with exact values before any training.

## 1. Why this step

On 3,000 scenes of R2 a head of 57,000 weights that looks at the frozen encoder's own patches (26 x 64) along each plan's path adds +0.66 [+0.27, +1.09] points on top of HAct V. The same head on coarser cells adds +0.1 to +0.2, a better head on HAct's present state nothing. It was fitted on 5,000 scenes, apart from HAct, on safety labels only. Trained inside HAct on all 25,163 scenes it should give more (HYPOTHESIS).

## 2. Arms (no imagination, encoder frozen, two seeds each)

| arm | what a plan reads | world-model terms |
|---|---|---|
| planner alone | none | none |
| B (exists) | all 4 x 10 cells, one query | v8F's weights |
| **P** | as B, **plus the 26 x 64 cells along its own path, each level its own stretch**: operative 0 to 2 s, tactical 0 to 6 s, strategic the end of the plan | as B |
| **PL** | as P | the same terms, weights divided by one factor so that planning gives about half of the gradient on the shared layers (measured on B's training scenes before sealing; now about 180 to 500) |

P changes one thing and is built to win. PL adds the second finding. No new loss term. The path reading uses where the plan goes, the camera's mounting and the present image; no label, no map, no future frame.

## 3. Bars (paired bootstrap over logs, B 2,000, two seeds on one draw)

1. **Use:** P minus planner on R1 at least +1.0 PDMS, interval above 0.
2. **Gain over B:** P minus B on R2 at least +0.5, interval above 0.
3. **No trade:** on R1 none of NC, DAC, TTC, EP of P separated worse than the planner.
4. **Balance:** PL minus P on R2, reported with its interval; PL replaces P later only if it is separated better.

Controls: untrained arms change no pick; banked scores reproduce; room on R1 at least 5; **P with its full-detail cells averaged to 8 x 20 must lose to P on R2** (or the detail is not used, as in arm V); P with the path cells of a foreign image must lose; PL: spread of the state at least 0.5 at each level (no collapse at the lower weight). Reported beside: four families with every separated-worse row, share of the room on its own training scenes, value of each level.

## 4. What follows, decided now

| result | next |
|---|---|
| 1, 2, 3 pass | **PATH-PASS.** One read on drives never read; then arm A on top of P: does imagination help a scorer that sees? |
| 2 passes, 1 or 3 fails | **PATH-HELPS.** The size is short: train on all navtrain scenes (HAct used 25,163) |
| 2 fails, detail control passes | **PATH-WEAK.** The detail is used but not enough: train the encoder's top layers with the planning loss, as the first card says |
| 2 fails, detail control fails | **PATH-UNUSED.** The training does not reach the detail: find the fault before any further run |
| another control fails | no verdict |

What to expect: B stands at +0.68 [-0.11, +1.63] on R1. With +0.66 more, if it carries over to new drives, bar 1 is within reach but not safe.

## 5. Cost on Thor

| step | time | basis |
|---|---|---|
| image features once more: 4 x 10 cells and 26 x 64 cells at 96 numbers each, one pass | 35 min | MEASURED 48 ms per frame, 43,173 frames |
| P and PL, two seeds each | about 2.7 h | ESTIMATED 0.25 to 0.4 s per step (B 0.19 MEASURED); the gate measures it and refuses a run above 2.0 h |
| gate four times | about 0.5 h | MEASURED 4 to 9 min each |
| scoring and read | about 0.6 h | MEASURED 21 min for two runs |
| **total** | **about 4.5 h, once** | ESTIMATED from the rows above |

Disk about 18 GB (80 GB free), deleted after the read. No cloud cost, nothing on the dev box. The run gives the machine back if the approved veto-RL training needs it.
