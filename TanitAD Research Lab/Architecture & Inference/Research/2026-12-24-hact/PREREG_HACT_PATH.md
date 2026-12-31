# Test card: does HAct pick better plans when each plan is read along its own path at full detail? (H-HACT-PATH-1)

Frozen 2026-12-24, after the finer-view read (`RESULTS_HACT_VIEW.md`, VIEW-FAIL) and before any training of arms P and PL. PI go, 2026-12-24 22:17Z: "Yes, build and run", to "Build and run the path-reading test on Thor (about 4.5 hours)?". The sha256 is in `PREREG_HACT_PATH.md.sha256`. Reader: `hact_read.py path`.

Changed against the draft the PI saw, before any training: the weight of PL as a number, the control with another drive's image counts together with the detail control, the outcome PATH-UNEXPLAINED, which arm is carried on, and what happens if only bar 1 passes.

## 1. Why this step

On 3,000 scenes of R2 a head of 57,000 weights that looks at the frozen encoder's own patches (26 x 64) along each plan's path adds +0.66 [+0.27, +1.09] points on top of HAct V (exploratory). The same head on coarser cells adds +0.1 to +0.2, a better head on HAct's present state nothing. It was fitted on 5,000 scenes, apart from HAct, on safety labels only. HYPOTHESIS: trained inside HAct on all 25,163 scenes it carries to drives the planner never saw.

## 2. Arms (no imagination, encoder frozen, training seeds 0 and 1)

| arm | what a plan reads | world-model terms |
|---|---|---|
| planner alone | none | none |
| B (exists, trained 2026-12-24) | all 4 x 10 cells, one query | v8F's weights |
| **P** | as B, **plus the 26 x 64 cells along its own path, each level its own stretch**: operative 0.5 to 2 s, tactical 0.5 to 6 s, strategic 4.5 to 6 s | as B |
| **PL** | as P | the same terms, weights times **0.0013** |

P changes one lever (`--path 26x64`). A plan's front bumper (left corner, middle, right corner) is placed on the road at every half second, projected into the present image with the planner's own camera record, and the patch there is read. Every patch is reduced to 96 numbers with directions computed on training frames. With the same seed, every other part of P starts with the same weights as in B. Inputs: present image, plan, camera mounting, measured ego motion. No label, no map, no future frame, no situation class.

PL changes one lever against P (`--w-reg 0.0013`): inverse dynamics, spread of the states and of the actions. The value was measured before sealing on the finished runs of B (`read/WREG.json`: 12 batches, two seeds, ratio 778): there, these terms then pull on the shared layers as hard as planning does. No new loss term in either arm.

## 3. Bars (paired bootstrap over logs, B 2,000, two seeds on one draw)

1. **Use:** P minus planner on R1 at least +1.0 PDMS, interval above 0.
2. **Gain over B:** P minus B on R2 at least +0.5, interval above 0.
3. **No trade:** on R1 none of NC, DAC, TTC, EP of P separated worse than the planner.
4. **Balance:** PL minus P on R2, reported with its interval. PL is the arm carried on only if that interval lies above 0 and its states have not collapsed (spread at least 0.5 at each level).

Controls. K1: untrained P changes no pick. K2: scores of the planner's picks equal the banked ones. K3: room on R1 at least 5 points. **Detail: P with the path's cells averaged to 8 x 20 must lose to P on R2 (interval below 0). Place: P with the path's cells of another drive must lose on R2.** If either does not lose, the gain does not come from what is seen along the path. Both are necessary, not sufficient.

Reported beside: four families for P and PL with every separated-worse row, share of the room on 6,000 of its own training scenes (B seed 0: 0.269), value of each level, P and PL per seed.

R1 and R2 have been read before. This test was chosen because of those reads, so a pass needs one more read on drives never read before anything is adopted.

## 4. What follows, decided now

| result | next |
|---|---|
| 1, 2, 3 pass, both cell controls pass | **PATH-PASS.** One read on new drives with the arm carried on; then arm A on top: does imagination help a scorer that sees? |
| 2 passes, 1 or 3 fails, cell controls pass | **PATH-HELPS.** The size is short: train on all navtrain scenes (HAct used 25,163) |
| 2 passes, a cell control fails | **PATH-UNEXPLAINED.** No claim; find the cause |
| 2 fails, cell controls pass | **PATH-WEAK.** The detail is used but not enough: train the encoder's top layers with the planning loss, as the first card says |
| 2 fails, a cell control fails | **PATH-UNUSED.** The training does not reach the detail: find the fault before any further run |
| K1, K2 or K3 fails | no verdict |

If bar 1 passes and bar 2 fails, the last three rows hold; the size on R1 is reported, no use follows from it. The outcome is decided on P. Any next training needs the PI's go.

Expectation, written now: B stands at +0.68 [-0.11, +1.63] on R1. With +0.66 more, if it carries over, bar 1 is within reach but not safe. Bar 2 is more likely than bar 1.

## 5. Cost on Thor

| step | time | basis |
|---|---|---|
| image features: 4 x 10 cells and all patches, one pass | 36 min | MEASURED 50 ms per frame, 43,173 frames, running |
| P and PL, two seeds each | about 2.7 h | ESTIMATED 0.25 to 0.4 s per step (B 0.19 MEASURED); the gate measures it and refuses a run above 2.0 h |
| gate four times | about 0.5 h | MEASURED 4 to 9 min each |
| scoring and read | about 0.6 h | MEASURED 21 min for two runs |
| **total** | **about 4.5 h, once** | ESTIMATED from the rows above |

Disk 17 GB (80 GB free), deleted after the read. No cloud cost, nothing on the dev box. The run gives the machine back if the approved veto-RL training needs it.
