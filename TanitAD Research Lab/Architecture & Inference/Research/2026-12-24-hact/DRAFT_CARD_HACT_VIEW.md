# DRAFT card: does a finer view let HAct pick better plans? (H-HACT-VIEW-1)

Draft of 2026-12-24, after the first read (`RESULTS_HACT.md`, HACT-FAIL). **Not sealed, not run.** It is sealed, with the code and the launch gate, only after the PI's go. No training starts without that go.

## 1. Why this step

HAct sees each frame through a frozen image encoder whose 26 x 64 patches are averaged to 4 x 10 cells. It recovers a quarter of the possible gain even on its own training scenes, its safety estimates are honest but not sharp, and perfect safety knowledge would be worth +4.4 (R1) to +6.8 (R2) points. The first card names the encoder as the next lever. This is the cheapest test of that lever: the same encoder, frozen, with four times as many cells.

## 2. Arms

| arm | view | seeds |
|---|---|---|
| planner alone | none | none |
| B (exists, trained 2026-12-24) | 4 x 10 cells | 0, 1 |
| **V** = B with a finer view | **8 x 20 cells** | 0, 1 |

V changes one value (`HActConfig.grid`); data, plans, losses, steps and learning rate stay. No imagination in either arm: at the present view it adds nothing, and it costs four times the training time.

## 3. Bars (paired bootstrap over logs, B 2,000, two seeds on one draw)

1. **V minus B on R2:** mean at least +0.5 PDMS, interval above 0.
2. **V minus planner on R1:** mean at least +1.0 PDMS, interval above 0. This is the first card's bar for use.
3. **No trade:** on R1 none of NC, DAC, TTC, EP separated worse than the planner.

Controls: V untrained changes no pick; scores of the planner's picks equal the banked ones; **V fed with its own cells averaged back to 4 x 10 must lose** against V, or the finer detail is not what helps. Reported beside: share of the room gained on 6,000 of its own training scenes (B: 0.27), sharpness for off-road, collision and time to collision, the four families, the human-likeness rows that the first read found worse.

R1 and R2 have been read before. This test was chosen because of that read, so a pass needs one more read on drives that were never read before anything is adopted.

## 4. What follows, decided now

| result | next |
|---|---|
| 1, 2, 3 pass | **VIEW-PASS.** Read on new drives; then arm A at the finer view: does imagination help once the scorer sees well? |
| 1 passes, 2 or 3 fails | **VIEW-HELPS.** The encoder step starts from the finer view |
| 1 fails, gain on its own training scenes up by a quarter or more | **VIEW-DATA.** It learns more but does not carry over: the larger data step comes first |
| 1 fails, no such rise | **VIEW-FAIL.** The frozen features are the limit: train the encoder's top layers with the planning loss, as the first card says |

## 5. Cost on Thor

| step | time | basis |
|---|---|---|
| image features again, finer | 35 min | MEASURED 48 ms per frame, 43,173 frames |
| training V, two seeds | 0.8 to 3.4 h | B took 0.19 s per step at 4 x 10; at most four times that |
| gate, scoring, read | 20 min | MEASURED on the first test |
| **total** | **2 to 4.5 h, once** | ESTIMATED |

Disk 14 GB (94 GB free), deleted after the read. No cloud cost, nothing on the dev box. The run gives the machine back if the approved veto-RL training needs it.
