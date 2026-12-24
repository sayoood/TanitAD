# Test card: does a finer view let HAct pick better plans? (H-HACT-VIEW-1)

Frozen 2026-12-24, after the first read (`RESULTS_HACT.md`, HACT-FAIL) and before any training of arm V. PI go, 2026-12-24 17:38Z: "Yes, run it", to "Build and run the finer-view test on Thor (about 2 to 4.5 hours)?". The sha256 is in `PREREG_HACT_VIEW.md.sha256`. Reader: `hact_read.py view`.

Changed against the draft the PI saw, before any training: the outcome VIEW-UNEXPLAINED, the exact number for "a quarter or more", a second suspect named under VIEW-FAIL, and the measured step time.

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

Controls: K1 V untrained changes no pick; K2 scores of the planner's picks equal the banked ones; K3 room on R1 at least 5 points; **K7 V fed with every 2 x 2 block of its cells averaged must lose against V on R2** (interval below 0), or the finer detail is not what helps. K7 is necessary, not sufficient: a model may lose on blurred cells only because it never saw any. Reported beside: share of the room gained on 6,000 of its own training scenes (first 6,000 of the pack; B seed 0: 0.269), sharpness for off-road, collision and time to collision, the four families, the human-likeness rows that the first read found worse.

R1 and R2 have been read before. This test was chosen because of that read, so a pass needs one more read on drives that were never read before anything is adopted.

## 4. What follows, decided now

| result | next |
|---|---|
| 1, 2, 3 pass | **VIEW-PASS.** Read on new drives; then arm A at the finer view: does imagination help once the scorer sees well? |
| 1 passes, 2 or 3 fails | **VIEW-HELPS.** The encoder step starts from the finer view |
| 1 passes, K7 fails | **VIEW-UNEXPLAINED.** No claim; find the cause |
| 1 fails, share of the room on its own training scenes at least 0.336 (0.269 times 1.25) | **VIEW-DATA.** It learns more but does not carry over: the larger data step comes first |
| 1 fails, no such rise | **VIEW-FAIL.** Two suspects stay: the frozen features, and the reading (each plan reads all cells through one pooled query, not along its own path). Train the encoder's top layers with the planning loss, as the first card says, and let each plan read the cells along its path |

K1, K2 or K3 fails: no verdict.

## 5. Cost on Thor

| step | time | basis |
|---|---|---|
| image features again, finer | 35 min | MEASURED 48 ms per frame, 43,173 frames |
| training V, two seeds | about 2.2 h | MEASURED 2.6 times B's step (side by side), B 0.19 s, 7,860 steps |
| gate, scoring, read | 20 min | MEASURED on the first test |
| **total** | **about 3.5 h, once** | ESTIMATED from the rows above; the gate refuses a run above 2.0 h |

Disk 14 GB (94 GB free), deleted after the read. No cloud cost, nothing on the dev box. The run gives the machine back if the approved veto-RL training needs it.
