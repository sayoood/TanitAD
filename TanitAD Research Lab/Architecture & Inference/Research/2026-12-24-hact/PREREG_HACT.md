# Test card: does an imagined future per plan make the car pick better plans? (H-V8F-WMSCORE-1)

Frozen 2026-12-24 before any training data was built and before any score of this model existed. The sha256 is in `PREREG_HACT.md.sha256`. **No training starts without the PI's go.**

Design: `SPEC_HACT.md`. Tier of every driving number here: NAVSIM v1.1 PDMS, open loop, other traffic does not react. It says nothing about how other traffic would respond.

## 1. Question

The base planner (refcv10, `nt-r10rl-veto-s0`) proposes 149 plans per scene. On the held-out sample the best of the 149 scores about 10 points more than the one an earlier version of it picks (INHERITED: 99.65 against 89.67 and 89.46 for A1). Can HAct recover part of this, and is the imagined future the reason?

Changes against the row proposed on 2026-12-23, made before any data:
* **Bench:** the hierarchical refcv10 in place of REFe P6. It keeps the hierarchy (PI must-have), and its scenes have real future frames and a scoring cache on Thor.
* **Ceiling:** the best of the 149 plans (K3) in place of an arm fed with true future frames. Real frames exist only for the path that was driven, not for the other plans.
* **Extrapolation control:** inside arm B, which sees the motion between the same two frames.

## 2. Arms

| arm | what it is | seeds |
|---|---|---|
| base | the planner's own pick | none, no training |
| **A** | HAct: one imagined future per plan at three levels | 0, 1 |
| **B** | the same network, losses, labels and data without imagination: every "future" is the present state. It sees the same two frames, so it can extrapolate motion | 0, 1 |
| X | deliberate fault: B trained with the true scores shuffled between the plans of a scene | 0 |
| C (only if A beats B) | A without the loss that compares the imagined with the real future | 0 |

Fixed for all arms: 10 passes, batch 32, 32 plans per scene (the 16 best by the base ranking plus 16 drawn at random), AdamW at 2e-4, averaged weights read at the end, `base_drop` 0.5, all other values as the defaults of `HActConfig`. No tuning on any read below.

## 3. Data

| set | scenes | role |
|---|---|---|
| train | 25,236 scenes, 305 whole drives drawn at random (seed 0) | fit. Real frames to 2 s for 11,396 scenes and to 4 s for 5,044 |
| **R1** | the 2,089 held-out scenes, 30 drives, never trained on by the base or by HAct; two inference seeds of the base | decides A against base |
| **R2** | 8,039 scenes, 90 drives, unknown to HAct but known to the base | decides A against B, because it is larger and both see the same plans |

navtest is not read in this stage.

## 4. Bars

Estimator: paired bootstrap over drives (B 2,000), the two training seeds crossed with **one shared draw of drives** (lesson of row 287). It answers "another draw of drives". Two seeds only hint at "another training run".

1. **A minus base on R1:** mean of the two seeds at least **+1.0** PDMS, and the interval above 0.
2. **A minus B on R2:** mean at least **+0.5** PDMS, and the interval above 0.
3. **No trade:** on R1 none of NC, DAC, TTC, EP is separated worse than the base. Earlier scorers bought safety with progress (EP -7.6).

**Hierarchy read** (reported, decides nothing here): remove one level at a time on R2. A level counts as used if the score falls with the interval below 0. A flat comparison arm is not part of this card; that is the PI's choice.

## 5. Controls (a failed control means no verdict)

| | must read |
|---|---|
| K1 untrained HAct against base | difference exactly 0 on every R1 scene |
| K2 scores of the base's picks against the banked benchmark scores | equal within 1e-6 |
| K3 room to improve on R1 (best of 149 minus base) | at least 5 points |
| K4 arm X minus base on R1 | not separated above 0 |
| K5 the imagination is alive (arm A, R2): better than "nothing changes" at every level; spread of the states at least 0.5; response of the imagined lead to the plan at least 0.5 | all three. If not, bar 2 is not a verdict on imagination |
| K6 plans judged on another plan's future (arm A) | reported: the loss of score is the part that comes from the plan's own future |

Reported beside: how often the base's own pick is best on train, R2 and R1 (the base knows its training scenes, `L7-NS-2`), and `m_jump` for T and S (is one slow step better than two fast ones).

Four families on R1 for A, B and base: LONGITUDINAL (speed error, distance to the lead), LATERAL (heading, curvature, yaw rate, cross-track), TACTICAL (manoeuvre agreement, target speed and stop goal), STRATEGIC (progress along the route, position goal of the S level). A choice between routes is not scored: no scene carries such a label.

## 6. What follows, decided now

| result | meaning | next |
|---|---|---|
| bars 1, 2, 3 pass | **HACT-PASS**: imagination improves the pick | arm C, then the full data and one navtest read |
| 1 and 3 pass, 2 fails | **HACT-SCORER-ONLY**: the scorer helps, the imagination does not | use the scorer; the paper does not claim a planning gain from the world model; next lever is the perception behind it (distance-tuned encoder) |
| 2 passes, 1 fails | **HACT-NO-TRANSFER**: works on drives the base knows, not on new ones | plans from a base that never saw the scorer's drives |
| 3 fails | **HACT-TRADE** | not used; the progress level gets the deciding weight in a new card |
| 1 and 2 fail | **HACT-FAIL** | one more lever only: train the top layers of the image encoder and the world model together with the planning loss. If that also fails, the claim waits for the larger data step |
| mean at least +1.0 on bar 1 but the interval includes 0 | **HACT-OPEN** | no verdict; R1 is small, the PI decides on the full run with the R2 numbers |

## 7. Limits known before the run

* R1 has 30 drives. An earlier read on it had a mean of +1.01 with one seed's interval crossing 0, so a true gain near +1 can be missed.
* The base's checkpoint was chosen on R1, which places the base slightly too high. That works against HAct.
* One front camera, 6 s plans, 8 s strategic look-ahead.
* True scores and lead tracks are labels. They are never read at inference (pinned by a test).

## 8. Cost on Thor

| step | hours | basis |
|---|---|---|
| image features, about 42,000 frames | 0.5 | MEASURED 46 ms per frame |
| plans of the base, 35,400 scenes plus the second inference seed on R1 | 2.5 | upper bound: the navtest read took 0.24 s per scene including scoring |
| true scores and lead tracks | 1.0, in parallel | MEASURED 0.10 s per scene |
| training A, two seeds | 3.4 | MEASURED 24.1 ms per scene |
| training B, two seeds, and X | 1.2 | MEASURED 5.8 ms per scene |
| reads, gate and start-up | 0.8 | ESTIMATED |
| **first test** | **about 8.5 hours, once** | arm C adds 1.7 hours, only after a pass |
| full data, two seeds, navtest | about 23 hours | ESTIMATED from the same rates; needs its own go |

Disk: 3.4 GB of features on Thor (19 GB free), deleted after the read. No pod, no cloud cost, nothing on the dev box.

## 9. Before the first training step

1. Data scripts and trainer with tests (not written yet).
2. The launch gate must know the new trainer and give a PASS for this exact commit, arguments and data. Every option of the trainer gets a "declared equals built" check.
3. Thor must be free. The run stops itself if the other approved training needs the machine.
