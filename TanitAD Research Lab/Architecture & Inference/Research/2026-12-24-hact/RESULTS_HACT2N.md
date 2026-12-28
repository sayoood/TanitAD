# More moments of known recordings teach: Sa0 read (H-HACT2-14)

2026-12-28. MEASURED: NAVSIM v1.1 PDMS, open loop, other traffic does not react; one training seed per arm; paired bootstrap over logs, B 2,000 (another draw of drives, not another training run). D = 8,424 scenes, 75 logs, on which no arm trained. R1 = 2,089 scenes, 30 logs, Las Vegas. Raw: `read/H2_READ_THIN.{json,txt}`, `read/H2_FAMILIES_R1_SA0.txt`, `read/H2_LIMITS_SA0.txt`. Card: `PREREG_HACT2N.md`. Sa0: 25,163 scenes over 983 recordings, 7,860 steps, launch check passed, finished 2026-12-28 02:20Z.

**Outcome 1 of the card: MOMENTS COUNT.** The full run after 3 passes minus Sa0 on D **+0.55 [+0.20, +0.91]**; the mark was +0.4 with the interval above 0. The further moments of Boston, Pittsburgh and Singapore are the next training data.

## 1. The read

| arm | scenes | recordings | steps | D PDMS | R1 PDMS |
|---|---|---|---|---|---|
| Ma0 | 25,163 | 305 | 7,860 | 92.86 | 93.87 |
| **Sa0** | 25,163 | 983 | 7,860 | **93.36** | **95.26** |
| the full run after 3 passes | 82,977 | 989 | 7,779 | 93.91 | 95.31 |

| difference | D | R1 |
|---|---|---|
| **moments** (full run minus Sa0) | **+0.55 [+0.20, +0.91]** | +0.05 [-0.53, +0.62] |
| recordings (Sa0 minus Ma0) | +0.50 [+0.04, +0.99] | +1.40 [+0.71, +2.12] |
| both | +1.05 [+0.61, +1.56] | +1.44 [+0.49, +2.29] |

* What moments bring on D: on the road +0.28 [+0.05, +0.51], distance kept +0.80 [+0.34, +1.28], plans with zero points -0.39 [-0.68, -0.10].
* What recordings bring on D: no collision +0.38, distance kept +1.39, direction +0.28.
* **On R1 the moments bring nothing that can be seen.** R1 is Las Vegas only, and 65 % of our training scenes are from there. In Las Vegas on D they bring +0.49 [+0.01, +1.05].

| moments, by city on D | scenes, logs | difference |
|---|---|---|
| Singapore | 547, 4 | +1.02 [-0.04, +1.40] |
| Boston | 259, 2 | +0.80 [-0.46, +0.99] |
| Pittsburgh | 2,931, 27 | +0.55 [-0.08, +1.12] |
| Las Vegas | 4,687, 42 | +0.49 [+0.01, +1.05] |

Outside Las Vegas no city is separated by itself; the direction is the same in all four.

* The expectation in the card was recordings +0.4 to +0.8 and moments +0.2 to +0.6; both came out inside.

**Every separated-worse row**
* moments: none, on D, in the cities, on R1.
* recordings: turn command in Pittsburgh -1.93 [-3.48, -0.68]. The full run has the same against Ma0: -1.93 [-2.87, -0.89].
* Sa0 against PL, families on R1: less room to the road user ahead. Over all -0.16 m; steady following -0.34 m, -0.07 s, -0.78 s to collision, -0.26 s at 2 s; braking -0.36 m, -0.05 s, -0.63 s to collision; the other leaves -0.09 m, -0.05 s, -0.43 s to collision; unlabelled -0.78 m, -1.23 s to collision.
* Sa0 against Tf0, families on R1: none.

## 2. Four families (R1, against the recorded human drive)

| family | Sa0 against PL | Sa0 against Tf0 |
|---|---|---|
| STRATEGIC (PARTIAL: no heading at the goal, no label of the human's route) | better: turn command followed +7.3 points, end point 0.25 m nearer | nothing separated |
| LONGITUDINAL | better: speed error 0.10 m/s smaller, more room at 2 s in a queue and after a cut-in; less room in the rows above | more room at 2 s: steady, in a queue, when the other leaves (0.02 to 0.17 s) |
| LATERAL | nothing separated | nothing separated |
| TACTICAL | nothing separated | nothing separated |

## 3. How it was read

`thin_read.py` stopped after D on 2026-12-28 02:21Z: the picks of the full run after 3 passes had been made for D only, and the card asks for R1 too. They were made on the processor (`thor/y3_r1.py`, same weights and code), because the graphics card trains. Control: on 128 scenes of D the processor picks the same plan as the graphics card in all of them (largest change of a score 0.06). Then the same reader ran once more, unchanged. D did not depend on it.

## 4. What follows

1. The PI allowed the download on this condition (2026-12-27). `thor/open_chain.sh` started 02:30Z and waits for 14 GB of free disk on the Thor (7.3 GB free).
2. It fetches 63,135 chosen moments of 417 recordings outside Las Vegas; we train on 29,324 scenes there now.
3. What to expect of them: 3.3 times the moments brought +0.55, that is about +0.3 for each doubling (ESTIMATED, two points, no fit). The new moments double the scenes outside Las Vegas 1.7 times and all scenes 0.8 times: **+0.2 to +0.5 on D**, more on navtest, which is 67 % outside Las Vegas. That is not enough for 95 by itself (navtest is at 92.12).
4. A draft card for the training that uses them: `DRAFT_CARD_HACT2V.md`. It needs the PI's go.

## 5. Scope

One training seed per arm. The full run after 3 passes had not lowered its learning rate yet, the other two had; that is to the disadvantage of "moments". D has been read many times for design choices.
