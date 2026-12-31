# All simulated scenes beside the recorded ones: Zf0 read (H-HACT2-10)

2026-12-28. MEASURED: NAVSIM v1.1 PDMS, open loop, other traffic does not react; one training seed per arm; paired bootstrap over logs, B 2,000 (another draw of drives, not another training run). D = 8,424 scenes, 75 logs, on which no arm trained. R1 = 2,089 scenes, 30 logs, Las Vegas. Raw: `read/H2_READ_ZF0.{json,txt}`, `read/H2_FAMILIES_R1_ZF0.txt`, `read/H2_LIMITS_ZF0.txt`, `read/H2_SIM_ALIKE.txt`. Card: `PREREG_HACT2J.md`.

Zf0 = Tf0's recipe (same start, two passes, same rates, the encoder learns) on 82,977 recorded and 56,907 simulated scenes, 8,742 steps, finished 2026-12-27 23:55Z. Its twin is Tf0, the adopted form.

**The claim is not met.** Zf0 minus Tf0 on D **+0.05 [-0.10, +0.21]**, bar +0.3. Bar 2 (recipe) is not met either, so there is **no navtest read** and Tf0 stays the adopted form. On 914 simulated scenes held back from it, Zf0 gains **+6.83 [+5.33, +8.43]** over Tf0. That is case (b) of the card: it learned them and D did not move. Three times the scenes of Xf0 (`RESULTS_HACT2K.md`, +0.04) and an encoder that learns changed nothing about it.

## 1. The read

| arm | D PDMS | no collision | on the road | distance kept | progress | R1 PDMS | held-back simulated | 4,011 trained recorded scenes |
|---|---|---|---|---|---|---|---|---|
| planner | 87.74 | 98.44 | 95.54 | 94.73 | 82.27 | 91.48 | 68.30 | 87.05 |
| Tf0 (twin, adopted) | 94.17 | 99.15 | 99.19 | 97.09 | 90.35 | 95.78 | 81.60 | 95.42 |
| **Zf0** | **94.22** | 99.21 | 99.22 | 97.15 | 90.34 | 95.75 | **88.42** | 95.24 |
| the two together | 94.23 | 99.20 | 99.20 | 97.23 | 90.33 | 96.01 | 87.54 | |

| difference | D | R1 |
|---|---|---|
| Zf0 minus Tf0 (bars 1 and 2) | +0.05 [-0.10, +0.21] | -0.03 [-0.30, +0.30] |
| the two together minus Zf0 | +0.02 [-0.09, +0.12] | +0.26 [+0.08, +0.45] |
| Zf0 minus PL | +2.43 [+1.88, +3.04] | +1.73 [+1.12, +2.43] |

* No speed group and no city moves: under 5 m/s +0.13 [-0.10, +0.38], over 5 m/s -0.04 [-0.34, +0.23]; Las Vegas +0.07, Singapore -0.26, Boston -0.27 (2 drives).
* The expectation in the card was +0.3 to +0.9. PUBLISHED: DrivoR gains 0.9 on navtest from 65,000 scenes of the same source (arXiv 2601.05083, table 1). Ours does not show on D; whether it would on navtest is not known and not claimed.
* Points left to the best plan: 3.92 on trained recorded scenes (Tf0 3.75), 4.92 on D (Tf0 4.97).
* What is missing on D is the same in both: with the truth about collisions and distance they would reach 96.4, with the truth about all but progress 97.45.

**Every separated-worse row of Zf0**
* against Tf0. D: turn command under 5 m/s -0.43 [-0.79, -0.11] and in Las Vegas -0.25 [-0.47, -0.06]; 0.13 m farther from the human after 4 s in Boston (2 drives). R1: progress over 5 m/s -0.48 [-0.99, -0.13]. Held-back simulated scenes: turn command -3.55 [-6.23, -0.75].
* against Mf0. D: turn command -0.79 [-1.22, -0.38] (under 5 m/s -0.67, over -1.08, Las Vegas -0.37, Pittsburgh -1.43); direction over 5 m/s -0.33 [-0.57, -0.12], Las Vegas -0.04; progress in Boston -0.50 (2 drives). R1: progress -0.49 [-1.02, -0.01], over 5 m/s -0.89 [-1.21, -0.61]. Held back: turn command -3.90 [-7.06, -0.87].

## 2. Four families (R1, against the recorded human drive)

| family | Zf0 against Tf0 | Zf0 against PL |
|---|---|---|
| STRATEGIC (PARTIAL: no heading at the goal, no label of the human's route) | nothing separated | better: turn command followed +7.8 points, end point 0.24 m nearer |
| LONGITUDINAL | nothing separated, room to the road user ahead included | better: speed error 0.10 m/s smaller. **Less room:** steady following 0.22 m, 0.88 s to collision, 0.27 s at 2 s; braking 0.04 s, 0.58 s to collision; the other leaves 0.07 s, 0.55 s to collision; unlabelled 1.22 s to collision, 0.16 s at 2 s |
| LATERAL | better: heading 0.63 degrees [0.04, 1.33] | nothing separated |
| TACTICAL | nothing separated | nothing separated |

## 3. The two kinds of picture stay apart (exploratory, read after the bar)

`RESULTS_HACT2K.md` found that the model can tell simulated from recorded pictures without error, and named Zf0 as the first test of an encoder that learns on both. A linear classifier on one picture, fitted on one half of the drives and read on the other (`thor/alike.py`):

| numbers read by | simulated or recorded, area under the curve | distance of the two means, in spreads |
|---|---|---|
| the published encoder | 1.000 | 1.06 |
| **Zf0's encoder, after learning on both** | **1.000** | **1.29** |
| controls: shuffled labels, recorded against other recorded drives | 0.486, 0.507 | |

Learning on both kinds does not bring them together by itself; the means lie a little farther apart. That fits a model that keeps two sets of habits. It does not prove that the pictures are the only reason: the simulated cars also behave differently (`RESULTS_HACT2K.md`, section 2).

## 4. What follows

1. Tf0 stays. The second part of the simulated scenes (55,000) is not fetched for this recipe.
2. **Recorded scenes are the only data that ever moved D** (+0.87 to +1.05 from 25,000 to 83,000). Whether more moments or more drives do it is the question of arm Sa0 (H-HACT2-14), which trains next; if moments count, the download that the PI allowed on that condition starts by itself.
3. The gap itself has one lever left that fits the finding: to train so that the two kinds cannot be told apart. It is a new loss, so it needs a card, code and the PI's go; it waits for Sa0, because recorded scenes would make it unnecessary.

## 5. Interval and scope

One training seed. Two passes over more scenes are also a longer training; a gain would have been "these scenes and the longer training they bring".

## 6. World model and levels (D, points lost; `read/H2_LEVELS_ZF0.txt`)

| D | Tf0 | Zf0 |
|---|---|---|
| level O is silent | 0.67 | 0.40 [0.21, 0.62] |
| level T is silent | 9.85 | 9.61 [8.58, 10.66] |
| level S is silent | 1.46 | 1.60 [1.29, 1.88] |
| the present map stands in for the imagined one | 4.42 | 4.62 [3.87, 5.50] |
| another scene's future is imagined | 25.02 | 24.58 [23.28, 25.91] |

All three levels and the foreseen future count in Zf0 as they do in Tf0.
