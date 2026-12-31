# The first twenty archives of simulated scenes: Xf0 read (H-HACT2-11)

2026-12-27. MEASURED: NAVSIM v1.1 PDMS, open loop, other traffic does not react; one training seed per arm; paired bootstrap over logs, B 2,000 (another draw of drives, not another training run). D = 8,424 scenes, 75 logs, on which no arm trained (the planner did, so levels are not comparable with navtest). R1 = 2,089 scenes, 30 logs, Las Vegas. Raw: `read/H2_READ_DOSE.{json,txt}`, `read/H2_FAMILIES_R1_XF0.txt`, `read/H2_LIMITS_XF0.txt`, `read/H2_LEVELS_XF0.txt`, `read/H2_SIM_*.txt`. Card: `PREREG_HACT2K.md`.

Xf0 = Bf0 with 17,818 simulated scenes beside the 82,977 recorded ones; same start, two passes, same rates, encoder as published.

**The claim is not met.** Xf0 minus Bf0 on D **+0.04 [-0.10, +0.19]**, bar +0.15. On 1,752 simulated scenes held back from it, it gains **+6.66 [+5.57, +7.62]**. That is the second case of the card: the simulated scenes are learned, and D does not move. **What was learned there stays there.** Section 2 looks for the reason: the two kinds of picture are told apart without error, and D scenes that are like the simulated ones in everything but the picture gain nothing either.

What the card fixes for this case: the gap between simulated and recorded pictures is worked on while the full arm trains, and the second part of the scenes (55,000) waits for the read of the full arm.

## 1. The read

| arm | D PDMS | no collision | on the road | distance kept | progress | R1 PDMS | held-back simulated | 4,011 trained recorded scenes |
|---|---|---|---|---|---|---|---|---|
| planner | 87.74 | 98.44 | 95.54 | 94.73 | 82.27 | 91.48 | 67.67 | 87.05 |
| Bf0 (twin) | 94.14 | 99.17 | 99.22 | 96.96 | 90.35 | 95.56 | 82.22 | 95.40 |
| **Xf0** | **94.18** | 99.19 | 99.24 | 96.98 | 90.40 | 95.46 | **88.88** | 95.31 |
| Tf0 (adopted) | 94.17 | 99.15 | 99.19 | 97.09 | 90.35 | 95.78 | | 95.42 |

| difference | D | R1 |
|---|---|---|
| Xf0 minus Bf0 (bar) | +0.04 [-0.10, +0.19] | -0.10 [-0.36, +0.17] |
| Xf0 minus Tf0 | +0.01 [-0.17, +0.20] | -0.32 [-0.69, +0.03] |
| Xf0 minus Mf0 | +0.45 [+0.16, +0.77] | +0.16 [-0.31, +0.60] |
| Xf0 minus PL | +2.38 [+1.80, +3.01] | +1.44 [+0.68, +2.21] |
| Xf0 and Bf0 together minus Xf0 | +0.01 [-0.10, +0.10] | +0.09 [-0.13, +0.32] |

* Slow and fast alike: under 5 m/s +0.04 [-0.16, +0.25], over 5 m/s +0.05 [-0.22, +0.30]. No city moves (Las Vegas +0.05, Pittsburgh +0.02, Singapore +0.09, Boston -0.02).
* Against the expectation written in the card: held back +5 to +10, got +6.66; D +0.1 to +0.4, got +0.04. The interval on D excludes a gain of +0.2 for this arm, so the miss says more than the card feared. It does not say what three times as many scenes and a learning encoder do.
* Points left to the best plan: 3.86 on trained recorded scenes (Bf0 3.77), 4.96 on D (Bf0 5.00). The simulated scenes do not hold back learning by heart either.

**Every separated-worse row of Xf0**
* against Bf0. D and R1, parts of the score: none. R1, families: steady following, room 0.17 m [0.04, 0.39] and 0.06 s [0.01, 0.11] smaller. Held-back simulated scenes: turn command -4.33 [-6.76, -1.89] (under 5 m/s -5.14 [-7.77, -2.50]).
* against Tf0. D: none. R1: no collision -0.29 [-0.52, -0.05], distance kept -0.48 [-0.90, -0.15] (under 5 m/s -0.65 [-1.23, -0.16]); over 5 m/s PDMS -0.40 [-0.92, -0.00] and progress -0.47 [-0.95, -0.09]. Families: steady following 0.08 s and at 2 s 0.11 s less room; when the other leaves 0.29 s less to collision.
* against Mf0. D: direction -0.18 [-0.37, -0.02] (over 5 m/s -0.31 [-0.58, -0.06]); progress in Las Vegas -0.26 [-0.50, -0.02] and in Boston -0.54 [-0.75, -0.50] (2 logs). R1: progress -0.46 [-0.87, -0.02], over 5 m/s -0.89 [-1.39, -0.53]. Held back: turn command -5.42 [-7.72, -3.05].
* against PL. D and R1, parts of the score: none. R1, families: less room to the road user ahead. Over all: -0.16 m, -0.39 s to collision. Steady following: -0.40 m, -0.12 s, -1.17 s to collision, -0.40 s at 2 s. Braking: -0.35 m, -0.06 s, -0.63 s to collision. When the other leaves: -0.16 m, -0.09 s, -0.79 s to collision. Unlabelled: -0.64 m.
* against the planner: 0.41 m further from the human after 4 s on D.

## 2. Why what is learned there stays there (exploratory, read after the bar, no training)

What each of the first three readings would look like was written into its script before it ran; the fourth was measured last, with its two controls.

| reading | test | result | verdict |
|---|---|---|---|
| The simulated scenes hold other situations, rare on D | D scenes weighted so that they are like the simulated ones in speed, place on the lane, road users and how the 149 plans score, but have recorded pictures | gain +0.06 [-0.32, +0.47] (weights up to 5), +0.14 [-0.25, +0.69] (up to 20), against +6.66 on the simulated ones. The other way round, simulated scenes weighted like D still gain +2.72 [+1.60, +3.94] and +2.03 [+0.86, +3.46] | not the reason |
| They are known by heart | held-back scenes by the time to the nearest trained simulated scene of the same drive | +7.10 [+5.55, +8.65] within 1 s, +6.63 within 5 s, +5.07 [+1.84, +8.45] at 5 to 15 s, +4.95 [+1.27, +9.23] at 15 to 60 s | at most a small part; every held-back scene is from a drive that was trained on, so the place itself is not excluded |
| The simulator's cars behave differently | scenes without a moving car within 40 m | simulated +6.49 [+4.75, +8.13], D -0.10 [-0.38, +0.19] | not the main reason, but the difference is real (below) |
| **The pictures are of another kind** | a linear classifier on one picture, in the numbers Xf0 reads, other drives than it was fitted on | area under the curve **1.000**; recorded training drives against recorded D drives 0.475, shuffled labels 0.501 | **fits; the model can keep two sets of habits** |

* The matching is not perfect: the planner's pick scores 80.7 on the weighted D scenes and 67.7 on the simulated ones. There was room to gain: Bf0 has 92.4 on the weighted D scenes, the best plan 98.3.
* What this does not show: that the pictures are the only reason. It shows that situations and moving cars are not enough.
* **A fixed shift and stretch of the numbers does not close the gap** (same classifier, fitted on the other half of the drives): per number 1.000, per number and image row 0.959, per number and patch 0.966, all numbers together 1.000.
* **So the first step named in the card (telling the model which kind it looks at) is not expected to help:** it can tell already. The step that follows from this read is the opposite one, to train so that the two kinds cannot be told apart. The full arm Zf0 is the first test of that direction, because its encoder learns on both kinds.

**What else is different in the published scenes (MEASURED on the published records, before any step of ours)**
* Other cars are moved by a rule (IDM, PUBLISHED, arXiv 2511.23369) from 4 s before the present moment on. At the present moment the moving ones stand 6.2 m (middle value, 1,491 cars, 272 scenes) from where the recording has them, and they drive half as fast as the real ones at the same time: 2.4 to 3.3 m/s against 5.8 to 5.9.
* In the 4 s that are scored they slow down: 4.1 m/s in the first half second, 2.8 in the second, 1.7 in the last; real cars keep their speed (5.2 to 5.4).
* There are no people on foot and no bicycles: 0 in 1,752 scenes; the recordings of 272 checked scenes had people in 238.
* The labels are right for the simulated world. They teach that others brake, which does not hold on the road. This does not show as harm on D (scenes with 3 and more moving cars +0.01 [-0.28, +0.25]); on R1 distance kept is -0.64 [-1.41, +0.08] there.

## 3. World model and levels (D, points lost)

| D | Tf0 | Xf0 |
|---|---|---|
| level O is silent | 0.67 | 0.44 [0.22, 0.69] |
| level T is silent | 9.85 | 9.72 [8.58, 10.79] |
| level S is silent | 1.46 | 1.53 [1.25, 1.82] |
| the present map stands in for the imagined one | 4.42 | 4.63 [3.91, 5.44] |
| another scene's future is imagined | 25.02 | 25.52 [24.16, 27.02] |

These are disturbed models, not trained controls.

## 4. Four metric families (R1; 39 rows each)

| family | against PL seed 0, separated | against Bf0, separated |
|---|---|---|
| STRATEGIC (goal and route) | better: turn command followed in active turns +7.3 points; end point 0.23 m closer to the human's | none |
| LONGITUDINAL | better: speed error 0.092 m/s smaller, time gap at 2 s when someone cuts in +0.18 s; worse: section 1 | worse: steady following, section 1; better: none |
| LATERAL | none | none |
| TACTICAL (chosen against driven manoeuvre) | none | none |

Not computed: rows of the strategic family that need a route or map label of the human's choice; the set has none.

## 5. What follows

1. The full arm Zf0 (`PREREG_HACT2J.md`, 56,907 scenes, encoder learns) stays as sealed. Expectation after this read, written before it trains: Zf0 minus Tf0 on D 0 to +0.3; the claim of +0.3 is unlikely.
2. The second part of the scenes is not fetched before that read.
3. The largest loss that is measured is what Tf0 does not know about safety (+3.23 on D with the truth, `DIAGNOSIS_HACT2_PROGRESS.md`). The arm against it, a teacher that is told where road users are (`DRAFT_CARD_HACT2L.md`), learns from recorded scenes and does not depend on this gap.
4. If Zf0 shows the same picture (large gain on simulated scenes, none on D), simulated scenes are used again only with a step that makes the two kinds of picture alike for the part that decides.
