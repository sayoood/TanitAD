# Every level in a latent space of its own, read (H-HACT2-17, arm Ft0): the spaces work and hold the score, but do not raise it

2026-12-29. MEASURED: NAVSIM v1.1 PDMS, the model's own pick on recorded traffic, open loop, other traffic does not react; the numbers of section 2 are T0 diagnostics of the world model, no driving result. One training seed; paired bootstrap over recordings, B 2,000: another draw of drives, not another training run. D = 8,424 scenes, 75 recordings; R1 = 2,089 scenes, 30 recordings. Card: `PREREG_HACT2R.md`. Raw: `read/H2_READ_OWN_FT0.{json,txt}`, `read/H2_FAMILIES_R1_FT0.txt`, `read/H2_LIMITS_FT0.txt`.

Ft0 = Tf0's recipe + one option (`w_spread` 0.002): each level is held against what it makes itself of the later picture, in 96, 64 and 32 numbers per place (operative, tactical, strategic) instead of one common space of 160. By the card's rule the recipe is Tf0's, because the joint arm Jf0 had failed its score mark. 5,186 steps, finished 2026-12-28 23:24Z, weights sha256 078673dbc46090ce. Launch check passed on commit 06556e162ca7. Twin: Tf0, the adopted form.

**As sealed: A HOLDS, B PASS, C PASS, D FAIL. ADOPT: NO.** Tf0 stays; navtest is not read with Ft0.

| mark | asked | read | |
|---|---|---|---|
| A score | D, Ft0 minus Tf0: HELPS if the lower end is above 0; HOLDS if at least -0.2 and lower end at least -0.5 | **-0.05 [-0.26, +0.17]** (94.12 against 94.17) | **HOLDS** |
| B no collapse | every level foresees better than "nothing changes"; numbers in use at least 15 / 13 / 9; at least 5 % changes within a scene | error 40 / 48 / 68 % smaller than "nothing changes", all intervals above 0; numbers in use 39 / 41 / 24; least change 9.7 % | **PASS** |
| C upper levels keep what lasts | share that changes within 2 s falls from operative to tactical to strategic | 22.1 / 19.4 / 17.0 %; steps -2.7 [-2.9, -2.5] and -2.4 [-2.7, -2.2] points | **PASS** |
| D strategic level counts more | points lost on D without its say, Ft0 minus Tf0: lower end above 0 | 1.55 against 1.46, **+0.09 [-0.09, +0.28]** | **FAIL** |

## 1. The score

| D | Tf0 | Ft0 | difference |
|---|---|---|---|
| no collision | 99.14 | 99.19 | +0.05 [-0.09, +0.21] |
| on the road | 99.19 | 99.18 | -0.01 [-0.15, +0.12] |
| time to collision | 97.12 | 97.13 | +0.01 [-0.22, +0.23] |
| progress | 90.34 | 90.20 | -0.15 [-0.37, +0.10] |
| **score** | **94.17** | **94.12** | **-0.05 [-0.26, +0.17]** |
| traffic direction / turn command | 97.79 / 94.06 | 97.83 / 94.03 | +0.04 [-0.05, +0.12] / -0.03 [-0.27, +0.19] |

What a level is worth (points lost on D when it says nothing): operative 0.62 against 0.66, tactical 9.65 against 9.88, strategic 1.55 against 1.46. No difference is separated.

## 2. The three spaces (every fourth scene of D, 2,096; T0)

| | operative | tactical | strategic |
|---|---|---|---|
| numbers per place, own space (common: 160) | 96 | 64 | 32 |
| of these in use, own (common) | 39 (55) | 41 (55) | 24 (52) |
| error of the imagined state against "nothing changes", own | -40 % [-42, -38] | -48 % [-50, -46] | -68 % [-70, -66] |
| the same in the common space | -39 % | -40 % | -52 % |
| changes within a scene after 2 s, own | 22 % | 19 % | 17 % |
| the same in the common space | 48 % | 48 % | 42 % |
| after 6 s, own | - | 67 % | 62 % |

* The two spaces are measured each by their own yardstick, so "68 against 52 %" does not prove a better forecast: a level may leave out what it cannot foresee, and that is the point of a space of its own.
* This is the property H-JEPA asks for, on real driving pictures: no collapse, and the farther a level looks, the more lasting is what it holds. In the common space the operative and tactical level cannot differ at all.
* The difference between levels is small (22, 19, 17 %). The strategic level's space is not yet very abstract.

## 3. Four families (R1, against the recorded human drive)

| family | Ft0 against Tf0 | Ft0 against the planner's own pick |
|---|---|---|
| STRATEGIC (PARTIAL: no heading at the goal, no label of the human's route) | nothing separated | better: turn command followed +7.6 points [3.9, 11.3], end point 0.24 m nearer [0.15, 0.34] |
| LONGITUDINAL | speed error not separated. More room: steady following +0.07 m and +0.01 s. **Less: the other leaves, 0.22 s to collision** | better: speed error 0.09 m/s smaller. **Less room, 14 rows, listed below** |
| LATERAL | nothing separated | nothing separated |
| TACTICAL | nothing separated | nothing separated |

**Every separated-worse row of Ft0 against Tf0 (39 rows on R1, 10 on D):** least time to collision while the other leaves -0.22 s [-0.41, -0.01], n 207. That is one of 39, as many as chance alone would bring.

**Every separated-worse row of Ft0 against the planner's own pick:** all road users ahead: least gap -0.17 m. Steady following: gap -0.25 m, time gap -0.03 s, time to collision -0.86 s, gap at 2 s -0.25 s. Braking: gap -0.36 m, time gap -0.05 s, time to collision -0.62 s. The other leaves: gap -0.16 m, time gap -0.08 s, time to collision -0.85 s. Unlabelled: gap -0.71 m, time to collision -1.25 s, gap at 2 s -0.18 s. The same as with Tf0: HAct 2 drives farther than the planner.

## 4. What follows

By the card: the content of the levels is not the lever, the plans are. The next arm learns from plans of HAct 2's own making (H-HACT2-25, labels of all 82,977 scenes finished 2026-12-28 22:01Z, training queued). Separate spaces cost nothing separable in score and change nothing in inputs or speed, so the option stays available for a run that starts from scratch, which this pair (two passes left after three in the common space) could not test. What the label of road users on the later pictures' own states contributes is not told apart from the spaces themselves.
