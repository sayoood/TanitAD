# HAct 2 taught by its own plans, read (H-HACT2-25, arm Tp0): better, by a little, and all five marks pass

2026-12-29. MEASURED: NAVSIM v1.1 PDMS by the official scorer, one pick per scene on recorded traffic; open loop, other traffic does not react. D = 8,424 held-back scenes, 75 recordings; R1 = 2,089 scenes, 30 recordings; none of them trained on. Paired bootstrap over recordings, B 2,000, 95 %: another draw of drives, not another training run. **One training seed of the new arm.** Card: `PREREG_HACT2O.md`, sealed before the training. Raw: `read/H2_READ_OWNPLANS_TP0.{txt,json}`, `read/H2_OWNPLANS_BESIDE.txt` (`thor/free_beside.py`).

Tp0 = Tf0's recipe + 48 plans of HAct 2's own making per scene and step, with the official scorer's labels. 5,186 steps, finished 2026-12-29 12:19Z, weights sha256 7a90ead5ee7ea445. Launch check passed on commit 8f1e751356fe. Twin: Tf0, the adopted form; its second seed Tf1 beside.

**As sealed: 1 PASS, 2 PASS, 3 PASS, 4 PASS, 5 PASS. ADOPT for driving alone: YES. ADOPT with all plans: YES.** The card gave mark 1 a chance of one in four.

**But by the card's rule on training seeds only the gain of driving alone counts as more than another training run** (+0.27 against 0.09 between two seeds of the twin). With all plans it is +0.23 against 0.23: **not told apart from another training run.**

| mark | asked | read | |
|---|---|---|---|
| 1 better alone (P: its own 298 plans) | lower end above 0; no collision, on the road, time to collision not separated worse | **+0.27 [+0.09, +0.49]**, 94.84 against 94.57; time to collision -0.26 [-0.51, +0.02], close to worse | **PASS** |
| 2 better with all plans (B: those and the planner's 149) | the same | **+0.23 [+0.07, +0.42]**, 94.84 against 94.61; time to collision +0.25 [+0.04, +0.47] | **PASS** |
| 3 knows its doubt | the price on doubt is not the last of the list | 1.6 of 0 to 4.5 (twin 2.6) | **PASS** |
| 4 direction | traffic direction of P against the adopted form not separated worse | -0.41 [-0.99, +0.03], close to worse | **PASS** |
| 5 nothing lost | adopted form (planner's plans): at least -0.2, lower end at least -0.5 | +0.03 [-0.10, +0.18] | **PASS** |

Controls: the adopted picks of Tf0 repeat in 100 %; Tf0's P at price 1.2 reads 94.60 (94.5 expected, 0.5 allowed).

## 1. Every term on D

| | no collision | on the road | time to collision | comfort | progress | **score** | score 0 | direction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tf0 as adopted | 99.15 | 99.19 | 97.09 | 100 | 90.35 | 94.17 | 1.63 % | 97.79 |
| Tf0, P | 99.20 | 99.25 | 97.60 | 99.85 | 90.72 | 94.57 | 1.53 % | 97.20 |
| **Tp0, P** | 99.17 | 99.31 | 97.34 | 99.98 | 91.53 | **94.84** | 1.50 % | 97.38 |
| Tf0, B | 99.12 | 99.29 | 97.39 | 99.95 | 91.00 | 94.61 | 1.59 % | 97.71 |
| **Tp0, B** | 99.20 | 99.35 | 97.64 | 99.98 | 91.20 | **94.84** | 1.44 % | 97.81 |
| Tp0 minus Tf0, P | -0.02 [-0.13, +0.09] | +0.06 [-0.07, +0.22] | -0.26 [-0.51, +0.02] | **+0.13 [+0.05, +0.22]** | **+0.81 [+0.64, +1.01]** | **+0.27 [+0.09, +0.49]** | | +0.17 [-0.02, +0.37] |
| Tp0 minus Tf0, B | +0.08 [-0.01, +0.20] | +0.06 [-0.08, +0.20] | **+0.25 [+0.04, +0.47]** | +0.02 [-0.04, +0.10] | **+0.19 [+0.00, +0.39]** | **+0.23 [+0.07, +0.42]** | | +0.10 [-0.12, +0.33] |

* **What changed is the trade between care and progress, and it moved outwards.** Each arm got the price on doubt that suits it; Tp0 needs less of it (1.6 against 2.6). Against the twin at that price it gains progress at equal score 0. Against the twin at the old price 1.2 it gains care at equal progress: no collision +0.24 [+0.10, +0.38], time to collision +0.33 [+0.11, +0.56], direction +0.33 [+0.11, +0.56], progress -0.07 [-0.27, +0.15], score +0.24 [+0.06, +0.44].
* **With the planner's plans beside its own it gains nothing more:** B minus P for Tp0 0.00 [-0.25, +0.25]. Alone it is as good.
* Against the adopted form: P +0.67 [+0.17, +1.22], B +0.67 [+0.28, +1.09]. Most of that is the change of form, which Tf0 has too.
* By part, P: Pittsburgh +0.67 [+0.34, +0.98], under 2 m/s +0.37 [+0.06, +0.76], left turns +0.45 [+0.10, +0.82]; the rest is not separated. B: Pittsburgh +0.56, under 2 m/s +0.27, left +0.28, straight +0.19, all above 0.

## 2. How sure is it?

| | P | B |
|---|---|---|
| D, against seed 0 of the twin (the mark) | +0.27 [+0.09, +0.49] | +0.23 [+0.07, +0.42] |
| D, seed 1 against seed 0 of the twin | -0.09 [-0.28, +0.13] | -0.23 [-0.42, -0.03] |
| D, against the mean of both seeds of the twin (beside the card) | +0.32 [+0.15, +0.52] | +0.34 [+0.18, +0.53] |
| **R1, at the chosen prices (beside the card)** | **+0.09 [-0.15, +0.38]** | **+0.02 [-0.26, +0.32]** |

On R1, a set four times smaller on which the prices were chosen, the gain points the same way and is not separated. At equal prices there, P reads from -0.11 (price 0) to +0.12 (price 4.5), never separated. A second seed of Tp0 would settle whether the gain belongs to the lever; it is not covered by the go.

## 3. Does it know its own plans better?

Its 16 favourites per scene (8,424 scenes): said and true, in %. Mean true score of the 16: **93.48 against 93.04** with Tf0.

| | Tp0 said / true | too sure by | Tf0 said / true | too sure by |
|---|---|---|---|---|
| no collision | 99.81 / 99.22 | 0.60 [0.35, 0.88] | 99.84 / 99.26 | 0.58 [0.34, 0.86] |
| on the road | 99.64 / 99.07 | 0.57 [0.29, 0.90] | 99.70 / 99.02 | 0.68 [0.38, 1.07] |
| time to collision | 98.85 / 97.41 | 1.44 [0.96, 1.96] | 99.01 / 97.58 | 1.43 [0.95, 1.94] |

**The reason I gave for this training does not hold.** The favourites are over-rated as much as before. What improved is the order among good plans, mainly by their progress.

## 4. Four families (R1, against the recorded human drive)

| family | P, Tp0 against Tf0's P | P against the adopted form | B, Tp0 against Tf0's B | B against the adopted form |
|---|---|---|---|---|
| **STRATEGIC** (partly computed) | **end point 0.36 m farther off (9.73 against 9.37)**; turn command followed not separated | **end point 1.86 m farther off; turn command followed -3.3 points** | nothing separated | **end point 0.35 m farther off** |
| **LONGITUDINAL** | **speed error 0.20 m/s larger (4.92 against 4.73)** | **1.08 m/s larger** | not separated | **0.17 m/s larger** |
| **LATERAL** | **cross-track 0.05 m larger**; heading, yaw rate, curvature not separated | **cross-track 0.51 m, yaw rate 0.007 rad/s, curvature 0.004 1/m larger** | nothing separated | **cross-track 0.14 m, yaw rate 0.013 rad/s, curvature 0.005 1/m larger**; heading 5.2 degrees better |
| **TACTICAL** (chosen against driven manoeuvre) | not separated: across 87.3 against 87.4 %, along 97.9 against 97.9 % | not separated | not separated | not separated |

Not computed: heading at the goal and the route rows of the strategic family (plans hold x and y only, and there is no label of the human's route).

**Room to the road user ahead, every row whose interval leaves out 0.** "Less" is closer.

* **P, Tp0 against Tf0's P: 13 rows, all less.** All with one ahead: nearest distance -0.21 m (9.57 against 9.82 m), time gap -0.05 s, gap after 2 s -0.04 s. Steady: time to collision -0.21 s. Braking: distance -0.56 m, time gap -0.09 s, after 2 s -0.12 s. Stopped queue: distance -0.24 m, time gap -0.06 s, after 2 s -0.07 s. Unlabelled: time gap -0.04 s, to collision -0.15 s, after 2 s -0.05 s.
* **B, Tp0 against Tf0's B: less in 6 rows, more in 2.** Less: braking, distance -0.27 m, time gap -0.04 s, to collision -0.06 s, after 2 s -0.03 s; stopped queue, distance -0.15 m, time gap -0.04 s. More: the other leaves, time gap +0.11 s, after 2 s +0.05 s.
* **P against the adopted form.** Less: all, distance -0.27 m, time gap -0.10 s, after 2 s -0.24 s; cut-in, distance -0.75 m, time gap -0.14 s; the other leaves, distance -0.75 m, time gap -0.50 s, after 2 s -0.81 s. More: steady, distance +1.32 m, time gap +0.41 s, to collision +1.25 s; stopped queue, to collision +0.80 s.
* **B against the adopted form.** Less: all, distance -0.27 m, time gap -0.11 s, after 2 s -0.14 s; braking, distance -0.59 m, time gap -0.13 s, to collision -0.38 s, after 2 s -0.21 s; stopped queue, distance -0.20 m, time gap -0.07 s; cut-in, distance -0.41 m; the other leaves, distance -0.57 m, time gap -0.53 s, after 2 s -0.33 s. More: steady, distance +0.97 m, time gap +0.39 s, to collision +0.87 s.

**Other separated-worse rows on D.** P against the twin's P: 0.06 m farther from the human after 4 s and 0.15 m after 6 s. P against the adopted form: turn command followed -0.41 points [-0.74, -0.14]; Boston -1.11 [-3.14, -0.81]; 0.55 / 1.50 / 3.17 m farther from the human after 2 / 4 / 6 s (B 0.21 / 0.47 / 0.83 m). Adopted form, Tp0 against Tf0: Boston -0.20 [-0.21, -0.12].

It drives more briskly and closer to the road user ahead than its twin. The score does not count that as long as nothing comes within a second of a collision. Whoever drives this in a car would want a limit on the gap.

## 5. A fault of mine on the way

The chain stopped at 13:23Z in the judge's last part: `SC` was set in the environment file and not exported to the families reader. The scores, prices and picks were already written; only `free_judge.py read` ran again, unchanged (sha256 a37f200c...). `thor/chain_tp.sh` now exports it. The rehearsal ran the families too, but from a script of its own that exports `SC` (`thor/free_reh.sh`), so it could not show this: a rehearsal has to start the real chain.

## 6. What follows

* By the card: a navtest reading of Tp0 is put to the PI. It is not covered by the go. Tf0 reads 93.10 (P) and 93.32 (B) there. ESTIMATED for Tp0 from the difference on D: about 93.4 and 93.5. Published best 95.3, goal 95.
* This lever is worth about a quarter of a point. It does not close the distance alone. The larger ones are more recorded moments (+0.55 in the small test) and the six cameras; both wait for room on the Thor's disk.
* Tp0's recipe carries over: the next arm on new moments should learn from its own plans too.
