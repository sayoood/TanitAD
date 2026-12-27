# The teacher that is told where road users are: Of0, Of1 read (H-HACT2-12)

2026-12-27. MEASURED: NAVSIM v1.1 PDMS, open loop, other traffic does not react; one training seed per arm; paired bootstrap over logs, B 2,000 (another draw of drives, not another training run). D = 8,424 scenes, 75 logs, on which no arm trained (the planner did, so levels are not comparable with navtest). R1 = 2,089 scenes, 30 logs, Las Vegas. Raw: `read/H2_READ_TEACH.{json,txt}`, `read/H2_FAMILIES_R1_TEACH.txt`, `read/H2_LIMITS_TEACH.txt`, `read/H2_LEVELS_OF0.txt`, `read/H2_LEVELS_OF1.txt`, `read/H2_TEACH_*.txt`. Card: `PREREG_HACT2L.md`. Commit of the runs 96356c468156, both launch checks passed.

**Bar 1 is not met.** The mean of the two teachers minus Bf0 on D is **+0.07 [-0.19, +0.29]**, bar +0.5. By the card no student is trained and the lever is closed. **To know exactly where road users stand and how fast they move does not make this model pick better.** What it misses is what they do next (section 2).

## 1. The read

| arm | D PDMS | no collision | on the road | distance kept | progress | R1 PDMS |
|---|---|---|---|---|---|---|
| Bf0 (twin) | 94.14 | 99.17 | 99.22 | 96.96 | 90.35 | 95.56 |
| Tf0 (adopted) | 94.17 | 99.15 | 99.19 | 97.09 | 90.35 | 95.78 |
| Of0 (told, half of the drives) | 94.22 | 99.25 | 99.10 | 97.15 | 90.50 | 95.19 |
| Of1 (told, the other half) | 94.18 | 99.26 | 99.06 | 97.03 | 90.57 | 95.56 |

| difference | D | R1 |
|---|---|---|
| **teachers' mean minus Bf0 (bar)** | **+0.07 [-0.19, +0.29]** | -0.18 [-0.52, +0.19] |
| teachers' mean minus Tf0 | +0.03 [-0.16, +0.23] | **-0.41 [-0.71, -0.09]** |
| teachers' mean minus Mf0 | +0.47 [+0.15, +0.80] | +0.08 [-0.33, +0.48] |

Every row in which the teachers are separated worse than Bf0:

* D: traffic direction -0.16 [-0.28, -0.04]; under 5 m/s direction -0.18 [-0.36, -0.04] and 0.02 m further from the driver's place; Las Vegas direction -0.07 [-0.14, -0.01]; Singapore (4 logs) PDMS -0.37 [-0.73, -0.20], road -0.55 [-0.92, -0.27], scenes that score 0 +0.46 [+0.18, +0.92], 0.06 m further from the driver's place.
* R1: collisions -0.22 [-0.40, -0.05], scenes that score 0 +0.31 [+0.03, +0.54]; under 5 m/s PDMS -0.53 [-0.77, -0.23], collisions -0.33 [-0.55, -0.10], road -0.29 [-0.54, -0.08], scenes that score 0 +0.61 [+0.36, +0.84].

Separated better: Las Vegas PDMS +0.27 [+0.07, +0.47]; progress under 5 m/s +0.21 [+0.02, +0.41], in Las Vegas +0.36 [+0.16, +0.58], in Boston (2 logs) +0.75 [+0.56, +2.03], on R1 over 5 m/s +0.61 [+0.32, +1.09].

Four families on R1, each teacher against Bf0 (1,357 scenes with a car ahead):

* **LONGITUDINAL:** both leave less room to the car ahead: smallest distance -0.13 m [-0.17, -0.08] and -0.09 m [-0.15, -0.04], smallest time gap -0.03 s [-0.04, -0.02] and -0.02 s [-0.03, -0.01], smallest time to collision -0.14 s [-0.27, -0.04] and -0.13 s [-0.24, -0.06]. Target speed unchanged (-0.01 and 0.00 m/s, both intervals hold 0).
* **LATERAL:** cross-track, heading, yaw rate and curvature not separated.
* **TACTICAL:** lateral and longitudinal decision not separated.
* **STRATEGIC:** goal point not separated; choice of the commanded turn +0.002 and +0.003, not separated. The rest of this family is not computed: the corpus has no route decision beyond the command.

## 2. Why the truth brings nothing

**It arrives.** The map of road users now is off by 0.015 in the teachers' training against 0.092 in Bf0's (last fifth of the steps), and the imagined map after 4 s by 0.114 against 0.142 on D. Imagining beats leaving the map as it is by 60 to 67 % in the teachers, by 13 to 38 % in Bf0. So the world model itself does much better on a true present.

**It does not become a sharper judgement of the plans.** Exploratory, D; how often, of two plans of one scene, the one that stays clear is believed safer, and what a small network gains that reads the room to the road users beside the arm's own beliefs (fitted on four fifths of the logs, read on the rest):

| | Bf0 | Of0 | Of1 |
|---|---|---|---|
| plans ordered right, collision / distance | 0.944 / 0.939 | 0.951 / 0.947 | 0.951 / 0.946 |
| added: others at constant speed | +0.22 [+0.08, +0.36] | +0.16 [-0.02, +0.32] | +0.10 [-0.05, +0.28] |
| added: others as they really drove | **+1.32 [+0.91, +1.80]** | **+1.08 [+0.70, +1.52]** | **+1.23 [+0.84, +1.70]** |
| the same with that truth, ordered right | 0.982 / 0.981 | 0.983 / 0.982 | 0.982 / 0.981 |

The present carried on in a straight line is worth a fifth of a point at most; the future is worth more than one. `DIAGNOSIS_HACT2_PROGRESS.md` had found the same for Bf0 with the car's real drive (+0.29 and +1.13). The teachers say it for a model that reads the truth itself.

**Its beliefs do get sharper about others, and vaguer about the road.** Surprise = log loss over all plans, `read/H2_TEACH_FIT.txt`; the trained scenes are the 4,011 of `RESULTS_HACT2I.md`, split by the half a teacher trained on:

| | collision | road | distance | limit | PDMS |
|---|---|---|---|---|---|
| D: Bf0 | 0.223 | 0.101 | 0.256 | 1.25 | 94.14 |
| D: Of0 / Of1 | 0.203 / 0.204 | 0.108 / 0.107 | 0.235 / 0.237 | 1.26 / 1.25 | 94.22 / 94.18 |
| own half: Of0 / Of1 | 0.154 / 0.141 | 0.062 / 0.067 | 0.172 / 0.173 | 0.85 / 0.84 | 96.07 / 95.49 |
| the same scenes, Bf0 (trained on both) | 0.171 / 0.152 | 0.061 / 0.065 | 0.189 / 0.187 | 0.86 / 0.85 | 95.81 / 95.07 |
| the other half: Of0 / Of1 | 0.172 / 0.189 | 0.085 / 0.078 | 0.209 / 0.212 | 1.06 / 1.02 | 94.04 / 95.08 |

About others they are 7 to 9 % better on new drives, about the road 6 % worse. On scenes they trained on they gain +0.26 [-0.17, +0.63] and +0.42 [+0.16, +0.73] over Bf0, on those of the other half, which Bf0 trained on, they lose 1.03 [0.54, 1.57] and 0.73 [0.22, 1.34]. Points left to the best plan on trained scenes: 3.34 and 3.49 (Bf0 on the same 3.59 and 3.91): even with the truth about others most of what is missing stays missing.

**What the half of the drives hides** (after the read, exploratory, `read/H2_TEACH_MIX.txt`): Bf0's own beliefs with only collision and distance taken from a teacher read **+0.26 [+0.09, +0.43]** on D and -0.01 [-0.30, +0.33] on R1; with the same two taken from Tf0, which is told nothing, +0.01 [-0.10, +0.14] and +0.22 [-0.02, +0.52]. With only the road taken from a teacher it is -0.14 [-0.34, +0.01]. So the truth about others is worth about a quarter of a point on D, half of the bar, and the teachers lose part of it where they learned from fewer drives. That does not change the verdict: a student gets less than its teacher.

**What this does not say.** Each teacher saw half of the drives, Bf0 all of them, and nothing here corrects for it; the two teachers' beliefs joined read 94.41 on D (+0.28 [+0.04, +0.49] against Bf0) and +0.00 [-0.37, +0.40] on R1. The ground cells are about 2 m wide. PUBLISHED: a policy that is told the road users and the map and that trained in simulation reaches 95.8 on navtest (arXiv 2609.06055), so more can be made of the present than this model makes in two passes.

## 3. What can be known now

Exploratory, stored picks of Bf0 on D (`read/H2_TEACH_STATIC.txt`, `_SPLIT.txt`, `_KNOW.txt`, `_ROAD.txt`):

| known exactly | gain on D |
|---|---|
| what others do (collision and distance) | +2.33 [+1.77, +2.98] |
| the road | +1.01 [+0.68, +1.39] |
| how far each plan and the official reference get | +0.69 [+0.50, +0.88] |
| the limit alone (how far the reference gets) | +0.48 [+0.30, +0.67] |

* **The route line is no lever.** A network that is given the true route line and the cars standing on it foresees the limit better (error 2.26 m in place of 2.42 m) and the picks gain 0.00 [-0.07, +0.07].
* **The road could be one.** It is fixed now, and 95 % of the plans that leave it do so at a place inside the picture. 0.68 of the 1.01 points come from the 0.78 % of the scenes whose pick leaves the road; Pittsburgh holds 0.65 of the 1.01, five drives of 75 hold 0.40. The model has never been shown the road itself: it learns it from which of 149 plans leave it.
* **But it has to be seen finely.** Read with an error of 0.25 m the road is worth +0.38 [+0.20, +0.60] beside Bf0's own belief, with 0.50 m +0.12 [-0.09, +0.35] (`read/H2_TEACH_EDGE.txt`): a quarter of a metre is what counts, half a metre is worth no more than what the model believes already.
* Averaging Bf0 and Tf0 brings +0.07 [-0.04, +0.19] on D and +0.19 [+0.05, +0.41] on R1, three arms +0.10 [-0.03, +0.23] and +0.17 [+0.03, +0.31]: not a lever by itself.

## 4. What follows

1. The long run Zf0 (`PREREG_HACT2J.md`, unchanged) started by itself at 12:39:59Z: 56,907 simulated scenes, in which others act in ways the recordings do not hold.
2. The road taught directly was drafted and is closed (`DRAFT_CARD_HACT2M.md`): the picture holds the road's edge to 0.20 to 0.35 m up to 25 m ahead (coarser than about 0.3 m was to close it), but a road map read from it brings the picks +0.01 [-0.10, +0.12]. The model already knows that much.
3. More recorded scenes: `PREREG_HACT2N.md` asks whether further moments of known recordings teach or only new recordings. If the answer is that moments count, `thor/open_chain.sh` fetches them (PI, 2026-12-27: yes, on that condition). Of the 146,309 moments the card counts, 126,487 have the route and the 5 s of future frames the scorer needs; 63,135 of them are chosen (`read/H2_OPEN_PICK.txt`). They are the moments the official list leaves out, so they may teach less than the test, which spreads moments of the list, suggests.
4. All recorded scenes: D, R1 and the other scenes held out for choices are about 20,000 of the 103,000 of the official training set. PUBLISHED: 93.7 with them against 93.1 without for DrivoR (arXiv 2601.05083, table 1, training and validation split against training split). They can only be used once the recipe is fixed, because then nothing is left to choose on.
5. No navtest read from this card. Tf0 stays adopted.
