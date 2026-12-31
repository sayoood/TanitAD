# HAct 2 trained on its own plans, on navtest: 93.47 driving alone (H-HACT2-27)

2026-12-29. Card `PREREG_HACT2AB.md`, sealed before any navtest scene was judged with this run; both forms and both prices were fixed on R1. **Nothing was trained for this reading: the model is Tp0** (`RESULTS_HACT2O.md`). MEASURED: official NAVSIM v1.1 devkit, 12,146 scenes, 136 logs. Tier: open loop, other traffic does not react. Paired bootstrap over logs, B 2,000, 95 %: another draw of drives, not another training run; one training seed of each recipe.

**Verdict as sealed: ALONE BETTER: YES. ALONE HOLDS: YES. ALL PLANS BETTER: NO.**

| form | PDMS | Tf0 in the same form | difference |
|---|---:|---:|---|
| **P, alone** (298 plans of its own) | **93.47** | 93.10 | **+0.37 [+0.12, +0.62]** |
| B, all plans (those and the planner's 149) | 93.39 | 93.32 | +0.07 [-0.10, +0.21] |
| B minus P, same model | | | -0.08 [-0.33, +0.19] |

What this says: **the gain seen on D (+0.27) is there on navtest, too (+0.37), and the outside planner's plans add nothing that can be measured any more** (with Tf0 they added +0.22, not separated). 93.47 is the highest value HAct 2 has reached on navtest. The goal of 95 is NOT met: 1.5 points are missing.

How far it carries: on D two seeds of the older recipe lay 0.09 (P) and 0.23 (B) apart. The gain of P is larger than that, but two seeds are a thin measure of the scatter and Tp0 has one seed. The +0.07 of B is not told apart from another training run. This is the fourth reading of navtest by a HAct scorer.

## 1. Every term

| | NC | DAC | TTC | C | EP | **PDMS** | score 0 | direction | turn command |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tf0 as adopted | 99.11 | 98.21 | 96.44 | 100 | 87.50 | 92.12 | 2.65 % | 97.66 | 94.63 |
| Tf0, P | 99.02 | 98.23 | 96.90 | 99.93 | 89.44 | 93.10 | 2.72 % | 97.09 | 94.38 |
| **Tp0, P** | 99.19 | 98.52 | 97.27 | 99.99 | 89.43 | **93.47** | 2.25 % | 97.42 | 94.11 |
| Tf0, B | 99.26 | 98.42 | 97.24 | 99.99 | 89.23 | 93.32 | 2.29 % | 97.75 | 96.22 |
| **Tp0, B** | 99.28 | 98.59 | 97.39 | 99.98 | 89.00 | **93.39** | 2.10 % | 97.92 | 96.08 |
| P against Tf0's P | **+0.17 [+0.03, +0.31]** | **+0.29 [+0.06, +0.52]** | **+0.37 [+0.18, +0.58]** | **+0.07 [+0.02, +0.12]** | -0.01 [-0.26, +0.24] | **+0.37** | **-0.47 [-0.75, -0.20]** | **+0.32 [+0.15, +0.51]** | -0.27 [-0.62, +0.03] |
| B against Tf0's B | +0.03 [-0.07, +0.12] | **+0.17 [+0.04, +0.30]** | +0.15 [-0.01, +0.32] | -0.01 [-0.03, 0.00] | **-0.23 [-0.38, -0.10] worse** | +0.07 | **-0.19 [-0.34, -0.02]** | **+0.17 [+0.07, +0.29]** | -0.15 [-0.34, +0.05] |
| P against Tf0 as adopted | +0.08 [-0.12, +0.29] | +0.31 [-0.04, +0.66] | **+0.83 [+0.43, +1.30]** | -0.01 [-0.03, 0.00] | **+1.94 [+1.02, +2.87]** | **+1.35 [+0.86, +1.84]** | **-0.40 [-0.80, -0.01]** | -0.25 [-0.63, +0.12] | -0.52 [-1.26, +0.24] |
| P against the planner | **+1.44** | **+4.44** | **+3.45** | -0.01 | **+10.4** | **+8.36 [+7.03, +9.65]** | **-5.57** | -0.04 | **+5.15** |

The gain is **safety, not progress**: fewer collisions, fewer exits from the road, more time to collision, at the same progress. On D it was the other way round (progress +0.81, time to collision close to worse). Which term gains does not repeat from one set to the other; the sum does.

| PDMS by part | P against Tf0's P | B against Tf0's B |
|---|---|---|
| Singapore | **+0.93 [+0.32, +1.45]** | **+0.43 [+0.04, +0.78]** |
| Pittsburgh | +0.53 [-0.08, +1.12] | +0.05 [-0.42, +0.41] |
| Boston | +0.22 [-0.24, +0.65] | +0.14 [-0.09, +0.38] |
| Las Vegas | +0.15 [-0.12, +0.45] | -0.16 [-0.36, +0.05] |
| left / straight / right | **+0.57** / +0.22 / **+0.84** | +0.12 / +0.01 / +0.30 |
| under 2 / 2 to 6 / 6 to 10 / over 10 m/s | +0.26 / +0.33 / **+0.46** / +0.49 | +0.02 / +0.05 / +0.21 / -0.27 |

## 2. The four families, against Tf0 in the same form

Against the logged human drive; a plus is better. P has no inference seed; B in both seeds of the planner.

| family | P | B (seed 0 / 1) |
|---|---|---|
| **STRATEGIC** (partly computed) | end point error **+0.06 m [+0.02, +0.09]**; turn command followed -0.27 points, not separated | **+0.05 / +0.05 m**; -0.12 / -0.17 points, not separated |
| **LONGITUDINAL** | speed error **+0.020 m/s [+0.003, +0.037]** | 0.000 / +0.001, not separated |
| **LATERAL** | cross-track **+0.050 m**, yaw rate **+0.0010 rad/s**; heading and curvature not separated | cross-track **+0.035 / +0.035 m**, yaw rate **+0.0007 / +0.0007**; heading and curvature not separated |
| **TACTICAL** (chosen against driven manoeuvre) | lateral **+0.94 points [+0.56, +1.32]**; longitudinal 0.00 | lateral **+0.55 / +0.58 points**; longitudinal not separated |

Distance from the human's place: P 1.15 / 3.77 / 8.04 m after 2 / 4 / 6 s against 1.17 / 3.83 / 8.16 m (nearer, separated at all three); B 0.80 / 2.69 / 5.65 m against 0.85 / 2.75 / 5.69 m (nearer at 2 and 4 s).

Not computed: heading at the goal and the route or map rows of the strategic family (the stored plans hold x and y only, the set has no label of the human's route).

## 3. Everything that is worse

1. **Less room in a stopped queue (P):** nearest distance to the road user ahead -0.19 m [-0.31, -0.08], time gap -0.044 s [-0.083, -0.003], n 1,397 and 1,321. The time gap after 2 s in the same scenes is longer, +0.13 s. B: not separated in either seed.
2. **Progress of B:** -0.23 [-0.38, -0.10] against Tf0's B, -0.43 [-0.83, -0.03] against its own P.
3. **All plans against alone, same model:** Singapore -0.86 [-1.42, -0.16], 6 to 10 m/s -0.57 [-1.07, -0.01].
4. **Farther from the human than the adopted form,** as every form with own plans: P +0.58 / +1.66 / +3.43 m after 2 / 4 / 6 s, B +0.23 / +0.58 / +1.03 m, all separated.
5. Descriptive rows, no better or worse in them: the way driven in relation to the human's is 1.5 % (P) and 1.3 % (B) shorter, the end point 0.04 and 0.03 m less far to the side.

**More room, every row whose interval leaves out 0.** P: time gap after 2 s over all scenes with someone ahead +0.07 s, steady following +0.09, stopped queue +0.13, someone cuts in +0.06; unlabelled scenes nearest distance +0.13 m, time to collision +0.64 s. B in both seeds: time gap after 2 s in every kind of scene, +0.04 to +0.11 s; time to collision over all +0.15 / +0.10 s, the other leaves +0.12 / +0.12 s, unlabelled +0.65 / +0.47 s; unlabelled time gap +0.03 / +0.02 s. B in seed 0 only: steady following +0.07 m, +0.03 s, +0.33 s to collision; braking +0.23 s to collision; unlabelled +0.15 m.

## 4. Is it real?

| control | read |
|---|---|
| 48 scenes of R1 judged again by this program | the same path in 48 of 48, both forms (asked: 46) |
| every scene has an official row | yes, 12,146 in each of three sets |
| the references come out as stored | Tf0 92.118, planner 85.115, Tf0's P 93.101, Tf0's B 93.320 |
| second program from the official rows alone, own formula and own draws (`thor/tp_nt_indep.py`) | P +0.371 [+0.125, +0.614], B +0.069 [-0.080, +0.215]; every term the same to 0.001 |

Expected before the read: P between -0.1 and +0.6, B between 0 and +0.5; both inside. Odds written down: 40 %, 85 %, 35 %.

## 5. Where that stands

| | PDMS | |
|---|---:|---|
| **HAct 2 alone (Tp0)** | **93.5** | MEASURED, one camera, no planner |
| HAct 2 with all plans (Tp0) | 93.4 | MEASURED |
| DrivoR, training split | 93.1 | PUBLISHED, arXiv 2601.05083 |
| Drive-JEPA, ViT-L | 93.7 | PUBLISHED, arXiv 2601.22032 |
| DrivoR with 134,000 simulated scenes | 94.6 | PUBLISHED, arXiv 2601.05083 |
| DriveZero with 237,000 simulated scenes | 95.3 | PUBLISHED, arXiv 2609.06055 |

Short are progress (89.4 against 91.4 to 92.5 in those papers) and the road (98.5 against up to 99.4).

## 6. What follows

1. As the card says: **Tp0's P is the number quoted for HAct 2 without a planner.** The recipe stays in use.
2. **For the PI, an architecture question with a clear reading now:** HAct 2 can drive alone. Leaving the planner out costs nothing that can be measured (-0.08 for keeping it) and is the only form for cars without the planner's front picture.
3. Tp0 has one common latent space, sees 6 s and one camera. The arm with every part (H-HACT2-28, Uf0) has Tp0 as its twin and waits for the side pictures.
4. The next lever for the score is new information: more recorded moments (H-HACT2-21), which needs the PI's go for a training.
