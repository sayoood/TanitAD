# 63,135 further recorded moments: 95.13 alone on D, the gain is not proven (arm Np0, H-HACT2-21)

2026-12-31. Card `PREREG_HACT2V.md`, sealed before anything was trained on these moments; how it is read `PREREG_HACT2V_READING.md`. Go: PI 2026-12-30, "Yes, train it": one training. MEASURED on the Thor, commit cd05c178e667, launch check passed with every planted fault caught, 9,132 steps without a restart, weights sha256 61d79f242b2f783c..., `work2/READ_MORE_Np0.json`, `work2/free/judge_Np0/READ_FREE.json`. D = 8,424 scenes of 75 recordings, R1 = 2,089 scenes of 30, none trained on. Tier: open loop, NAVSIM v1.1 PDMS, other traffic does not react. Paired bootstrap over recordings, B 2,000, 95 %: another draw of drives, not another training run; one training seed.

**Verdict by the sealed marks: CLAIM: FAIL. ADOPT: FAIL.** The value itself would be enough for both marks (+0.29; asked +0.25 and +0.15), the interval is not: it reaches below 0. **Tp0 stays the best driver, and no navtest reading of Np0 follows.**

| mark | asked | read | |
|---|---|---|---|
| 1 CLAIM | alone at least +0.25, interval above 0 | 95.13 against 94.84: **+0.29 [-0.10, +0.69]** | **FAIL** (interval) |
| 2 ADOPT | at least +0.15, interval above 0; no collision, road, time to collision, direction not separated worse; R1 not separated worse | +0.29 [-0.10, +0.69]; none of the four worse; R1 +0.20 [-0.21, +0.71] | **FAIL** (interval) |
| 3 NOTHING LOST | for Nu0 only | does not apply | |

The rule of the card took Np0 (Tp0's recipe), because the joined run Uf0 had not passed mark 1 of its own card.

## 1. Driving alone and with the planner's plans

| D | PDMS | against Tp0 | NC | DAC | TTC | C | EP | direction | turn command |
|---|---:|---|---|---|---|---|---|---|---|
| Tp0, alone (P) | 94.84 | | | | | | | | |
| **Np0, alone (P)** | **95.13** | +0.29 [-0.10, +0.69] | +0.05 [-0.14, +0.23] | -0.01 [-0.30, +0.28] | -0.08 [-0.46, +0.27] | +0.01 [-0.03, +0.06] | **+0.80 [+0.40, +1.22] better** | -0.07 [-0.42, +0.22] | +0.01 [-0.16, +0.18] |
| Np0, all plans (B) | 94.95 | +0.11 [-0.21, +0.49] | **+0.19 [+0.02, +0.37] better** | +0.04 [-0.17, +0.28] | +0.30 [-0.01, +0.62] | -0.01 [-0.05, +0.03] | -0.12 [-0.45, +0.26] | **+0.25 [+0.05, +0.46] better** | -0.06 [-0.23, +0.09] |
| Np0, the planner's plans (A) | 94.15 | -0.05 [-0.24, +0.12] | +0.02 | -0.05 | -0.01 | 0.00 | -0.03 | +0.09 | +0.04 |

* Prices on doubt, chosen on R1 for each run by itself: Np0 0.9 (P) and 2.0 (B), Tp0 1.6 and 1.6. Part of the progress is the lower price: against Tp0 at 1.2 progress is +0.44 [+0.05, +0.86] and the score +0.24 [-0.14, +0.64].
* **Counted again** by a second program from the official rows alone, own formula and own draws (`thor/np_where.py`): 95.130 against 94.837, +0.29 [-0.10, +0.66]; every term the same.
* R1 at the chosen prices (the set they were chosen on): P 96.16 against 95.96, +0.20 [-0.21, +0.71]; B +0.18 [-0.21, +0.62].
* 95.13 is a value on our own held-back scenes. On navtest Tp0 had 1.4 points less than on D (93.47 against 94.84). **It does not say that 95 is reached.**

## 2. Where it gains: outside Las Vegas, as meant, but not separated (mark 4 of the card)

| D, form P | scenes, recordings | Np0 | Tp0 | difference |
|---|---|---:|---:|---|
| Las Vegas | 4,687, 42 | 96.33 | 96.27 | +0.06 [-0.35, +0.39] |
| **outside Las Vegas** | 3,737, 33 | | | **+0.59 [-0.17, +1.36]** |
| Singapore | 547, 4 | 94.40 | 93.77 | +0.64 [-0.10, +3.10] |
| Pittsburgh | 2,931, 27 | 93.52 | 92.91 | +0.61 [-0.33, +1.54] |
| Boston | 259, 2 | 93.23 | 93.00 | +0.23 [-0.34, +0.31] |
| A: turning or changing speed | 7,057 | 95.00 | 94.71 | +0.29 [-0.09, +0.69] |
| B: a little of it | 1,231 | 96.21 | 95.70 | +0.51 [-0.43, +1.39] |
| C: keeping on or standing | 130 | 91.71 | 93.23 | -1.52 [-3.85, +0.39] |

The new moments come from Boston, Singapore and Pittsburgh only, and the gain sits where they come from. That is the direction the card expected; no row is separated. Kinds as in the choice of the moments (place after 4 s against keeping speed and direction: over 3 m, 1 to 3 m, under 1 m). By speed and direction: left turns +0.32 [+0.02, +0.66] better, everything else not separated.

**Were the new moments themselves learned (mark 4)? Yes, and little of it carries over.** 1,000 of the 63,135 drawn at random (327 recordings), scored like D, form P, each run at its own price; paired bootstrap over recordings (MEASURED, `read/H2_NEW_FIT.txt`, `thor/new_fit.{sh,py}`, `thor/new_fit2.sh`):

| 1,000 new moments | Np0, trained on them | Tp0, never saw them | difference |
|---|---:|---:|---|
| all | **90.33** | **84.83** | **+5.50 [+4.20, +6.86]** |
| progress | 86.13 | 78.33 | +7.80 [+6.25, +9.31] |
| time to collision | 97.60 | 94.90 | +2.70 [+1.36, +4.12] |
| no collision | 99.35 | 97.75 | +1.60 [+0.62, +2.65] |
| on the road | 95.00 | 93.40 | +1.60 [+0.64, +2.61] |
| Pittsburgh, 295 | 87.94 | 78.85 | +9.09 [+5.96, +12.34] |
| Boston, 475 | 92.07 | 87.10 | +4.97 [+3.71, +6.29] |
| Singapore, 230 | 89.82 | 87.81 | +2.00 [-0.34, +4.56] |

* What it gains on moments it trained on is 5.50 points; on drives it never saw it is +0.29, outside Las Vegas +0.59. About a tenth carries over (the two sets differ in difficulty, so this is a size, not an exact share).
* The new moments are hard: Tp0 gets 84.83 on them against 94.84 on D; the best of the planner's 149 plans gets 93.31 there. 40 of the 1,000 have no plan of the planner that passes.
* By the card, the **choice of the moments** is now the next suspect: too little learning is ruled out. The gain is there in every kind (A +5.03, B +2.90, C +11.30), so it is not one kind that was not learned.
* It is a reading on trained moments. It says nothing about driving skill and is not to be quoted as a score.

## 3. What limits the reading

* **Two recordings carry most of the doubt**: one of 98 scenes gains 7.86 points a scene, one of 71 loses 7.59. Np0 is better in 47 recordings, worse in 26, the same in 2.
* The bar asked for more than the set can show at this size of gain: the interval is 0.4 wide on each side, so a true gain of 0.3 passes in about one of three such readings (ESTIMATED). That was known when the card was sealed (expected +0.2 to +0.5, "one chance in two") and does not change the verdict.

## 4. Where the remaining points go (D, form P)

| points lost to | Np0 | Tp0 |
|---|---:|---:|
| too little progress | 2.58 | 2.90 |
| time to collision | 0.81 | 0.75 |
| collision | 0.78 | 0.83 |
| leaving the road | 0.70 | 0.68 |
| all | 4.87 | 5.16 |

* The best of its 16 favourites would score 97.98, its first choice scores 95.13: **2.85 points lie in the order of plans it already likes.** With Tp0 97.75 and 94.84.
* Scenes with score 0: 1.47 against 1.50 %. In 68 scenes both fail, in 56 only Np0, in 58 only Tp0.
* Its 16 favourites, said and true: no collision 99.72 / 99.29 %, on the road 99.55 / 99.06 %, time to collision 98.54 / 97.27 %. It is still too sure, a little less than Tp0 (0.43, 0.50, 1.27 points against 0.60, 0.57, 1.44; not compared pairwise). Mean true score of the 16: 93.85 against 93.48.

## 5. The four families on R1, against the recorded human drive

| family | P against Tp0's P | B against Tp0's B |
|---|---|---|
| **STRATEGIC** (PARTIAL) | **worse:** end point -0.42 m [-0.59, -0.24] | nothing separated |
| **LONGITUDINAL** | **worse:** speed error -0.31 m/s [-0.42, -0.19] | nothing separated |
| **LATERAL** | **better:** curvature +0.0025 [+0.0001, +0.0057]; cross-track, heading, yaw rate not separated | **better:** yaw rate +0.0030 rad/s [+0.0020, +0.0041] |
| **TACTICAL** | nothing separated | **better:** lateral decision +0.77 points [+0.06, +1.41] |

Not computed: heading at the goal and the route rows of the strategic family, because the plans hold x and y only and the recordings carry no label of the human's route.

**Room to the road user ahead, every row whose interval leaves out 0.**
* **P, less in 4 rows, more in 1.** Less: steady, time to collision -0.51 s [-1.85, -0.03]; braking, nearest distance -0.53 m [-1.06, -0.14] and time gap -0.09 s [-0.15, -0.04]; cut-in, time gap after 2 s -0.19 s [-0.31, -0.11]. More: the other leaves, after 2 s +0.13 s [+0.05, +0.21].
* **B, more in 5 rows, less in none.** All, after 2 s +0.04 s; steady, distance +0.38 m, time gap +0.10 s, to collision +0.17 s; unlabelled, after 2 s +0.07 s.

Farther from the human than Tp0 (P): 0.07 m [+0.03, +0.12] after 4 s, 0.21 m [+0.10, +0.32] after 6 s.

**Alone it drives a little faster and closer; with the planner's plans it keeps more room.** Its lower price on doubt is part of that.

## 6. Every row that is separated worse

1. P against Tp0's P, families: end point, speed error; room in the four rows above; farther from the human after 4 and 6 s. On PDMS terms and groups: none.
2. P against Tp0's P at price 1.2: Boston -0.35 [-0.41, -0.34], two recordings.
3. P against Tp0's planner-guided form (A): turn command -0.45 [-0.79, -0.16]; Boston -0.69 [-3.36, -0.28]; speed error, end point, turn followed, cross-track, yaw rate, curvature; room in 11 rows less, 5 more. The score there is +0.93 [+0.43, +1.49].
4. B against that form: end point -0.31 m, speed error -0.24 m/s, yaw rate, curvature; room in 10 rows less, 5 more. The score there is +0.75 [+0.34, +1.19].
Full list: `read/H2_MORE_NP0_ALONE.txt`.

## 7. What follows

1. **Tp0 stays.** Np0 is kept (`runs2/Np0`), not adopted, and not read on navtest.
2. By the rule written before Np0 was trained, the further joined training (H-HACT2-29, arm Ug1) learns from the **known** scenes, not from the new moments: `PREREG_HACT2AD.md`, about 12 h, sealed before it started; the PI gave the go on 2026-12-31, "Yes, train it further". Its launch check refused the start the same day (section 8).
3. What could settle the new moments: a second seed of Np0 and Tp0 tells whether +0.29 belongs to the data (two trainings, about 18 h, go needed). It does not make the interval over recordings narrower; more held-back recordings would, and there are none without taking them from training.
4. The largest loss is progress, and the points lie in the order among good plans. More data moved exactly that (+0.80 progress), so the lever is not used up.

## 8. The launch check refused Ug1 (2026-12-31), and why

G-HYG, G-DVB, G-LIVE and G-EVAL pass; G-CKPT was still running when this was written and cannot change the refusal. **G-CLOCK: FAIL**, "the encoder at its start does not give the stored numbers (12 compared, likeness down to 0.914)". Nothing was trained.

MEASURED on the processor of the Thor with the gate's own comparison (`thor/eyes_start.py`, `thor/eyes_start_control.py`):

| what is compared with the stored numbers | likeness (asked at least 0.995) |
|---|---|
| the encoder as Uf0 left it, three steps, 12 pictures | 0.913 to 0.944 |
| the same without what Uf0 learned | **0.9989 to 0.9994** |
| the same with every picture one step too early (control, 4 pictures) | 0.47 to 0.66; 60 of 87 pictures named as wrong |

* The part of the check assumes that a run starts with the published encoder. That held for every run so far; Ug1 is the first that goes on from a model whose encoder has learned. The encoder at the start is Uf0's own, number for number.
* So the data and the start are right and the check does not fit this kind of run. The repair is written, not used: compare the start with the start file number for number, look at the pictures without what was learned, and plant one more fault (an encoder that is not the start file's).
* **A changed launch check is used only on the PI's yes.** That this case was not rehearsed on the real start file before the launch is my mistake: the rehearsal covered the options only.
