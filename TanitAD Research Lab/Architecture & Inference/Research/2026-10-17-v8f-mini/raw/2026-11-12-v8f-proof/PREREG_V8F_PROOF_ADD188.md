# PREREG ADD188 — the longer training rollout (R1) on unseen fine-tune seeds, box 2

**Status: FROZEN 2026-12-14 by the coordinator, before any training step of this card.**

## 1. Why

**The A4 lead-gap read, which decided ADD155 to ADD187, is confounded with ego speed** (row 280). On real 2 s changes the gap reader moves 1.41 m per m/s of ego speed and 0.066 m per metre of gap, so a physically right response to an acceleration offset reads about −1.3 (second extraction, own code: 1.76, 0.075, −1.68 [−2.26, −1.03]). The controls' −0.98 and −1.24 are not evidence of a wrong imagination. The act-cons term leaves the recipe: it removed the speed response (A4 L2 k5 `speed` 0.39 / 0.42 to 0.01 to 0.04) and the 6 s speed skill.

**What the same files show without that read** (MEASURED, T0, RESULT_IMAG files of ADD156 and ADD157): the rollout reach R1 alone, no act-cons term, against its same-seed control, A3 speed skill over copy-last:

| pair | 2 s (L2 k5) | 6 s (L2 k15) | 12 s (L3 k15) | A4 `speed` slope, 2 s |
|---|---|---|---|---|
| RKHI_s0 − CTL_s0 | +0.027 | +0.076 | +0.025 | 0.387 → 0.427 |
| RKHI_s1 − CTL_s1 | +0.022 | +0.056 | +0.023 | 0.358 → 0.425 |
| C0R1_s0 − C0R0_s0 | +0.025 | +0.064 | +0.015 | 0.390 → 0.419 |
| C0R1_s1 − C0R0_s1 | +0.022 | +0.060 | +0.018 | 0.357 → 0.427 |
| half dose, RKLO − CTL (s0 / s1) | +0.013 / +0.006 | +0.029 / +0.020 | +0.008 / +0.011 | |

Four of four pairs, two bases, with a dose order. This is a post-hoc finding, so it needs its own card. Its weak point: all four pairs use fine-tune seed 0, and a change of fine-tune seed alone moves the 6 s cell by −0.059 to −0.075.

## 2. Arms (3,000 steps each, box 2, in this order)

| run | change | fine-tune seed | own-seed control | pseudo seed |
|---|---|---|---|---|
| C0R1Bb_s0 | `--wm-rollout-k 10 7 3` added to C0R0Bb_s0's argv | 100 | C0R0Bb_s0 (ADD185) | 9056 |
| C0R1Bc_s0 | the same, added to C0R0Bc_s0's argv | 200 | C0R0Bc_s0 (ADD187's chain) | 9057 |

ONE lever. Base RH_s0, box 2, ADD185's tree (873 files), cache and torch. No act-cons flag, no probe, DAgger off. Compute about 1.8 GPU-h (R1 cost 1.2 to 1.33 × the control per step on the pod); **STOP above 3 GPU-h**. The ADD187 chain is stopped after C0R0Bc_s0; its third-seed arm V2Fc_s0 is not trained, because the bar it was to pass rewards the wrong thing.

## 3. Reads and bars

Frozen extraction and out-of-fold readers of ADD155. The A4 `lead_gap` cell is printed, labelled CONFOUNDED, and decides nothing.

1. **Gain at 6 s (primary):** D6 = A3 L2 k15 `speed` skill, arm minus own-seed control. D6 > 0 on both pairs, and the mean of the two pairs has a lower bound above 0 (paired clip-cluster bootstrap over the 141 clips, the same resamples for both arms and both pairs, B 2,000).
2. **No loss at 2 s:** A3 L2 k5 `speed` skill difference not separated below 0 on either pair.
3. **Response kept:** A4 L2 k5 `speed` slope not separated below the control's on either pair (same paired bootstrap).
4. **Cost:** four families, 13 cells, T1-kin/hb0.2, paired episode-cluster bootstrap B 2,000, as ADD186. A replicated cost = the same cell separated worse on both pairs. Single-seed costs are listed against the control pairs' largest |D|.
5. **The read can see a loss (deliberate regression):** V2Eb_s0 − C0R0Bb_s0 on the 6 s cell reads separated below 0 (its point value is −0.40).

## 4. Names, first matching

| # | name | condition | committed next lever |
|---|---|---|---|
| 1 | `R1-INVALID` | a control or bar 5 fails | fix the reader or the build first |
| 2 | `R1-COST` | a replicated cost | the half dose `--wm-rollout-k 5 3 2` on the same two seeds, own card |
| 3 | `R1-CARRY` | bars 1, 2 and 3 pass | R1 enters the world-model recipe of the scaled-run candidate; then the lead: a distance reader that is not confounded with speed, and the lead-distance encoder's integration |
| 4 | `R1-SPLIT` | D6 has opposite signs on the two pairs | a third unseen pair (seed 300, arm and control), own note |
| 5 | `R1-NO-GAIN` | anything else | R1 stays out; go straight to the lead line of row 3 |

## 5. Beside (decide no name)

Every A3 cell at L2 and L3 for speed, lead gap, nearest-agent position and closing speed; the six pairs of section 1 and this card in one table; headway (two seeds, quoted only if its controls pass); wall time per step.

## 6. Predictions (ESTIMATED)

D6 +0.04 to +0.08 on each pair; D at 2 s +0.01 to +0.03; no replicated family cost and no replicated family gain (ADD156 and ADD157 pooled reads were open).

## 7. Controls and limits

Selfcheck PASS bound to argv, tree and cache sha; argv difference audit (the rollout flag, its three values and `--out`, nothing else); the built rollout length equals (10, 7, 3); reader controls r1, r3 and c9 of ADD186. T0 for A3 / A4 and T1-kin/hb0.2 for families; never driving performance. One base, two unseen fine-tune seeds, one machine. A gain here says the world model predicts the car's own speed better over 6 s. It does not say the car drives better, and it says nothing about the lead vehicle, which the level-2 state barely encodes (gap reader R² 0.14 to 0.48 by pair set).
