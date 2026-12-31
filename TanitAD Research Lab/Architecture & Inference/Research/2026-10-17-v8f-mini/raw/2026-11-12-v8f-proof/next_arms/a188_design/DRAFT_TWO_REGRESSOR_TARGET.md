# DRAFT PREREG ADD188 — the two-regressor action-consistency target (gap and ego speed), box 2

**Status: DRAFT 2026-12-14, not frozen. Nothing built, trained or launched.** Written by a design agent for the v8proof coordinator. Build work: `next_arms/ADD188_BUILD_NOTE.md`. Design artifacts: `F:/TanitAD-scratch/v8proof/next_arms/a188_design/` (called `D/` below).

## 0. Activation

* Activates only if ADD187 (`PREREG_V8F_PROOF_ADD187.md` section 3) names this lever: row 3 (`V2F3-LEVEL`) with a failing `speed` cell, or row 6 / row 7 (`V2F3-LOW`, `V2F3-MIXED`) with ×9's failing cell `speed` in ADD186. The dose follows the row: ×3√3 for row 3, ×9 for rows 6 and 7.
* **If ADD187 names the other lever** (`lead_gap` only: the old vector target on `--wm-rollout-k 10 7 3`), this card does not run as written. Section 8 states what that card would need.
* Any other ADD187 name parks this draft. The finding of section 1b also bears on a `V2F3-CARRY`, so the coordinator reads it first whatever the name.

## 1. Facts (all MEASURED, T0, unless marked)

**1a. The fit** (`D/FIT188_s0.json`; RH_s0 train-split level-2 states, real 2.0 s changes; the pairs of `u2_probe180.py`: 22,807 lead pairs, 388 clips; ego speed = the clip files' `v`, the A3 speed reader's source). The old probe reproduces exactly (|u| 0.08592, held-out c_u 0.9383).

| quantity | value |
|---|---|
| held-out R² of Δz, gap alone / speed alone / joint | 0.0091 / 0.0440 / **0.0456** (joint − gap alone +0.0365 [+0.0292, +0.0437]) |
| held-out joint slope, gap on gap / speed on speed | 0.835 [0.641, 1.036] / **1.009 [0.894, 1.131]** |
| cross-reads, speed read per m of gap / gap read per m/s | 0.000 [−0.014, 0.015] / −0.20 [−1.18, +0.72] |
| corr(Δg, Δv), variance inflation, condition number (scaled) | 0.327, 1.12, 1.40: the two regressors are separable |
| cos(β_g, β_v) / cos(β_g, old β) / cos(β_v, old β) | 0.402 / 0.800 / **0.871** |
| norms β_g (per m) / β_v (per m/s) / old β (per m) | 0.0461 / 0.7956 / 0.0806 |
| cosine across clip halves, β_g / β_v | 0.796 / 0.988 |
| β_v on all ego pairs (47,746 pairs, 525 clips) | slope 0.995 [0.933, 1.058], half cosine 0.993, cos to the joint β_v 0.972 |
| all-pairs β_v used on lead pairs, R² against the joint fit | −0.0020 [−0.0040, −0.0002]: more stable, slightly worse where the term trains. The joint β_v is used |

Controls: clip sign-flip null: gap slope +0.03 [−0.19, +0.24], speed slope +0.02 [−0.16, +0.20], both include 0. Within-row coordinate null: gap slope 0.005 [−0.020, 0.029]; speed slope **0.051 [0.041, 0.061], small but not 0**, because a row permutation keeps the row mean.

**1b. ⚠️ The old target is mostly a speed direction, and the gap bar rewards removing the speed response.**
* The old u equals β_g + 0.0708 β_v (exact to 6e-10, `D/PLANTED188.json`). **57 % of u is speed.** At d = 1 m/s², T = 2 s the old target asks for a speed change of −0.13 m/s where physics gives +2.0 m/s.
* A4's gap reader, on real eval-141 pairs, moves **1.41 [0.95, 1.86] m per m/s of ego speed** and 0.066 [0.019, 0.129] m per metre of gap (`D/RESP188_main.json`, C0R0B_s0). A physically right offset (gap −2 m, speed +2 m/s) therefore reads an A4 gap slope of **−1.34 [−1.83, −0.86]** (seed 100: −1.31 [−1.82, −0.76]).
* The controls' −0.979 and −1.241, called a wrong sign since ADD157, lie inside that interval. The reader cannot tell a right response from a wrong one. A joint read does put the control's gap part at +6.7 m against −2 m expected, but 51 % of the response lies outside both directions, so a real gap fault is neither shown nor excluded.
* ⇒ **ADD186's bar 1 cannot be passed by an arm that does what this card asks.** The new target itself reads −1.25 on A4 `lead_gap`.

**1c. Diagnosis of the speed loss.** The cell is L2 k15 = **6.0 s** (`h_s` in RESULT_IMAG), not 3 s. CPU rollouts of the banked checkpoints with logged and with zeroed acceleration (`D/diag188.py`, `D/RESTORE188.json`); every banked A3 skill reproduces to 0.000.

| arm (dose) | 2 s speed response, A4 | 6 s speed skill | loss to own control | lost action gain | zero-acceleration part |
|---|---|---|---|---|---|
| C0R0B_s0 / C0R0Bb_s0 | 0.389 / 0.419 (readable limit 0.669) | 0.318 / 0.258 | | | |
| V2TB_s0 (×1) | 0.156 | 0.164 | 0.154 | 0.124 | 0.030 [−0.008, 0.062] |
| V2DB_s0 / V2DBb_s0 (×3) | 0.066 / 0.069 | 0.027 / −0.030 | 0.290 / 0.289 | 0.201 / 0.188 | 0.089 / 0.101 |
| V2F_s0 / V2Fb_s0 (×3√3) | 0.033 / 0.036 | −0.044 / −0.129 | 0.362 / 0.387 | 0.227 / 0.213 | 0.135 / 0.174 |
| V2E_s0 / V2Eb_s0 (×9) | 0.006 / 0.011 | −0.095 / −0.142 | 0.412 / 0.401 | **0.252 [0.164, 0.359]** / 0.226 | 0.161 [0.068, 0.260] / 0.175 |

* **The missing speed term explains 55 to 81 % of the loss.** The rest is a worse rollout even with the acceleration set to zero; it grows with dose. Both explanations hold; the first is larger in every arm.
* **An effect only beyond the 2 s target horizon is not supported.** The speed response is already gone at 2 s, inside the target, and the 2 s skill falls with it (0.135 → 0.053).
* Against a pure response account: NEG3_s0 keeps its speed response (0.611) and still reads −0.699 at 6 s (`C:/Users/Admin/v8proof_reads_a179`). A strong push in any wrong direction damages the rollout.
* **Limit of the lever.** Giving the control a fully calibrated speed response changes its 6 s skill by +0.005 [−0.024, +0.033] and +0.007 [−0.026, +0.038] (`D/HEADROOM188.json`, linear readout-level ESTIMATE). **This lever is expected to undo the damage, not to beat the control.**

## 2. The lever

ONE lever against ADD186's arms: the target vector. For each valid pair and read T ∈ {1.2, 2.0} s:

r = (z_off − z_ref) − ( β_g · (−0.5 d T²) + β_v · (d T) ), term = mean of sqrt(κ² ‖r‖² + ε²), κ = |w_old| = 12.4087, ε = 1e-6 m.

κ keeps ADD184's per-pair gradient size, so only the target changes. β_g and β_v are the joint fit of 1a, unscaled (both held-out slopes include 1). Flag: `--act-cons-target vector2`. Valid set, offsets, start states, reach set, level 2 and inference are unchanged; nothing of it runs at inference.

**Weight:** W2 = W_dose / ρ2, W_dose = 2.51125e-05 (×3√3) or 4.34961e-05 (×9) by section 0; ρ2 = RMS gradient on `predictors.1` of the new term over the old vector term at step 0, RH_s0, median of 16 batches (CPU, build note C-1). Outside [0.25, 4] the draft returns to the coordinator. The number is written here at freeze.

## 3. Arms (3,000 steps each, box 2, in this order)

| run | `--w-act-cons` | seed | own-seed control | read pseudo seed |
|---|---|---|---|---|
| V2R_s0 | W2 | 0 | C0R0B_s0 (ADD185, reused) | 9056 |
| V2Rb_s0 | W2 | 100 | C0R0Bb_s0 (ADD185, reused) | 9057 |
| V2Rc_s0 | W2 | 200 | C0R0Bc_s0 (ADD187), only if it exists with its controls passed | 9058 |

Pseudo seeds 9056 to 9058 occur in no ADD180 to ADD187 card (grep 2026-12-14); grep every card again at freeze. The argv differs from V2F / V2E in the target, the probe file, its sha, the weight, the seed and the out dir only.

## 4. Reads and bars

ADD186's readers, cells, pairs, floor rule and cost rule. **Bars 2, 3 and 5 as ADD186. Bars 1 and 4 change their cell from `lead_gap` to `speed`, for the measured reason in 1b, before any data** (open question Q1).

1. **Speed response calibrated:** A4 `L2|k5|lon|speed` slope s_v with lower bound > 0 and s_v / c*_v ∈ [0.5, 1.5]; c*_v = the `speed` ceiling in the arm's own `READER_CEILING_L2.json` (C0R0B_s0: 0.669 [0.581, 0.761]).
2. **Level kept:** ADD186's bar 2, plus **2b:** A3 L2 k15 `speed` skill not separated worse than the own-seed control (paired clip-cluster bootstrap, B 2,000, `restore188.py`'s `loss_ci`). ADD186's bar only saw the loss once it was worse than copy.
3. **Cost:** no family cell separated worse than the own-seed control.
4. **Above the floor:** s_v − own control > the largest absolute `speed` slope difference among the control pairs, never below 0.030 (C0R0Bb_s0 − C0R0B_s0). The control already passes bar 1 (0.389 / 0.669 = 0.58), so this bar carries the claim.
5. NEG3 on `lead_gap` as ADD186. **5b:** V2E_s0's s_v lies below C0R0B_s0's by more than the bar 4 floor (MEASURED 0.383, holds): the read sees an arm whose speed response is gone.

**Beside, decide no name:** ADD186's bars 1 and 4 on `lead_gap`, printed with their predicted failure; s / s_phys with s_phys from each arm's own eval pairs (`resp188.py`); the joint (gap, speed) read of the mean response; the split into action gain and zero-acceleration part (`diag188.py`); headway, the 13 pooled family cells and the train-log split. All four families are reported in full (T1-kin/hb0.2).

## 5. Names, first matching ("both" = at least 2 of the arms run)

| # | name | condition | committed next lever |
|---|---|---|---|
| 1 | `ACTCONS-V2R-INVALID` | any control fails on any arm | fix the reader or the build first |
| 2 | `ACTCONS-V2R-COST-REPL` | the same family cell separated worse on both | reach set without `act_embed` at W2 plus twin, own card |
| 3 | `ACTCONS-V2R-LEVEL` | bar 2 or 2b fails on both | failing cell `speed`: the damage is the push itself; the act-cons term leaves the recipe and C0R1 (R1 rollout, no term) runs on box 2 with its twin. `lead_gap` only: this target on `--wm-rollout-k 10 7 3`. Own card |
| 4 | `ACTCONS-V2R-CARRY` | bars 1, 2, 2b and 4 pass together on both; every single-seed cost inside the control pairs' largest \|D\| | RH_s1 / RH_s2 replication (β_g, β_v, ρ2 per base), own note; PENDING until it reads |
| 5 | `ACTCONS-V2R-OVER` | s_v / c*_v > 1.5 on both | W2 / √3 plus twin, own note |
| 6 | `ACTCONS-V2R-NO-GAIN` | bar 2 and 2b kept on both, bar 4 fails on both | first time at ×3√3: the ×9 weight plus twin, own note. At ×9: the term leaves the recipe; C0R1 on box 2 with its twin, own card |
| 7 | `ACTCONS-V2R-SPLIT` | anything else (the seeds disagree, or a single-seed cost outside the floor) | a third seed (200) of arm and control if not yet run; else as row 6 at ×9 |

Why C0R1: R1 without the term raised the 6 s speed skill by +0.064 and +0.060 on two bases (ADD157, `D/HEADROOM188.json`; one fine-tune seed each, pod), the only trained gain over a control measured on this cell.

## 6. Predictions (ESTIMATED, decide no name)

* Target fully met: A4 `speed` slope 0.55 to 0.62, A4 `lead_gap` slope −1.19 to −1.25 (the target vector through both seeds' readers, `D/RESP188_main.json`). Partly met: s_v between the control's 0.39 to 0.42 and that.
* 6 s speed skill within ±0.04 of the own-seed control.
* Residual at step 0 of the order of the old target's: the control's mean response has norm 0.92 to 1.03, cosine 0.78 to 0.84 to the new target (norm 1.56).

## 7. Controls, launch rules, compute

* As ADD186 section 6: selfcheck PASS bound to argv, tree and cache sha; `levers.w_act_cons` = W2, `levers.act_cons_target` = `vector2`; built `beta_g_norm`, `beta_v_norm`, `kappa` equal the probe file's. The tree is NEW, so the build note's identity test, tests, mutations and a paired G-SUITE pass before freeze.
* **Reused controls stay valid only if the new tree at the default target is bit-equal to ADD185's tree** (max abs 0.0). Otherwise all controls are retrained and the card returns for a new budget.
* Compute (ESTIMATED from 0.67 GPU-h per 3,000 steps on box 2): two arms 1.35 GPU-h, three arms 2.0, smoke 0.1. **STOP** when realised plus projected time exceeds **3 GPU-h**. An out-of-memory stop ends the card.

## 8. If ADD187 names the other lever

The arm would be the OLD vector target with `--wm-rollout-k 10 7 3`: no code change, but the rollout recipe moves too, so it needs its own R1 controls (C0R1 at seeds 0 and 100 on box 2), four runs, about 2.7 GPU-h before R1's extra step time. Evidence for it: with ADD157's scalar term R1 moved the 6 s speed skill by +0.021 (RH_s0) and +0.339 (RH_s1), not consistent. Evidence against: it keeps a target that asks for no speed gain (1b). Recommendation: run its two C0R1 controls first; they answer the committed next lever of rows 3 and 6 as well.

## 9. Limits and open questions

T0 for A3 / A4, T1-kin/hb0.2 for families; never driving performance. One base, two or three fine-tune seeds, one machine. β_g is weak (gap alone explains 0.9 % of Δz; half cosine 0.80; train-to-eval cosine 0.54). The gap part of the target is 6 % of its length, so this card tests the speed part. The 1b reading rests on real traffic, where speed changes come with scene changes; the A4 `speed` slope does not depend on it.

* **Q1:** accept bars 1 and 4 on `speed`? With ADD186's `lead_gap` bars unchanged the card cannot pass by construction and should not run.
* **Q2:** is the card worth 1.4 to 2.0 GPU-h when its expected end state equals the control (1c)? The alternative is to run C0R1 on box 2 now and leave the act-cons term out.
