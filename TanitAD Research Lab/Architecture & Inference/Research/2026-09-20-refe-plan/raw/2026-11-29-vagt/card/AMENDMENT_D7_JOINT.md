# AMENDMENT D7: the joint read VT ∘ VA (H-VTVA-TRK-1), frozen BEFORE either head has a PDMS

**Status: FROZEN by the Master Mind (MM) by sha256 (`AMENDMENT_D7_JOINT.sha256`) on 2026-11-30 ~21:40Z.**
- At this time, no head-based PDMS exists for VT or for VA, on HC40 or on navtest. VDAC-TRK s0 and shuf are trained and pass their zero-grad gates; s1 is training. No VAGT head is trained.
- It fills `PREREG_VAGT_TRK.md` D7 (§17), which left the joint read to "a dated amendment after VDAC-TRK's verdict and VA's outcome".
  - ⚠ It is written **earlier** than D7 asked, on purpose. Every choice below is fixed before either verdict, so no single-card result can shape the joint read.
- Parents: `ART/vdactrk/PREREG_VDAC_TRK.md` (+ AMENDMENT_1, AMENDMENT_2) and `PREREG_VAGT_TRK.md`. Where this amendment is silent, VAGT's text applies; where VAGT is silent, VDAC-TRK's text applies.

## 0. What the MM has seen (disclosure)
All of these are oracle cells from gate F's map-free re-run, `ART/ttcveto/mft/TTC_RESULTS_AUTO.md` (dPDMS × 100 vs C1, T1, paired log-cluster bootstrap, 10,000 draws, seed 20260927, 136 logs) `[M·T1]`.
- The checker is `dac_nc_ttc`: TRUE tracked DAC (the VT stand-in) AND the agent NC/TTC bits.
- Variants: d0m = t0 agents, true future, map-free; a0m = t0 agents, constant velocity, map-free.

| checker | ranking | variant | switched (better/worse) | dPDMS | dEP | dTTC | dNC | dDAC |
|---|---|---|---|---|---|---|---|---|
| dac_nc_ttc | agg32 | d0m | 708 (703/3) | +3.825 [+3.294, +4.415] | +2.372 | +4.199 | +1.029 | +1.622 |
| dac_nc_ttc | agg32 | a0m | 1,334 (574/214) | +2.349 [+1.950, +2.794] | +1.705 | +1.680 | +0.387 | +1.556 |
| dac_nc_ttc | prog | d0m | 5,021 (3,249/104) | +4.398 [+3.836, +5.006] | +3.742 | +4.191 | +1.058 | +1.622 |
| dac_nc_ttc | prog | a0m | 5,328 (3,041/341) | +2.806 [+2.341, +3.305] | +2.965 | +1.540 | +0.325 | +1.556 |
| dac_nc_ttc | p_ep | a0m | 9,987 (5,158/656) | +2.224 [+1.587, +2.896] | +4.776 | **-1.326 [-2.099, -0.592]** | -0.226 | +1.556 |
| nc_ttc (VA alone) | agg32 | a0m | 1,180 (383/245) | +0.656 [+0.407, +0.921] | +0.109 | +1.638 | +0.383 | **-0.263 [-0.379, -0.160]** |

- **The perfect tracked-DAC checker alone** (VT's oracle): +1.532 [1.147, 1.974] `[I·T1]` (`PREREG_VDAC_TRK.md` §0).
- **Comfort (C) is not tabulated for any of these cells. It is UNMEASURED.**

**The goal arithmetic** (descriptive, not a bar):
- 94.55 - 92.5548 = **+1.995** is needed.
- Every perfect-perception joint cell above clears it. Neither single veto does at a0m quality: VA alone gives +0.656; VT's oracle alone gives +1.532.
- The **capture** a head pair needs (needed gain / oracle cell):

  | oracle cell | capture needed |
  |---|---|
  | a0m, agg32 | 0.849 |
  | a0m, prog | 0.711 |
  | d0m, agg32 | 0.522 |
  | d0m, prog | 0.454 |

- **The two vetoes are complementary, by measurement.**
  - VA alone moves DAC the wrong way: -0.263, separated worse.
  - With the DAC term the same agent bits give DAC +1.556.
  - That is the reason this read exists, and why its read condition (§3) does not depend on the single verdicts.
- **⚠ ESTIMATED, not measured:** at VDAC-TRK's i.i.d. miss sensitivity, VT keeps:
  - +0.926 of +1.532 at e_miss 0.10;
  - +0.573 at e_miss 0.25.

  A head pair at that quality plus a CV-quality agent head would land near +1.0 to +1.7, short of +1.995.
  - Method: VA alone (+0.656), plus 0.60 or 0.37 (the VT keep ratios above) of the DAC increment inside the joint (2.349 - 0.656 = 1.693). That gives +1.67 or +1.29.
  - Then lower, for an agent head below perfect t0 perception.
- ⇒ **The forecast is the dominant residual inside the joint.** a0m -> d0m is +1.476 under agg32 and +1.592 under prog `[M·T1]`. §6 names it as the next arm.

## 1. The composed selector (fixed)
For each token:
- survivors = the proposals that VT passes (HT head, margin m\*; veto if d_k < m\*) **AND** that VA passes (VAGT head at tau\*, MF-T checker: NC > 0 and TTC > 0);
- pick = argmax of the ranking R\*_J over the survivors;
- **no survivor ⇒ C1's pick.**

This is `ttc_analyse.py`'s `dac_nc_ttc` rule exactly, so the §0 cells are this read's oracle ceiling under the same checker × ranking. `share` = J / oracle cell, reported against both d0m and a0m.

## 2. Operating points and ranking (inherited, never re-chosen)
- **VT:** HT-s0 at m\*_0 and HT-s1 at m\*_1, exactly as VDAC-TRK §5 wrote them to its calibration record.
- **VA:** HA-s0 at tau\*_0 and HA-s1 at tau\*_1, exactly as VAGT §6 wrote them to `CALIB.json`.
- No margin or tau is re-chosen for the joint, on HC40 or on navtest.
- **Ranking candidates:**
  - **R_A = agg32**;
  - **R_G = prog** = (5 p_ep + 5 p_ttc + 2 p_c) / 12, with p_* = sigmoid of C1's logits, as in `ttc_analyse.py`.
- **p_ep and pdac\*p_ep are excluded now:** at a0m quality p_ep breaks TTC (-1.326, separated worse, §0).
- **R\*_J is chosen on HC40 with VT-s0 ∘ VA-s0, BEFORE any joint navtest PDMS is computed.** The rule is VAGT §7's guard with R_P replaced by R_G. R\*_J = R_G if and only if all three hold; otherwise R_A:
  - (g1) VA's tau\*_0 came from step 1 of VAGT's tau rule (not `TARGET_MISSED`);
  - (g2) the HC40 joint gain under R_G is at least that under R_A (points; the paired difference is reported with its CI);
  - (g3) R_G adds no separated-worse HC40 sub-score row (NC, DAC, TTC, EP, C).
- R\*_J and every HC40 number go to `CALIB_D7.json`. Its sha256 is registered before the joint bits are joined to navtest `tr`.
- One ranking reaches navtest, and it is read once.

## 3. Read condition (decided now, before either verdict)
- **D7 is read if and only if neither card ends INVALID or CAL-NULL** (and VAGT is not F2-STOP; F2 already read OUTCOME 2 STANDS).
- **It is read REGARDLESS of every other single-card outcome:** ADVERSE, NULL, TRADE-DAC, MECHANISM-SMALL, SINGLE-SEED, ADOPT-CANDIDATE, ADOPT.
  - Reason: §0's complementarity. A single-card TRADE-DAC or NULL does not predict the joint.
- An INVALID or CAL-NULL in a parent card is a named blocker of D7. Its fix follows that card's rules, and D7 is read after it.

## 4. Arms and bars (vs C1; same estimator, same 12,146 tokens and 136 logs)
| arm | composition |
|---|---|
| **J** | VT (HT-s0, m\*_0) ∘ VA (HA-s0, tau\*_0), R\*_J |
| J-r | VT-r (HT-s1, m\*_1) ∘ VA-r (HA-s1, tau\*_1), R\*_J |
| J-SHUF | VT-SHUF ∘ VA-SHUF, R\*_J |
| J-ORACLE | true tracked DAC ∘ VA-GT0 (d0m bits), R\*_J (the control in §5) |

| id | bar |
|---|---|
| **P1** | J PDMS CI-lo > 0 |
| **P2** | J PDMS point >= **0.2316**, the selection-lever bar, unchanged |
| **G** | J's NC, DAC, TTC, EP and C: none separated worse (CI-hi < 0 fails). Strict on all five, with no DAC exception: VT is inside J |
| **R** | J-r meets P1, and G holds for J-r |
| **X** | J-SHUF must NOT meet P1 (else INVALID) |
| **Families** | the four families, binding, as in VAGT §10 (STRATEGIC in full) |

## 5. Controls (each can FAIL; a FAIL = INVALID; fix the instrument, no bar moves)
- **CTRL-J-ORACLE:** fed J-ORACLE's bits and run under EACH ranking (this control is on the reader, not on R\*_J), the joint reader must reproduce the §0 cells:
  - dac_nc_ttc d0m: agg32 +3.825 and prog +4.398;
  - dPDMS to 1e-9, and switched counts exactly.
  - (A reader that composes the bits wrongly cannot pass this.)
- **CTRL-J-REG (deliberate regression):** J-ORACLE's VT bits permuted across tokens (seed 20261130), its VA bits intact. The joint gain must fall below J-ORACLE's and the reader must report the change. If the permuted gain is not lower, the reader is not using VT's bits.
- **CTRL-J-T:** J's picks become seam rows scored by the pinned harness. The CSV must equal the table at J's picks to 1e-6 on every token. Until then J is PROVISIONAL (absent = PENDING, never PASS).
- **CTRL-J-C1:** with both checkers forced to pass every proposal, the joint must return C1's pick on 12,146 / 12,146 tokens.

## 6. Outcomes (in precedence order; each names its next arm)
1. **INVALID:** a §5 control fails, or X meets P1.
2. **BLOCKED:** a parent card is INVALID or CAL-NULL (§3). Next: that card's fix.
3. **ADVERSE:** J's CI-hi < 0, or G fails.
   - If G fails only on DAC, VT is the limiter. Next: VDAC-TRK's named next arm (the HB LoRA trunk copy).
   - If G fails on NC, TTC, EP or C, VA is the limiter. Next: VAGT's next-arm rule.
4. **SHORT:** P1 and G hold, P2 fails.
   - Next: VAGT's FORECAST-LIMITED arm (t0 and t0 - 0.5 s through the frozen trunk), composed with VT, under its own card. The forecast is the measured dominant residual (§0).
5. **SINGLE-SEED:** P1, P2 and G hold, R fails. Next: HT-s2 ∘ HA-s2, read by these bars unchanged.
6. **ADOPT-CANDIDATE:** P1, P2, G and R hold, X fails P1, and CTRL-J-T or the families are PENDING.
7. **ADOPT:** the same, plus CTRL-J-T PASS and all four families present, with none separated worse on a binding family component.
   - **Preference:** J replaces an ADOPTED single (VT or VA) only if the paired J - single has CI-lo > 0. Otherwise the better adopted single is kept, and J is reported.
   - Deploying is the PI's call.
- **Every outcome reports:**
  - the goal status, 92.5548 + J vs 94.55;
  - `share` vs the d0m and a0m cells;
  - every separated-worse row of every arm.
- **If ADOPT but still short of 94.55:** the next arm is the forecast arm above, then the composition with ENS1 (if ENS1 adopts) under a dated amendment.

⛔ Every outcome is reported as written. No bar, margin, tau, ranking or token set moves after a number is seen.

## 7. Build and compute
- **B-J1 joint reader** (CPU; numpy only): it joins VDAC-TRK's per-proposal veto bits and VAGT's MF-T bits to the banked `tr` table, then applies §1 and §4. Its tests include CTRL-J-ORACLE, CTRL-J-REG and CTRL-J-C1. It is built after both parents' dump formats are final, and before either parent's navtest read is joined.
- **HC40 inputs:** VT's and VA's HC40 outputs, produced by each parent card's own calibration step. If either parent does not write per-proposal HC40 bits, that is a build item of B-J1, not a reason to calibrate on navtest.
- **Compute:** CPU only, beyond the two parents' GPU. No download, no pod.

## 8. Registration
`Project Steering/GOALS_AND_CLAIMS.md` row **H-VTVA-TRK-1 (AMENDMENT FROZEN)**, in the same commit, citing this file's sha256, both parent cards and `ART/ttcveto/mft/TTC_RESULTS_AUTO.md`.
