# DIAG ADD184 ACTCONS-V2-WRONG-SIGN — build correct, arm under-dosed along β (2026-12-11)

Executes card ADD184 section 5's committed consequence for `ACTCONS-V2-WRONG-SIGN`: train-log split, both own probes, build re-check on real data. Zero GPU. Tier: everything here is **T0** (world-model diagnostics on training batches / eval-141 logged frames). Evidence classes: **M** = MEASURED (artifact named), **D** = derived from M numbers, **E** = ESTIMATED.

**Instrument.** `a184/diag/diag184.py` (sha 7496c23a…), run on the pod CPU (CUDA hidden, nice 10) through the pod's `tree_a184`: the trainer's own `main()` with V2T_s0's argv, `--lr 0`, 6 loop steps (seed 0 batches and `draw_offsets(0, step)`); at each loop call, six checkpoints (RH_s0, C0R0_s0, U2D30_s0, V2T_s0, C0R0b_s0, V2Tb_s0) are loaded into a copy of the model and scored on the **same** batch and offsets (mean 27.2 valid pairs, 54.3 pair-reads per batch). Output `a184/diag/DIAG184.json` (sha fce7fe6a…, pod copy equal). Own u-probe of C0R0b_s0: `own_probe_read180.py` (sha 403baccc…, unedited) → `a184/diag/own_c0r0b.json`; the same run reproduces U2D30_s0's banked −1.015 [−1.582, −0.517] exactly (control).

## 1. Build re-check (the committed step) — no sign or convention bug

| hop | file:line | check on real data, all 6 checkpoints × 6 batches (M, DIAG184.json) |
|---|---|---|
| offsets | trainer `v8f_mini_train.py:3815` (vector) / `:3825` (scalar) → `act_cons_rh.py:42-46` | both branches call `ACR.draw_offsets(a.seed, step, …)`; branches are exclusive on `target` (`:3814`, `:3824`) |
| d on the action channel | `act_cons_rh.py:177`, `act_cons_vec.py:78`; `v8f_mini.py:796` (`scale_actions` divides acc by `WM_ACC_SCALE` 2.0, `:173`) | identical line in both paths; the two captured rollouts `rolled_s` vs `rolled_v`, `ref_s` vs `ref_v`: **max abs 0.0** |
| 0.5 d T² term | `act_cons_rh.py:185,190`; `act_cons_vec.py:87,92` | same `dd`, same sign (+0.5 d T²; target w·Δz = −0.5 d T², a positive d closes the gap) |
| (a) along-β = scalar residual | `act_cons_vec.py:93` (`par = r @ w`, w·β = 1) vs `act_cons_rh.py:190` | w·β **1.0000**; max \|resid − par\| **≤ 2.0e-05 m** (float32; residuals ~1–20 m); **sign agreement 100 %**; ACR's own term and ACV's logged `par` equal my per-pair recompute to ≤ 2.1e-06 |
| (b) d / 0.5 d T² sign | as above | identical expressions on identical tensors; no path flips a sign |
| (c) gradient on z_off projected on β̂ | `act_cons_vec.py:96-101` vs `act_cons_rh.py:190-192` | **sign agreement 100 %**; scalar projection = \|w\|·sign(par)/den exactly (ratio 1.000), vector projection = scalar × \|par\|/‖r‖_β |
| weight into the total | `act_cons_lvl.py:163-170` (`T["total"] = before + w * r["term"]`) | ADD184 G-LIVE control total(W) − total(0) = W × term (rtol 1e-4), banked selfcheck |

Note: the train-log key `act_cons_par` is the mean of **|par|** (`act_cons_vec.py:98`), not a signed mean; the signed reads below come from the re-run.

## 2. Train-log split (M, `C:/Users/Admin/v8proof_runs/A18{4_V2T,4_V2Tb,2_U2D30}_s0/train_log.jsonl`, 60 entries, first vs last sixth)

| arm | along-β \|resid\| first → last (ratio) | orthogonal ‖r_⊥‖/\|β\| first → last (ratio) |
|---|---|---|
| U2D30_s0 (scalar) | 3.18 → 2.09 m (0.66) | not logged |
| V2T_s0 | 4.28 → 3.10 m (0.72) | 10.91 → 6.97 m (0.64) |
| V2Tb_s0 | 3.77 → 3.45 m (0.92) | 8.42 → 6.30 m (0.75) |

V2T_s0 and U2D30_s0 share seed, data order and offsets, so the logs pair batch for batch (step-50 values 8.97 vs 8.74 m, still nearly the base): V2T's along-β residual stays **1.46×** U2D30's (median over 60 paired entries, D). **Yes, the along-β residual moved toward 0 in both vector arms, and less than in U2D30.** Signed form on the re-run batches (M): mean par·sign(d) RH_s0 **8.15**, C0R0_s0 8.23, U2D30_s0 **2.51**, V2T_s0 **4.15**, C0R0b_s0 9.08, V2Tb_s0 **4.59** m — positive everywhere, i.e. the imagined gap still responds to d with the wrong sign in every arm, and the fine-tunes removed (8.23 − x)/8.23 = **70 % (U2D30), 50 % (V2T)**, (9.08 − 4.59)/9.08 = **49 % (V2Tb)** of it (D).

## 3. Why the u-probe reads −2.4 while A4 moves the right way — there is no contradiction

* **The own u-probe IS the along-β residual.** The training-batch slope of w·Δz on −0.5 d T² (M) reads C0R0_s0 **−5.78**, C0R0b_s0 −6.46, U2D30_s0 −0.96, V2T_s0 **−2.33**, V2Tb_s0 −2.70; the eval-141 own u-probe reads −5.776, **−6.474** (new, M), −1.015, −2.373, −2.768. Agreement within 0.07 on all five ⇒ candidate 3 (**encoder drift away from the base-fitted probe**) is **not supported**: the probe reads on eval what the term sees in training.
* **Both readers moved by the same fraction.** u-shift over the own control: U2D30 +4.761, V2T **+3.403**, V2Tb +3.707; A4 shift +1.085 / **+0.777** / +0.919; A4 ÷ u = **0.228 / 0.228 / 0.248** (D). V2T made 0.715 of U2D30's u-move and 0.716 of its A4 move. "More negative than U2D30" is a smaller step from a start at −5.8, not a move the wrong way. The `WRONG-SIGN` name comes from the control's A4 start (−0.966; seed 100: −1.223, D) and an under-sized shift, not from a reversed response.
* **Candidate 1 holds and is the dose account (the norm weights the along-β part by |par|/‖r‖).** Per pair, the vector gradient's β̂-component is the scalar's × |par|/‖r‖_β (M, exact): mean **0.557** at RH_s0, **0.441** at V2T_s0's end state, 0.259 at U2D30_s0's — it falls as the along-β residual is pinned. On `predictors.1` (M, mean of 6 batches at RH_s0): the vector gradient projected on the scalar gradient per unit weight κ = **0.685** (along-β part 0.504, orthogonal part 0.181); cos(scalar, vector) 0.53. With W_V = W/(30 ρ), ρ 1.1499: **V2T's scalar-direction dose ≈ 0.60 × U2D30's** (along-β part alone 0.44) (E, step-0 gradients). ρ re-read on these 6 batches is 1.27 (mean; ADD184's frozen 1.15 is the median of 16): ρ matched the **RMS**, and 40–56 % of that RMS is not along the gradient the A4 response needs.
* **Candidate 2 (orthogonal pinning removes what u reads) is not needed and partly contradicted.** u is a single direction; pinning r_⊥ cannot change w·Δz. The orthogonal residual is not a d-locked direction (d-linear share of ‖r_⊥‖² 0.23–0.29 in every checkpoint, M). And the scalar arm did **not** inflate it: ‖r_⊥‖/|β| U2D30_s0 **10.05** vs RH_s0 10.43 m (M). ⇒ ADD184 section 1's "orthogonal components ride along with the push on u" is not seen on training batches; whether A4's over-reading at full dose comes from r_⊥ stays open (the co-movement test did not apply).

## 4. Evidence-ranked next lever

1. **Dose: W_V × 3 = 1.44987e-05** (ADD184 FAIL-RESPONSE-LOW's committed step). Build correct (§1); the response is right-signed and short (§3); the shortfall equals the measured along-β dose fraction. ESTIMATED scalar-direction dose at 3 W_V: 0.8–1.8 × U2D30's (κ at U2D30-like states 0.30–0.59), ⇒ seed-0 A4 shift ~1.0–1.2, s ≈ +0.03 to +0.23, s/c* ≈ 0.2–1.4; seed 100 borderline (needs shift ≥ 1.307 from −1.223). Note 3 W_V × ρ = **U2D10_s0's W exactly**, so U2D10 (scalar, s/c* 1.854, OVER) is its RMS-matched twin. Draft: `F:/TanitAD-scratch/v8proof/DRAFT_PREREG_V8F_PROOF_ADD185.md`.
2. If the dose does not reach the along-β residual (par/‖r‖ keeps falling): the **split target** (|par| at the scalar W + ‖r_⊥‖/|β| at its own W), code change, own card — named as ADD185's STILL-SHORT row.
3. Bar 2 at higher dose stays the open risk: V2T's A3 L2 k15 `lead_gap` copy − imagined **−38.5 [−99.9, +18.7]** sits between C0R0_s0 −15.9 and U2D30_s0 −81.4 [−156.0, −12.9] (M, `RESULT_IMAG_s9040/9039.json`), 0.35 of U2D30's excursion for 0.72 of its A4 shift (D): a weak sign the orthogonal pin helps the level, read directly by ADD185's bar 2.

Limits: 6 batches (κ per batch 0.32–0.97 at RH_s0); one base; the dose-to-shift map below W/30 has two vector points only.
