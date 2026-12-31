# PREREG v8f-proof ADD182 — ACTCONS-U2-LOWDOSE: the U2 term below the AdamW balance point (FROZEN 2026-12-10)

FROZEN by the coordinator at 2026-12-10T06:00Z, before any ADD182 pod action (nothing rendered on the pod, gated, smoked, trained or read). The PI's go on the GPU line, verbatim: *"Yes, run ADD182"* (2026-12-10, answering the ask for a 2,400 GPU-s line). Seeds 9038 / 9039 re-grepped at freeze: 0 of 326 cards `PREREG_V8F_PROOF_ADD*.md` carry either, not even as raw digits. Build: `next_arms/a182_chain.py` sha256 a83d18ba0c01f7cc25fb91a5d46d68ca6095784ff97e97362cb37f10baa25a6b, derived from `a181_chain.py` by `make_a182.py` (counted replacements); `a182code/PROBES_ADD182.json` de12d1028243a6e8ab15f965cdbcc37358d547ed3e8606519038b821e8edb589; dry render `dry_add182/RENDER_ADD182.json` 6913aa2c2c2028d211f7335ac6b7b0222676ce850f375344ac0a297dfde633ed; `test_a182_chain.py` 7 pass (the render differs from ADD180's U2_s0 argv only in the weight and the run dir). The tree is ADD180's `tree_a180`, reused, so no new G-SUITE run: no file of the tree changes.

## 1. Facts this card rests on (MEASURED unless marked)

* **ADD181** (rows 267-268, hold 194 landed 06c40906; `results/add181/RESULT_A181.json`). Both arms `ACTCONS-U2D-FAIL-COST-OVER`, every control passing. A4 L2 k5 lead-gap slope s (T0): W/3 **0.391 [0.295, 0.496]**, 0.77 W **0.399 [0.315, 0.488]**; ADD180's W **0.508 [0.412, 0.605]**; W = 0 (C0R0_s0) −0.966. c* ≈ 0.17, so s / c* = 2.32 / 2.35 / 3.02. A 3× cut in W moved s by 0.008.
* **Row 269** (`results/add181/ADAM_SAT_A181.json`, `next_arms/adam_sat181.py`): at step 3,000 the RMS of AdamW's sqrt(exp_avg_sq) on `predictors.1` reads **×3.093 / ×6.895 / ×8.783** the W = 0 control at W/3, 0.77 W, W; the other reach groups and `predictors.0` read ×0.995–1.053. The term's RMS gradient per unit W is constant at **52,670 / 53,145 / 52,340** × the control's sqrt(v) (within 1.5 %), so its share is ∝ W and outweighs the world-model share 2.9× / 6.8× / 8.7×. Under m / sqrt(v) a dominated group steps at the learning rate whatever W is: the flat dose curve.
* **ESTIMATED balance point:** W ≈ 1/52,700 ≈ **1.9e-05 = W ÷ 8.8**. Below it the world-model gradient dominates `predictors.1` again and W should set the step size. The response there is unmeasured: between W = 0 (s −0.966) and W/3 (s 0.391) the curve is known at its ends only.

## 2. The lever (training only)

U2_s0's recipe unchanged (level 2, `--act-cons-level 2` declared, R0, seed 0, RH_s0, 3,000 steps, probe `PROBE180_U2_RH_s0.pt` sha256 03c9abe3…), with ONE lever moved: the coefficient W.

| arm | W | reads pseudo seed |
|---|---|---|
| **U2D10_s0** | 1.66717e-04 ÷ 10 = **1.66717e-05** (just under the balance point) | 9038 |
| **U2D30_s0** | 1.66717e-04 ÷ 30 = **5.55723e-06** (the world-model gradient ~3.4× the term's on `predictors.1`) | 9039 |

Reused: C0R0_s0, C0R0b_s0 (ADD157), NEG3_s0 (ADD179, bar 5), U2D3_s0 and U2M77_s0 (ADD181) and U2_s0 (ADD180), the dose curve's upper points. Seeds 9038 / 9039: no PREREG card ADD1 to ADD181 contains either (grep 2026-12-09); re-grepped at freeze.

## 3. Compute

Pod chain `next_arms/a182_chain.py`, derived from `a181_chain.py` by counted replacements (`make_a182.py`; tree_a180 reused unchanged, so no new G-SUITE run): render equal to the dry render `dry_add182`, CPU selfcheck per arm, smoke of U2D10_s0, then U2D10_s0, U2D30_s0, under `flock /workspace/locks/gpu.lock`, yields to `PRIORITY_refcv9`, posted in `SHARING.md`. **ESTIMATED 2,100 GPU-s** (ADD181 realised 2,040 for the same two-arm shape). **STOP** if realised + projected exceeds the line the PI grants (granted by the PI 2026-12-10: **2,400 GPU-s**). The coordinator does not raise a line.

## 4. Reads (frozen readers, as ADD181 section 4)

A3/A4 (T0, dev-box CPU) through ADD181's stack (`ac_reads_driver_a181.py` derivation, eval-141), cell L2 k5, c*_X from each arm's own extraction; four families (T1-kin/hb0.2, box 2, pinned `v8f_t1_eval.py` 61e140ed…, the rule of `read_rhacc10k.py` 0a4408b1… unedited), pairs X − C0R0_s0, paired episode-cluster bootstrap B 2,000, LONGITUDINAL, LATERAL, TACTICAL, STRATEGIC. Beside: each arm's own u-probe and g_b readings, the dose curve s(W) over W ∈ {0, W/30, W/10, W/3, 0.77 W, W}, the family cells against the floor pair C0R0b − C0R0, and `adam_sat181.py` on the two new checkpoints.

## 5. Committed bars and names (both outcomes committed now)

For each X ∈ {U2D10_s0, U2D30_s0}, against C0R0_s0, bars 1–5 exactly as ADD181 section 5 (response calibrated: lower bound > 0 and s / c* ∈ [0.5, 1.5]; level kept; cost: no family cell separated worse; above the floor 0.257; NEG3_s0 bar 5 reused). Names per arm: `ACTCONS-U2L-PASS` if 1–5 and the controls hold; else `-INVALID`, `-FAIL-COST`, `-FAIL-LEVEL`, `-FAIL-RESPONSE` in that order; suffix `-WRONG-SIGN` when s_X < 0; suffix `-OVER` when s / c* > 1.5. One base, one seed: a PASS is PENDING until replicated.

**Mechanism prediction (beside, committed now, decides no name):** the `predictors.1` sqrt(v) ratio to C0R0_s0 at step 3,000 reads sqrt(1 + (52,700 W)²) = **1.33** at W/10 and **1.04** at W/30, each within ±25 %. A miss on either says row 269's account is incomplete.

Consequences, committed:
* **Exactly one arm PASS** → that W is the level-2 term's dose; replicate at RH_s1 and RH_s2 (u fitted per base), own note; on those, the U2 term is the world-model term of the scaled-run candidate.
* **Both PASS** → the lower W (U2D30) is carried, by the same route.
* **No PASS, and s over the five nonzero doses and W = 0 brackets the band** (one dose with s < 0.084 next to one with s > 0.252) → the next dose is the interpolation of the bracketing pair onto s = c*, linear in log W, own note.
* **Both arms `-OVER` with the mechanism prediction met** → the response does not follow the step size even where W sets it; the direction itself carries the over-response, and the next lever is the vector (direction-space) target of ADD180 section 8 Q2, own card.
* **Both arms `-OVER` with the mechanism prediction missed** → the optimizer account is re-measured first (per-parameter census, both checkpoints and C0R0b_s0), no dose moves.
* **An arm with s / c* in [0.5, 1.5] fails bar 2** → the level cost travels with the response itself; the vector target, own card.
* **FAIL-COST with every separated-worse cell's |D| inside the floor pair's |D| on that cell** → not promoted; the next card replicates that arm and C0R0_s0 at a second training seed, so the cost is read against a two-seed floor (H-ESTIM-SEED-1). **FAIL-COST with any cell outside the floor** → not promoted; that family decides the next card.
* **INVALID** → the reader or the build is fixed first; no dose moves.

## 6. Controls (each must read its known value; else INVALID)

As ADD181 section 6 (trainer selfcheck, declared-vs-built, G-LIVE, step 0 equals RH_s0 bit for bit, reach set > 0 at level 2 and none at level 1, the all-invalid control exactly 0.0, `grad_abs_sum_elsewhere` exactly 0.0, probe sha 03c9abe3…, `levers.w_act_cons` equals section 2's W for the arm), reader controls r1–r3, reader-ceiling control (reused C0R0_s0 c* 0.169 at L2 k5). Card control: the selfcheck's built W of U2D10_s0 over that of U2D30_s0 equals 30 / 10 = 3 (relative 1e-4; a swapped argv reads INVALID).

## 7. Limits

One base, one seed. The balance point is an estimate from one optimizer snapshot (step 3,000, a group RMS). Bar 3 at one base has a measured exposure: in ADD181 every separated-worse family cell lay inside the floor pair's own spread, which section 5 now reads explicitly. The probe's u is fitted on the base and held fixed while the encoder drifts.
