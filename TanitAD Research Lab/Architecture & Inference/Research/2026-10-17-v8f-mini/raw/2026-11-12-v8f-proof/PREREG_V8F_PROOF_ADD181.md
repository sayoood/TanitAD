# PREREG v8f-proof ADD181 — ACTCONS-U2-DOSE: the U2 term at two doses (FROZEN 2026-12-08)

FROZEN by the coordinator at 2026-12-08T21:17Z, before any ADD181 pod action (nothing rendered on the pod, gated, smoked, trained or read). The PI's go on the GPU line, verbatim: *"Yes, run ADD181"* (2026-12-08, answering the ask for a 2,400 GPU-s line). Seeds 9036 / 9037 re-grepped at freeze: 0 of 325 cards `PREREG_V8F_PROOF_ADD*.md` carry either as a word; the two raw digit matches sit inside sha256 strings (ADD35_N1, ADD37_N1). Build: `next_arms/a181_chain.py` sha256 bf9bc7911e984ac600bf631ab7c5ee9ac84641e6a0348ea055111f5051db2e4c, derived from `a180_chain.py` by `make_a181.py` (counted replacements); `a181code/PROBES_ADD181.json` 51e516176bbfeb17a2203670d9ebbfd1d52e9719a35988895dabd70ba89f4523; dry render `dry_add181/RENDER_ADD181.json` 0d9eb04a56a44ac96543176068c3de2a0d6290a855a39088b84970e6cbb0a765; `test_a181_chain.py` 7 pass (the render differs from ADD180's U2_s0 argv only in the weight and the run dir). The tree is ADD180's `tree_a180`, reused, so no new G-SUITE run: no file of the tree changes.

## 1. Facts this card rests on (MEASURED unless marked)

* **ADD180** (rows 264-265; `C:/Users/Admin/v8proof_reads_a180/RESULT_A180.json`, landed 9833bf40). U2_s0 (level-2 act-cons term, probe `PROBE180_U2_RH_s0.pt` sha256 03c9abe3…, W 1.66717e-04): A4 L2 k5 lead-gap slope **+0.508 [+0.412, +0.605]** against C0R0_s0 −0.966 (shift +1.473), c* 0.168, ratio 3.02; bar 2 fails (L2 k5 and k15 `lead_gap` and `speed` WORSE-THAN-COPY); bar 3 fails on LATERAL heading_mae_deg +0.082 [+0.0007, +0.204] (floor pair C0R0b − C0R0 on the same cell +0.202 [+0.002, +0.525], also separated worse); bars 4 and 5 pass; every control passes. Own u-probe reading **1.038 [0.912, 1.156]** (target 1).
* **Reading:** the term reaches its own target, and that target sits where A4 reads 3× its ceiling. The open variable is the dose.
* **ESTIMATED dose (row 265, linear in W, not measured):** bar 1 needs s in [0.084, 0.252], a shift of 1.050–1.218 from C0R0_s0, i.e. W × 0.71–0.83. The committed level consequence of ADD180 (FAIL-LEVEL → coefficient ÷ 3) gives s ≈ −0.47 under linearity and ≈ the target under a saturating response. Only a dose pair separates the two.

## 2. The lever (training only)

U2_s0's recipe unchanged (level 2, `--act-cons-level 2` declared, R0, seed 0, RH_s0, 3,000 steps, the same probe file), with ONE lever moved: the coefficient W.

| arm | W | reads pseudo seed |
|---|---|---|
| **U2M77_s0** | 1.66717e-04 × 0.77 = **1.28372e-04** (the linear-dose point for ratio 1) | 9036 |
| **U2D3_s0** | 1.66717e-04 ÷ 3 = **5.55723e-05** (ADD180's committed FAIL-LEVEL rule) | 9037 |

Reused: C0R0_s0, C0R0b_s0 (ADD157), NEG3_s0 (ADD179, bar 5), U2_s0 (ADD180, the dose curve's third point). Seeds 9036 / 9037: no PREREG card ADD1 to ADD180 contains either (grep 2026-12-08; the only matches anywhere under v8proof are decimal digits inside five VERDICT_HEADWAY.md files); re-grepped at freeze.

## 3. Compute

Pod chain derived from `next_arms/a180_chain.py` (render equal to a dry render, CPU selfcheck per arm, smoke of U2M77_s0, then U2M77_s0, U2D3_s0), under `flock /workspace/locks/gpu.lock`, yields to `PRIORITY_refcv9`, posted in `SHARING.md`. **ESTIMATED 2,100 GPU-s** (ADD180 measured: smoke 260, U2_s0 920). **STOP** if realised + projected exceeds the line the PI grants (granted by the PI 2026-12-08: **2,400 GPU-s**, about 40 min of the pod's RTX A5000). ADD157's leftover (420 GPU-s) is not enough for one arm; the coordinator does not raise a line.

## 4. Reads (frozen readers, as ADD180 section 4 for U2)

A3/A4 (T0, dev-box CPU) through ADD180's stack (`ac_reads_driver_a180.py` derivation, eval-141), cell L2 k5, c*_X from `reader_ceiling_a180.py --level 2` on each arm's own extraction; four families (T1-kin/hb0.2, box 2, pinned `v8f_t1_eval.py` 61e140ed…, the rule of `read_rhacc10k.py` 0a4408b1… unedited), pairs X − C0R0_s0, paired episode-cluster bootstrap B 2,000, LONGITUDINAL, LATERAL, TACTICAL, STRATEGIC. Beside: each arm's own u-probe and g_b readings (`own_probe_read180.py`), the dose curve s(W) over W ∈ {0, W/3, 0.77 W, W}, the family cells read against the floor pair C0R0b − C0R0.

## 5. Committed bars and names (both outcomes committed now)

For each X ∈ {U2M77_s0, U2D3_s0}, against C0R0_s0, bars 1–5 exactly as ADD180 section 5 for U2 (response calibrated: lower bound > 0 and s / c* ∈ [0.5, 1.5]; level kept; cost: no family cell separated worse; above the floor 0.257; NEG3_s0 bar 5 reused). Names per arm: `ACTCONS-U2D-PASS` if 1–5 and the controls hold; else `-INVALID`, `-FAIL-COST`, `-FAIL-LEVEL`, `-FAIL-RESPONSE` in that order; suffix `-WRONG-SIGN` when s_X < 0; suffix `-OVER` when s / c* > 1.5. One base, one seed: a PASS is PENDING until replicated.

Consequences, committed:
* **Exactly one arm PASS** → that W is the level-2 term's dose; replicate at RH_s1 and RH_s2 (u fitted per base), own note; on those, the U2 term is the world-model term of the scaled-run candidate.
* **Both PASS** → the lower W (U2D3) is carried, by the same route.
* **No PASS, and s over the three doses brackets the band** (one arm below 0.084, one above 0.252, or ADD180's U2 above) → the next dose is the linear interpolation of the bracketing pair onto s = c*, own note.
* **An arm with s / c* in [0.5, 1.5] fails bar 2** → the level cost travels with the response itself; the next lever is the vector (direction-space) target of ADD180 section 8 Q2, own card.
* **Both arms FAIL-RESPONSE with s / c* < 0.5 and the own u-probe at its target** → the A4-visible move is not monotone in the dose; the vector target, own card.
* **FAIL-COST** → not promoted; the failing family decides the next card, read beside against the floor pair.
* **INVALID** → the reader or the build is fixed first; no dose moves.

## 6. Controls (each must read its known value; else INVALID)

As ADD180 section 6 for U2 (trainer selfcheck, declared-vs-built, G-LIVE, step 0 equals RH_s0 bit for bit, reach set > 0 at level 2 and none at level 1, the all-invalid control exactly 0.0, `grad_abs_sum_elsewhere` exactly 0.0, probe sha 03c9abe3…, `levers.w_act_cons` equals section 2's W for the arm), reader controls r1–r3, reader-ceiling control (reused C0R0_s0 c* 0.169 at L2 k5). New: the selfcheck's built W differs between the two arms by the factor 0.77 × 3 = 2.31 (a swapped argv reads INVALID).

## 7. Limits

One base, one seed, a three-point dose curve (plus W = 0); the linear dose is an estimate. Bar 3 at one base has a measured exposure: the floor pair itself (two runs differing in nothing) reads two LATERAL cells separated worse, so a single FAIL-COST on a LATERAL cell carries the beside reading against that floor. The probe's u is fitted on the base and held fixed while the encoder drifts. L1F's committed ÷ 3 note (ADD180) waits behind this card: the largest measured effect goes first.
