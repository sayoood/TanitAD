# PREREG_A1_GATE_SCALE -- E-GATE-K: is A1 under-using its grounding? Scale the 4 trained `bev_wp` gates by k at inference

Master Mind, 2026-12-03. Sealed by `PREREG_A1_GATE_SCALE.sha256.txt` in the same commit, **before any scaled-gate roll exists**
(no code for it exists yet).

## 1. Why (Rule Zero after X3)
X3 (MEASURED, `results/x3_pod/`): zeroing A1's four `bev_wp` gates (0.0742 / -0.0507 / -0.0238 / 0.0561) costs 23.37 PDMS on
navtest: the grounded BEV branch (refc's port of DD v1's waypoint-indexed BEV sampling, behind a zero-init gate) is LOAD-BEARING.
The gates are small. The cheapest discriminating question: is the trained operating point under-using the branch, so that a
LARGER gate scores better with zero training? A knockout says the branch matters; it does not say more of it helps.

## 2. Arms, data, backend (fixed)
* Checkpoint A1 `ckpt_ema_12478.pt`, md5 `0dcb5056cde01233cb43185d52cb0118`. No training.
* **k in {0.5, 2, 4}**: each of the 4 gates multiplied by k at load (all four, same k). **k = 1** is the registered selection read of
  the same snapshot (`results/selection_pod/scores/r8sel_ema12478_R8_LEGAL{,_s1}/`): same backend; X3-C3 showed the gate
  wrapper with no change is bit-identical to B_POD's plain roll.
* Tokens: the 2,089-token navtrain selection sample (38 logs held out of A1's training pool, NT-DECIDE K3; INHERITED). Inference
  seeds 0 and 1. **navtest is not read** by this prereg (one later confirmation read is sec. 4's lever, separately registered).
* Backend B_POD (pod GPU roll through the unedited bridge + the gate wrapper; pod CPU harness scorer).

## 3. Statistic
`D_k = PDMS(k) - PDMS(1)` x100, two-seed mean. Paired log-cluster bootstrap (`navsim_bars8.pair_record`, B 2000, seed 0) per seed.
**Separated** = the paired interval excludes 0 at log level AND at drive level where the drive level is OK, at BOTH seeds, same side
(a drive level that CANNOT-RULE is not separated). F = |PDMS_s0(1) - PDMS_s1(1)|; **T = max(2F, 0.5)**.

## 4. Outcomes (committed now)
| outcome | rule | next lever |
|---|---|---|
| **UNDER-USED** | some k in {2, 4} has D_k >= T, separated | the gate learned too small: (i) confirm the best such k ONCE on navtest (its own short prereg, paired vs A1, both seeds) before any adoption claim; (ii) fine-tune pair with the gate re-scaled / its LR raised vs a no-lever control (PI go) |
| **AT-OPTIMUM** | neither k in {2, 4} has D_k >= T separated, AND D_0.5 <= -T separated | the trained operating point is at or near the best gate size; stronger grounding needs TRAINING (richer BEV / fine-tune pair; PI go), not a gate edit |
| **INCONCLUSIVE** | anything else | report every arm as measured; no gate-edit claim |
A k > 1 that HURTS (D_k <= -T separated) is reported as such and is evidence for AT-OPTIMUM's second clause, not a separate outcome.
Three arms are read; requiring separation at BOTH inference seeds at log and drive level is the multiplicity guard.

## 5. Controls -- all must PASS before any outcome
* **G1 record:** per arm, 4 gates; after load = k x before EXACTLY (float32), unchanged at the end of the roll, rc 0.
* **G1-MUT:** scaling only 3 of the 4 gates must fail G1.
* **G2 identity:** the wrapper at k = 1 on SMOKE20 is bit-identical to B_POD's plain roll (the X3-C3 form).
* **G3:** scorer count guards on every CSV (2,089 rows, 0 invalid, token set = the sample).
* **G4:** self-pair of each arm = 0.0, CI [0, 0].

## 6. Beside, never deciding
NC / DAC / TTC / EP / C per arm; the four families of each k vs k = 1 on the seams (paired_families_navsim; distance keeping and
STRATEGIC reported UNAVAILABLE with the reason, n 0). Tier: T1-family NAVSIM v1.1 PDMS, non-reactive open loop. Winner's curse:
A1 was CHOSEN on this sample, equally for every arm; a k chosen here is confirmed on navtest before any claim.

## 7. Admissibility
A gate edit changes no input: vision-only inference is untouched; no situation-classifier output enters. One training seed.
