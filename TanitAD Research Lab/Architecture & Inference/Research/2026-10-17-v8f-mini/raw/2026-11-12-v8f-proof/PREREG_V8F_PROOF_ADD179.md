# PREREG ADD179 — ACTCONS-CAL: the action-consistency term on RH with a CALIBRATED target, on three bases

Frozen by the coordinator on 2026-12-07, before any ADD179 probe file was written, before any argv was rendered, and before any arm was gated, smoked, trained or read. PI 2026-12-07, verbatim, to "Which arm should get the next GPU: a probe-set act-cons card (ADD179) or AXC1D at W 5.503?": *"Card ADD179 first"*. Row 260 (the instrument finding, section 1) lands with this card in hold 189; result rows 261-262, hold 190. Amendments only as separate frozen notes `PREREG_V8F_PROOF_ADD179_N<n>.md`, written before the data they govern.

## 0. Object, tier, variance, rules that bind every arm

* Bases: stage B RH_s0, RH_s1, RH_s2 (`rhacc10k/inputs/RH_s<k>/ckpt_last.pt`, sha256 351bb5f2… / c387f4ce… / 0ba5d78e…, full hashes in `rhacc10k/inputs/INPUTS.json`).
* Trainer: ADD157's tree `tree_a157` UNCHANGED (the RH trainer plus the ADD157 port; `PINS_ACTCONS_RH.sha256`, sha-verified against `rhacc10k/tree` plus the port by the chain before every run). No code of the trainer or the port is edited by this card: the lever is a probe file and a weight.
* ⛔ DAgger OFF in every arm (`--dagger-p 0`, no bank flags), as ADD157 section 0.
* Inference is unchanged and vision only: the term is training only; the probe is a training-time tensor; the lead label enters only the training validity mask. No goal input is involved.
* Tier: T0 for A3 / A4 (world-model diagnostics on logged frames, never driving performance); T1-kin/hb0.2 for the four families. STRATEGIC is read in full (PI ruling 11-16).
* Variance, named: episode draw = clip-cluster / paired episode-cluster bootstrap (B 2,000); training variance = three bases plus ADD157's replicate C0R0b_s0 (noise floor); inference = deterministic (ADD155: repeat extraction bit-identical).

## 1. Facts this card rests on (MEASURED unless marked)

* **ADD157** (rows 227-229, hold 160, commit f0626391): both C1 arms ACTCONS-RH-INVALID (bar 5: NEG −1.150 vs C0R1 −1.084, a drop of 0.067 against the floor 0.257); A4 L2 k5 slopes C1R1 −0.682 / −0.775, C1R0 −0.542 / −0.521 (wrong sign); bars 2, 3, 4 held; the term's own frozen probe read +0.73 to +0.88 on the C1 arms and −0.79 to −0.99 on the controls.
* **Instrument finding (row 260; `anticopy/read2/reader_ceiling_a4.py`, `actcons179/diag/READER_CEILING_A4.json`).** On REAL 2.0 s changes of the base's own encoded L2 states (no imagination), the frozen A4 lead-gap reader (wua_imag.py's out-of-fold fold models, applied exactly as A4 applies them) reads a slope of **0.167 [0.097, 0.256]** at RH_s0, **0.170 [0.096, 0.261]** at RH_s1, **0.185 [0.106, 0.280]** at RH_s2 (1,453 pairs, 56 clips, slope = Σ dĝ·dg / Σ dg², clip-cluster bootstrap). The ADD157 frozen training probe reads **0.175** / **0.180** on the same pairs. The speed reader reads 0.67 to 0.74. ⇒ A world model whose imagined L2 change equals what the encoder produces for a real gap change reads about 0.17 on A4, not 1: a linear probe of R² 0.25 to 0.47 attenuates every change it reads. ADD155's KINEMATIC band [0.5, 1.5] for the lead gap therefore asks for about 3× the faithful response on this reader, and ADD157's term (zero at probe slope 1) asked for about 5.7× the faithful response along one direction — which is what its C1 arms did on their own probe.
* **Design diagnostics (beside, `anticopy/read2/probe_direction_diag_a157.py`, `actcons_rh/tools/probe_design_diag.py`).** The frozen probe's R² on the arms' eval states is the same on C0 and C1 arms (0.34-0.40): the representation did not drift away from it. Refitting the probe on 5× more train clips raises train CV R² from 0.36 to 0.47 (the label shift k = 2j ± 1, 2 changes nothing); the eval-141 in-sample ridge (R² 0.73) is overfit (A1's out-of-fold value is 0.25), so its direction is not a reference. These diagnostics used base states of eval-141 and no arm's data; they chose the lever (the target), not a probe direction.

## 2. The lever (training only; tree_a157 unchanged)

The ADD157 term, unchanged in code: per window and start s ∈ {0, 2, 4}, two level-2 rollouts of 5 steps from z2(s) under the logged and the offset actions (one offset d ~ U(−1.5, +1.5) m/s² per sample), term = mean over valid pairs and T ∈ {1.2, 2.0} s of | g(z_off) − g(z_ref) + 0.5 d T² |, total += W · term; gradient reaches the level-2 predictor, the level-2 macro encoder and the action embedding only.

What changes is the probe file and the weight:
* **Calibrated probe** `PROBE179_RH_s<b>.pt` = g_b / c_r,b, where g_b is the ADD157-rule frozen probe of base b (s0, s1: ADD157's files 22defd35… / 8e24cf55…; s2: fitted now by the same tool `fit_probe.py` e08e6adf… and rule, 226 train clips) and c_r,b is g_b's own slope on REAL 2.0 s changes of TRAIN-split L2 states, rounded to 3 significant figures (`actcons_rh/tools/calib179.py`: every 4th train clip after the 540:600 holdout, the probe's own fit clips excluded, lead labels at both ends, Σ dĝ·dg / Σ dg²; it refuses if c ≤ 0 or its interval includes 0). The term's zero is then probe slope c_r,b — what the encoder itself produces for a real gap change — instead of 1.
* **Weight** W = 0.0001 · c_r,b, so the coefficient on | Δg_b + c_r,b · 0.5 d T² | equals ADD157's 0.0001 (one lever: the target; the strength is ADD157's).
* **Regression arm NEG3** `PROBE179_RH_s0_N3.pt` = g_0 · (−1/3): the term's zero is probe slope −3, below RH's own reading (−0.79 to −0.99 on g_0); W = 0.0003 keeps the coefficient 0.0001. Its target lies AWAY from the base, so bar 5 is reachable (ADD157's NEG aimed at −1, where RH already was).
* The c_r,b, the file sha256s and the W values are written by `calib179.py` into `actcons179/probe/CALIB179.json` and `PROBES.sha256` and copied into this card's build note `actcons179/BUILD_ADD179.md` BEFORE the first render; the chain refuses a probe whose sha differs.

## 3. Arms (3,000-step fine-tunes, R0 = RH's (1, 1, 1) rollout, ADD157's C0R0 recipe otherwise)

| arm | probe / W | bases (init, fine-tune seed) | status |
|---|---|---|---|
| C0R0 (control) | none | RH_s0 seed 0; RH_s1 seed 1 | REUSED from ADD157 (same tree, same argv, already trained and read) |
| C0R0 (control) | none | RH_s2 seed 2 | NEW (argv = CTL_s1's with seed 2, `--init-ckpt` RH_s2) |
| C0R0b (replicate) | none | RH_s0 seed 100 | REUSED from ADD157 (noise floor 0.257 on A4 at s0, MEASURED) |
| **C1P (named arm)** | PROBE179_RH_s<b>, W 0.0001·c_r,b | RH_s0 seed 0; RH_s1 seed 1; RH_s2 seed 2 | NEW |
| NEG3 (deliberate regression) | PROBE179_RH_s0_N3, W 0.0003 | RH_s0 seed 0 | NEW |

5 new runs. Pod (`a179_chain.py`, derived from ADD157's chain): render, CPU selfcheck per arm (ADD157 AM1 section 3 conditions, with W and the probe sha from CALIB179.json), smoke of C1P_s0 (60 steps), then runs in the order C1P_s0, NEG3_s0, C1P_s1, C0R0_s2, C1P_s2 (a partial stage still decides bar 5 at s0 first). Under `flock /workspace/locks/gpu.lock`, yields to `PRIORITY_refcv9`, posted in `SHARING.md`. **ESTIMATED** 5,900 GPU-s (ADD157 measured 860 to 1,580 s a run). **STOP** if realised + projected exceeds **7,320 GPU-s** (the ADD157 line's 5.0 GPU-h less its realised 10,680 GPU-s). The coordinator does not raise it.

## 4. Reads, by frozen readers

* **A4 / A3 (T0, dev-box CPU):** ADD157's read stack unchanged (`wua_extract.py` 039181c1…, `wua_imag.py` 1d2dd802… through ADD156's path-only wrapper, eval-141), new pseudo seeds 9029-9033 in run order.
* **Reader ceiling per extraction:** `reader_ceiling_a4.py`'s computation applied to each arm's own extraction (the arm's encoded states; the arm's own fold models), giving c*_X; and to the reused controls.
* **Four families (T1-kin/hb0.2, box 2 when `BOX2_BUSY.txt` is absent):** pinned `v8f_t1_eval.py` 61e140ed…, the rollout settings of rows 210-218, the family rule of `read_rhacc10k.py` 0a4408b1… unedited; pairs X − C0R0 of the same base, paired bootstrap pooled over the bases. LONGITUDINAL, LATERAL, TACTICAL, STRATEGIC.

## 5. Committed bars and names (both outcomes committed now)

For C1P against C0R0 of the same base:
1. **Response, calibrated:** at EACH of the three bases, the A4 L2 k5 lead-gap slope s_X has its clip-bootstrap lower bound > 0 AND the ratio s_X / c*_X lies in [0.5, 1.5] (point estimates; c*_X from the arm's own extraction).
2. **Level kept:** no `lead_gap` or `speed` cell of ADD155 section 3 at level 2 reads WORSE-THAN-COPY, and the A3 `lead_gap` skill at 2 s is not separated worse than C0R0's (each base).
3. **Cost:** no cell of the four families separated worse than C0R0 (pooled paired interval entirely on the worse side).
4. **Above the floor:** s_X − s_C0R0 at RH_s0 exceeds 0.257 (|C0R0b − C0R0| at RH_s0, ADD157's reads).
5. **The regression arm reads as committed:** NEG3_s0's A4 slope lies BELOW C0R0_s0's (−0.94…, ADD157's read) by more than 0.257. If not, the read cannot see the term and nothing below is named.

**`ACTCONS-CAL-PASS`** if 1 to 5 hold. Otherwise exactly one name, the first failing in this order: **`ACTCONS-CAL-INVALID`** (5 or any control of section 6), **`ACTCONS-CAL-FAIL-COST`** (3), **`ACTCONS-CAL-FAIL-LEVEL`** (2), **`ACTCONS-CAL-FAIL-RESPONSE`** (1 or 4). Suffix **`-2OF3`** on FAIL-RESPONSE when bar 1 holds at exactly two bases. Beside, deciding nothing: the uncalibrated ADD155 band on s_X; the calibrated probe's own eval reading; the term's train-log trajectory; the NEG3 own-probe reading.

Consequences, committed:
* PASS → C1P's recipe (calibrated term) is the world-model term of the scaled-run candidate, and the A4 lead-gap band of ADD155 is re-stated on the calibrated scale in its own note.
* FAIL-RESPONSE with the right sign and the ratio below 0.5 → W × 3 (coefficient 0.0003) on the same cells, own note.
* FAIL-RESPONSE with the WRONG sign → the level-2 path cannot express the response at this coefficient: the level-1 probe form of the term is the next lever (ADD157 section 6 queue), own card.
* FAIL-LEVEL → coefficient 0.00003, own note. FAIL-COST → not promoted; the costing family decides the next card.
* INVALID → the reader or the build is fixed first; no dose is moved.

## 6. Controls (each must read its known value; else INVALID)

* **Build:** `calib179.py`'s refusal (c ≤ 0 or interval including 0) did not fire; each PROBE179 file's sha256 equals CALIB179.json; each file's `meta.base_sha256` equals its base checkpoint; `w` of PROBE179_RH_s<b> equals g_b's `w` / c_r,b to float32 rounding, NEG3's equals −g_0's `w` / 3.
* **Trainer (every arm, pod selfcheck, ADD157 AM1 section 3):** SELFCHECK PASS, declared-vs-built PASS, G-LIVE terms finite, `levers.dagger_p` = 0, step 0 equals RH_s<b> bit for bit; C1 arms: `act_cons_probe.n_valid` > 0, gradient norms > 0 on the level-2 predictor, macro encoder and action embedding, exactly 0.0 elsewhere, the all-invalid control exactly 0.0 without a graph, `levers.w_act_cons` equal to CALIB179.json's W; C0 arm: no act-cons key.
* **Reader controls r1 to r3 of ADD156** on every new arm; the reused controls carry theirs from ADD157.
* **Reader-ceiling control:** c* of each reused C0R0 extraction is reported; at RH_s0 and RH_s1 it must lie inside the base intervals of section 1 (else the ceiling computation is not reproducing and the bar 1 ratio is INVALID).

## 7. Limits

Linear probes throughout: the faithful-target argument assumes the probe's attenuation is the same for imagined and encoded changes; the calibration uses real changes whose cause is mostly the lead's motion, not the ego's acceleration; 2.0 s horizon only; c_r,b is measured on train-split states of the BASE and held fixed while the encoder drifts (ADD157's R² on arm states says the drift is small); the reused controls were trained on the same tree and argv by the ADD157 chain, not alongside the new arms (same pod, same GPU class); one replicate, at s0 only.
