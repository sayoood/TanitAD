# PREREG ADD184 (FROZEN 2026-12-10) — ACTCONS-V2: the level-2 act-cons term with a vector (direction-space) target, read on two fine-tune seeds

**Status: FROZEN 2026-12-10 by the coordinator, before any pod GPU step of this card.** PI go, 2026-12-10: "Both, ADD183 first" (answering "Which pod lines do you grant?": ADD183 5,400 GPU-s, ADD184 about 2,600 GPU-s). Answers to section 9: **Q1** the line is 2,600 GPU-s (`BUDGET_S` 2600 in `a184_chain.py` 5315f134…). **Q2** ε = 1e-6 m as drafted. **Q3** rule `rho`: ρ = 1.1499 [1.008, 1.320] (median over 16 batches, pod CPU, RH_s0, `a184/calib/RHO_A184.json` c7595b26…), so W_V = 5.55723e-06 / 1.1499 = **4.8329e-06** for both arms (`PROBES_ADD184.json` 38aa1f1b…). Build decisions adopted: a slope whose lower bound is ≤ 0 fails bar 1 (FAIL-RESPONSE, suffix -WRONG-SIGN when s < 0); a floor cell that was not read counts as outside the floor; the mechanism prediction is read at W_V × ρ; a family read that is missing or undecided names the card PENDING. Build MEASURED: `tree_a184` = the pod's `tree_a180` + 4 files (trainer f489adc4…, `act_cons_lvl.py` ad076e23…, `act_cons_vec.py` 98667568…, its test); vector tests 16/16, `test_v8f_act_cons_lvl.py` 14 and `test_v8f_act_cons_rh.py` 18 unchanged; identity at the default scalar target max abs 0.0 in six shapes (tree_a180 against itself also 0.0); every mutation RED; G-SUITE: the 61 v8f test files, one file at a time, fail the same 205 tests on `tree_a184` and on `tree_a180` (0 failures only on `tree_a184`; `a184/checks/regress_a184_vs_a180ref.txt`). Pseudo seeds 9040 / 9041 re-grepped at freeze: in no other card.

Drafted 2026-12-10 by a pre-registration design agent for the v8proof coordinator. Nothing built, rendered, gated, smoked, trained or read for this card. Build work, file:line and reachability tests: `next_arms/ADD184_BUILD_NOTE.md`. Result rows and hold number are assigned at freeze.

Raised by: card ADD182 (`PREREG_V8F_PROOF_ADD182.md`, sha256 97a9b17d…), committed consequence **IN-BAND-FAILS-BAR2**, verbatim: *"An arm with s / c* in [0.5, 1.5] fails bar 2 → the level cost travels with the response itself; the vector target, own card."* The target form is ADD180 section 8 Q2: *"the full vector (direction-space) target z_off − z_ref ≈ β · (−0.5 d T²) … needs a code change and its own card."* The same ADD182 result also fired **FAIL-COST-WITHIN-FLOOR** for both arms, whose committed next step is a replicate at a second training seed; this card folds that replicate in for the arm it carries (section 3).

## 0. Object, tier, variance, rules that bind every arm

* Base: stage B RH_s0 only (`rhacc10k/inputs/RH_s0/ckpt_last.pt`, sha256 351bb5f2…). Recipe: ADD182 U2D30_s0's argv (`next_arms/dry_add182/U2D30_s0.argv.json`, argv sha256 0b706303…) with the changes of section 2 only. 3,000 steps, batch 64, lr 1e-4, warmup 100, `--detach-upper --fit-join`, R0 (RH's (1, 1, 1) rollout), level 2 declared.
* ⛔ DAgger OFF in every arm (`--dagger-p 0`, no bank flags), as ADD157 section 0.
* Inference unchanged and vision only: the term is training only, the target direction β is a training-time tensor read from a file, the lead label enters only the training validity mask. No goal input is involved, so the goal / situation disjointness rule is not touched.
* Tier: **T0** for A3 / A4 (world-model diagnostics on logged frames, never driving performance); **T1-kin/hb0.2** for the four families. LONGITUDINAL, LATERAL, TACTICAL and STRATEGIC are all read in full (PI ruling 11-16).
* Variance, named per question. Episode draw: clip-cluster bootstrap (A3/A4) and paired episode-cluster bootstrap B 2,000 (families). **Training run:** this card's second arm (fine-tune seed 100) paired against C0R0b_s0 (the C0R0 recipe at fine-tune seed 100), so every lever difference is read at two fine-tune seeds (H-ESTIM-SEED-1). Inference: deterministic (ADD155: repeat extraction bit-identical).
* Trainer: a new tree `tree_a184` = `tree_a180` with the files of the build note changed. At the default `--act-cons-target scalar` the trainer equals the `tree_a180` trainer bit for bit (section 6), so ADD182's arms and every reused control stay comparable.

## 1. Facts this card rests on (MEASURED unless marked)

* **ADD182** (row 271; `C:/Users/Admin/v8proof_reads_a182/RESULT_A182.json`, `VERDICT_A182.md`; T0 for A4, T1-kin/hb0.2 for families). U2D30_s0 (W 5.55723e-06): A4 L2 k5 lead-gap slope **+0.119 [+0.029, +0.207]**, c* 0.1687, s / c* **0.707** (bar 1 PASS); bar 2 FAIL on `L2|k15|lead_gap` WORSE-THAN-COPY (skill −0.202, copy − imag −81 [−156, −13]; these two numbers INHERITED from the coordinator's row 271 text; the failing cell name MEASURED in RESULT_A182 `bars.U2D30_s0.bar2`); bar 3 FAIL on LONGITUDINAL `along_mae_m` D +0.0123 [+0.0029, +0.0228] and TACTICAL `ade_tac_m` D +0.0171 [+0.0014, +0.0346]; bars 4 (shift 1.085 > 0.257) and 5 pass; every control passes. U2D10_s0 (W 1.66717e-05): s / c* 1.854, `-FAIL-COST-OVER`.
* **The floor pair is already a two-seed pair.** C0R0b_s0 is the C0R0 recipe at **fine-tune seed 100** (`next_arms/dry_add157/C0R0b_s0.argv.json`: `--seed 100`, init RH_s0; C0R0_s0: `--seed 0`; ADD157 card section 3 table). Its family difference C0R0b − C0R0 on the cells ADD182 failed: `along_mae_m` **−0.0528 [−0.0888, −0.0202]**, `ade_tac_m` −0.0395 [−0.0942, +0.0088]; the pair itself reads LATERAL `cross_mae_m` and `heading_mae_deg` separated worse (RESULT_A182 `family_cells_vs_floor_pair_beside`). ⇒ a change of fine-tune seed alone moves `along_mae_m` by 4× the U2D30 cost. The bar-3 failures are at the scale of training variance, which the episode bootstrap does not see.
* **Dose curve s(W), A4 L2 k5 (T0):** W 0 −0.966; W/30 +0.119; W/10 +0.314; W/3 +0.391; 0.77 W +0.399; W +0.508 (RESULT_A182 `dose_curve`; W = 1.66717e-04).
* **Own u-probe reading (T0, beside in ADD182) against the A4 ratio:** C0R0_s0 −5.78 (A4 ratio −5.73); U2D30_s0 **−1.015 [−1.582, −0.517]** (A4 0.71); U2D10_s0 +0.144 [−0.242, +0.472] (A4 1.85); U2_s0 **+1.038 [+0.912, +1.156]**, on its target 1 (A4 **3.02**) (RESULT_A182 `own_u_probe_beside`). ⇒ the A4 reader reaches its band only while the u-component of the imagined change is far below its own target, and reads 3× its ceiling when the u-component is on target. **Reading (HYPOTHESIS, this card tests it):** the imagined change carries components orthogonal to u that A4's out-of-fold readers read as gap; the scalar target leaves them free, and they ride along with any push on u. A target that pins the whole vector pins them too.
* **The U2 probe defines the vector target with no new fit.** `actcons180/probe/U2PROBE180_s0.json`: the file `PROBE180_U2_RH_s0.pt` (sha256 03c9abe3…) holds w = w_u / c_u_r with w_u = u / |u|², b = 0, `meta.probe_form` = `u_response_direction`; |u| 0.08592, c_u_r 0.938, |w| 12.4087. Hence **β ≡ w / |w|² = c_u_r · u**, |β| = 1 / |w| = **0.08059** (derived, exact). u is the regression through the origin of the level-2 real-change Δz on Δg (22,807 train-split pairs, 388 clips; cos(u_A, u_B) 0.941 across clip halves).
* **AdamW account (row 269, `results/add181/ADAM_SAT_A181.json`; row 271 check, `next_arms/a182_result/ADAM_SAT_A182.json`).** The U2 term's RMS gradient on `predictors.1` per unit W is about 52,700 × the W = 0 control's sqrt(v); the balance point is W ≈ 1.9e-05 (ESTIMATED). ADD182's committed prediction sqrt(1 + (52,700 W)²) was met: U2D10_s0 measured **1.367** (predicted 1.33), U2D30_s0 **1.059** (predicted 1.04). Implied coefficient sqrt(r² − 1) / W: U2D10 55,900, U2D30 63,000 (derived from those two files).

## 2. The lever (training only): the target form, scalar along u → vector in direction space

ONE lever moves against ADD182's U2D30_s0: the target form. New flag `--act-cons-target {scalar, vector}`, default `scalar` = the ADD157 / ADD180 / ADD182 term bit for bit.

For each valid (sample, start s ∈ {0, 2, 4}) pair, the same two level-2 rollouts as ACR (`act_cons_rh.act_cons_term`: 5 level-2 steps from the detached start state, context 1, logged macro actions without gradient = z_ref, the same actions with offset d on the acceleration channel with gradient = z_off), read at level-2 steps 3 (T = 1.2 s) and 5 (T = 2.0 s):

* **scalar (ADD182):** resid = w · (z_off − z_ref) + 0.5 d T²; term = mean of |resid|.
* **vector (this card):** r = (z_off − z_ref) + 0.5 d T² · β, a wm_dim vector with β = w / |w|² from the same probe file; **term = mean over valid pairs and the two times of ‖r‖₂ / |β|**, in metres (implemented as sqrt(‖r‖² / |β|² + ε²), ε = 1e-6 m, so the gradient is defined at r = 0).

Properties fixed by the algebra (each pinned by a test in the build note):
1. **Decomposition.** ‖r‖² / |β|² = resid² + ‖r_⊥‖² / |β|², where resid is the scalar form's residual exactly (β̂ · r / |β| = w · Δz + 0.5 d T²) and r_⊥ is the part of r orthogonal to β. So the vector term equals the scalar term per pair when r_⊥ = 0 and exceeds it otherwise. The zero along u is unchanged; what is added is the zero of every orthogonal component.
2. **Per-pair stiffness is matched.** The gradient of each pair's residual with respect to z_off has norm 1 / |β| = |w| = 12.4087 in both forms; only its direction changes (±β̂ for scalar, r̂ for vector).
3. Unchanged against ADD182: valid set, offsets (`draw_offsets`, run seed and step), start states (detached), reads, reach set (`predictors.1`, `macro_encoders.0`, `act_embed`), probe file (sha 03c9abe3…), level 2, nothing at inference.
4. Refused combinations (G-DVB): `vector` with W = 0; `vector` at level 1; `vector` with a probe whose `meta.probe_form` is not `u_response_direction` or whose b ≠ 0 (w / |w|² of a forward-ridge probe is not a response direction).

### 2.1 The weight W_V (decided here, frozen as a number at freeze)

Below the balance point, AdamW's `predictors.1` denominator is set by the world-model gradient, so the term's contribution to each step is ∝ W × (the term's own gradient RMS on `predictors.1`). The per-pair stiffness is matched (property 2), but the batch-mean gradient can differ: scalar per-pair gradients share one direction ±β̂, vector ones spread over r̂. So:

* **ρ** = RMS over `predictors.1` of ∂term_vector / ∂θ divided by the same for ∂term_scalar, both unweighted, on RH_s0 at step 0, on 16 batches of the training loader at seed 0 (offsets `draw_offsets(0, step, …)` for steps 0..15), median over batches with a batch bootstrap interval; dev-box CPU, zero GPU (build note C-1). ESTIMATED ρ ≈ 1 (property 2); unmeasured.
* **W_V = 5.55723e-06 / ρ**, rounded to 6 significant figures and written into section 3 at freeze. This matches U2D30_s0's AdamW step on `predictors.1` to first order.
* If ρ lies outside [0.25, 4], the draft goes back to the coordinator before freeze: the first-order account does not cover a gradient that different.

**Mechanism prediction (beside, committed now, decides no name).** With W_V × ρ = 5.55723e-06, the `predictors.1` sqrt(v) RMS ratio to the arm's own-seed control at step 3,000 reads sqrt(1 + (52,700 × 5.55723e-06)²) = **1.04 within ±25 %** for V2T_s0 against C0R0_s0 and for V2Tb_s0 against C0R0b_s0 (if C0R0b_s0's optimizer state is banked; otherwise against C0R0_s0, stated). Second, sharper form: the implied coefficient sqrt(r² − 1) / W_V lies within [0.5, 2] × 52,700 ρ. A miss on either says the step-0 ρ does not carry to step 3,000; the optimizer census is re-measured before any dose moves.

## 3. Arms (3,000-step fine-tunes from RH_s0)

| arm | target / W / level | fine-tune seed | read pseudo seed | status |
|---|---|---|---|---|
| C0R0_s0 (control, seed 0) | none | 0 | s9019 | REUSED (ADD157) |
| C0R0b_s0 (control, seed 100; also the floor pair) | none | 100 | s9027 | REUSED (ADD157) |
| NEG3_s0 (bar 5) | PROBE179_RH_s0_N3, W 0.0003 | — | s9030 | REUSED (ADD179) |
| U2D30_s0 (the scalar arm this card moves from) | scalar, 5.55723e-06, level 2 | 0 | s9039 | REUSED (ADD182), beside |
| **V2T_s0 (the named arm)** | **vector, W_V, level 2**, probe 03c9abe3… | **0** | **9040** | NEW |
| **V2Tb_s0 (its seed replicate)** | **vector, W_V, level 2**, probe 03c9abe3… | **100** | **9041** | NEW |

V2T_s0's argv = U2D30_s0's argv with `--w-act-cons W_V`, `--act-cons-target vector` and its run dir; V2Tb_s0's = V2T_s0's with `--seed 100` and its run dir. Nothing else differs (a card control checks the token diff). Pseudo seeds 9040 / 9041: grep 2026-12-10 finds neither in any `PREREG_V8F_PROOF_ADD*.md` or `DRAFT_PREREG_*.md` under v8proof; re-grepped at freeze.

**Why two arms of one W and not two W.** The cost that failed ADD182's arms sits at the scale of fine-tune-seed variance (section 1: the floor pair moves `along_mae_m` by 0.053 m, the arm by 0.012 m). A second W would leave that question where ADD182 left it and would need the replicate card next anyway. The control's seed-100 twin is already banked (C0R0b_s0), so the replicate costs one run, not two. The dose question is cheaper to settle after this card (one note, one run), and the bars name it (section 5).

## 4. Compute

| item | where | estimate |
|---|---|---|
| build: tree_a184 patch, tests, identity, mutations (build note) | dev-box CPU | no GPU |
| ρ calibration C-1 (16 batches, RH_s0, scalar and vector backward) | dev-box CPU | ~15 min ESTIMATED |
| G-SUITE on tree_a184 against ADD157's pre-existing failure list | dev-box CPU | as ADD180's build run |
| launch_gate PASS token per arm (new tree: G-HYG, G-DVB incl. the new flag, G-LIVE, G-CKPT, G-SUITE) | dev box + pod CPU | no GPU |
| pod: render (= dry render `dry_add184`), CPU selfcheck per arm | pod CPU | — |
| pod: smoke of V2T_s0 (60 steps) | pod GPU | **~240 GPU-s** (MEASURED 226 s ADD181, 260 s ADD180; 474 s under CPU contention, ADD182 AM1) |
| pod: V2T_s0, V2Tb_s0, 3,000 steps each | pod GPU | **860–960 GPU-s each** (INHERITED: coordinator brief, ADD182's pod ledger `run_a182/GPU_LEDGER.json`, not re-read here); the vector norm adds one D-wide op per read over the scalar dot product: ESTIMATED < 2 % |
| **pod total** | | **~2,150 GPU-s ESTIMATED**; line granted by the PI 2026-12-10: **2,600 GPU-s** (margin for one contended smoke, AM1's lesson) |
| box 2: T1-kin/hb0.2 rollouts, two arms (C0R0_s0 and C0R0b_s0 rollouts reused) | box 2 | as ADD182 for two arms |
| dev box: A3/A4 extraction (eval-141), reader ceilings, own-probe reads, `adam_sat` on two checkpoints | dev-box CPU | as ADD182 for two arms |

Chain `next_arms/a184_chain.py`, derived from `a182b_chain.py` by counted replacements (arms, argv, tree a180 → a184, budget), under `flock /workspace/locks/gpu.lock`, yields to `PRIORITY_refcv9`, posted in `SHARING.md`. **STOP** if realised + projected exceeds the line the PI grants; the coordinator does not raise a line.

## 5. Reads, bars and names (both outcomes committed now)

**Reads** (frozen readers, as ADD182 section 4): A3/A4 T0 through ADD181's stack (`ac_reads_driver_a181.py` derivation, eval-141), cell L2 k5, c*_X from each arm's own extraction (`reader_ceiling_a180.py --level 2`); four families T1-kin/hb0.2 on box 2 (pinned `v8f_t1_eval.py` 61e140ed…, the rule of `read_rhacc10k.py` 0a4408b1… unedited), paired episode-cluster bootstrap B 2,000. **Pairs: V2T_s0 − C0R0_s0 (seed 0) and V2Tb_s0 − C0R0b_s0 (seed 100).**

**Per-arm bars**, bars 1–5 exactly as ADD181 section 5 (= ADD180 section 5 for U2), each arm against its own-seed control:
1. Response calibrated: A4 L2 k5 lead-gap slope lower bound > 0 and s / c* ∈ [0.5, 1.5].
2. Level kept: no `lead_gap` or `speed` cell at L1 k5 / k10 and L2 k5 / k15 WORSE-THAN-COPY, and the A3 `lead_gap` skill at 2 s (L1 k10, L2 k5) not separated worse than the control's.
3. Cost: no family cell separated worse than the control.
4. Above the floor: s_X − s_control at L2 k5 > **0.257**.
5. NEG3_s0 below C0R0_s0 by more than 0.257 (MEASURED holding, row 261; reused for both arms).

Per-arm names: `ACTCONS-V2-PASS` if 1–5 and the controls hold; else `-INVALID`, `-FAIL-COST`, `-FAIL-LEVEL`, `-FAIL-RESPONSE`, first failing in that order; suffix `-WRONG-SIGN` when s < 0, `-OVER` when s / c* > 1.5.

**Card-level reading (the two-seed rule; committed before any data, the executed form of ADD182's FAIL-COST-WITHIN-FLOOR consequence).** A family cell is a **replicated cost** when it is separated worse in BOTH pairs. A cell separated worse in one pair only is a **single-seed cost**. Card names, first matching:

| card name | condition | committed next lever |
|---|---|---|
| `ACTCONS-V2-INVALID` | any control of section 6 fails on either arm | fix the reader or the build first; no dose moves |
| `ACTCONS-V2-CARRY` | both arms pass bars 1, 2, 4, 5; no replicated cost; every single-seed cost has \|D\| inside the floor pair's \|D\| on that cell | the vector target is carried: replicate at RH_s1 and RH_s2 (u and β fitted per base, ρ re-measured per base), own note; on their pass the vector-target term is the world-model term of the scaled-run candidate. A per-arm `-FAIL-COST` name stays on the record next to `CARRY`. |
| `ACTCONS-V2-FAIL-COST-REPL` | a replicated cost exists | not carried; the family of that cell decides the next card. Default lever, unless that family's own diagnosis names a larger one: the reach set without `act_embed` (the level-1 action embedding is the only reach group shared with level 1 and the action path; the offset rollout then embeds actions without gradient), one arm plus its seed-100 twin, own card |
| `ACTCONS-V2-FAIL-COST-FLOOR` | no replicated cost, but a single-seed cost lies outside the floor pair's \|D\| | not carried; a third fine-tune seed of the carried arm and of C0R0 (seed 200), own note |
| `ACTCONS-V2-FAIL-LEVEL` | bar 2 fails on either arm with s / c* ∈ [0.5, 1.5] | the direction-space target did not carry the level. Which cell decides: a `speed` cell → the vector target omits the ego-speed response to d (a real offset changes ego speed by d·T): **two-regressor target** Δz ≈ β_g · (−0.5 d T²) + β_v · (d T), β's fitted on the same pairs, own card; `lead_gap` at L2 k15 only → the 2 s target leaves the 6 s imagination free: **the vector target on ADD157's R1 rollout recipe** (`--wm-rollout-k 10 7 3`), own card |
| `ACTCONS-V2-FAIL-RESPONSE-LOW` | bar 1 fails on V2T_s0 with lower bound > 0 and s / c* < 0.5, bar 2 kept | dose: W_V × 3 (ADD182's step from W/30 to W/10), one arm plus its seed-100 twin, own note |
| `ACTCONS-V2-OVER` | s / c* > 1.5 on V2T_s0, bar 2 kept | dose: W_V ÷ 3, same shape, own note |
| `ACTCONS-V2-UNREPLICATED` | V2T_s0 passes bars 1, 2, 4, 5 and V2Tb_s0 fails bar 1, 2 or 4 | the response itself does not survive a fine-tune seed: a third seed (200) of the vector arm, own note, before any dose or form change |
| `ACTCONS-V2-WRONG-SIGN` | s < 0 on V2T_s0 | read the ‖r_⊥‖ / resid split of the train log and both own probes first; the build is re-checked before any arm |

A `CARRY` is a single-base result and stays PENDING until the RH_s1 / RH_s2 note reads.

**Beside (decide no name, reported in full):**
* the mechanism prediction of section 2.1;
* the train-log split of the vector term into resid (along β) and ‖r_⊥‖ / |β| (orthogonal), first and last sixth of the log; **committed expectation:** the orthogonal part falls to ≤ 0.7 × its first-sixth value. If it does not, the vector term acts only through its along-β part and has reduced to the scalar form at a weaker dose; that reading goes with any FAIL-RESPONSE-LOW;
* **the co-movement test of section 1's hypothesis:** if the orthogonal components carry A4's over-reading, then at V2T_s0 the A4 ratio s / c* lies in [0.5, 1.5] AND the own u-probe slope lies above U2D30_s0's upper bound −0.517. A4 in band with the own u-probe at or below −0.517 says the vector arm reproduced U2D30's low-dose state, not the direction-space target, and section 1's hypothesis is not supported;
* U2D30_s0 − V2T_s0 on every A4, A3 and family cell (same seed, same W-matched step: the target form's own effect);
* C0R0b_s0's own bar-2 state (is its L2 k15 `lead_gap` WORSE-THAN-COPY?), so the bar-2 cell of V2Tb_s0 is read beside its control's.

## 6. Controls (each must read its known value; else INVALID)

* **Build (dev box, before freeze; build note T1–T8):** identity at the default target: tree_a184 trainer vs tree_a180 trainer, synthetic world, 100 steps, the four identity180 shapes plus the ADD182 shape (level 2, scalar, a U2-format probe, W 5.55723e-06): max abs state-dict difference **exactly 0.0**; projector identity (vector term with r_⊥ removed = scalar term, rtol 1e-6); planted world (Δz = −0.5 d T² β exactly → vector term ≤ 1e-6 m; plus a planted orthogonal offset e → vector term = ‖e‖ / |β| while the scalar term reads ≤ 1e-6 m); the four mutations go RED; `test_v8f_act_cons_lvl.py` (14) and `test_v8f_act_cons_rh.py` (18) pass unchanged on tree_a184.
* **Trainer, every arm (pod selfcheck):** SELFCHECK PASS, declared-vs-built PASS (incl. `act_cons_target`), G-LIVE terms finite, `levers.dagger_p` 0, step 0 equals RH_s0 bit for bit, `act_cons_probe.n_valid` > 0; **reach: abs-sum gradient of the vector term > 0 on `predictor_L2`, `macro_L2`, `act_embed`**, `grad_abs_sum_elsewhere` **exactly 0.0**, the all-invalid control **exactly 0.0** without a graph; total(W) − total(0) = W × term (rtol 1e-4); probe sha 03c9abe3…, `meta.base_sha256` = RH_s0's, `meta.probe_form` `u_response_direction`, b = 0; built record `target` = `vector`, `beta_norm` = 1 / |w| (rtol 1e-6); `levers.w_act_cons` = W_V; `levers.act_cons_target` = `vector` (scalar arms carry no such key, the ADD157 key set); the first logged step carries `act_cons_par` and `act_cons_perp` keys.
* **Card controls:** V2T_s0 and V2Tb_s0 argv differ in `--seed` and the run dir only; V2T_s0 and U2D30_s0 argv differ in `--w-act-cons`, `--act-cons-target vector` and the run dir only (a swapped or extra token reads INVALID).
* **Reader controls** r1–r3 of ADD156 on both new arms; reader-ceiling control: C0R0_s0's c* at L2 k5 reproduces 0.169 (reused). C0R0b_s0 has only an L1 k10 ceiling banked (`actcons180/read/ceiling/A157_C0R0b_s0/READER_CEILING_L1.json`, 0.153); its L2 k5 c* is computed in this card's reads with the same tool and reported, and its L1 k10 run of that tool must reproduce 0.153.

## 7. Limits

One base (RH_s0). Two fine-tune seeds, which answer *"would another training run say this?"* for one alternative seed only: a cell can be separated worse in both pairs by chance (H-ESTIM-SEED-1 measured a 9.5 % per-cell false-separation rate on the v7-tiny rig, INHERITED, other rig), so with 13 cells the chance of one replicated false cost is small but not zero. β is fitted on the base's train-split real changes and held fixed while the encoder drifts; c_u's held-out interval [0.771, 1.127] carries into β's length. W_V rests on a step-0 gradient ratio and a first-order AdamW account (section 2.1 checks it beside). The vector target forbids any orthogonal response to d, including the ego-speed response a real acceleration offset has; bar 2's speed cells see that directly, and the FAIL-LEVEL row names the lever.

## 8. What would make this card wrong (stated in advance)

* **ρ is wrong for training.** If the step-0 ratio does not carry to the trained regime, the two forms are not step-matched and a difference from U2D30_s0 mixes target form with dose. Detected by the mechanism prediction (section 2.1); the next step is the optimizer census, not a reading of the target form.
* **The orthogonal pin is the wrong physics.** A real offset of acceleration moves ego speed as well as gap; u absorbs only the part of that correlated with Δg in real data. If the vector term drives the speed readout off, bar 2's speed cells fail and the two-regressor target is next (section 5). A pass with speed cells close to WORSE-THAN-COPY on both seeds is reported as a weak pass, in those words.
* **A4 reads something the vector target does not control.** If both own probes reach target and A4 still reads over its band, section 1's hypothesis is wrong; the A4 reader direction differs from every training direction here, and fitting a training target on A4's own readers would tune on the scorer (refused, traps catalogue). The dose row then applies.
* **The replicate pair is not a clean seed pair.** C0R0b_s0 was trained by the ADD157 chain on `tree_a157`; V2Tb_s0 runs on `tree_a184`. The identity control (section 6) makes the trainers bit-equal at the default; a selfcheck difference between C0R0b_s0's banked `selfcheck.json` and a W 0 render on tree_a184 at seed 100 would make the seed-100 pair a tree comparison, and the card-level reading would fall back to the per-arm names.
* **Fine-tune seed 100 is not independent of seed 0 in the way the rule assumes.** Both start from the same RH_s0 weights; the replicate varies data order and offsets, not the base. Base variance is read only by the RH_s1 / RH_s2 note.
* **Bar 2's k15 cell is itself seed-noisy.** If C0R0b_s0 reads WORSE-THAN-COPY at L2 k15 `lead_gap`, ADD182's bar-2 failure is at the scale of fine-tune-seed variance, and the committed lever that raised this card was fired by noise. That reading is reported first in the result; it does not change the names above.

## 9. Open questions for the coordinator before freeze

* Q1: the GPU line to ask the PI: 2,600 GPU-s (two runs, one smoke, contention margin) proposed.
* Q2: ε = 1e-6 m in the norm. Smaller is closer to the exact norm; the identity tests hold for either.
* Q3: if the build's C-1 ρ is within [0.8, 1.25], does the coordinator keep W_V = 5.55723e-06 / ρ (proposed) or round to U2D30's W exactly (simpler argv diff, card control unchanged)? Proposed: keep the measured ρ.

## Coordinator note before freeze (MEASURED 2026-12-10, A3 L2 k15 lead_gap, copy − imagined [interval])
The bar-2 failure that raised this card is not at seed-noise scale. None of the four banked control runs is separated worse than copy on the cell:
* C0R0_s0: −15.9 [−85.9, +47.4]
* C0R0b_s0 (seed 100): +13.2 [−84.7, +105.1]
* C0R0_s1: −21.8 [−77.3, +33.6]
* C0R0_s2: +42.3 [−7.4, +93.1]

U2D30_s0 reads −81.4 [−156.0, −12.9], below all four control point values. Files: `C:/Users/Admin/v8proof_reads_a157/anticopy/A157_{C0R0_s0,C0R0b_s0,C0R0_s1}/imag/RESULT_IMAG_s*.json`, `v8proof_reads_a179/anticopy/A179_C0R0_s2/imag/`, `v8proof_reads_a182/anticopy/A182_U2D30_s0/imag/RESULT_IMAG_s9039.json`.
