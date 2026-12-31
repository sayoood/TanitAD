# PREREG ADD185 (FROZEN 2026-12-12) — ACTCONS-V2D: the ADD184 vector-target term at W_V × 3, two fine-tune seeds

**Status: FROZEN 2026-12-12 by the coordinator, before any pod GPU step of this card.** PI go, 2026-12-12: "Both, ADD183 first" (answering "Grant ADD183 6,500 GPU-s and ADD185 2,600 GPU-s?"). Answers to section 9: **Q1** the line is 2,600 GPU-s. **Q2** the smoke stays. **Q3** the STILL-SHORT threshold stays 0.10.

**Three rows added at freeze, before any data.** The section 5 table left three reachable outcomes without a name. They are read after every drafted row, so no drafted row changes:

| card name | condition | committed next lever |
|---|---|---|
| `ACTCONS-V2D-OVER-LEVEL` | s / c* > 1.5 on V2D_s0 and bar 2 fails | the level is judged in band, so the dose comes down first: W_V × √3 = 8.37083e-06, same shape, own note |
| `ACTCONS-V2D-LOW-LEVEL` | s / c* < 0.5 on V2D_s0 (any sign) and bar 2 fails | the level is lost before the response reaches the band: the FAIL-LEVEL row's lever for the failing cell, own card; no higher dose |
| `ACTCONS-V2D-UNRESOLVED` | s / c* ∈ [0.5, 1.5] on V2D_s0 with a lower bound ≤ 0, bar 2 kept | third fine-tune seed (200) of the arm, own note, before any dose or form change |

**Build (MEASURED, zero GPU):** the tree is ADD184's `tree_a184`, reused unchanged, so its paired G-SUITE of 2026-12-10 (0 failures only on that tree) stands. `a185_chain.py` a8849b56…, `PROBES_ADD185.json` 30c9775b…, `card_a185.py` 227d0264…, `assemble_a185.py` b25282ff…. Chain tests 11 pass, reads tests 26 pass, including an enumeration in which no reachable bar state stays unnamed. V2D_s0's argv differs from V2T_s0's in `--w-act-cons` and the run dir only. Build decisions adopted: STILL-SHORT reads the seed-0 shift, an equal last-sixth along-β residual counts as "not below", and an unread input names the card PENDING. Pseudo seeds 9042 / 9043 re-grepped at freeze: in no other card.

Raised by: card ADD184 (`PREREG_V8F_PROOF_ADD184.md`), card name **ACTCONS-V2-WRONG-SIGN** (`C:/Users/Admin/v8proof_reads_a184/RESULT_A184.json`), whose committed consequence (*"read the ‖r_⊥‖ / resid split of the train log and both own probes first; the build is re-checked before any arm"*) was executed in `F:/TanitAD-scratch/v8proof/a184/DIAG_WRONGSIGN_A184.md`. That diagnosis finds the build correct on real data and the arm **under-dosed along β**: the vector gradient's along-β part is the scalar's × |par|/‖r‖ (0.557 at RH_s0, 0.441 at V2T_s0's end state), and V2T_s0's scalar-direction dose was ≈ 0.60 × U2D30_s0's (ESTIMATED from step-0 `predictors.1` gradients). Its lever is the ADD184 row FAIL-RESPONSE-LOW's committed dose step, W_V × 3, which the evidence selects over the row WRONG-SIGN's literal reading (section 1).

## 0. Object, tier, variance, rules that bind every arm (as ADD184 section 0)

* Base: stage B RH_s0 only (`rhacc10k/inputs/RH_s0/ckpt_last.pt`, sha256 351bb5f2…). Recipe: ADD184 V2T_s0's argv (`a184/code/dry/V2T_s0.argv.json`) with `--w-act-cons` changed and nothing else. 3,000 steps, batch 64, lr 1e-4, warmup 100, `--detach-upper --fit-join`, R0, level 2, `--act-cons-target vector`, probe `PROBE180_U2_RH_s0.pt` (sha 03c9abe3…).
* ⛔ DAgger OFF in every arm (`--dagger-p 0`, no bank flags).
* Inference unchanged and vision only (the term is training only; β is a training-time tensor read from a file; the lead label enters only the training validity mask). No goal input; the goal / situation disjointness rule is not touched.
* Tier: **T0** for A3 / A4 (world-model diagnostics, never driving performance); **T1-kin/hb0.2** for the four families, all read in full (PI ruling 11-16).
* Variance, named per question. Episode draw: clip-cluster bootstrap (A3/A4), paired episode-cluster bootstrap B 2,000 (families). Training run: the seed-100 arm against C0R0b_s0 (H-ESTIM-SEED-1). Inference: deterministic (ADD155).
* Trainer: `tree_a184` unchanged (pod copy `/workspace/v8proof/a184/tree_a184`, 873 files = `code/expected_tree.json`). No code change in this card.

## 1. Facts this card rests on (MEASURED unless marked)

* **ADD184** (T0 A4 L2 k5 lead-gap slope, `RESULT_A184.json`): V2T_s0 **−0.189 [−0.262, −0.114]**, V2Tb_s0 **−0.304 [−0.393, −0.216]**; shifts over the own-seed control **+0.777 / +0.919** (bar 4 floor 0.257); bar 2 kept on both seeds; one single-seed cost (V2T `ade_tac_m` D +0.0197 [+0.0005, +0.041], inside the floor pair's |D| 0.0395); no replicated cost. Controls all pass. Mechanism prediction met (`predictors.1` sqrt(v) ratio 1.036 / 1.037, predicted 1.042).
* **The response moved the right way and stopped short.** The controls start at C0R0_s0 **−0.966** and C0R0b_s0 **−1.223** (= −0.304 − 0.919, derived). U2D30_s0 (scalar, W 5.55723e-06) reached +0.119 with a shift of **+1.085**. V2T's shift is **0.716** of U2D30's.
* **Own u-probe moves in lockstep with A4.** U-probe (target +1): C0R0_s0 −5.776, C0R0b_s0 **−6.474 [−7.396, −5.625]** (measured by the diagnosis, `a184/diag/own_c0r0b.json`; the same run reproduces U2D30_s0's −1.015 exactly), U2D30_s0 −1.015, V2T_s0 −2.373, V2Tb_s0 −2.768. U-shifts +4.761 / +3.403 / +3.707; A4-shift ÷ u-shift = **0.228 / 0.228 / 0.248** for U2D30 / V2T / V2Tb (derived). ⇒ the two readers do not disagree: the vector arms made the same move as U2D30, smaller.
* **Build re-check on real data** (`a184/diag/DIAG184.json`, sha fce7fe6a…, six checkpoints × six seed-0 training batches through the pod `tree_a184`): the scalar and vector paths roll out bit-identical tensors (max abs 0.0); along-β residual par = the scalar residual to ≤ 2.0e-05 m with **100 %** sign agreement; the gradient on z_off projected on β̂ agrees in sign **100 %**. No sign or convention defect.
* **The along-β dose is a fraction of the matched RMS dose.** ρ matched the vector term's total gradient RMS on `predictors.1` to the scalar's (ρ 1.1499). Per pair the vector gradient's β̂-component is the scalar's × |par|/‖r‖_β: mean 0.557 (RH_s0), 0.441 (V2T_s0), 0.259 (U2D30_s0) (MEASURED, DIAG184.json). Projected on the scalar gradient on `predictors.1`, per unit weight: κ 0.685 at RH_s0 (along-β part 0.504), 0.588 at U2D30_s0's state (along-β part 0.302). The own u-probe equals the training-batch along-β slope within 0.07 on five checkpoints (encoder drift not supported).
* **The scalar dose curve** (ADD182 `dose_curve`, A4 L2 k5, seed 0): W/30 +0.119, W/10 +0.314, W/3 +0.391, 0.77 W +0.399, W +0.508 (W = 1.66717e-04). Below W/30 only the vector arms exist.
* **W_V × 3 × ρ = 1.66717e-05 = U2D10_s0's W exactly** (derived: 4.8329e-06 × 3 × 1.14988). U2D10_s0 is therefore the RMS-matched scalar twin of this card's arm: s / c* **1.854** (`-FAIL-COST-OVER`), `predictors.1` sqrt(v) ratio **1.367**.

## 2. The lever (training only): the vector-target weight, W_V → 3 W_V

ONE lever against ADD184's V2T_s0 / V2Tb_s0: `--w-act-cons` **1.44987e-05** (= 4.8329e-06 × 3, the step ADD182 took from W/30 to W/10 and the step ADD184's FAIL-RESPONSE-LOW row commits). Target form, probe, reach set, offsets, starts, reads, level, tree: unchanged.

**Mechanism prediction (beside, committed now, decides no name).** `predictors.1` sqrt(v) RMS ratio to the own-seed control at step 3,000 = sqrt(1 + (52,700 × 1.66717e-05)²) = **1.33 within ±25 %** on both arms (U2D10_s0 measured 1.367 at the same ρ-matched dose). Train-log split: paired on the seed-0 batches (same data order and offsets as V2T_s0), the last-sixth mean `act_cons_par` lies **below V2T_s0's 3.10** and the last-sixth `act_cons_perp` **below V2T_s0's 6.97**. A miss on the first says the optimizer account does not carry to 3 W_V; a miss on the second says the extra dose did not reach the along-β residual, and the dose is not the lever (section 5, row STILL-SHORT).

**Response prediction (ESTIMATED, beside, decides no name):** scalar-direction dose at 3 W_V ≈ 0.8–1.8 × U2D30_s0's (3 × W_V × κ with κ 0.30–0.68 over the measured states, ÷ 5.55723e-06). On the scalar dose curve that is an A4 L2 k5 shift of ~1.0–1.2 at seed 0 ⇒ s ≈ +0.03 to +0.23, s / c* ≈ 0.2–1.4; at seed 100 (V2Tb / V2T shift ratio 1.18) shift ~1.2–1.4 ⇒ s ≈ −0.04 to +0.19. The prediction straddles bar 1's lower edge; both outcomes are named in section 5.

## 3. Arms (3,000-step fine-tunes from RH_s0)

| arm | target / W / level | fine-tune seed | read pseudo seed | status |
|---|---|---|---|---|
| C0R0_s0 (control, seed 0) | none | 0 | s9019 | REUSED (ADD157) |
| C0R0b_s0 (control, seed 100; floor pair) | none | 100 | s9027 | REUSED (ADD157) |
| NEG3_s0 (bar 5) | PROBE179_RH_s0_N3, W 0.0003 | — | s9030 | REUSED (ADD179) |
| V2T_s0 / V2Tb_s0 (the W_V arms) | vector, 4.8329e-06 | 0 / 100 | 9040 / 9041 | REUSED (ADD184), beside |
| U2D10_s0 (scalar at the same ρ-matched dose) | scalar, 1.66717e-05 | 0 | (ADD182) | REUSED (ADD182), beside |
| **V2D_s0 (the named arm)** | **vector, 1.44987e-05, level 2** | **0** | **9042** | NEW |
| **V2Db_s0 (its seed replicate)** | **vector, 1.44987e-05, level 2** | **100** | **9043** | NEW |

V2D_s0's argv = V2T_s0's argv with `--w-act-cons 1.44987e-05` and its run dir; V2Db_s0's = V2D_s0's with `--seed 100` and its run dir. Pseudo seeds 9042 / 9043: grep 2026-12-11 finds neither in any `PREREG_V8F_PROOF_ADD*.md` or `DRAFT_PREREG_*.md` under v8proof; re-grep at freeze.

## 4. Compute

| item | where | estimate |
|---|---|---|
| render (dry render from ADD184's `a184_chain.py` by one counted replacement of W and the arm names), CPU selfcheck per arm | pod CPU | no GPU |
| launch_gate / selfcheck PASS binding per arm (tree unchanged; G-DVB reads W) | dev box + pod CPU | no GPU |
| pod: smoke of V2D_s0 (60 steps) | pod GPU | ~260 GPU-s (ADD184 MEASURED 260 s, `run_a184/GPU_LEDGER.json`) |
| pod: V2D_s0, V2Db_s0, 3,000 steps each | pod GPU | **~1,000 / ~900 GPU-s** (ADD184 MEASURED 1,000 / 900 s, same tree, same argv shape) |
| **pod total** | | **~2,160 GPU-s ESTIMATED**; line to ask: **2,600 GPU-s** (as ADD184) |
| box 2: T1-kin/hb0.2 rollouts, two arms | box 2 | as ADD184 |
| dev box: A3/A4 extraction (eval-141), ceilings, own-probe reads, `adam_sat` | dev-box CPU | as ADD184 |

Chain under `flock /workspace/locks/gpu.lock`, yields to `PRIORITY_refcv9`, posted in `SHARING.md`. **STOP** if realised + projected exceeds the PI's line.

## 5. Reads, bars and names (both outcomes committed now)

**Reads, pairs, per-arm bars 1–5:** exactly ADD184 section 5 (frozen readers, cell L2 k5, c* from each arm's own extraction, pairs V2D_s0 − C0R0_s0 and V2Db_s0 − C0R0b_s0, floor 0.257, NEG3 bar 5). Per-arm names `ACTCONS-V2D-PASS`, else `-INVALID`, `-FAIL-COST`, `-FAIL-LEVEL`, `-FAIL-RESPONSE`, first failing in that order; suffix `-WRONG-SIGN` when s < 0, `-OVER` when s / c* > 1.5.

**Stated before any data:** bar 1 is an absolute band, and the seed-100 control starts lower (C0R0b_s0 −1.223 against C0R0_s0 −0.966). V2Db_s0 needs a shift ≥ 1.307 to reach s / c* 0.5 (c* 0.168), V2D_s0 ≥ 1.051. The card names do not change for this; the result reports both shifts beside.

**Card names, first matching** (replicated cost = separated worse in both pairs):

| card name | condition | committed next lever |
|---|---|---|
| `ACTCONS-V2D-INVALID` | any control of section 6 fails on either arm | fix the reader or the build first; no dose moves |
| `ACTCONS-V2D-STILL-SHORT` | shift of V2D_s0 over V2T_s0 on A4 L2 k5 ≤ 0.10, or the train-log last-sixth `act_cons_par` not below V2T_s0's | the dose does not reach the along-β residual: the **split target** (`|par|` at the scalar weight 5.55723e-06 plus `‖r_⊥‖/|β|` at W_V, one term each, code change), own card |
| `ACTCONS-V2D-CARRY` | both arms pass bars 1, 2, 4, 5; no replicated cost; every single-seed cost inside the floor pair's \|D\| | the vector target at 3 W_V is carried: RH_s1 / RH_s2 replication (β and ρ per base), own note |
| `ACTCONS-V2D-FAIL-COST-REPL` | a replicated cost exists | as ADD184's row: reach set without `act_embed`, one arm plus its seed-100 twin, own card |
| `ACTCONS-V2D-FAIL-COST-FLOOR` | no replicated cost, a single-seed cost outside the floor pair's \|D\| | third fine-tune seed (200) of the arm and of C0R0, own note |
| `ACTCONS-V2D-FAIL-LEVEL` | bar 2 fails on either arm with s / c* ∈ [0.5, 1.5] | the orthogonal pin does not keep the level at the dose that sets the response. `speed` cell → two-regressor target; `lead_gap` at L2 k15 only → the vector target on the R1 rollout recipe (`--wm-rollout-k 10 7 3`), own card (ADD184's row) |
| `ACTCONS-V2D-LOW` | bar 1 fails on V2D_s0 with s / c* < 0.5 (any sign), shift over V2T_s0 > 0.10, bar 2 kept | dose W_V × 9 (one more ×3 step), one arm plus its seed-100 twin, own note |
| `ACTCONS-V2D-OVER` | s / c* > 1.5 on V2D_s0, bar 2 kept | dose W_V × √3 = 8.37083e-06, same shape, own note |
| `ACTCONS-V2D-UNREPLICATED` | V2D_s0 passes bars 1, 2, 4, 5 and V2Db_s0 fails bar 1, 2 or 4 | third seed (200) of the arm, own note, before any dose or form change; if V2Db_s0 fails bar 1 only with its shift ≥ V2D_s0's, the result says so first (the seed-100 baseline, above) |

A `CARRY` is single-base and stays PENDING until the RH_s1 / RH_s2 note reads.

**Beside (decide no name, reported in full):** the mechanism prediction (section 2); the train-log split, first and last sixth, paired against V2T_s0 on the seed-0 batches; V2D_s0 − U2D10_s0 on every A4, A3 and family cell (the target form's own effect at a matched ρ-step: U2D10 read OVER at this step); V2D_s0 − V2T_s0 (the dose's own effect); the co-movement test of ADD184 section 5 (A4 in band AND own u-probe above U2D30_s0's upper bound −0.517); the A3 L2 k15 `lead_gap` copy − imagined of both arms beside C0R0_s0 −15.9, V2T_s0 −38.5 [−99.9, +18.7], U2D30_s0 −81.4 [−156.0, −12.9].

## 6. Controls (each must read its known value; else INVALID)

* **Trainer, every arm (pod selfcheck):** as ADD184 section 6 (SELFCHECK PASS, declared-vs-built incl. `act_cons_target` vector, G-LIVE finite, `levers.dagger_p` 0, step 0 = RH_s0 bit for bit, `n_valid` > 0, reach > 0 on `predictor_L2` / `macro_L2` / `act_embed` and exactly 0.0 elsewhere, all-invalid exactly 0.0, total(W) − total(0) = W × term rtol 1e-4, probe sha / base / form / b, `beta_norm` = 1 / |w| rtol 1e-6, split keys logged) with `levers.w_act_cons` = 1.44987e-05.
* **Tree:** the pod `tree_a184` equals `code/expected_tree.json` (873 files) at render.
* **Card controls:** V2D_s0 and V2Db_s0 argv differ in `--seed` and the run dir only; V2D_s0 and V2T_s0 argv differ in `--w-act-cons` and the run dir only.
* **Reader controls** r1–r3 of ADD156 on both arms; C0R0_s0's c* at L2 k5 reproduces 0.169, C0R0b_s0's 0.170 (ADD184 read).

## 7. Limits

One base (RH_s0); two fine-tune seeds, one alternative seed only (H-ESTIM-SEED-1's 9.5 % per-cell false separation, INHERITED, other rig). The dose prediction rests on a gradient fraction measured on 6 batches and a dose curve with no point below W/30; it decides no name. β is fitted on the base and held while the encoder drifts.

## 8. What would make this card wrong (stated in advance)

* **The along-β fraction falls as the dose rises.** par / ‖r‖ shrinks when the along-β residual is pinned faster than the orthogonal one, so 3 W_V may buy less than 3× along β. Detected by the train-log split (section 2) and named STILL-SHORT, whose lever (the split target) removes the coupling.
* **Bar 2 held at W_V because the response was small, not because of the orthogonal pin.** ADD184's A3 L2 k15 `lead_gap` cell sits between the control and U2D30 (−38.5 against −15.9 and −81.4; that is 0.35 of U2D30's excursion for 0.72 of its A4 shift, a weak sign the pin helps). At 3 W_V that question is answered by bar 2 directly.
* **The seed-100 baseline sets bar 1, not the lever.** Stated in section 5; reported first if it fires.
* **U2D10_s0 is not a clean ρ-twin.** ρ was measured at RH_s0 step 0; the mechanism prediction checks it at step 3,000.

## 9. Open questions for the coordinator before freeze

* Q1: the pod line: 2,600 GPU-s (two runs, one smoke, contention margin). Ask the PI.
* Q2: skip the smoke (tree and code path are ADD184's, which smoked and ran; only W changes) and ask 2,300 GPU-s instead? Proposed: keep the smoke.
* Q3: the STILL-SHORT threshold 0.10 on the A4 shift of V2D_s0 over V2T_s0 (V2T_s0's own interval half-width is 0.074): proposed 0.10; the coordinator may set it from the reader's noise floor before freeze.
