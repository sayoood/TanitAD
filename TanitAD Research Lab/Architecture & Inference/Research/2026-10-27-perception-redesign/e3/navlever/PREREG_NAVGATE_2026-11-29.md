# PRE-REGISTRATION: the planner route-following lever, stage B (inference-only route-bonus sweep on D1)

**MM 4a3d05, 2026-11-29 ~19:30Z.** Written BEFORE any stage-B data exists. Register row: `H-R9-NAVGATE-1` in `Project Steering/GOALS_AND_CLAIMS.md`.

## 1. Why this exists

The D1 early read (`../d1read/`, verdict CONTINUE, commits bbfb3f93 + 8f0f5b81) found that D1's planner follows the true route command less than K2's:

* Plan compliance was 0.633 / 0.626 for D1 against 0.696 / 0.682 for K2. That is separated WORSE at both inference seeds: −0.0630 [−0.1115, −0.0166] and −0.0556 [−0.0978, −0.0175] (T1, paired, n 270).
* That is a STRATEGIC report-only row. Rule Zero asks for the next lever and its result, not the refutation alone.

## 2. Stage A: what is already MEASURED (0 GPU, from banked artifacts)

### A1. The learned route-bonus weight did NOT shrink

* The bonus is `core.decoder.navc_gate`. It is a zero-init scalar times a 0/1 "the candidate turns the commanded way by at least τ" prior, added to the selection score. The code is `stack/tanitad/refs/refc.py:3887-3893` @ 9b71d987, from `--graft-nav-compliance`.
* It is read straight from the checkpoints with `code/read_gates.py`, a torch-free zip reader run on Thor CPU. The output is `raw/gates_1129.txt`, sha256 `f1ee4b63…`.

| checkpoint | `navc_gate` | `goal_gate` |
|---|---|---|
| refcv8 final EMA (`refcv8-r101-s0/model_ema.pt`, E3's warm start) | 0.1496 | 0.2939 |
| K2 = E2 K2DC02 EMA, step 6,000 | 0.1468 | 0.2790 |
| E3 EMA, step 5,000 | 0.1486 | 0.2836 |
| E3 EMA, step 30,000 | 0.1889 | 0.2693 |
| D1 EMA, step 36,000 | 0.1834 | 0.2811 |

⇒ **"The selector stopped weighting compliance" is REFUTED.** The gate grew by about 25 % from K2 to D1.

### A2. Where the 6-point loss sits

The source is the banked `../d1read/result/strategic/navcomp_*.json`, read by `code/decompose.py` into `raw/decompose_1129.txt`.

| arm · seed | a compliant reachable candidate exists (fan coverage) | compliant candidates, mean of 149 | selected ANCHOR complies | emitted PLAN complies | deferred windows: plan HOLDS |
|---|---|---|---|---|---|
| D1 · s0 | **1.000** (n 270, 22 ep) | 67.8 | 0.676 (n 213) | 0.633 (n 270) | 0.715 (n 123) |
| K2 · s0 | **1.000** | 64.7 | 0.668 (n 232) | 0.696 | 0.650 |
| D1 · s1 | **1.000** | 67.5 | 0.657 (n 251) | 0.626 | 0.699 |
| K2 · s1 | **1.000** | 64.4 | 0.690 (n 261) | 0.682 | 0.675 |

Three readings:

1. **Coverage is not the limit.** Every informative window offers a compliant reachable candidate, about 65 of 149.
2. **Selection leaves 31–34 points of headroom in BOTH arms.** The selected anchor complies on only 0.66–0.69 of those windows. This is the largest lever in the table.
3. **The D1-specific loss is in refinement, not selection.**
   * The step is anchor → emitted plan, i.e. the DDIM refinement. It moves compliance by −0.043 / −0.032 for D1 and +0.028 / −0.008 for K2.
   * Caveat: the anchor readout excludes non-finite partition windows (n 213–261), so the anchor and plan columns are not on identical windows. This split is INDICATIVE, not paired.

D1 also **holds straight more** on deferred windows, where the commanded turn lies beyond the 6 s plan (0.715 / 0.699 vs 0.650 / 0.675). D1 is a more conservative turner overall, not one that follows the command less in every respect.

### A3. A threshold mismatch

* The bonus uses τ = 0.1806 rad (10.35°): the TRAIN-split derivation, `--nav-compliance-tau-rad`.
* The metric uses τ = 0.3185 rad (18.25°): Youden-J on the evaluated windows' GT.
* So a candidate that turns between 10.35° and 18.25° the commanded way earns the bonus and still fails the metric.

## 3. Stage B: the experiment

### Question

Does a larger route-bonus weight at inference recover route-following without costing the other families?

This is the selection lever: reading 2, the largest headroom.

### Arms

* The D1 EMA weights at step 36,000, with ONLY `core.decoder.navc_gate` overwritten in a copy of the checkpoint. Every other tensor is byte-identical, and that is checked.
* Same DEV windows, same labels (sha256 `2c6abfe3370fcad5`), same dump code. Inference seeds 0 and 1.

| arm | `navc_gate` | role |
|---|---|---|
| **GL** | 0.183394 (learned) | the paired BASE. Re-dumped on the stage-B rig; never the banked Thor dump, because cross-rig bit identity is not assumed |
| **G0** | 0.0 | deliberate regression: anchor compliance must DROP vs GL (point, both seeds), or the gate is inert at this scale and the sweep reads nothing |
| **G1** | 1.0 | |
| **G3** | 3.0 | |
| **G10** | 10.0 | near-forced compliance among reachable candidates |

### Bars (committed now; each arm vs GL, paired episode-cluster bootstrap on windows informative for both, DEV, T1, both inference seeds)

* **P (primary)**: plan compliance with the TRUE command must rise by **Δ ≥ +0.040** and be separated, at BOTH seeds.
  * That recovers about two thirds of the 6-point D1 − K2 gap.
  * It must also exceed GL's own seed-to-seed spread, |s0 − s1| on plan compliance. That spread is the inference replicate floor.
* **M (mechanism)**: plan `paired_true_minus_flipped` must rise vs GL at both seeds (point). A gain that does not follow the command is a turn bias, not route-following.
* **C (controls, structural; a violation voids the run and proves nothing about the lever)**:
  * **C1.** The bonus term is identically zero when nav is absent (`nav_cmd_sel` None), so the selected index `sel_idx_nav_zero` must be IDENTICAL to GL's on every window.
  * **C2.** The predicate is zero on follow/straight windows, so `sel_idx_nav_true` must be IDENTICAL to GL's on every `follow` window.
  * For C1 and C2, the emitted plans' max |Δ| is reported beside the index check. If the sampler's noise couples rows, the plans may differ while the selection does not; that is reported, not voided.
  * **C3.** REF − REF = 0.0 in the tool.
* **G (guards, an arm that fails any guard is REJECTED even if P passes)**:
  * **G-a.** Deferred-window hold rate (`consistency_deferred.plan_holds`, nav_true) ≥ GL − 0.05 (point) at both seeds. The bonus applies whenever the command is left/right, so turning EARLY on a far turn is its specific risk.
  * **G-b.** LATERAL and TACTICAL family rows: none separated worse at both seeds.
  * **G-c.** S6c-DEV sidewalk rate ≤ GL + 0.010 (point) at both seeds, **if** the stage-B rig can roll S6c.
    * If it cannot, G-c is NOT-COMPUTED, with the reason, and the arm is at most PROVISIONAL until the E3 read rolls it.
  * Perception (map, boxes) is downstream-invariant by construction: selection does not feed the perception heads. It is stated, not run.

### Selection rule and what each outcome commits to

* **PASS.** The SMALLEST gate in {1, 3, 10} that passes P, M, C and G becomes g\*.
  * At E3's final read, `E3 + navgate(g*)` is read as an ADDITIONAL inference arm beside E3, on the E3 read's own windows and families.
  * E3's own verdict is unchanged, and g\* is not re-tuned on E3.
  * A training follow-up (a compliance-aware selection loss, so the model learns the weight it needs) is drafted then.
* **FAIL-P** (no gate reaches +0.040 at both seeds). The selection lever is refuted at inference. Next is stage C, the refinement lever (reading 3):
  * a training change on the DDIM refiner (anchor adherence, or a nav-contrastive denoising margin);
  * ⛔ a branch run needs a PI go (compute).
* **FAIL-G-a** (P passes, early turns). Next is stage B2: a distance-aware bonus, applied only when the nav arguments say the turn is within the plan horizon. That is a small code change behind a new flag, launch-gated.
* **FAIL-C0** (G0 is not below GL). The gate is inert at the learned scale. Report it and go to stage C.

### Admissibility

* The bonus is computed from the nav command, an inference INPUT (PI, standing ruling), and from the candidates' geometry.
* It carries no situation-classifier output and no label. The binding rule of 2026-08-03 holds.

### Evidence class, tier, caveats

* Every stage-B number is T1 (self-action open loop, one forward at the window origin for the plan readouts) on DEV only. HOLD is not read.
* D1 is ONE training run (H-ESTIM-SEED-1). Stage B varies only inference on fixed weights, so the variances it answers are episodes and the inference seed.
* D1 is a monitor. A g\* found on it is a hypothesis about E3, confirmed only at E3's read.

## 4. Files

* `code/read_gates.py`: reads small tensors from a torch zip checkpoint without torch.
* `code/decompose.py`: the A2 table from the banked navcomp JSONs.
* `raw/gates_1129.txt`, sha256 `f1ee4b63eaef180e32d46d22ae517cb099953b75b1ac2ecb93c47d41efee62d1`.
* `raw/decompose_1129.txt`, sha256 `c2d42f6216ffff6aa590fab9b655c5f8a560202851a225e57ed22d23de3b7b66`.
* The navcomp inputs are at `../d1read/result/strategic/`, banked 8f0f5b81. Their sha256: D1_s0 `07f1ed78…`, K2_s0 `a3a649fd…`, D1_s1 `f041fd87…`, K2_s1 `87c5462f…`.
