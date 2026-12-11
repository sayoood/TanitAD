# SPEC_REFCV10_S3: the S3 build on Thor only (L8 hierarchy wiring, X-TACK / X-TACO, the R10-H / R10-F arms)

* **For:** the Master Mind (MM 4a3d05). **Brief:** `C:/Users/Admin/s3spec/BRIEF.md` (2026-12-10).
* **Written:** 2026-12-10 by an Architecture & Inference design agent. Read-only: nothing was trained, rolled, launched, committed or pushed.
* **Code tree:** every `file:line` below is at mirror commit **5e83fc5c** (`C:/Users/Admin/tanitad-push`), read from the export `C:/Users/Admin/s3spec/stack/` or by `git show 5e83fc5c:<path>`.
* **Status: SPEC (DRAFT).** Every bar, weight and schedule below is a proposal. The MM seals the S3 card (and the X-TAC card) by sha256 before either produces data.
* **Evidence classes:** MEASURED (ours, artifact path) · PUBLISHED · INHERITED (our doc, not re-verified here) · ESTIMATED · HYPOTHESIS. "From source" means I read the code line in this session; that is a fact about the code, not a measurement of a model.
* **Tiers:** PDMS numbers are NAVSIM v1.1 PDMS x100, T1-family (non-reactive open loop). X-TACO arms inject ground truth at inference and are **T0 diagnostics, never driving performance**.

---

## 0. Summary

1. **The arms.** R10-H and R10-F are both A1X-C's argv + the S2-admitted lever blocks + the L8 build, warm-restarted from A1's step-12,478 `ckpt.pt`, read at EMA 21,837. They differ in ONE flag: `--r10-hier-feed live` vs `const`.
   * In R10-F every hierarchy-to-planner feed is replaced by a sealed, token-independent constant (the train-set marginal). The parameter set, the loss set, the data order and the RNG draws are identical.
   * Cost on Thor (ESTIMATED from MEASURED paces): **~34-36 h per run, ~134-143 Thor-h for 4 runs**. That is about 27 % of the plan's 508 Thor-h. Stopping each run at the read step 21,837 gives ~103-109 h.
   * Order: R10-H s0, then R10-F s0, then the seed-1 pair. A pre-committed stop rule follows the R10-H s0 mechanism check.
2. **Why a perfect tactical output is worth ~0 today.** From source, the tactical layer reaches the plan only in five ways:
   * as **detached posteriors** through **four zero-init selection scalars** that were never trained on a correct posterior;
   * as **extra copies of anchors the fan already holds**;
   * as a **3x6 class space** that cannot localise the within-class choice where A1's fan headroom sits (EP/TTC);
   * as a **goal consumed only at the 2 s operative slot**;
   * with **the strategic layer off**.

   L8 changes each of these (§2.0, §2.7).
3. **L8 = five items:**
   * (A) a scene-reading **tactical goal point at 4.0 s** that conditions every candidate's decoding and adds a selection term, trained with scheduled GT-goal teacher forcing;
   * (B) **maneuver-posterior teacher forcing**;
   * (C) the **strategic layer re-enabled into the tactical layer only**;
   * (D) the **`--r10-hier-feed const` switch** that makes R10-F;
   * (E) **leak tests**.

   Each item comes with its insertion points, flags, G-DVB entry, loss, warm-restart rule, mutation tests and loader replay.
4. **X-TACK / X-TACO.** These run as a kit wrapping the unedited R8_LEGAL bridge, in the pattern of `gate_knockout.py` and `fan_dump.py`.
   * Arms: OWN / SELF / K-CUT / K-SHUF / O-SHARP / O-HYP / O-GOAL2 / O-ALL, on A1 EMA-12,478, the 2,089-token sample, both inference seeds.
   * Cost: **~2.1 A5000 GPU-h + ~8.8 CPU-h scoring** (ESTIMATED). Both outcomes are committed below.
5. **Ten work packages.**
   * Six run in parallel and touch new files only.
   * Four are sequential, each owning one shared core file set.
   * Each is ≤ 1 day, with its own tests and a RED arm.

---

## 1. The S3 arms on Thor at warm-restart scale

### 1.1 The common base (both arms)

| component | definition | source |
|---|---|---|
| base argv | `stack/ops/runs.d/nt-a1x-cont-s0.argv.json` (A1X-C), every token unchanged except `--out` and the instrument lines below | from source |
| warm restart | A1's step-12,478 `ckpt.pt` staged into `--out` and resumed, as for A1X-C and every S2 arm | INHERITED (registry §21 "Init"; `nt-r10wps-s0.argv.json` note) |
| admitted levers | each lever the S2 reads admit is appended **verbatim** from its S2 argv (§1.2). Which levers are admitted is decided by the S2 reads, not here | brief |
| L8 block | the flags of §2 (identical in both arms except `--r10-hier-feed`) | §2 |
| read | EMA 21,837 = A1X-C's sealed read step, A1's pinned reader, paired log-cluster bootstrap (136 logs) + drive-cluster, both inference seeds, four families | INHERITED (GOALS `D-R10READ-KIT-1` rulings D1-D6) |
| launch | a launch-gate PASS token under new profiles `r10s3-h` / `r10s3-f` (WP9) | CLAUDE.md launch-gate rule |

**State of the S2 levers at this tip** (all INHERITED from the register and registry; none re-measured here):

| lever | status |
|---|---|
| R10-SCR | read **ADVERSE**, −2.18 PDMS, EP −7.6 (GOALS `D-R10SCR-READ-1`). Its attribution read is sealed and waits on a go (`D-R10SCR-ATTR-PREREG-1`). |
| R10-BEV | **STOPPED** at 19,901 with INVALID-DOSE projected (`D-R10BEV-STOP-1`). Relaunch queued. |
| R10-WPS | **TRAINING** since 2026-12-10T13:04:26Z (registry §24). |
| P3 `--wp-index` | prereg **unsealed** (`launch_gate.py` `_P3W_PREREG_BLOB = None`). |

### 1.2 Composition rule for the admitted levers

1. **Append each admitted lever's flag block exactly as its S2 profile requires it.** Template: the R10-WPS block, 9 flags (`nt-r10wps-s0.argv.json`; `launch_gate.py:1333-1399`).
2. **Instrument lines are UNIONED, not overwritten.**
   * `--grad-share-terms` = `tac_v6,map_hires` + each admitted lever's term + `r10_tgp`.
     * `r10_str` is omitted on purpose: its head reads detached features, so its trunk share is exactly 0. The gate records it as an exact-zero control instead (§2.3).
   * `--grad-share-at` = the union of the lever schedules.
3. **The trainer must stop refusing more than one head set per launch.** Today it does, at `stack/scripts/refc_v3_train.py:11483-11488`:
   > "[r10] --r10-wps is a separate arm from R10-SCR / R10-BEV: launch ONE (the warm restart admits one head set)"

   It refuses `--wp-index on` beside any R10 lever the same way. Each S2 gate profile also forbids the other levers (`forbidden_levers`, e.g. `launch_gate.py:1394-1397`). S3 replaces both with **one union warm-restart exemption** (WP5, WP8) and **one profile that names the admitted set** (WP9).
4. ⚠ **Dosed levers do not compose by default.**
   * R10-WPS runs the P4 dose controller on `r10_wps` (band 0.05-0.15, initial w 93.4; `launch_gate.py:1354`, `:1363`).
   * R10-BEV runs its own share controller (`--r10-bev-share-target 0.10`).
   * Each dose was calibrated **alone** on A1's checkpoint. Two controllers acting on one trunk change each other's measured share. R10-BEV's alone-calibrated dose already read 0.33 against a band of [0.05, 0.15] (INHERITED, `D-R10BEV-STOP-1`).
   * ⇒ **MM question Q6.**

### 1.3 R10-H (hierarchy ON): the argv delta from the composed base

```
--out /home/nvidia/r8ns/nt/runs/nt-r10s3h-s0
<admitted lever blocks, verbatim>
--r10-tgp --w-r10-tgp 0.5 --r10-tgp-t 4.0 --r10-tgp-tf 1.0,0.5 --r10-tgp-drop 0.1      # L8-A (sec. 2.1)
--r10-man-tf 0.5,0.25                                                                   # L8-B (sec. 2.2)
--r10-strategic-tac --w-r10-str 0.1 --r10-str-labels <path> --r10-str-labels-md5 <md5>  # L8-C (sec. 2.3)
--r10-hier-feed live                                                                    # L8-D (sec. 2.4): THE arm flag
[--stop-at-step 21837]                                                                  # sec. 1.5, MM question Q3
```

`--no-strategic` **stays** in the argv on purpose. It keeps the strategic context out of the operative decoder:
* `ctx_dec = None`, `stack/tanitad/refs/refc.py:5218`;
* `route_prior = None`, `refc.py:5111-5113`.

The new `--r10-strategic-tac` re-opens only the strategic→tactical edge (§2.3). This also keeps the bridge premise `strategic_off` true (`refcv8_bridge.py:283`), so the banked bridge rolls S3 checkpoints unchanged.

**Weights** (proposals; each L8 head reads DETACHED features, so a weight scales only its own head's learning and moves no trunk share; §2.1 and §2.3):
* `--w-r10-tgp 0.5` follows `GOAL_TAC_WEIGHT = 0.5` (`refc_v3_train.py:252`).
* `--w-r10-str 0.1` follows `GOAL_STR_WEIGHT = ROUTE_WEIGHT` (`refc_v3_train.py:255`). `ROUTE_WEIGHT = 0.1` is imported from `stack/scripts/refc_train.py:79` (`refc_v3_train.py:77-79`, from source).

### 1.4 R10-F (hierarchy OFF): exactly how it differs, and why it is a fair OFF arm

**The argv.** R10-F = R10-H's argv with exactly these changes:

```
--out /home/nvidia/r8ns/nt/runs/nt-r10s3f-s0
--r10-hier-feed const --r10-hier-const <table.json> --r10-hier-const-md5 <md5>
```

**What `const` does.** Every hierarchy-to-planner feed is replaced, at its consumer, by a token-independent constant from a sealed table. The table holds the train-set marginals, built by `build_r10_hier_const.py` (WP3) from the same label releases A1 trains on.

| # | path (A1's existing wiring unless marked L8) | where it enters the plan (from source) | R10-F constant |
|---|---|---|---|
| F1 | tac8 anchor prior | `refc_v3.py:2057-2063` → `refc.py:3607-3618` | marginal log-probabilities over the 8 v7 lat / 8 lon classes |
| F2 | behaviour selection term | `refc_v3.py:2064-2065` → `refc.py:3870-3877` | `tac_behaviour_gate_v6`(marginal valid-behaviour frequencies [22]); the 5 situation columns stay structurally dead |
| F3 | refcv8 posterior + constraints → allocation, phi, factorised selection, sub-score heads | `refc_v3.py:2037-2041` → `refc.py:2541-2652`, `3894-3917` | marginal `logp_lat3` / `logp_lon6` (floored at `LOGP_FLOOR`, `refcv8_conditioning.py:87`); per-query median constraints [8, 2] |
| F3t | refcv8 GT-hypothesis allocation floor in training (`force_hyp`) | `refc_v3.py:2047-2055`, `refc.py:2567-2576` | **not applied**; the teacher coin is still DRAWN (common random numbers) |
| F4 | E7 `target_latent` FiLM on the decoder condition | `refc_v3.py:1866-1867` → `refc.py:3483-3484` | `tac_latent_proj(0)`: a constant vector |
| F5 | E9 goal selection at the 2 s slot | `refc_v3.py:2678-2742` | the marginal mean 2 s goal (x, y) |
| F6 (L8) | tactical goal point → per-candidate modulation + selection | §2.1 | the **no-goal row** (valid 0, values 0), which R10-H also sees on `--r10-tgp-drop` rows |
| F7 (L8) | maneuver teacher forcing | §2.2 | the coin is drawn and not applied: the planner sees F3's constant |
| — | strategic → tactical (L8-C) | §2.3 | unchanged: it shapes only the tactical heads, whose outputs never reach R10-F's plan |

**Why this is a fair OFF arm:**
1. **Identical parameter set and init.** Every module is BUILT in both arms by the same flags in the same order. `param_breakdown_v3` (`refc_v3.py:2985`) must read equal, and the gate pins it (WP9). The L8 modules draw their init from a dedicated stream inside a forked RNG, the refcv8 rule at `refc_v3.py:2093-2100`. ⇒ "parameter count matched by constant inputs" holds by construction.
2. **Identical loss set.** The tactical decoder, `g_tac` (E8), the TGP head and the strategic head train on their own labels in BOTH arms. The planner feeds are DETACHED in both:
   * `refc_v3.py:2021-2022`, `2039-2040`;
   * `refcv6_tactical.py:753-785`;
   * `refcv8_conditioning.py:341`.

   So the planner loss never reaches a tactical head in either arm. ⇒ The tactical layer learns the same thing in H and F up to trunk drift, and **the only causal difference is whether its outputs reach the plan.**
3. **Identical data order and random draws.** Same seed, same `ResumableEpochSampler` position, and the teacher-forcing coins are drawn in both arms (F3t, F7). A WP8 test asserts the RNG states after N tiny-build steps are equal across H and F.
4. **In-distribution constants, not zeros.** The marginal is what a flat planner with a learned class/goal prior would see. R10-F is therefore "the best flat planner of the same capacity", not a crippled one. ESTIMATED reading: a zero row would be OOD for weights trained on live posteriors.
5. **The cut is proven, not declared.** In `const` mode the plan must be bit-identical under any intervention on the tactical heads (§2.4, test D-1); a live-feed mutation must turn that RED.

**What R10-F cannot answer (disclosed with the verdict):**
* (a) **Whether the hierarchy's auxiliary SUPERVISION helps** the shared trunk. R10-F keeps those losses. A "flat model without the hierarchy losses" (F-b, the `--no-strategic` precedent at `refc_v3_train.py:6290-6311`, which drops a bypassed layer's loss) is MM question Q1.
* (b) **Whether a flat model trained from scratch alike would match.** Both arms inherit A1's 12,478 hierarchical steps from θ_DEC.
* (c) R10-F starts from A1 with its feeds switched to constants. **Its step-0 plan is A1 under K-CUT (§3)**, and it adapts during the 12,478 steps. R10-H's step-0 plan is A1's exactly (all L8 tensors zero-init, §2.1). The convergence guard in §1.6 keeps adaptation lag from being read as a hierarchy gain.

Compared with the plan's Thor-only fallback ("R10-F as a 2-epoch fine-tune from the R10-H base", `REFCV10_PLAN.md` §4.1 cost notes), this design:
* trains both arms from the SAME A1 state for the SAME schedule, so init, length and data order are matched;
* costs the same per run;
* avoids R10-F inheriting a planner that was trained to depend on the hierarchy.

### 1.5 Thor cost (one run at a time)

**Paces:**

| pace | value | class / source |
|---|---|---|
| A1 | 9.146 s/step | INHERITED, plan §3 L2 |
| A1 run row | 8.89 s/step | INHERITED, registry §18 |
| A1X-C all-in wall | 12,478 steps from 2026-12-05 07:09:32Z to 2026-12-06 16:54:39Z = 33.75 h ⇒ **9.74 s/step**, incl. evals and saves | derived from the INHERITED registry §21 timestamps |
| R10-WPS rows | **8.93-9.03 s/step** | INHERITED, registry §24 |
| R10-SCR median (online labeller) | **11.018 s/step** | INHERITED, registry §23 |
| L8 overhead | **< 3 %**, measured by the G-LIVE smoke | ESTIMATED. The TGP is ~0.6 M params and goal-mod ~14 k, against a 100.6 M model and a ResNet-101 trunk at 416x1024 |

**Cost per run and for 4 runs:**

| item | to step 24,956 (12,478 steps) | stop at the read step 21,837 (9,359 steps) |
|---|---|---|
| one run, steps at 9.1-9.74 s/step | 31.5-33.8 h | 23.7-25.3 h |
| + bind, gate and stage (~2 h, INHERITED plan §3 L3) | **33.5-35.8 h** | **25.7-27.3 h** |
| 4 runs (H, F × 2 seeds), serial | **134-143 Thor-h ≈ 5.6-6.0 days** | **103-109 Thor-h ≈ 4.3-4.6 days** |
| vs the plan's 508 Thor-h (8 epochs × 4) | 26-28 % | 20-22 % |
| if an online-label lever is admitted (11.018 s/step) | 40.2 h per run, 161 h for 4 | 30.6 h per run, 123 h for 4 |
| seed-1 option (b), train A1R-s1 first (`nt-a1r-s1.argv.json`, 12,478 steps at 9.146) | +33.7 h | +33.7 h |

All ESTIMATED.

* **Why stopping at 21,837 changes nothing at the read step.** The LR schedule reads `--steps 24956`. A run stopped at 21,837 has the same LR, data and draws at every step ≤ 21,837, so its EMA-21,837 snapshot is the one a full run writes (HYPOTHESIS until pinned by test F-3, WP5). Nothing later is read (ruling D1/D2).
* **Disk.** One run directory is ~7.6 GB (INHERITED, registry §21), and Thor had 31 GB free at A1X-C's fire (INHERITED). Four runs need a bank-then-delete sweep between runs, under the deletion rules.

### 1.6 Order, bars, and what a seed-0 pair can and cannot decide

**Order: R10-H s0 → R10-F s0 → R10-H s1 → R10-F s1.**
1. **R10-H s0 first.** It carries every new mechanism. The "built, tested, unreachable" class has surfaced five times, every time AFTER an arm was trained (CLAUDE.md). R10-H s0's post-run zerograd gate and its mechanism check (§3.9) are the cheapest place for a dead wire to show.
2. **R10-F s0 starts on Thor as soon as R10-H s0 ends**, so Thor does not idle. R10-H s0 is read on the pod while R10-F s0 trains.
3. **Pre-committed stop rule, applied at the R10-H s0 mechanism check** (§3.9, zero training, pod). If **K-SHUF on R10-H s0 reads DECORATIVE AND O-TGP4 on R10-H s0 reads < 1.0 PDMS headroom**, the new wiring still cannot carry tactical information:
   * HIER-1 cannot pass by construction;
   * R10-F s0 is stopped and the seed-1 pair is not launched;
   * L8 is redesigned (next arm: the goal-allocated candidate group of §2.1 "not in v1", or attached hierarchy features).

   Otherwise the chain runs to the seed-1 pair.
4. **Seed 1 needs a new mechanism.** A warm restart cannot change the seed today:
   * `resume_data_position` REFUSES a changed `--seed` (`refc_v3_train.py:9464-9468`);
   * RNG-RESUME restores the checkpoint's streams (`refc_v3_train.py:12100-12112`).

   WP5 adds `--r10-reseed N` (option a: new data permutation and fresh RNG streams from N, stamped). Option (b) is a warm restart from an A1R-s1 replicate. ⇒ MM question Q2.

**Bars** (as the plan proposes, `REFCV10_PLAN.md` §4.1 S3; sealed by the MM):
* **R10-DD:** R10-H navtest two-seed mean ≥ 88.1 AND paired vs A1X-C CI-lo > 0.
  * ⚠ A1X-C has ONE training seed, so "paired vs A1X-C" is matched only at seed 0. The seed-1 comparison is cross-seed and is reported beside.
* **HIER-1:** R10-H − R10-F paired CI-lo > 0 (log AND drive level) at BOTH training seeds and both inference seeds; mean ≥ 2 × max(F_train, F_inf); TACTICAL and STRATEGIC not separated worse.
  * **F_inf** = that read's inference-seed floor (A1X-C's navtest F_inf was 0.071, INHERITED `D-A1XC-READ-1`).
  * **F_train** = max over arms of |PDMS(s1) − PDMS(s0)|.
* **Proposed convergence guard** (new; the MM seals it or drops it):
  * Compute each arm's navtrain-sample EMA mean slope from 18,717 to 21,837.
  * If R10-F's slope exceeds R10-H's by more than the sample F_inf (0.184 at A1X-C, INHERITED `D-A1XC-READ-1`), a HIER-1 PASS is reported as **PASS-OFF-UNCONVERGED**: not a thesis claim. The next arm is the same pair trained to 24,956 + 6,239.

**What a seed-0 pair CAN decide:**
* Whether the L8 mechanisms are live after training: the zerograd gate plus the §3.9 knockout and oracle on R10-H s0. This decides the stop rule above.
* A one-seed, beside-only reading of R10-H s0 − A1X-C and of R10-H s0 − R10-F s0, each with its log/drive CI. That reading answers "another draw of LOGS" only.
* The size of R10-F's step-0 handicap (K-CUT on A1, §3) and whether R10-F recovered from it.

**What a seed-0 pair CANNOT decide:**
* **HIER-1 or any lever claim.** The register's replicate-floor rule (`H-ESTIM-SEED-1`, CLAUDE.md) says: a separated interval from a one-seed arm is necessary, not sufficient. A same-seed replicate on the tiny rig produced "separated" cells at 9.5 % (4 of 42), about twice the nominal 5 %. This rig has **no training-seed floor at all**: A1X-C's outcome is BAND pending its replicate (`D-A1XC-READ-1`). A seed-0 H−F difference is therefore indistinguishable from run-to-run training noise.
* **R10-DD**, which is a two-seed mean.
* With seed option (a), **init-level variance**: a reseeded warm restart varies data order and noise draws, not the init, so it under-states F_train against a from-scratch replicate. This is disclosed with every F_train.

---

## 2. L8 build items

### 2.0 What in today's refc wiring makes a perfect tactical output worth ~zero

**The evidence:**
* `REFC_LINE_RECIPE.md` §2 "hierarchy" row (INHERITED): the strategic layer is OFF; the tactical decoder emits lat/lon class posteriors used as graft and selection priors, "not a goal point"; refcv8 adds 32 allocated candidates.
* R8-ORACLE (INHERITED; register `R8-ORACLE REGISTERED RESULT`; T0, PhysicalAI): a PERFECT tactical layer buys S6 ADE **+0.0427 [−0.109, +0.197] / +0.0916 [−0.051, +0.246] m**, not separated. That is **NO-HEADROOM**.
* What R8-ORACLE forced (`PREREG_R8_ORACLE.md` §1): classes and constraints via `set_r8_force`, reaching allocation, phi, factorised selection and the tac8 prior. It did not touch E7 or E9.

**From source, the five reasons the channel cannot carry a correct decision:**

| # | the reason | where |
|---|---|---|
| W1 | **Selection reads the maneuver through four zero-init scalars on detached, floored log-probabilities, and the planner never sees a CORRECT posterior during training.** The posterior fed to phi and selection is always the head's own prediction (`refc_v3.py:2037-2041`). Only the allocation floor sees the GT hypothesis (`force_hyp`, `refc_v3.py:2047-2055`; `refc.py:2567-2576`). The trained scalars on refcv8 were small: γ_head +0.4562, γ_prog +0.1219, β_lat −0.0430, β_lon −0.0210 (INHERITED, MEASURED in `PREREG_R8_ORACLE.md` §0 on EMA-48,852; A1's values have not been read). The β signs do not favour the predicted class. A one-hot GT posterior at inference is an input the selection never learned to trust. | `FactorizedSelection`, `refcv8_conditioning.py:474-502`; `hypothesis_posteriors` detach + floor, `:338-345` |
| W2 | **Generation is tactical-independent except for 32 copies of anchors the fan already holds.** The 117 base anchors are decoded whatever the tactical output. Allocated candidates re-decode EXISTING anchors whose own tag matches the hypothesis. A correct class adds copies of trajectories that are already present. A1's fan already holds a plan 10.09 PDMS better than its pick (sample, INHERITED, `FANHEAD_VERDICT.json`), so the loss is in choosing, not in missing candidates. | `select_source_anchors`, `refcv8_conditioning.py:439-456`; `bank.gather(1, src_a…)`, `refc.py:2590` |
| W3 | **The decision space cannot localise the error.** The space is 3 lat × 6 lon (`refcv8_conditioning.py:59-68`). On NAVSIM most tokens are LANE_KEEP. A1's fan headroom is in EP 12.0 and TTC 8.6 (sample, INHERITED, plan §2): within-class speed and progress choices. Continuous constraints enter only through two param-free satisfaction terms (`sat_terms`, `:486-496`) and phi; R8-ORACLE put exact constraints at ~0.02 m (INHERITED). | — |
| W4 | **The only continuous tactical goal is consumed at the 2 s slot, which is the operative band** (PI horizon bands: op ≤ 2 s). E9 reads `g_tac[:, _tau_slot_2s(), :2]` (`refc_v3.py:2678`), where the residual kinematic prior `ha0_ext_pose` already pins the plan. The goal never conditions decoding: E7 is one global FiLM vector (`refc.py:3483-3484`), not a per-candidate goal. | `refc_v3.py:2672-2742` |
| W5 | **No route intent reaches the tactical layer.** `--no-strategic` bypasses the E4 FiLM (`refc_v3.py:1769-1770`), and the trainer drops the strategic loss (`refc_v3_train.py:6345`). On NAVSIM no strategic label exists: the bridge asserts `no_lan`, `refcv8_bridge.py` premises. | — |

**Reading** (HYPOTHESIS, to be tested by X-TACO §3): together W1-W4 mean a perfect tactical output changes which copies are generated and adds a small, untrusted additive term to a selection dominated by other terms. That is consistent with R8-ORACLE's null. X-TACO on A1 measures it on NAVSIM; X-TACO on R10-H s0 (§3.9) measures whether L8 removed it.

### 2.1 L8-A: the tactical goal point (TGP) at the tactical band → generation + selection

**The design** (GoalFlow's principle: generate and select conditioned on a goal point, trained with the true goal; PUBLISHED, `2503.05689`, banked per the plan, not re-read here):

* **Head** `TacticalGoalPoint` (new `stack/tanitad/refs/refcv10_tgp.py`):
  * one learned query and 2 decoder layers, its OWN instance of the `refcv6_tactical._DecoderLayer` recipe (`refcv6_tactical.py:361-431`);
  * cross-attention over the scene hook's **agent tokens + BEV tokens, DETACHED** (v1: the hierarchy reads perception and never trains it, so no dose problem; the R10-BEV lesson);
  * its own input projections;
  * output: goal (x, y) at **t_g = 4.0 s** in the t0 ego frame (metres) and a Laplace scale b.
  * Params ≈ 0.6 M (ESTIMATED; stamped by G-DVB).
* **Why 4.0 s:** it is in the PI tactical band (2 s < t ≤ 6 s), it is NAVSIM's scored horizon, and it is a plan knot: `V3_HORIZONS` (5, 10, 15, 20, 30, 40, 50, 60) ticks → slot 5 (`refc_v3.py:139`).
* **Condition** (FiLM, 11 dims):
  * `nav_1h` (4; the all-zero row when nav is None, as at `refc_v3.py:1942-1952`);
  * **measured ego motion** (v0, a0, ω0, keep) from the observed pose window via `refcv9_progress.ego_t0` (`refcv9_progress.py:142`, "reads `poses[:, :n_past]` only"), read before the core pops the window (pattern `refc_v3.py:2650-2655`);
  * `g_str` (3, detached) when L8-C is on, else zeros.
  * No tensor of the tactical behaviour decoder is an input (§2.5). The decoder's self-attention mixes the situation queries into its action queries (`refcv6_tactical.py:404-405`), so reading it would be a back door.
* **Generation:** `GoalModulation`, a per-decoder-layer zero-init `Linear(6 → 2d)`, applied as `q ← q(1+γ) + β` right after `r8_mod`. Per-candidate features at that DDIM pass are [(x_k(t_g) − g)/s, ‖x_k(t_g) − g‖/s, g/s, valid], from the CURRENT metric fan `x_path` (`refc.py:2872`) or `x_est` (`refc.py:2833`).
  * Zero-init ⇒ step 0 is A1's forward bit-for-bit (the `PerCandidateModulation` argument, `refcv8_conditioning.py:376-395`).
* **Selection:** a zero-init scalar γ_goal; term = γ_goal · (−‖x_k(t_g) − g‖ / max(b, 0.5 m)) · valid, appended to `r_terms` beside the refcv8 term. It is trained by the existing E9 selection CE (`refc_v3_train.py:6357-6367`).
* **Training feed (the W1/W4 fix):** per window, a coin from the dedicated generator `r8_gen` with ratio `tf(step)`, linear from START to END (pattern `refcv8_train.tf_ratio`, `refcv8_train.py:353`):
  * true → the GT goal `traj_tgt[:, 5]` (already built by the trainer);
  * false → the TGP's own detached prediction;
  * with probability `--r10-tgp-drop` → the no-goal row.
  * **Eval: always the prediction.** The teacher setter is REFUSED in eval, as `set_r8_force` refuses training (`refc_v3.py:2181-2182`).
* **Loss:** Laplace NLL on (x, y) at slot 5, masked by `slot_valid[:, 5]`; weight `--w-r10-tgp`. Labels come from the ego's future: label-time privileged and admissible.

**Insertion points:**

| hop | file:line at 5e83fc5c | change |
|---|---|---|
| build | `refc_v3.py:1518-1527` (after `enable_refcv8` / `enable_refcv9`, before `_bypass_declared`) | `if cfg.r10_tgp: self.r10_tgp = TacticalGoalPoint(...)` inside `fork_rng` with a dedicated seed offset; `self.core.decoder.attach_r10_goal(d)` builds `r10_goal_mod` (per layer) + `r10_goal_sel` (scalar). Both last, so every existing init is unchanged |
| ego window | `refc_v3.py:2650-2655` pattern | read `(poses, n_past)` without popping; `ego_t0` |
| head call | `_scene_hook`, after the tactical decoder call `refc_v3.py:2016-2020` | `tg = self.r10_tgp(agent_tokens.detach(), agent_pad, bev_tokens.detach(), bev_pad, cond)`; `cache["r10_tgp_mu"/"_b"]` ATTACHED (loss) |
| planner feed | `r8_feed` dict, `refc_v3.py:2038-2041` | `r8_feed["tgp"] = {goal, b, valid}`: DETACHED prediction, or the teacher's GT/no-goal row in training |
| decoder state | `refc.py:3516-3522` (set) and `refc.py:4061` (clear) | `self._r10_goal = r8.get("tgp")`; per-batch [B, 2], so no `_r8_split` slicing is needed (`refc.py:2783-2810`): features are computed from the sliced `x` |
| generation | `refc.py:2842-2843`, `2886-2887`, `2898-2899` | after each `r8_mod`: `if self._r10_goal is not None: q = self.r10_goal_mod(i, q, feats(x, self._r10_goal))` |
| selection | `refc.py:3917` (after `r_terms.append(_r8t…)`) | `r_terms.append(self.r10_goal_sel(x, self._r10_goal))`; tele `r10_gamma_goal` |
| teacher | trainer, beside `r8train.r8_before_forward` (`refc_v3_train.py:6116-6132`) | `_r10tgp.before_forward(model, traj_tgt, slot_valid, step, steps)` → `model.set_r10_tgp_teacher(...)` |
| loss | `compute_losses_v3`, after the R10 terms at `refc_v3_train.py:7195-7201` | `_r10tgp.loss_term(model, out, batch, device, extra)` |

**Flags and G-DVB** (registered by `refcv10_tgp.register_dvb_levers`, imported beside `refc_v3_train.py:236-246`):

| flag | kind | check |
|---|---|---|
| `--r10-tgp` | built | `model.r10_tgp` exists ⇔ flag; one `r10_goal_mod` per decoder layer; `r10_goal_sel` exists; n_params stamped |
| `--w-r10-tgp` | loss | `model._w_r10_tgp` == argv; > 0 needs the head (`REFC_WEIGHT_GATES` entry, `refc_v3_train.py:2824`, pattern `:3214-3222`) |
| `--r10-tgp-t` | built | `model.r10_tgp.t_g` == argv AND it is a `V3_HORIZONS` knot with 2.0 < t ≤ 6.0 (the PI tactical band) |
| `--r10-tgp-tf` | built | the attached schedule's (start, end) == argv |
| `--r10-tgp-drop` | built | `model._r10_tgp_drop` == argv |

* `pin_args` refuses: the switch without a weight; a weight without the switch; `--r10-tgp` without `--refcv8` (it rides the r8 feed).
* Defaults are OFF. The S3 profiles REQUIRE every one of these flags to be named (CLAUDE.md "check the DEFAULT").

**Warm restart:** new keys `r10_tgp.*`, `core.decoder.r10_goal_mod.*`, `core.decoder.r10_goal_sel.*`. They are admitted only through the union exemption (WP5):
* missing keys = exactly the declared prefixes, no unexpected key;
* optimiser re-keyed by position (`refcv10_resume.py` precedent);
* EMA shadow gains the new tensors from their live (zero / init) values.

**Tests** (`stack/tests/test_r10_tgp.py`, tiny build):
* A-1 step-0 identity: an R10-H build loaded from an A1-like state gives an eval forward bit-identical to the same build with `--r10-tgp` off (zero-init goal_mod / γ_goal).
* A-2 G-LIVE reach: after K tiny steps, non-zero grad on `r10_tgp.*` (NLL), `r10_goal_mod.*` and γ_goal (planner and selection losses). **Exact-zero control:** in `const` mode, `r10_goal_mod.*.weight.grad == 0.0` and `γ_goal.grad == 0.0`, because the no-goal row's features are all 0.
* A-3 **RED arm:** delete the `q = self.r10_goal_mod(...)` line → the goal_mod grad reads 0 and the reach intervention (perturb g by 5 m → the plan moves on ≥ 1 row once γ ≠ 0) reads 0 rows. Both RED.
* A-4 the teacher coin rate matches the schedule (binomial 3σ); eval REFUSES the teacher setter.
* A-5 future-blindness: mutate `ego_poses[:, n_past:]` → the TGP output is bit-identical.

**Eval-loader replay:**
* `refcv7_loader.py` builds the same modules from the argv at the trainer's order (beside `:444-445` / `:541-552`) and sets `_w_r10_tgp` (`test_w_attr_parity.py` census).
* The launch gate's G-EVAL / G-BOX-OVERFIT replays must mirror the build (the 5th-instance lesson, `D-R10SCR-BIND-GBO-1`).
* The banked bridge needs no new input: ego comes from the window it already passes via `set_ego_window` (`refcv8_bridge.py` `run_model8`, `:335-361`), and nav from `nav_cmd`.

**Not in v1, named as the next lever:** a goal-allocated candidate group (GoalFlow's goal-near anchor subset). It changes the fan size and pace. It runs only if §3.9 shows the fan lacks goal-consistent candidates.

### 2.2 L8-B: the maneuver at the tactical band, trained to be trusted (posterior teacher forcing)

* **What is already right.** The lat3/lon6 hypotheses are tagged on the 6 s plan (`tag_paths`, `refcv8_conditioning.py:228`), so they sit at the tactical band, and they already feed allocation, phi and selection (§2.0).
* **What L8-B changes (W1).** With per-window ratio `--r10-man-tf START,END`, the posterior handed to phi, `FactorizedSelection`, the sub-score heads and the tac8 prior is the **GT one-hot** (floored at `LOGP_FLOOR`) instead of the prediction. The GT comes from `hyp`, which `set_r8_teacher` already receives (`refc_v3.py:2161-2171`). So β/γ and `r8_mod` learn what a correct maneuver means. **Eval: always the prediction.**
* **No new parameter**, so no warm-restart key.
* **Insertion:** `_scene_hook` between `_r8_apply_force` and `r8_feed` (`refc_v3.py:2036-2041`); the same replacement in the dict `planner_feeds` reads (`:2057`). The coin comes from `r8_gen`, drawn in `r8train.r8_before_forward` (`refcv8_train.py:526-566`, coin pattern `:557`).
* **Flag / G-DVB:** `--r10-man-tf`, built: `model._r10_man_tf` schedule == argv. `pin_args` refuses it without `--refcv8`.
* **Loss:** none new. The existing E9 selection CE and refcv8 losses now see correct posteriors on coin-true rows.
* **Tests** (`stack/tests/test_r10_hier.py`):
  * B-1: on coin-true rows phi's `logp` columns equal the GT one-hot; on eval rows they equal the head's prediction.
  * B-2 **RED:** a mutation that ignores the coin → B-1 fails.
  * B-3: `const` mode overrides B (F7) while the coin is still drawn (RNG equality).
* **Loader replay:** schedule attribute only (inert in eval); stamped.
* ⚠ **Admissibility of this existing path is an open question** (§2.5, MM Q8).

### 2.3 L8-C: the strategic layer re-enabled, feeding the tactical layer only

* **Today.** `--no-strategic` (`refc_v3_train.py:14527`) makes one flag do four things:
  1. `ctx_dec = None` (`refc.py:5218`);
  2. `route_prior = None` (`refc.py:5111-5113`);
  3. the E4 FiLM `g_str → z_tac` and the E15 goal point are bypassed (`refc_v3.py:1639`, `1733`, `1769-1770`);
  4. the strategic and route losses are dropped (`refc_v3_train.py:6290-6311`, `6345`).

  Its help text states that "every strategic parameter stays in state_dict". So **A1's checkpoint already holds** `StrategicCtx`, `str_goal_head` (`refc_v3.py:1170`) and `gstr_embed` / `gstr_film` (`:1175`, zero-init) ⇒ **no new keys**.
* **Change.** New `--r10-strategic-tac` (requires `--no-strategic`). In the hook, `bypass` splits into `bypass_ctx` (= today; (1), (2) and the E15 goal stay cut) and `bypass_tac = no_strategic and not r10_strategic_tac` (`refc_v3.py:1639`, `1769`).
  * ⇒ The E4 FiLM runs: strategic → `z_tac` → {E7, E9, `g_tac`}.
  * `g_str` (detached) also enters the TGP condition (§2.1).
  * The strategic layer reaches the plan ONLY through the tactical layer, as the plan requires.
* **Label** (new `stack/scripts/build_r10_str_labels.py` + `stack/tanitad/refs/refcv10_str.py`):
  * Target: the ego's position at **T_s = 10 s** (inside the PI strategic band, 6-30 s), as (bearing cos, sin, tanh-scaled distance), in the t0 ego frame. It matches `g_str`'s 3 dims and the `strategic_goal_loss` form (`refc_v3.py:3190`).
  * Source: the OpenScene navtrain log poses. Label-time privileged, admissible under the PI's labels-may-use-ego ruling. Masked where the log ends before T_s.
  * The nav command is already an input (`nav_to_str`, `refc_v3.py:1685-1687`).
* **StrategicCtx input:** `pooled_seq` **detached** in v1, so the strategic loss trains only the strategic modules. The precedent warns that an attached strategic loss "would still shape the trunk" (`refc_v3_train.py:6345` comment).
* **Insertion:**
  * hook bypass split, `refc_v3.py:1639` / `1769-1775`;
  * the strategic loss gated by `r10_strategic_tac`, beside `refc_v3_train.py:6345-6355`, with the NAVSIM target from the label store, joined in the dataset (pattern `refcv10_wps.item_fields`, `refc_v3_train.py:5096-5098`, `attach_dataset` `:11423`).
* **Flags / G-DVB:**

  | flag | kind | check |
  |---|---|---|
  | `--r10-strategic-tac` | built | the hook's `bypass_tac` is False ⇔ flag; `ctx_dec` still None (`no_strategic` True) |
  | `--w-r10-str` | loss | — |
  | `--r10-str-labels` | elsewhere | path |
  | `--r10-str-labels-md5` | elsewhere | md5 |

* **Warm restart:** strict for these modules (no new keys). ⚠ Whether A1's strategic parameters ever received a gradient is UNVERIFIED. A1's zerograd record lists 21 offenders, none strategic (INHERITED, `…/2026-10-26-nt-a1-zerograd/README.md`). WP10 reads A1's optimiser state (`probe_zerograd3`) before the fire.
* **Tests** (`stack/tests/test_r10_str.py`):
  * C-1: with the flag, perturbing `ctx` changes `z_tac` and leaves the decoder's `cond` unchanged except through E7. Proven by the `goal_provenance` dependency probe (`stack/tanitad/eval/goal_provenance.py:317`, `461`).
  * C-2 **RED:** re-open `ctx_dec` → C-1 fails.
  * C-3: G-LIVE non-zero grad on `str_goal_head`, `gstr_film`. Exact-zero control: with the flag off, the same groups read 0.0.
  * C-4: label builder on a synthetic log; masking at the log end.
* **Loader replay:** the cfg field `r10_strategic_tac` from the argv; `_w_r10_str` set in the loader (`w_attr_parity`).
* **STRATEGIC family:** without an instrument, STRATEGIC stays UNAVAILABLE on the bridge (n 0, INHERITED `D-A1XC-READ-1`). WP6 ports REFe's S_DEC (turn-active command adherence) and S_GOAL (route-progress ratio) to the refc bridge, and adds the TACTICAL goal-setting cell: TGP 4 s error vs the human log, and vs a constant-velocity baseline.

### 2.4 L8-D: `--r10-hier-feed {live, const}`, the R10-F switch

* **Module:** `stack/tanitad/refs/refcv10_hier.py`, pure functions over the feed dicts plus the table loader. Table builder: `stack/scripts/build_r10_hier_const.py`, which writes the marginals of §1.4 from A1's train label releases (`s2_labels_nt_train`, `v9_labels_nt_train`, `traj_tgt` at 2 s), md5-sealed.
* **Insertion** (all in `refc_v3.py` and `refc.py`; owned by WP7):
  * F1/F2 at the scene-hook return `refc_v3.py:2057-2068`;
  * F3 at `r8_feed` `:2038-2041`;
  * F3t at the teacher merge `:2047-2055`;
  * F4 at `:1866-1867`;
  * F5 at `:2678`;
  * F6 at the TGP feed;
  * F7 in the man-TF transform.
* **Flags / G-DVB:**

  | flag | kind | check |
  |---|---|---|
  | `--r10-hier-feed` | built | `model._r10_hier_feed` == argv; in `const` mode the loaded table md5 == argv |
  | `--r10-hier-const` | elsewhere | path |
  | `--r10-hier-const-md5` | elsewhere | md5 |

  * `pin_args` refuses `const` without a table and a table with `live`.
  * Neither S3 profile accepts a default: each REQUIRES its value (`r10s3-h` = live, `r10s3-f` = const).
* **Tests** (`stack/tests/test_r10_hier.py`):
  * D-1 **decorative by construction:** in `const` mode, scaling every tactical-head parameter by 2 (tactical decoder, `tac_goal_head`, `phi_tac`, `lat/lon_head_tac`, TGP, strategic heads) leaves `traj`, `sel_idx` and `anchor_traj` bit-identical. In `live` mode the same intervention moves them.
  * D-2 **RED:** skip any ONE of F1-F7 → D-1 fails and names the feed.
  * D-3: `param_breakdown_v3` of H == F.
  * D-4: the RNG states after N steps are equal in H and F (common random numbers).
* **Loader replay:** `attach_model_from_stamp` (the R10-LIGHT pattern, `refcv7_loader.py:600-603`). The table ships with the eval kit, md5-checked. The banked bridge's premise checks are unaffected.
* **Warm restart:** no keys.
* **Bonus:** the same switch builds the plan's optional S2 arm R10-HOFF (A1X-C + `const`) if the MM wants it after X-TACK.

### 2.5 L8-E: leak tests (the goal-input and vision-only rules)

**The ruling:** a goal input is admissible but must not carry the situation classifier's output in any form, "class posterior, argmax, embedding, or any feature derived from them" (CLAUDE.md).

**The situation outputs in this graph** are `SITUATION_OUTPUT_TOKENS` (`refcv6_tactical.py:150-152`), read off the tactical decoder's goal queries. That decoder's **self-attention mixes those queries into the lat/lon action queries** (`refcv6_tactical.py:404-405`). The action queries carry the refcv8 posterior and constraints into the planner today.
* `assert_no_situation_feed` (`refcv8_conditioning.py:852-858`) checks hypothesis NAMES only.
* `provenance_roles` (`refc_v3.py:1532-1625`) declares the shared trunk.

The TGP (§2.1) avoids this by construction: its own query, no tactical-decoder tensor as input. The existing maneuver path (§2.2) is the open item, MM Q8.

| test (`stack/tests/test_r10_leaks.py`) | what it proves | RED arm |
|---|---|---|
| E-1 provenance audit | `provenance_roles` gains goal nodes `r10_tgp_mu`, `g_str` and situation nodes (the 5 situation logits AND their query hidden states). `goal_provenance.audit_arm` (`goal_provenance.py:461`) + `assert_information_disjoint` (`:607`) PASS: perturbing the situation nodes leaves the TGP bit-identical | wire the TGP condition to read `goal_logits` → the audit FAILS |
| E-2 future blindness | mutating `ego_poses[:, n_past:]`, `future_poses*` and every label key of the batch leaves the eval forward bit-identical (the pattern `refc.py:5220-5225` names) | read `traj_tgt` in eval → RED |
| E-3 teacher refusal | `set_r10_tgp_teacher` / man-TF are refused in `eval()`; a training-mode forward with no teacher set raises rather than silently feeding the prediction | remove the refusal → RED |
| E-4 echo readout (reported, not gated) | TGP 4 s error vs the constant-velocity extrapolation from the same `ego_t0` on the navtrain sample. If they are equal, the "goal" is an ego echo and the hierarchy adds nothing beyond the planner's own `ha0_ext_pose` prior | — |
| E-5 maneuver-path intervention (measurement for MM Q8) | swap the 5 situation queries' states between windows inside the tactical decoder; report the change in `logp_lat3/lon6` and in the plan | — |

### 2.6 Cross-cutting run mechanics (WP5, wired in WP8)

* **Union warm restart.** New `refcv10_s3_resume.py` replaces the three one-head-set refusals (`refc_v3_train.py:11483-11488`) and the exclusive `if/elif` exemption chain (`:11492-11519`):
  * missing keys must equal the union of the declared prefixes of the admitted levers (`refcv10_resume`, `refcv10_bev_resume`, `refcv10_wps_resume`, `refcv10_wpi_resume` define them) plus L8-A's;
  * any other missing or unexpected key REFUSES;
  * the optimiser is re-keyed by position;
  * the EMA gains the new tensors live;
  * the dose-controller resume guards keep their warm-restart exemption (`:11489-11491`); the refcv9 branch (`:11512-11516`) and the strict path (`:11517-11519`) stay as they are.
* **`--r10-reseed N`:** on a warm restart, the sampler permutation and every RNG stream come from N instead of the checkpoint. Stamped in `config.json` `data_order`. Refuses without a warm restart.
* **`--stop-at-step K`:** exits after the step-K snapshot. The LR schedule still reads `--steps`. The zerograd gate runs on the step-K state.
* All three are G-DVB `elsewhere` entries with reasons. Tests F-1..F-3:
  * F-1: union refusal on an undeclared key;
  * F-2: reseed changes the permutation and draws while the model and optimiser state are A1's;
  * F-3: LR(k) and EMA(k) of a stopped run equal a full run's for k ≤ K.

**G-LIVE reach table** (every new flag, argv → model → loss, the "built, tested, unreachable" rule):

| flag | argv → attribute | forward | loss | non-zero grad (H) | exact-zero control | mutation that must go RED |
|---|---|---|---|---|---|---|
| `--r10-tgp` / `--w-r10-tgp` | `model.r10_tgp`, `_w_r10_tgp` | scene hook | Laplace NLL | `r10_tgp.*` | `--r10-tgp` off build: no group | delete the loss line |
| goal feed (same flags) | `decoder.r10_goal_mod`, `r10_goal_sel` | per layer, selection | planner + E9 CE | goal_mod, γ_goal | R10-F: weight grad == 0.0 | delete the modulation line |
| `--r10-tgp-tf` | schedule | teacher | — | logged `r10_tgp_tf_frac` within 3σ of the schedule | eval: 0 | ignore the coin |
| `--r10-man-tf` | schedule | phi / selection feed | existing | logged `r10_man_tf_frac` | eval: 0 | ignore the coin |
| `--r10-strategic-tac` / `--w-r10-str` | hook flag, `_w_r10_str` | E4 FiLM | strategic loss | `str_goal_head`, `gstr_film` | flag off: 0.0 | re-bypass the FiLM |
| `--r10-hier-feed` | `_r10_hier_feed` | F1-F7 | — | D-1 live moves the plan | D-1 const: bit-identical | skip one of F1-F7 |

### 2.7 How each item changes W1-W5

| | L8-A TGP | L8-B man-TF | L8-C strategic | L8-D/E |
|---|---|---|---|---|
| W1 untrusted posterior | the goal is trained with GT teacher forcing, so the planner learns to follow a correct goal | the posterior is trained with GT teacher forcing, so β/γ/phi learn a correct maneuver | — | — |
| W2 copies only | every candidate is decoded toward the goal (per-candidate modulation from its current waypoint) | — | — | — |
| W3 coarse classes | a continuous 4 s point localises progress (EP) and lateral position within a class | — | — | — |
| W4 goal at 2 s, no generation | the goal sits at 4 s (tactical band) and feeds generation and selection | — | — | — |
| W5 no route intent | the TGP reads `g_str` | — | strategic → tactical re-opened, operative cut kept | — |
| measurable | X-TACO O-TGP4 on R10-H s0 (§3.9) | X-TACO O-HYP on R10-H s0 | the STRATEGIC family (WP6) | HIER-1 with a proven-decorative OFF arm |

---

## 3. X-TACK and X-TACO (inference only, pod, NAVSIM sample)

### 3.1 Setting

| item | value |
|---|---|
| checkpoint | **A1 EMA-12,478** (S3's init; it matches E-NS-HEAD's sample numbers). A1X-C EMA-21,837 is the alternative (MM Q4) |
| tokens | the 2,089-token navtrain selection sample, 30 logs; **held out from A1's training** (`stack/tanitad/configs/refcv8_nt/nt_heldout.json` `selection_sample_tokens` = 2,089, from source) |
| inference seeds | 0 and 1 (arms R8_LEGAL, R8_LEGAL_s1) |
| backend | B_POD, the shared A5000 pod |
| go | a read go is needed (each NAVSIM read needs a PI go, plan §5 R1; MM Q5) |

### 3.2 The exact code change: a wrapper kit; the banked bridge and the model source are NOT edited

New kit `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-1x-xtac/code/tac_probe.py`, in the pattern of `gate_knockout.py` (`…/2026-12-02-nt-a1-navtest-read/code/gate_knockout.py:90-105`, `:143-144`) and `fan_dump.py` (`…/fanhead/code/fan_dump.py:7-20`):

```
python tac_probe.py <pkg_code_dir> --xtac-arm {OWN,SELF,K-CUT,K-SHUF,O-SHARP,O-HYP,O-GOAL2,O-ALL} \
       --gt <xtac_gt.npz> [--donor <tac_OWN_s{seed}.npz>] [--hier-const <table.json>] -- <run_bridge8 argv>
```

* `--xtac-arm` has NO default (the `--x3-knockout` rule).
* It patches three module attributes of the imported banked `refcv8_bridge`. `run_bridge8` calls them as `B.<name>` (`run_bridge8.py:237`, `:239`).
  1. **`B.load_refcv8`** → calls the original (strict load, G-DVB, premises), then installs INSTANCE wrappers on the returned model: `model._hook` and `model._scene_hook`. The instance attributes shadow the methods: `self._hook(...)` at `refc_v3.py:2658` and `self._scene_hook(...)` at `:2608`.
     * Each wrapper calls the original hook factory and returns a closure that calls the original closure, then edits its RETURN dict and/or `cache` per arm.
  2. **`B.scene_seed`** → remembers `(token, seed)`. This is the only call that sees the token next to the forward.
  3. **`B.run_model8`** → before the original:
     * asserts the pairing (the seed handed in == the one `scene_seed` returned);
     * for O-SHARP / O-HYP / O-ALL / SELF, calls `model.set_r8_force(...)` (`refc_v3.py:2173-2184`).

     After the original:
     * asserts `model._r8_force is None` (consumed);
     * asserts the wrappers fired exactly once.

**Arms:**

| arm | edit | class | role |
|---|---|---|---|
| OWN | none; wrappers DUMP per token: the scene-hook return (`lat_prior`, `lon_prior`, `behaviour_term`, `r8.logp_lat3/lon6`, `r8.cons_lat8/lon8`), the v3 hook's `target_latent`, `cache["g_tac"]` → `tac_OWN_s{seed}.npz` | T1-family | reference + pass 1 for K-SHUF |
| SELF | `set_r8_force(cons = NaN×4, min_alloc = cfg.refcv8.alloc_min_each)` on every 10th log's tokens | — | must equal OWN bit-exactly (R8-ORACLE's C3 seam identity) |
| **K-CUT** | replace F1-F5 of §1.4 by the hier-const table | T1-family | **= R10-F's feed on A1 at step 0** (the S3 handicap); the channel as a whole |
| **K-SHUF** | replace every dumped feed by donor token π(tok)'s from OWN at the same inference seed. π is a fixed derangement (seed 0) with log(π(i)) ≠ log(i) | T1-family | **the information test:** is token-specific tactical output used? Marginals are exact, so nothing is OOD |
| O-SHARP | `set_r8_force(lat3 = own argmax, lon6 = own argmax)` | T0-control | one-hot sharpening alone (R8-ORACLE's OWN_ARGMAX) |
| O-HYP | `set_r8_force(lat3 = gt, lon6 = gt)` (class only); untagged tokens are not forced and are counted | T0 | maneuver oracle |
| O-GOAL2 | in the `_hook` wrapper, after the original: `cache["g_tac"][:, slot2s, :2] = GT pose at 2.0 s` | T0 | goal oracle on the existing E9 path (`refc_v3.py:2678`) |
| O-ALL | O-HYP + O-GOAL2 (+ GT constraints at `min_alloc = alloc_min_each` only if the 6 s GT exists, §3.3) | T0 | full tactical oracle |

### 3.3 Ground truth (`code/build_xtac_gt.py`)

* **GT 2 s goal:** `human_future_poses[3, :2]` (0.5 s spacing ⇒ index 3 = 2.0 s) from the sample's exported agent inputs. The families code already reads that field (`…/fanhead_pod/verdict/paired_families_navsim.fh.py:63-64`). This is E8's label semantics at τ = 2 s. Fully available.
* **GT class:** the bridge TACTICAL family's own trajectory tagger on the **4 s** human future (the definition every A1 TACTICAL number uses).
  * ⚠ A1's hypotheses were trained on **6 s** tags (`tag_paths` over `V3_HORIZONS`), so this is a declared definition shift, stamped `O-HYP4`.
  * The 6 s tags and constraints are used only if the pod's OpenScene logs give ≥ 12 future frames for the sample (UNVERIFIED; probed in the smoke). Never silently.

### 3.4 Controls (each must read its known value; a failed control is reported, never dropped)

* C1: OWN reproduces A1's banked sample rows (same backend and device class) to 1e-5 m, else the run is stamped NOT-ANCHORED.
* C2: SELF == OWN bit-exactly; else every constraint-bearing arm is VOID.
* C3: force consumed after every forward.
* C4 readback:
  * the post-force argmax == GT on 100 % of forced tokens;
  * `g_tac[:, slot2s, :2]` == GT exactly in O-GOAL2;
  * K-CUT: every replaced tensor differs from OWN on ≥ 1 token;
  * D-1's intervention on A1 under K-CUT leaves the plan bit-identical.
* C5: K-SHUF derangement valid (no fixed point, no same-log pair).
* C6 mutation: the decision function fed OWN as every arm reads Δ = 0 → NO-HEADROOM and DECORATIVE.

### 3.5 Estimator and the committed outcomes (both written before data; the MM seals)

* **Estimator:** paired log-cluster bootstrap, B 2000, over the 30 sample logs; every arm paired to OWN at the same inference seed. This answers *another draw of logs* only.
* **F_inf** = max(|lo|, |hi|) of OWN s0 − OWN s1 (the R8-ORACLE §4 definition).
* **Four families on every arm.** STRATEGIC is UNAVAILABLE on A1 (the bridge runs `strategic_off`), stated with n.

| reading | rule (both inference seeds) |
|---|---|
| X-TACO **HEADROOM** | O-ALL − OWN mean ≥ **1.0 PDMS**, log CI-lo > 0 and > 2·F_inf |
| X-TACO **NO-HEADROOM** | O-ALL − OWN < 0.5, or CI includes 0 at either seed |
| X-TACO WEAK | otherwise (treated as NO-HEADROOM for the L8 mandate; logged) |
| X-TACK **LOAD-BEARING** | OWN − K-SHUF (cost) CI-lo > 0 |
| X-TACK **DECORATIVE** | cost CI includes 0 at either seed: **a MEASURED zero**, registered |
| X-TACK **ADVERSE** | cost CI-hi < 0 (shuffled feeds score BETTER) |

* **Beside, never deciding:** O-HYP, O-GOAL2 and O-SHARP individually (the split by path); K-CUT (R10-F's step-0 handicap); A1's trained β/γ, `goal_gate`, `navc_gate` and `tgt_film` scalars read from the checkpoint (zero GPU).

### 3.6 What each outcome means for item 2 (L8)

| X-TACO | X-TACK | meaning | L8 consequence |
|---|---|---|---|
| NO-HEADROOM | DECORATIVE (the prior from R8-ORACLE) | A1's tactical layer is decorative on NAVSIM and its wiring cannot carry a correct decision | L8-A and L8-B are **mandatory** before any hierarchy arm. R10-F's cut costs ~0, so HIER-1 rests entirely on L8. Build as specified |
| HEADROOM via O-GOAL2 (not O-HYP) | any | the continuous goal path carries information, the class path does not | L8-A is the priority (move the goal to 4 s, add generation). L8-B is kept but secondary. The TGP's quality is the lever (E-4) |
| HEADROOM via O-HYP | any | a correct maneuver helps today; the deficit is the head's accuracy | keep A1's r8 wiring. L8-B (trusted posterior) plus the head's accuracy (L8-C strategic context, R10-LIGHT labels) come first. L8-A stays as an arm |
| any | LOAD-BEARING | A1 already uses its hierarchy on NAVSIM; R10-F will start below A1 (K-CUT) | HIER-1 has a non-zero baseline. The convergence guard (§1.6) binds. The plan's R10-HOFF S2 arm becomes informative |
| any | ADVERSE | today's feeds hurt | L8 must REPLACE them, not add to them. R10-H is then specified with F1-F5 at `const` and only L8 live (a profile variant; MM decision) |

### 3.7 Cost (ESTIMATED)

* **Pod forward pace:** 0.249 s/forward (4,218 rolls in 17.5 min, INHERITED from the plan, `fanhead_chain.out`) ⇒ 4,178 forwards (2 seeds × 2,089) ≈ **17.3 min per arm**.
* **Forwards:** 7 full arms + SELF on ~10 % ⇒ **≈ 2.1 A5000 GPU-h**. O-CONS, if the 6 s GT exists, adds +0.3 h.
* **Scoring:** 29,246 plans × 1.08 cpu-s (INHERITED, fanhead pre-smoke) ≈ **8.8 CPU-h**, ~1.5 h wall at 6 workers.
* **Build:** ~1 day (WP1).
* **No Thor time.**

### 3.8 Re-run on R10-H s0 (the S3 mechanism check, zero training)

The same kit, extended with an **O-TGP4** arm: the GT 4 s pose written into R10-H's TGP feed (valid 1). It runs with OWN and K-SHUF on R10-H s0 EMA-21,837: 3 arms ≈ 52 GPU-min + 3.8 CPU-h (ESTIMATED).
* K-SHUF tells whether R10-H uses its hierarchy.
* O-TGP4 tells whether the new wiring can carry a correct goal.
* Both feed the stop rule of §1.6.

---

## 4. Work packages (ordered; each ≤ 1 day; disjoint file ownership)

**Rules for every WP:**
* stage, never commit;
* `CUDA_VISIBLE_DEVICES=-1` on the dev box;
* the full `stack/` pytest stays green;
* a deliverable manifest;
* Sonnet unless marked.

**Parallel group** (new files only; may run at once):

| WP | owns (new files) | deliverable | tests (incl. the RED arm) | done when |
|---|---|---|---|---|
| **WP1** X-TAC kit | `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-1x-xtac/` (`code/tac_probe.py`, `code/build_xtac_gt.py`, `code/xtac_read.py`, `pod/xtac_chain.sh`, `tests/`, `PREREG_XTAC.md` DRAFT) | §3 | CPU tests on a tiny `RefCV3Model` with refcv8 seams: pairing proof; SELF bit-identity; each arm's edit fires exactly once; C6 decision-function mutation; K-CUT D-1 on the tiny build | tests green; a 5-token CPU smoke through the real `run_bridge8` with a stand-in checkpoint; the MM seals the prereg; the pod chain waits on the go |
| **WP2** TGP module | `stack/tanitad/refs/refcv10_tgp.py`, `stack/tests/test_r10_tgp.py` | §2.1: module, goal features, `GoalModulation`, goal selection term, teacher schedule, NLL, add_arguments / pin_args / attach / stamp / dvb checks / `register_dvb_levers`; NOT wired | A-1..A-5 on synthetic tensors (A-3 RED by deleting the modulation line) | tests green |
| **WP3** hier-const + man-TF | `stack/tanitad/refs/refcv10_hier.py`, `stack/scripts/build_r10_hier_const.py`, `stack/tests/test_r10_hier.py` | §2.2 + §2.4 transforms and the table builder (from label releases; a synthetic release in the test) | B-1..B-3, D-1..D-4 on synthetic dicts (D-2 RED per feed) | tests green; table schema pinned |
| **WP4** strategic label + loss | `stack/scripts/build_r10_str_labels.py`, `stack/tanitad/refs/refcv10_str.py`, `stack/tests/test_r10_str.py` | §2.3 label store (T_s 10 s, masked), dataset `item_fields` / `attach_dataset`, loss fn, dvb | C-4 + store md5 refusal + a mutated-store RED | tests green; build dry run on a synthetic OpenScene log |
| **WP5** run mechanics | `stack/tanitad/refs/refcv10_s3_resume.py`, `stack/tanitad/train/r10_s3_run.py`, `stack/tests/test_r10_s3_resume.py` | §2.6 union exemption, `--r10-reseed`, `--stop-at-step` | F-1..F-3 (F-1 RED: an undeclared key) | tests green |
| **WP6** STRATEGIC + goal-setting families | `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-1x-s3fam/` (a families module beside `paired_families_navsim.py`) | S_DEC, S_GOAL on the refc bridge + TACTICAL goal-setting cell | P1 self-pair 0, P2 human analytic (perfect), a mutated pairing RED | tests green; dry run on A1X-C's banked seams (STRATEGIC is n/a there by `strategic_off`; this checks the plumbing only) |

**Sequential group** (shared core files; one owner at a time, in this order):

| WP | owns | deliverable | tests | done when |
|---|---|---|---|---|
| **WP7** model wiring (Opus: architecture) | `stack/tanitad/refs/refc_v3.py`, `stack/tanitad/refs/refc.py` | every insertion of §2.1-§2.4 at the cited lines; `provenance_roles` update (§2.5 E-1) | WP2-4 tests end-to-end on the tiny build; E-1..E-3 in `stack/tests/test_r10_leaks.py`; R10-H step-0 bit-identity vs an L8-off build; D-1 on the real `RefCV3Model` | full pytest green incl. `test_refcv8_warm_start` and every existing pin |
| **WP8** trainer + loader wiring | `stack/scripts/refc_v3_train.py`, `stack/tanitad/eval/refcv7_loader.py` | imports + DVB registration (`:101-126`, `:236-246`), pin_args (`:958`), `REFC_WEIGHT_GATES` (`:2824`), attach (`:10395` pattern), dataset joins (`:5096`, `:11423`), teacher / before-forward (`:6116-6132`), loss terms (`:7195-7201`, `:6345`), union warm restart replacing `:11483-11520`, stamps (`:11887`), reseed / stop; loader replays (`:444-445`, `:541-552`, `:596-603`) | G-HYG / G-DVB / G-EVAL on a tiny dev-box build; `test_w_attr_parity.py`; RNG H==F (D-4); a mutation: drop one loader attach → G-EVAL RED | full pytest green; may split 8a trainer / 8b loader if over a day |
| **WP9** gate profiles + bridge premises | `stack/scripts/launch_gate.py`; `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-1x-s3fam/code/s3_premises.py` (records the S3 premises beside the unedited bridge) | profiles `r10s3-h` / `r10s3-f` (base `refcv8-nt-x4c` + the admitted set + L8 required VALUES; `const` table md5; H==F param-count check; G-LIVE live groups and F's exact-zero groups; open items: card seal, cost cap, the admitted list) | all launch-gate test files (the profile-fingerprint rule: ~69 files); a profile mutation (a missing L8 flag) RED | dev-box dress rehearsal G-HYG / G-DVB / G-EVAL / G-SUITE PASS on a tiny build; mutation arms RED |
| **WP10** Thor prep + R10-H s0 bind (MM-run, Haiku for mechanics) | Thor run dirs only | strategic label build and hier-const table build on Thor (CPU; WP3/WP4 tools); `probe_zerograd3` on A1's state for the strategic groups; bind + launch gate for R10-H s0 | the gate's own checks | a PASS token for `nt-r10s3h-s0`; the fire waits on the MM and the PI cost cap |

**Critical path** (ESTIMATED): WP2-6 in parallel (1 day) → WP7 (1) → WP8 (1-2) → WP9 (1) → WP10 (≤ 1). That is ≈ 5-6 days to the R10-H s0 fire, with WP1's pod read in parallel once its go exists. It overlaps the R10-WPS read (~12-11) and the R10-BEV relaunch, which decide the admitted set.

---

## 5. MM questions (not decided here)

* **Q1. R10-F's definition.** Registered here: feeds cut to constants, the hierarchy losses KEPT (one variable: the wiring). The alternative F-b drops the losses too, which is the `--no-strategic` precedent (`refc_v3_train.py:6290-6311`) and answers "the whole hierarchy incl. its supervision". Is F-b a fifth run (+34-36 Thor-h), or out of scope?
* **Q2. The seed-1 mechanism.**
  * (a) a reseeded warm restart from A1 s0's state: cheap, but F_train then covers data order and noise only;
  * (b) a warm restart from an A1R-s1 replicate (`nt-a1r-s1.argv.json`): +33.7 Thor-h, init-level F_train.

  A reseeded A1X-C (option a applied to A1X-C itself) would also be the replicate A1X-C's BAND outcome is waiting for. Does the MM want that run in the queue?
* **Q3. Stop at the read step 21,837** (saves ~31-34 Thor-h over 4 runs), or train to 24,956 to keep A1X-C's full record?
* **Q4. X-TAC checkpoint:** A1 EMA-12,478 (S3's init, the plan's text; recommended) or A1X-C EMA-21,837 (S3's control), or both for K-CUT only (+17 min)?
* **Q5. Go's and caps.** The PI read go for X-TACK/X-TACO (check `pi-go-log`). A PI cost cap (s/step stop line) for the S3 arms: A1X-C's was 9.8 and R10-WPS's 10.5 (INHERITED). The Thor disk sweep between runs.
* **Q6. Composing dosed levers.** If R10-WPS and R10-BEV are both admitted: inherit each S2 arm's final dose, or run a joint short calibration on A1's checkpoint before S3? Their doses were calibrated alone, and R10-BEV's alone dose already missed its band (0.33 vs [0.05, 0.15]).
* **Q7. TGP horizon and strategic target:** t_g = 4.0 s and T_s = 10 s are design choices made here (both inside the PI bands). Confirm, or name other values before the card is sealed.
* **Q8. ⚠ Admissibility of the EXISTING maneuver path.** The tactical decoder's self-attention mixes the five situation queries (the traffic-light tokens and YIELD) into the lat/lon action queries (`refcv6_tactical.py:404-405`), and those queries feed allocation, phi and selection today. The only guard checks hypothesis names (`refcv8_conditioning.py:852-858`). Under CLAUDE.md's rule ("any feature derived from" the classifier's output), is this path admissible as a declared shared-representation edge, with E-5's measured size? Or must L8-B mask the situation queries out of the action queries' attention, which would break A1's warm-restart identity? The TGP avoids the question by construction. R10-LIGHT, if admitted, strengthens a situation query.
* **Q9. ADVERSE X-TACK branch.** If today's feeds hurt, should R10-H run with A1's F1-F5 at `const` and only L8 live (§3.6 last row)?

## 6. UNVERIFIED / not answered here

* Pod-side: whether the OpenScene logs give ≥ 12 future frames for the sample (O-HYP 6 s tags, O-CONS). Thor-side: the NAVSIM navtrain log location for the T_s = 10 s strategic labels (the R10-WPS label build used NAVSIM data on Thor, INHERITED). Not probed: no network access to Thor, the pod or box 2 in this session.
* A1's trained values of β/γ, `goal_gate`, `navc_gate` and the tac8 grafts (only refcv8's β/γ are on record).
* Whether A1's strategic parameters received any gradient (§2.3).
* The TGP's parameter count (≈ 0.6 M ESTIMATED) and the L8 pace overhead (< 3 % ESTIMATED); both are measured by the WP9/WP10 smoke.
* GoalFlow `2503.05689` was not re-read here; its use is the plan's citation (INHERITED).

## 7. Provenance (read in this session, all at 5e83fc5c)

* **The plan and the base argv:** `REFCV10_PLAN.md` (§3 L8, §4 S3, cost notes); `stack/ops/runs.d/{nt-a1x-cont-s0,nt-r10wps-s0,nt-r10bev-s0,nt-r10scr-s0,nt-a1-s0,nt-a1r-s1}.argv.json`.
* **Model code** (`stack/tanitad/refs/`): `refc_v3.py`, `refc.py`, `refcv8_conditioning.py`, `refcv6_tactical.py`, `refcv10_wps.py`, `refcv10_*` docstrings; `stack/tanitad/refs/refcv9_progress.py:142`.
* **Training and eval code:** `stack/tanitad/train/refcv8_train.py`, `stack/scripts/refc_v3_train.py`, `stack/scripts/launch_gate.py:1333-1428`, `stack/tanitad/eval/refcv7_loader.py`, `stack/tanitad/eval/goal_provenance.py`.
* **Configs:** `stack/tanitad/configs/refcv8_nt/nt_heldout.json`.
* **Via `git show`:**
  * `REFC_LINE_RECIPE.md` §1b-§3;
  * `PREREG_R8_ORACLE.md`;
  * the R8_LEGAL bridge (`2026-10-19-refcv8-navsim/code/refcv8_bridge.py`, `run_bridge8.py`);
  * `2026-12-02-nt-a1-navtest-read/code/gate_knockout.py`, `fanhead/code/fan_dump.py`, `fanhead/README.md`, `fanhead_pod/verdict/paired_families_navsim.fh.py`;
  * `2026-10-26-nt-a1-zerograd/README.md`;
  * `Project Steering/GOALS_AND_CLAIMS.md` rows `D-A1XC-READ-1`, `D-R10READ-KIT-1`, `D-R10SCR-READ-1`, `D-R10BEV-STOP-1`;
  * `Project Steering/MODEL_REGISTRY.md` §18, §21-§24.

## 8. MM decisions on sec. 5 (MM 4a3d05, 2026-12-10, pre-data: no S3 code built, nothing rolled or trained)

Context: the PI said 2026-12-10 "To the moment I dont have additional GPU" => S3 runs on Thor only, one run at a time; speed decides every tie.
Source spot-checks by the MM before deciding (all at 5e83fc5c, confirmed): `refc_v3_train.py:9464-9468` (a changed `--seed` refuses at resume), `:11483-11488` (one head set
per warm restart), `refcv6_tactical.py:404` (self-attention over all tactical queries), `refcv8_conditioning.py:852-858` (the guard checks hypothesis NAMES only).

| Q | decision | why |
|---|---|---|
| Q1 | **R10-F = feeds at `const`, hierarchy losses KEPT** (one variable: the wiring). F-b (losses dropped too) is OUT of scope. | HIER-1 asks whether the WIRING carries a gain; a fifth run costs ~35 Thor-h. |
| Q2 | **(a) reseeded warm restart** (`--r10-reseed`, WP5) for the seed-1 pair. Disclosed: F_train then covers data order + noise, not init. A reseeded A1X-C is NOT queued now. | (b) costs +33.7 Thor-h before S3 can start. |
| Q3 | **Stop at the read step 21,837** (`--stop-at-step`). | saves ~31-34 Thor-h over 4 runs; every read is at 21,837 anyway. |
| Q4 | **A1 EMA-12,478** for X-TACK / X-TACO. | S3's init; the plan's text. |
| Q5 | X-TACK / X-TACO pod read: **asks the PI for a go** (~2.1 A5000 GPU-h) when WP1 is built. S3 cost cap: asked at the R10-H s0 gate with the measured G-LIVE pace (R10-WPS's 10.5 is the precedent). Thor disk: banked-only sweep between runs (PI 12-07; `2026-12-10-thor-run-banking/`). | |
| Q6 | **Deferred to the S2 reads.** If two dosed levers are admitted: a joint short calibration on A1's checkpoint, never two alone-calibrated doses stacked. | R10-BEV's alone dose already missed its band (0.330 vs [0.05, 0.15]). |
| Q7 | **t_g = 4.0 s, T_s = 10 s confirmed** (inside the PI bands: tac <= 6 s, strategic 6-30 s). | |
| Q8 | **ESCALATED TO THE PI** (the goal-input rule is the PI's). Until the PI rules: the new TGP takes NO input from the tactical decoder's situation queries (by construction, sec. 2.1), and WP7 adds the E-5 measurement of the existing path's size. Nothing already trained is re-labelled by this. | |
| Q9 | **Decided by X-TACK's outcome**, as sec. 3.6 commits. | |

Work order (max 2 implementation agents at a time, Sonnet): WP2 + WP3 first, then WP4 + WP5, then WP1 + WP6; WP7 (Opus) after WP2-4; WP8, WP9, WP10 in order.

### 8.1 MM decisions on WP7's findings (MM 4a3d05, 2026-12-11, pre-data: nothing trained)

* **Q10 (WP7 finding, uplink asymmetry).** MEASURED on the tiny build by WP7: `uplink_grad` is True with no trainer flag, so the planner loss reaches `phi_tac` through the LIVE feeds in R10-H (grad sum 16.78) and reads exactly 0.0 in R10-F (constant feeds have no path). Sec. 1.4(2) said F differs only in its feeds; that is still true of the code, but a constant feed also removes the uplink path. **Decision: the uplink stays ON in R10-H** (it is A1's trained regime, and the planner shaping the tactical representation is part of the hierarchy being tested). The H minus F contrast is therefore read as *the live hierarchy including its uplink training* vs *no hierarchy*, and every report says so. **WP8 makes `uplink_grad` an explicit trainer value named in both arms' argv and checked by G-DVB** (True in both; structurally inert in F); **WP9's G-LIVE lists F's planner-to-`phi_tac` path as an exact-0.0 group** and H's as a live group. An uplink-OFF H arm is a named follow-up only if R10-H passes.
* **Q11 (WP7 notes for WP8).** `GRAD_UNREACHABLE_BYPASS_RULES` must exempt the 6 modules L8 re-opens (WP7's list in `refc_v3.py`); the TGP seam field for the read kits is `tgp_xy` (WP6, `2026-12-11-s3fam`).
* **Q8 (PI question, still open).** WP7 built both tools OFF: `measure_tac_situation_mixing` and the `--r10-tac-sit-mask` option. MEASURED on the tiny build only: attention mass on the situation queries is about uniform (0.131 vs 5/38), a swap moves the lateral logits by up to 0.085 and flipped the selected candidate in 1 of 4 rows; masking the action rows alone still leaks through layer 2, the default `all` scope cuts it bit for bit. Nothing is enabled until the PI rules.

### 8.2 MM findings from the warm-restart rehearsal on A1's real ckpt.pt (MM 4a3d05, 2026-12-11, pre-data: nothing trained)

* **Sec. 2.3's UNVERIFIED premise is answered: A1's strategic parameters NEVER trained.** A1 ran under `--no-strategic`: the six re-opened modules are in its state_dict at init values (`gstr_film`, `nav_to_str` exactly 0) and in neither its optimiser nor its EMA. In S3 the strategic layer therefore trains from init within the ~9,359 warm-restart steps; `gstr_embed` receives exactly 0.0 gradient at step 1 behind the zero-init FiLM, which opens after the first update. (GOALS `D-S3-WARM-1`; retraction `R-S3-A1STR-1`.)
* **Warm restart:** the six modules are a DECLARED re-opened set (`refcv10_s3_resume.reopened_for`, WP8's `R10_STR_TAC_REOPENED`): loaded bit-exact, fresh Adam state, EMA from the loaded values. Sec. 2.3's "strict for these modules" holds for the VALUES; their optimiser and EMA state start fresh.
* **Seed 1:** `--r10-reseed N` also reseeds the model's dedicated generators (`r8_gen`) when the checkpoint has no `rng` (A1's has none), and a supervisor relaunch of a reseeded run resumes when the checkpoint records the same N.
