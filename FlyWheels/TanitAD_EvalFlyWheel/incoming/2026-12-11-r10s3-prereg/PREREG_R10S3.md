# PREREG R10-S3 — the refcv10 S3 pair on Thor: R10-H (the live hierarchy, incl. its uplink) vs its OFF twin R10-F, at two training seeds · **SEALED 2026-12-15 by the Master Mind (MM 4a3d05), before any S3 arm was bound.**

* **Drafted** 2026-12-11 by a documents-only agent for the Master Mind (MM 4a3d05; brief `C:/Users/Admin/s3prereg/BRIEF.md`). Nothing was built, run, trained, rolled, committed or pushed for this card.
* **Pre-data.** No S3 arm has been bound, gated, trained, rolled or read. At the drafting (2026-12-11) no X-TAC roll existed (GOALS `D-XTAC-PREREG-1`: "BUILT, SEALED, NOT RUN"). R10-WPS was training (registry §24) and R10-BEV awaited its relaunch (`D-R10BEV-A2-PIN-1`).
* **Seal.** Sealed 2026-12-15. Admitted S2 levers: **none** (no dosed lever); strategic labels md5 `18b3d237d90b68857bfe70682c237357`; const table md5 `a48c80105681d64c57d3a75f5f327b8f`; X-TACK on A1: LOAD-BEARING (K-SHUF cost +11.06 / +10.41 PDMS, log CIs exclude 0 at both inference seeds; X-TACO NO-HEADROOM; K-CUT -15.07 / -15.53). Done at the seal:
  * writes its sha256 beside it (`PREREG_R10S3.sha256`);
  * writes its git blob into `launch_gate._R10S3_PREREG_BLOB`, which closes the gate's open item `R10S3-PREREG` (`stack/scripts/launch_gate.py:1489`, `:1586-1587` at tip bc588869).

  The choices the draft proposed stand as sec. 9 rules them (marked ACCEPTED since 2026-12-14).
* **Sources.** All from the export of tip `bc588869884bc411c30b54a6fd2cf714caee01d6` (`C:/Users/Admin/s3prereg/`):
  * the spec, `TanitAD Research Lab/Architecture & Inference/Research/2026-12-04-refcv10-plan/SPEC_REFCV10_S3.md` ("SPEC"): sec. 1-3, 1.5, 1.6, 2.5, 3.8, 8, 8.1;
  * the R10-WPS card `PREREG_R10WPS.md` + Amendments 1-2 (the form this card copies);
  * `2026-12-07-r10-arm-read/MM_RULINGS_R10READ.md` (D1-D9);
  * the s3fam kit `2026-12-11-s3fam/`;
  * the X-TAC kit `2026-12-11-xtac/` (`PREREG_XTAC.md`, sealed, sha256 `d040fd3e…`);
  * `CAPABILITY_CRITERIA.md` and `REFCV10_PLAN.md` §4.1.

  Read-only via `git show bc588869:<path>`:
  * `CLAUDE.md`;
  * `Project Steering/GOALS_AND_CLAIMS.md` rows `G-REFCV10-1`, `D-A1XC-READ-1`, `D-A1XC-STRATEGIC-1`, `D-S3FAM-1`, `D-S3-L8-WIRED-1`, `D-S3-GATE-1`, `D-XTAC-PREREG-1`, `D-R10WPS-LAUNCH-1`;
  * `Project Steering/MODEL_REGISTRY.md` §21-§24;
  * code, read as source: `stack/scripts/launch_gate.py:1435-1600`, `stack/tanitad/refs/refcv10_tgp.py` (header), `stack/tanitad/refs/refc_v3.py:1040-1100`, `stack/tests/test_r10_leaks.py` (header), `stack/tanitad/train/r10_s3_run.py`, `stack/scripts/zerograd_allow_from_gate.py` (header), `stack/ops/runs.d/nt-a1x-cont-s0.argv.json`;
  * the A1X-C read artifacts `…/2026-12-06-a1xc-read/results/read/{A1XC_VERDICT.json, SELECTION_A1XC.json, families/}`.
* **Evidence classes:**

  | class | meaning |
  |---|---|
  | MEASURED (artifact) | "re-read" means the artifact was opened in this session |
  | INHERITED | register, registry or SPEC; not re-verified here |
  | ESTIMATED | |
  | PUBLISHED | |
  | HYPOTHESIS | |
  | ACCEPTED | a choice the draft proposed and the MM accepted (sec. 9) |
  | FROM SOURCE | a code fact at bc588869 (a fact about code, not a measurement of a model) |

  Every interval names its estimator (sec. 5).
* **Tier.** Every PDMS is NAVSIM v1.1 PDMS ×100: navtest (12,146 tokens per inference seed, 136 logs; MEASURED re-read, `A1XC_VERDICT.json` `n_logs` 136), non-reactive open loop, backend **THOR** = **T1-family** (every delta pairs a Thor read with a Thor read, `AMENDMENT_B_THOR.md`). The X-TAC oracle arms (O-*) inject ground truth: **T0 diagnostics, never driving performance**.
* **Precedence.** An MM decision already taken (sec. 2.5) outranks this draft wherever they differ. A disagreement is this draft's error.

---

## 1. Hypotheses (stated as in SPEC sec. 1.6; HYPOTHESIS until read)

**The prior is zero.** "0 is the measured prior" (`REFCV10_PLAN.md` §3 L8, INHERITED).
* R8-ORACLE: a PERFECT tactical layer buys S6 ADE +0.0427 [−0.109, +0.197] / +0.0916 [−0.051, +0.246] m, not separated, NO-HEADROOM (T0, PhysicalAI; INHERITED, SPEC sec. 2.0).
* SPEC sec. 2.0 gives five from-source reasons (W1-W5) why today's wiring cannot carry a correct tactical decision. L8 is built to remove them (SPEC sec. 2.7).

**H-HIER-1 (the thesis claim).** The live hierarchy raises navtest PDMS over R10-F.
* **What "the live hierarchy" means:**
  * the L8 tactical goal point at 4.0 s, conditioning generation and selection;
  * maneuver-posterior teacher forcing;
  * the strategic layer feeding the tactical layer only;
  * A1's existing tactical feeds F1-F5;
  * **its uplink training**: the planner loss reaches `phi_tac` through the live feeds. This is MM decision Q10. WP7 MEASURED it on the tiny build (INHERITED): grad sum 16.78 in R10-H, exactly 0.0 in R10-F.
* **What R10-F is:** the identically built, identically trained twin. Every hierarchy-to-planner feed is a sealed, token-independent constant (the train-set marginals).
* **Bar:** sec. 3.1. Every report states the contrast as **"the live hierarchy including its uplink training" vs "no hierarchy"** (Q10).

**R10-DD.** R10-H's navtest PDMS, as a two-training-seed mean, reaches DiffusionDrive v1:
* the target is **88.1** (PUBLISHED, arXiv 2411.15139, as cited by `G-REFCV10-1`; the primary was not re-read here);
* R10-H is also separated above A1X-C (bar in sec. 3.3).
* R10-SOTA (≥ 91.2, INHERITED from plan §4.1) is reported and never a bar.

**What this pair does NOT test** (disclosed with every verdict):
* (a) **Whether the hierarchy's auxiliary SUPERVISION helps the trunk.** R10-F keeps those losses. F-b is out of scope (MM Q1).
* (b) **Whether a flat model trained from scratch alike would match.** Both arms inherit A1's 12,478 hierarchical steps.
* (c) **How the gain splits between the feeds and the uplink.** An uplink-OFF R10-H is a named follow-up, only after a PASS (Q10).

---

## 2. Arms, order and the pre-committed stop rule

### 2.1 The common base (both arms, both seeds)

| component | definition | class / source |
|---|---|---|
| base argv | `stack/ops/runs.d/nt-a1x-cont-s0.argv.json` (A1X-C), every token unchanged except `--out` and the unioned instrument lines (SPEC sec. 1.2 (2)). It carries `--seed 0`, `--steps 24956`, `--snapshot-steps 15598,18717,21837,24956` | FROM SOURCE (argv at bc588869) |
| warm restart | A1's step-12,478 `ckpt.pt` (md5 `ab27768c…`), staged and resumed as for A1X-C and every S2 arm. The union warm restart admits exactly the declared new prefixes | INHERITED (registry §21; SPEC sec. 2.6; `D-S3-GATE-1`) |
| admitted S2 levers | each admitted lever's flag block, verbatim, in BOTH arms (`R10S3_ADMITTED_S2`, open item **R10S3-ADMITTED**, sec. 8) | FROM SOURCE `launch_gate.py:1487-1488` |
| L8 block, required VALUES | `--r10-tgp --w-r10-tgp 0.5 --r10-tgp-t 4.0 --r10-tgp-tf 1.0,0.5 --r10-tgp-drop 0.1 --r10-man-tf 0.5,0.25 --r10-strategic-tac --w-r10-str 0.1 --r10-str-labels <path> --r10-str-labels-md5 <md5> --uplink-grad on --stop-at-step 21837 --r10-hier-feed <arm>`. `--no-strategic` STAYS: it keeps the strategic context out of the operative decoder, and it keeps the bridge premise `strategic_off` true | FROM SOURCE `launch_gate.py:1465-1467`; SPEC sec. 1.3 |
| read | EMA **21,837** only, under rulings D1-D9 (sec. 2.3) | INHERITED (`D-R10READ-KIT-1`) |
| launch | a launch-gate PASS token under profile `r10s3-h` / `r10s3-f` | CLAUDE.md launch-gate rule |

### 2.2 The four runs and the control

| run | `--out` (Thor `/home/nvidia/r8ns/nt/runs/…`) | differs from R10-H s0 by | role |
|---|---|---|---|
| **R10-H s0** | `nt-r10s3h-s0` | — (`--r10-hier-feed live`) | hierarchy ON |
| **R10-F s0** | `nt-r10s3f-s0` | `--r10-hier-feed const --r10-hier-const <r10_hier_const.json> --r10-hier-const-md5 <md5>` | the OFF twin |
| **R10-H s1** | `nt-r10s3h-s1` | `--r10-reseed 1` | training seed 1 |
| **R10-F s1** | `nt-r10s3f-s1` | both of the above | training seed 1 |
| **control A1X-C** | `nt-a1x-cont-s0` (exists) | its **Thor** read at EMA 21,837 (queued; its pod read is context only, sec. 9 item 9) | R10-DD's control (one training seed) |

**How the seeds work:**
* **`--seed 0` stays in all four argvs.** A changed `--seed` refuses at resume (`refc_v3_train.py:9464-9468` at 5e83fc5c; the MM spot-checked it, SPEC sec. 8).
* **Training seed 1 = `--r10-reseed 1`** (MM Q2 (a)). On the warm restart, the sampler permutation and every RNG stream come from N, stamped in `config.json` `data_order.r10_reseed` (FROM SOURCE `r10_s3_run.py:15`).
* The gate refuses a reseed that is not ONE positive integer, and a seed-0 argv that names one (FROM SOURCE `launch_gate.py:1644-1651`).
* The gate's pair rule: R10-F's argv equals R10-H's up to the four named flags (`launch_gate.py:1441`, `:1470`).

**Why R10-F is a fair OFF arm** (SPEC sec. 1.4; MM Q1):
1. **Identical parameter set and init.** G-DVB builds the counterpart arm with the one flag flipped and requires `param_breakdown_v3` and the state_dict key/shape set to be EQUAL (FROM SOURCE `launch_gate.py:1442-1443`).
2. **Identical loss set.** The tactical decoder, `g_tac`, the TGP head and the strategic head train on their own labels in BOTH arms, and the planner feeds are detached in both.
3. **Identical data order and draws.** Common random numbers: the teacher-forcing coins are drawn in both arms (SPEC test D-4).
4. **Constants in distribution.** They are the train-set marginals, not zeros.
5. **The cut is proven, not declared.** Test D-1: in `const` mode the plan is bit-identical under any intervention on the tactical heads.

**Disclosed, by design** (MM Q10): F's constant feeds also remove the uplink path. So H − F is the live hierarchy **including its uplink training** vs none.

**Step 0** (SPEC sec. 1.4 (c)):
* R10-H's step-0 plan is A1's, bit for bit (all L8 tensors zero-init).
* R10-F's step-0 plan is A1 under K-CUT, a handicap it must adapt away from. The convergence guard (sec. 3.2) exists for exactly this.

### 2.3 Order, the stop rule, and what a seed-0 pair can and cannot decide (SPEC sec. 1.6, as written)

**Order: R10-H s0 → R10-F s0 → R10-H s1 → R10-F s1.** One run at a time, on Thor only (PI 2026-12-10: "To the moment I dont have additional GPU").
1. **R10-H s0 first.** It carries every new mechanism. The "built, tested, unreachable" class has surfaced five times, every time AFTER an arm was trained (CLAUDE.md:714). R10-H s0's post-run zerograd gate and its mechanism check are the cheapest place for a dead wire to show.
2. **R10-H s0's mechanism check runs on Thor between R10-H s0's end and R10-F s0's start** (one machine: the total time is the same in either order, and only this one keeps the stop rule's full saving). R10-F s0 starts when the check's reading exists.
3. **The pre-committed STOP RULE**, applied at the R10-H s0 mechanism check (SPEC sec. 3.8, which sec. 1.6 cites as "§3.9"; zero training, Thor).
   * **The rule:** if **K-SHUF on R10-H s0 reads DECORATIVE AND O-TGP4 on R10-H s0 reads < 1.0 PDMS headroom**, then:
     * HIER-1 cannot pass by construction;
     * **R10-F s0 is not launched, and neither is the seed-1 pair**;
     * L8 is redesigned (named next arm, sec. 6.1 STOPPED-BY-RULE).
   * Otherwise the chain runs to the seed-1 pair.
   * **The mechanism check's setting** (SPEC sec. 3.8 + `PREREG_XTAC.md` sec. 2-7, re-pointed):
     * R10-H s0 EMA-21,837 on the 2,089-token held-out navtrain selection sample (30 logs), both inference seeds, THOR;
     * three arms: OWN, K-SHUF, **O-TGP4** (the GT 4 s pose written into R10-H's TGP feed, valid 1);
     * estimator: paired log-cluster bootstrap, B 2000, every arm paired to OWN at the same inference seed;
     * the X-TAC controls C1-C7 apply.
   * **How the rule's two readings are made operational (ACCEPTED with one change, sec. 9 item 1):**
     * **DECORATIVE**: exactly `PREREG_XTAC.md` sec. 7. The cost OWN − K-SHUF has a CI that includes 0; for THIS stop rule at BOTH inference seeds (sec. 9 item 1; X-TAC's own read of A1 keeps its sealed "either"). A split across the seeds is reported to the PI and the chain continues. K-SHUF on R10-H replaces every dumped tactical feed, **including the TGP feed (F6)**, by its donor token's.
     * **"O-TGP4 reads < 1.0 PDMS headroom"**: the paired mean O-TGP4 − OWN is < 1.0 at BOTH inference seeds. This is conservative toward continuing: the stop forfeits the thesis test, so it needs no-headroom at both seeds.
   * The X-TAC kit carries the O-TGP4 arm and the TGP feed since WP11 (`tac_probe.py --s3-tgp`, `D-S3-READKIT-1`; amendment sealed, `D-XTAC-A4-SEAL-1`). The check still needs a PI read go (**R10S3-MECH**, sec. 8).
   * **ACCEPTED (sec. 9 item 2):** neither R10-F s0 nor the seed-1 pair is launched before the mechanism check has produced its reading. The check costs ~2.1 to 2.4 h of Thor (ESTIMATED, `PREREG_XTAC_AMENDMENT4.md` A4.9), once, before R10-F s0. A missing go is then a named blocker.
4. **Seed 1 = `--r10-reseed 1`** (MM Q2 (a); sec. 2.2).

**The control and the read rules:**
* **Control:** A1X-C (`nt-a1x-cont-s0`), read ONCE at EMA 21,837 (MEASURED re-read, `A1XC_VERDICT.json`):
  * P_X **84.0609**;
  * seed 0 **84.0963**, seed 1 **84.0254**;
  * hence navtest F_inf **0.0709**.
* **Every S3 run is read at EMA 21,837 only** (rulings D1/D2), with A1's pinned reader:
  * metric guard and "separated" as D3;
  * CAP guard on slice PDMS (D4);
  * a PI go per read, with the go file written by the MM only from the PI's own words (D5);
  * FAIL-BUILD clause 1 read on the run's own minting gate's G-LIVE (D6);
  * the arm's own launch-commit tree, config, reach check and EQ-A1XC (D8 (a)-(e), D9 pattern).
  * ⚠ **D1's run-finished check is `final_step == 24,956`** (FROM SOURCE `2026-12-07-r10-arm-read/code/r10_read.py:42`, `:328`). An S3 run stopped by `--stop-at-step 21837` (MM Q3) can never satisfy it. Its `summary.json` carries `r10_stop.stopped_at_step` instead (FROM SOURCE `r10_s3_run.py:245-247`). A pre-data read ruling must replace the check for S3 (open item **R10S3-READKIT**).

**What a seed-0 pair CAN decide:**
* **Whether the L8 mechanisms are live after training:** the zerograd gate plus the mechanism check on R10-H s0. This decides the stop rule.
* **A one-seed, beside-only reading** of R10-H s0 − A1X-C and of R10-H s0 − R10-F s0, each with its log/drive CI. It answers "another draw of LOGS" only.
* **R10-F's step-0 handicap and its recovery:** the size of the handicap (K-CUT on A1, from the X-TAC read; sec. 8 R10S3-XTAC-A1), and whether R10-F recovered from it.

**What a seed-0 pair CANNOT decide:**
* **HIER-1 or any lever claim.**
  * `H-ESTIM-SEED-1` (CLAUDE.md:265): a separated interval from a one-seed arm is necessary, not sufficient.
  * A same-seed replicate on the tiny rig read "separated" on 4 of 42 cells (9.5 %), about twice the nominal 5 % (INHERITED, CLAUDE.md).
  * This rig has **no training-seed floor at all**: A1X-C's outcome is BAND pending its replicate (`D-A1XC-READ-1`).
* **R10-DD**, which is a two-seed mean.
* **Init-level variance.** A reseeded warm restart varies data order and noise draws, not the init. So it **under-states F_train** against a from-scratch replicate, and this is disclosed with every F_train.

### 2.4 Cost (ESTIMATED; SPEC sec. 1.5 from INHERITED paces; MM Q3 = stop at 21,837)

| item | value |
|---|---|
| one run, 9,359 steps at 9.1-9.74 s/step, + ~2 h bind, gate and stage | **25.7-27.3 Thor-h** |
| four runs, serial | **103-109 Thor-h ≈ 4.3-4.6 days** |
| if an online-label lever is admitted (11.018 s/step) | 30.6 h per run, 123 h for four |
| mechanism check on R10-H s0 (OWN, its replicate, K-SHUF, O-TGP4, SELF) | ~2.1 to 2.4 Thor-h (ESTIMATED, `PREREG_XTAC_AMENDMENT4.md` A4.9) |
| convergence-guard sample reads, if needed (sec. 3.2): 2 snapshots × 4 runs × 2 seeds × 2,089 tokens | ≈ 2.6 Thor-h (ESTIMATED: 396 s per roll of 2,089 tokens, `AMENDMENT_XTAC_THOR.md` sec. 3, + scoring) |
| navtest reads (4) | per the R10 read kit; not priced here |

* **The L8 pace overhead is NOT MEASURED** (< 3 % ESTIMATED, SPEC sec. 1.5). The PI's cost cap is asked before the gate from this estimate (open item **R10S3-COSTCAP**), and the G-LIVE smoke holds the measured pace to it.
* **Thor disk:** one run dir is ~7.6 GB (INHERITED, registry §21). A banked-only sweep runs between runs (MM Q5; PI 12-07). The EMA snapshots at 18,717 and 21,837 of every run are kept until the HIER-1 verdict is written: the convergence guard reads them.

### 2.5 MM decisions this card is written under (SPEC sec. 8, 8.1; pre-data)

| Q | decision |
|---|---|
| **Q1** | R10-F = feeds at `const`, hierarchy losses KEPT (one variable: the wiring). F-b is OUT of scope |
| **Q2** | Seed 1 by a **reseeded warm restart** (`--r10-reseed 1`). F_train then covers data order + noise, not init (disclosed). A reseeded A1X-C is NOT queued |
| **Q3** | **Stop at the read step 21,837** (`--stop-at-step 21837`) |
| **Q4** | X-TACK / X-TACO on **A1 EMA-12,478** (sealed `PREREG_XTAC.md`) |
| **Q5** | The X-TAC read (on Thor) asks the PI for a go. The S3 cost cap is asked before the R10-H s0 gate (changed 2026-12-14: the gate cannot run while it is open; R10-WPS's 10.5 s/step is the precedent); the gate holds the measured pace to it. Banked-only Thor sweep between runs |
| **Q6** | Deferred to the S2 reads. Two dosed levers ⇒ a joint short calibration on A1's checkpoint, never two alone-calibrated doses stacked (the gate refuses the stack: `launch_gate.py:1507-1509`) |
| **Q7** | t_g = **4.0 s** (tactical band, ≤ 6 s); T_s = **10 s** (strategic band, 6-30 s) |
| **Q8** | ESCALATED TO THE PI, open. This card is written for the **UNMASKED** R10-H (sec. 7, sec. 8) |
| **Q9** | R10-H's F1-F5 at `const` only if X-TACK on A1 reads ADVERSE (SPEC sec. 3.6), by a pre-fire amendment |
| **Q10** | **The uplink stays ON in R10-H**: `--uplink-grad on` is named in both argvs and checked by G-DVB. G-LIVE lists R10-F's planner-to-`phi_tac` path as an **exact-0.0** group and R10-H's as a live group. An uplink-OFF R10-H is a named follow-up only if R10-H passes |
| **Q11** | `GRAD_UNREACHABLE_BYPASS_RULES` exempts the six modules L8 re-opens. The TGP seam field is `tgp_xy` |
| **guard** | **The convergence guard of SPEC sec. 1.6: ADOPTED as written** (sec. 3.2; outcome PASS-OFF-UNCONVERGED) |

---

## 3. Bars (SPEC sec. 1.6 / plan §4.1, as written; each definition the SPEC leaves implicit is marked ACCEPTED, sec. 9 item 1)

**Notation.**
* t ∈ {s0, s1} is the training seed; i ∈ {0, 1} is the inference seed (arms `R8_LEGAL`, `R8_LEGAL_s1`).
* PDMS_a(t, i) is arm a's navtest PDMS at EMA 21,837.
* PDMS_a(t) is its mean over i.
* Δ(t, i) = the paired mean of R10-H(t) − R10-F(t) on identical tokens at inference seed i.
* **"Separated"** is ruling D3's definition: the paired log-cluster bootstrap CI excludes 0 at BOTH cluster levels, `log_name` AND `nuplan_drive`.

### 3.1 HIER-1 (all four clauses must hold)

| clause | rule |
|---|---|
| **H1 separation** | Δ(t, i) CI-lo > 0 at log AND drive level, for **every** (t, i): both training seeds × both inference seeds (SPEC sec. 1.6) |
| **H2 size** | **mean Δ ≥ 2 × max(F_train, F_inf)**. *Mean Δ* = the mean of the four Δ(t, i) (ACCEPTED: the SPEC writes "mean") |
| **H3 families** | **TACTICAL and STRATEGIC not separated worse.** No DECIDING cell of sec. 4 is separated on its WORSE side at both inference seeds of both training-seed pairs. ACCEPTED: this mirrors H1's consistency requirement. The alternative is "at any (t, i)"; with ~6 deciding cells × 4 pairs, a single-pair trip would fire often from noise at the measured 9.5 % replicate false-separation rate (INHERITED). **Every separated-worse row at ANY (t, i) goes to the PI regardless** (standing rule; D3) |
| **H4 validity** | every control of sec. 6.3 reads its known value. A failed control means no HIER-1 verdict is drawn (FAIL-BUILD, or the control's own consequence) |

**The two floors:**
* **F_train** (SPEC sec. 1.6, as written) = max over a ∈ {R10-H, R10-F} of |PDMS_a(s1) − PDMS_a(s0)|.
  * ⚠ It comes from a reseeded warm restart, so it **under-states** the init-level floor (sec. 5).
* **F_inf** (SPEC: "that read's inference-seed floor") = max over the four S3 reads of |PDMS_a(t, 0) − PDMS_a(t, 1)|. ACCEPTED: each term is the `PREREG_R10SCR.md` §8 S1 form, and taking the max over the four reads is conservative.
  * Beside: A1X-C's navtest F_inf **0.0709** (MEASURED re-read, sec. 2.3).

### 3.2 The CONVERGENCE GUARD (MM decision: **ADOPTED as written** in SPEC sec. 1.6)

**As written:**
* Compute each arm's navtrain-sample EMA mean slope from 18,717 to 21,837.
* If R10-F's slope exceeds R10-H's by more than the sample F_inf (0.184 at A1X-C), a HIER-1 PASS is reported as **PASS-OFF-UNCONVERGED**: not a thesis claim.
* The next arm is the same pair trained to 24,956 + 6,239.
* *A1X-C's sample F_inf, MEASURED re-read:* 0.18363 (`SELECTION_A1XC.json` `F_inf`), defined there as "mean over the 4 new EMA snapshots of |s0 - s1|".

**Operational reading.** ACCEPTED (sec. 9 item 1): it changes no number or threshold, only fixes the units and scope the text leaves open.
1. **The sample read:**
   * A1's pinned navtrain-sample selection reader, as for A1X-C;
   * the 2,089-token sample, both inference seeds;
   * EMA snapshots 18,717 and 21,837. Both are in the base argv's `--snapshot-steps`, and K = 21,837 is added by `--stop-at-step` (FROM SOURCE `r10_s3_run.py:240-243`).
2. **The "slope"** is the rise over the fixed 3,120-step window: mean-PDMS(EMA 21,837) − mean-PDMS(EMA 18,717). It is thus in PDMS points, the unit of the F_inf it is compared with.
3. **Scope:** computed per training-seed pair. The guard trips if it trips at EITHER pair. This is conservative toward the thesis claim, since the guard can only downgrade a PASS.
4. **Threshold:** the S3 reads' own sample F_inf, in A1X-C's definition, taken as the max over the four runs. A1X-C's 0.18363 is quoted beside.
5. The guard is evaluated only when H1-H4 hold. Its snapshots are kept until then (sec. 2.4).

### 3.3 R10-DD, R10-SOTA and the capabilities (plan §4.1; `CAPABILITY_CRITERIA.md` §0.5)

**R10-DD**, both of:
* (D-a) **mean of PDMS_H(s0) and PDMS_H(s1) ≥ 88.1**;
* (D-b) **R10-H s0 − A1X-C separated above 0** (D3's form: CI-lo > 0 at log AND drive level) at both inference seeds. ACCEPTED: the SPEC writes "CI-lo > 0".
  * ⚠ A1X-C has ONE training seed. So D-b is a matched comparison at s0 only. R10-H s1 − A1X-C is cross-seed and is reported beside, never deciding.
  * D-b needs EQ-A1XC PASS under R10-H s0's launch tree (sec. 6.3).

**The CAP GUARD binds from S2** (`CAPABILITY_CRITERIA.md` §0.5). ACCEPTED: it is applied to R10-H s0 vs A1X-C, and a trip makes R10-DD FAIL:
* "not separated worse on any slice with n ≥ 50", at both inference seeds (ruling D3), on slice PDMS (ruling D4);
* slices with n < 50 are UNDERPOWERED and decide nothing.

**Reported, never deciding:**
* The **capability TARGETs** (binding at S3, reported per capability, PASS/FAIL).
* NC, DAC, TTC, EP and C for every comparison.
* **R10-SOTA (≥ 91.2).**
* "refcv10 is a capable driver" only when R10-DD AND every TARGET with n ≥ 50 pass (`CAPABILITY_CRITERIA.md` §0.5).

**Reporting rules that travel with every read:**
* the four families of sec. 4;
* the estimator and which variance it answers (sec. 5);
* the tier stamp;
* **every separated-worse row to the PI** (D3; standing rule);
* no bar moves after data (Rule Zero, CLAUDE.md:60).

---

## 4. The four metric families (CLAUDE.md:625, binding; per family, never pooled)

Every comparison runs on both inference seeds with the **paired episode-cluster bootstrap**:
* `taniteval.ci.paired_episode_cluster_bootstrap`, B 2000;
* cluster = `log_name`, 136 logs on navtest;
* identical tokens, B − A;
* it answers *another draw of logs* only (sec. 5).

**The comparisons:**
* **H − F** at both training seeds. This is what decides HIER-1's H3.
* **R10-H s0 − A1X-C** (R10-DD context).
* **R10-H s1 − A1X-C**: cross-seed, beside.

**ADE / FDE** are reported in addition, never alone.

| family | cells (DECIDING for H3 in **bold**; others reported) | worse side | instrument |
|---|---|---|---|
| **LONGITUDINAL** | `LON_speed_mae_mps`, `LON_along_mae_m`, `LON_accel_mae_mps2`. **Distance keeping: UNAVAILABLE**: there is no lead-agent track on the NAVSIM bridge (n 12,146; a work item, not a pass) | higher | `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-21-refcv8-wiseft/families/code/paired_families_navsim.py`, through the read kit's `dev/r10_pull_read.sh <arm> families` (controls P1-P3) |
| **LATERAL** | `LAT_cross_mae_m`, `LAT_heading_mae_deg`, `LAT_yaw_rate_mae_masked_radps` (+ unmasked), `LAT_curvature_mae_1pm` | higher | same |
| **TACTICAL** | **`TAC_traj_lat_correct`**, **`TAC_traj_lon_correct`** (trajectory-labelled lat / lon agreement) | lower | same |
| | **tactical goal-setting: `tgp_err_m`** = TGP 4 s error vs the human pose 7. The constant-velocity baseline and `beats_constant_velocity` are its SPEC E-4 echo readout, reported, not gated | higher | `2026-12-11-s3fam/code/s3fam.py` `tgp_cell` (GOALS `D-S3FAM-1`; seam field `tgp_xy`, MM Q11). It needs `tgp_xy` in BOTH arms' seams: R10-F's TGP head is built and trained, and only its feed to the plan is constant. Absent ⇒ UNAVAILABLE with reason and n, and the verdict is INCOMPLETE until it is computed |
| **STRATEGIC** (unpaused since 2026-11-16, CLAUDE.md:777) | **`s_dec_adherent`** (turn-active command adherence; at A1X-C: 4,076 windows / 113 logs, MEASURED re-read `s3fam/results/a1xc/s3fam_a1xc_minus_a1_R8_LEGAL.json`), **`s_goal_endpoint_error_m`**, **`s_goal_heading_err_rad`**. Reported only: `s_goal_route_progress_token_ratio` and `s_goal_lateral_offset_m`. ACCEPTED: these are directionless (target 1 / side-signed), so a signed delta has no "worse" side | adherence: lower; errors: higher | `s3fam.py` (GOALS `D-S3FAM-1`; REFe S_DEC / S_GOAL imported unchanged; controls P1-P4). REFe's native B 10,000 block is beside |
| | **`g_str` 10 s cell: UNAVAILABLE.** The navtest inputs carry 4 s of future (8 rows). A work item, not a pass (`D-S3FAM-1`) | — | — |

**What STRATEGIC measures here.** On the refc bridge, S_DEC and S_GOAL score the **emitted plan** against the command and the logged route. They read no strategic-layer output. So H3's STRATEGIC clause tests whether the hierarchy degrades the plan's route-level behaviour; it does not test whether L8-C's `g_str` is right.
* This is computable on a `strategic_off` seam (`D-S3FAM-1`; MM answer 2).
* At A1X-C, measured against A1, the instrument already returned one separated-worse cell: S_DEC −0.0076 [−0.0141, −0.0007] at s0 (MEASURED re-read, file above).

**Also reported per read:**
* the nine capabilities (`cap_scorecard`, `CAPABILITY_CRITERIA.md`), per capability with slice n;
* the NAVSIM sub-scores.

**Per family, never pooled** (CLAUDE.md:625 rule 1). A missing deciding cell stamps the verdict `INCOMPLETE_FAMILIES`, and HIER-1 is not reported until the cell is computed (CLAUDE.md:625 rule 3: a missing metric is a work item).

---

## 5. Estimator: which variance each interval answers (CLAUDE.md:265-275)

| interval / quantity | variance it answers | what it does NOT answer |
|---|---|---|
| PDMS Δ CI (paired log-cluster bootstrap, B 2000, seed 0, 136 logs; `nuplan_drive` alongside) and the family CIs (paired episode-cluster bootstrap) | **another draw of EPISODES / LOGS**, with models and inference draws held fixed | training run; inference run |
| **F_inf**: the 2 inference seeds `R8_LEGAL` / `R8_LEGAL_s1`, each read at both | **another INFERENCE run** (refc samples: the same checkpoint gives different plans across inference seeds) | training run |
| **F_train**: 2 training seeds (s0; s1 = `--r10-reseed 1`) | **another TRAINING run**, restricted to data order + noise draws | init-level variance (below) |

**The rules that travel with these intervals:**
* **`H-ESTIM-SEED-1` replicate rule** (CLAUDE.md:265). A separated CI is necessary, not sufficient, for a lever claim. HIER-1 therefore requires separation at BOTH training seeds (H1) and a mean above twice the larger floor (H2). Any S3 claim outside this two-seed design needs its own replicate (plan C3).
* **Disclosure 1: the reseeded warm restart under-states F_train.**
  * Both training seeds start from A1's single step-12,478 state. A reseed varies data order and noise, never the init.
  * So F_train is a lower bound on a from-scratch replicate floor.
  * And both arms inherit A1's 12,478 hierarchical steps (sec. 1 (b)).
  * Printed beside every F_train and every HIER-1 verdict.
* **Disclosure 2: A1X-C has no training-seed floor** (BAND pending its replicate, `D-A1XC-READ-1`). R10-DD's D-b is a one-seed-each comparison.
* **Disclosure 3** (`H-ESTIM-SEED-DRAW`, INHERITED, measured on another rig, not re-verified on refc): "the battery's inference-seed floor (seeds 0, 1) is likewise one draw reused" across checkpoints. F_inf from seeds 0/1 may therefore understate inference variance. Stated, not corrected.
* **Common random numbers within a pair.** H and F of one training seed share the seed, the sampler position and every teacher-forcing coin (SPEC D-4). Their difference is paired at the token level, and it is the pair's variance that F_train bounds across seeds.

---

## 6. Outcomes (committed before data), controls, and what not to conclude

### 6.1 HIER-1: outcome table. Every non-PASS row names its next arm (Rule Zero, CLAUDE.md:60)

| outcome | rule | what follows / NAMED NEXT ARM |
|---|---|---|
| **PASS** | H1-H4 hold and the convergence guard does not trip | **H-HIER-1 registered**: the first MEASURED hierarchy gain, a paper claim. Stated as "the live hierarchy incl. its uplink training vs no hierarchy", with disclosures 1-3. Named follow-up (Q10): **an uplink-OFF R10-H** (`--uplink-grad off`), to split the gain between the feeds and the uplink training |
| **PASS-OFF-UNCONVERGED** | H1-H4 hold and the convergence guard trips (sec. 3.2) | not a thesis claim. **Next arm: the same pair trained to 24,956 + 6,239** (as written; new PI cost approval) |
| **NULL** | the guard is not the issue, and H1 or H2 fails without the ADVERSE rule holding. This includes a seed split (one pair separated above, the other not, or below) | "the flat model matches": **reported to the PI as a thesis-level finding**. **Next arm (plan §4.1): strategic on navhard / EPDMS rule terms.** Rule Zero 4: the cheapest experiment, run in the same turn, is the zero-training per-path read on R10-H s1 (K-SHUF, O-TGP4, O-HYP; the mechanism-check kit) to localise which path carries nothing (ACCEPTED) |
| **NULL (FAMILY-GUARD)** | H1 and H2 hold, H3 trips | the hierarchy buys PDMS at a TACTICAL / STRATEGIC cost: every row to the PI. **Next arm (ACCEPTED, sec. 9 item 4): the uplink-OFF R10-H**. The uplink is the one mechanism by which the planner loss reshapes the tactical representation (Q10), the obvious path for trading tactical correctness for PDMS |
| **ADVERSE** | Δ(t, i) separated BELOW 0 (CI-hi < 0 at log AND drive) for every (t, i) (ACCEPTED: the mirror of H1) | the hierarchy costs PDMS: every failing row to the PI. **Next arm (plan §4.1): tactical as a selection-only prior** |
| **FAIL-BUILD** | any arm fails a build or validity control of sec. 6.3: a zerograd FAIL; an L8 group with no gradient in H; R10-F's exact-0.0 groups not exactly 0.0; a premise or reach refusal; D-1 on F not bit-identical; a non-finite declared term | the arm did not test the hierarchy: a launch/ops failure, never a refutation. **Next arm: fix and relaunch that arm** under a new gate token. A FAIL-BUILD of one arm does not void the other's run |
| **STOPPED-BY-RULE** | the stop rule of sec. 2.3 fires at R10-H s0's mechanism check | R10-F s0 is stopped; the seed-1 pair is not launched; HIER-1 is not decidable. **Next arm: the L8 redesign.** Two candidates: the **goal-allocated candidate group** (GoalFlow's goal-near anchor subset, SPEC sec. 2.1 "not in v1") if R10-H s0's fan lacks goal-consistent candidates, else **attached hierarchy features**. The measure that chooses between them is open item **R10S3-STOP-NEXT**, fixed before the check runs |

**Admitted levers inside the outcomes.** An admitted S2 lever's own validity clause is reported per arm, beside, for example R10-WPS's DOSE-MEAN band. It decides neither HIER-1 (both arms carry the lever) nor R10-DD. An admitted dosed lever runs at ONE FIXED weight, identical in H and F, its controller OFF (sec. 9 item 3), so the twins differ in the L8 switch only. Each arm's dose share is reported beside. Under `--stop-at-step`, grad-share rows scheduled after 21,837 never fire.

### 6.2 R10-DD: outcome table

| outcome | rule | NAMED NEXT ARM |
|---|---|---|
| **PASS** | D-a, D-b, and the CAP GUARD hold | refcv10 is the programme's first hierarchical model at DD level. The capability verdict per `CAPABILITY_CRITERIA.md` §0.5 |
| **FAIL** | any of D-a, D-b or the CAP GUARD fails | **Plan §4.1:** name the sub-score that misses, read R10-H's fan ceiling, and pick the next lever by attribution: **L6 RL** if EP/TTC; **L5 cameras** if the E-FOV bound was large; **L7 backbone** if G4 says the trunk. A CAP trip sends every failing slice to the PI |

### 6.3 Controls that must read known values (a failed control is reported, never dropped)

| id | control | known value | where |
|---|---|---|---|
| **C-ZG** | the post-training zerograd gate of each run, on the step-21,837 state (SPEC sec. 2.6) | **PASS.** R10-H: no L8 group untrained (TGP head, `r10_goal_mod`, `r10_goal_sel`, the six re-opened strategic modules `_R10S3_REOPENED_ROWS`). R10-F: only the two goal-path groups dead (pre-registered `_R10S3_F_DEAD_ROWS`, `launch_gate.py:1478-1480`); every other L8 group trained. ⚠ That `zerograd_allow_from_gate.py` derives R10-F's allow-list from those rows is UNVERIFIED here (open item **R10S3-ZG-F**) | `zerograd_gate.json` per run |
| **C-UPLINK** | the planner-to-`phi_tac` probe (Q10) | **R10-F: EXACTLY 0.0**; R10-H: non-zero; the control group `core.decoder.*` live in both | the minting gate's `evidence/G-LIVE.json` (D6 pattern; `launch_gate.py:1444-1448`) |
| **C-LIVE** | G-LIVE groups | H: non-zero gradient on the TGP head, `r10_goal_mod`, `r10_goal_sel`, the six strategic modules. F: `r10_goal_mod` / `r10_goal_sel` EXACTLY 0.0. Every declared term finite | same |
| **C-DVB** | H == F build | parameter count and key/shape set equal; built hier feed = the arm's; `uplink_grad` True in both | G-DVB evidence |
| **C-LEAK** | SPEC sec. 2.5 leak tests at each launch commit (G-SUITE), each with its RED arm | **E-1** goal point and situation nodes information-disjoint, with a powered control; **E-2** the eval forward bit-identical under replaced future poses and every label key; **E-3** teacher/coin refused in eval, and a training forward without them raises | `stack/tests/test_r10_leaks.py` (FROM SOURCE header) |
| **C-ECHO** | E-4, reported, not gated | the TGP beats the constant-velocity baseline (`beats_constant_velocity`), else the "goal" is an ego echo | s3fam `tgp_cell` |
| **C-D1** (ACCEPTED, read-time) | D-1 on the TRAINED R10-F s0 EMA-21,837, the first 20 tokens of the navtrain sample (`--d1-scale 2.0`; sec. 9 item 9), both seeds: every tactical-head parameter ×2 (X-TAC's `D1_PREFIXES` = WP7's list) | plan **bit-identical** (tol 0, or 1e-4 m only under `PREREG_XTAC.md` answer 7's fallback). Positive control: the same intervention on R10-H s0 moves the plan on ≥ 1 token | X-TAC `K-CUT_D1` pattern |
| **C-EQ** | **EQ-A1XC** (ruling D8 (d)) under each S3 arm's launch tree | A1X-C's `ckpt_ema_21837.pt` re-rolled on SMOKE20 reproduces its **Thor** read's SMOKE20 rows, every token, both seeds, ≤ 1e-4 m max abs. PASS ⇒ paired against that Thor read. FAIL ⇒ A1X-C re-read on that tree first (new PI go) | read kit `code/eq_a1xc.py` |
| **C-EQHF** (ACCEPTED, sec. 9 item 8) | H and F of a training-seed pair are paired under ONE eval tree | if their launch commits differ: R10-H's EMA-21,837 re-rolled under R10-F's tree on SMOKE20 reproduces R10-H's own rows ≤ 1e-4 m at both seeds, before any H − F pairing | read-kit extension |
| **C-PREM** | `s3_premises` | bridge files byte-equal to `BRIDGE_PINS`; the run record carries `L8_ARGV` with the arm's feed; the seam carries `tgp_xy`; the const-table md5 (F) equals the sealed one | `2026-12-11-s3fam/code/s3_premises.py` |
| **C-REACH** | D8 (c) reach check for S3 | the loaded model carries `r10_tgp`, `r10_goal_mod`, `r10_goal_sel` and `_r10_hier_feed` == the arm's; refuse otherwise | `r10_reach.CHECKS`: **no S3 entry yet** (R10S3-READKIT) |
| **C-RUN** | the run finished as registered | `summary.json` `done` true with `r10_stop.stopped_at_step` 21,837 and `steps` 24,956; F-3 (LR and EMA of a stopped run = a full run's for k ≤ K) green at the launch commit | replaces D1's `final_step` check for S3 (R10S3-READKIT) |
| **C-COUNT** | scorer count guards, the launcher's per-roll K0 and KD identity on Thor (`cuda_controls.json`), families P1-P3, s3fam P1-P4 | PASS / exact (P1 self-pair 0 with [0, 0]; P4 a mutated pairing reads non-zero) | read kit; s3fam |
| **C-XTAC** | the mechanism check's C1-C7 | as sealed in `PREREG_XTAC.md` sec. 5 | X-TAC kit |

### 6.4 What NOT to conclude

* **A PASS** is a gain of the live hierarchy **incl. its uplink training**:
  * over a twin that keeps the hierarchy's losses;
  * on top of A1's 12,478 hierarchical steps;
  * at a training floor that under-states init variance.

  It is not "a hierarchy beats a flat model trained alike from scratch".
* **A seed-0 H − F difference**, separated or not, is not a HIER-1 reading (sec. 2.3).
* **O-TGP4 and every O-* arm** inject ground truth (T0): a ceiling, never driving performance.
* **R10-DD** at a two-seed mean says nothing about the hierarchy. It is HIER-1 that attributes.
* **A NULL** says this L8 build, at this scale and init, adds nothing measurable on NAVSIM navtest. It does not say a hierarchy cannot.

---

## 7. Admissibility (CLAUDE.md:487 goal-input rule; CLAUDE.md:522 labels / inference rule; CLAUDE.md:807 measured ego motion; CLAUDE.md:775 nav is an input)

1. **The TGP is a PREDICTED goal computed from vision: admissible.** FROM SOURCE (`refcv10_tgp.py` header at bc588869):
   * The TGP is one learned query plus 2 decoder layers of its own.
   * It cross-attends the scene hook's **DETACHED agent and BEV tokens** (perception computed from the cameras) through its own projections.
   * Its 11-dim condition is the nav one-hot (4), measured ego motion (v0, a0, ω0, κ0) from the observed window `poses[:, :n_past]` (4), and `g_str` (3, detached).
   * At eval **the plan always receives the TGP's own detached prediction**. The teacher setter is REFUSED in eval, and a training forward with no teacher set raises (E-3).
   * The GT goal (`traj_tgt` slot 5 = 4.0 s) is used only as a training label and teacher feed. That is label-time privileged and admissible.
   * The goal is predicted, not supplied, so it also avoids the "a supplied route is optimistic by construction" trap (CLAUDE.md:487 section).
2. **No goal input carries the situation classifier's output.** FROM SOURCE:
   * the TGP takes **no tensor of the tactical behaviour decoder** (SPEC sec. 2.1; MM Q8 decision: "the new TGP takes NO input from the tactical decoder's situation queries (by construction)");
   * `g_str` comes from `StrategicCtx` over the detached pooled sequence plus the nav command (SPEC sec. 2.3), not from the tactical decoder;
   * **E-1** measures the TGP and the situation nodes (the five situation logits AND their query states) **information-disjoint** on the real tiny `RefCV3Model`, with `goal_provenance.audit_arm` + `assert_information_disjoint`, a powered control and a RED arm that wires the condition to the goal logits (`test_r10_leaks.py`).
   * **⚠ The EXISTING maneuver path is NOT covered by this statement (PI question Q8, OPEN).**
     * The behaviour decoder's self-attention runs over all 38 queries, mixing the five situation queries (YIELD + four TRAFFIC_LIGHT_*) into the 16 lat/lon action queries. Those queries feed the refcv8 posterior and constraints into allocation, phi, selection and the tac8 prior (FROM SOURCE `refc_v3.py:1040-1048`; `refcv6_tactical.py:404` MM-spot-checked).
     * The only guard checks hypothesis NAMES (`refcv8_conditioning.py:852-858`).
     * Measured on the tiny build only (INHERITED, SPEC sec. 8.1): attention mass on the situation queries ≈ uniform (0.131 vs 5/38); a swap moves the lateral logits by up to 0.085 and flipped the selected candidate in 1 of 4 rows.
     * L8-B (maneuver teacher forcing) trains selection to trust this posterior MORE.
     * **This card is written for the UNMASKED R10-H.** On the trained R10-H s0, E-5 (`measure_tac_situation_mixing`) is reported to the PI, beside and never a bar (ACCEPTED).
3. **Inference inputs: vision + nav + measured past ego motion.** No privileged channel.
   * **Vision:** the camera frames.
   * **Nav:** the nav command. "Nav is an INPUT at training AND inference" (CLAUDE.md:775).
   * **Measured ego motion and its history**, never steering: PI 2026-10-17, CLAUDE.md:807-811; "measured ego motion" here is the observed pose window only.
   * The same input set is stated for every refcv10 read (`CAPABILITY_CRITERIA.md` §0.2). **No future pose, label, map or agent ground truth reaches an eval forward**: E-2 proves the eval forward bit-identical under replaced future poses and every label key, with RED arms.
   * The CLAUDE.md:522 "VISION ONLY" ruling binds the **situation classifier** (`head_img`); S3 adds no classifier input.
   * **Labels are label-time privileged and admissible under the labels-may-use-ego ruling:**
     * the TGP's 4 s ego future;
     * the strategic target, the ego position at T_s = 10 s from the navtrain log poses;
     * the maneuver GT tags.

---

## 8. Open items (each with its owner) and MM questions

| id | what | owner | blocks |
|---|---|---|---|
| **R10S3-PREREG** | **CLOSED.** This file is the sealed card (2026-12-15); its sha256 is in `PREREG_R10S3.sha256`, its git blob in `_R10S3_PREREG_BLOB`. Was: seal this card: sha256 + git blob into `_R10S3_PREREG_BLOB` | MM | every S3 token |
| **R10S3-ADMITTED** | **CLOSED.** Admitted: **none** (no dosed lever). Own-card outcomes: r10bev ADVERSE, r10wps INVALID-DOSE. Was: the S2 levers admitted after the R10-WPS read and the R10-BEV relaunch. R10-SCR read ADVERSE (INHERITED, `D-R10SCR-READ-1`); its selector fix is pending. **The bars do not depend on the set:** H and F carry the same set (pair rule), so it cancels in H − F; R10-DD claims the composed arm and attributes nothing among levers. `()` (none) is a valid decision. **Admission rule (MM, written 2026-12-14 before the R10-BEV and R10-WPS navtest reads): a lever is admitted only if its own sealed card reads PASS. NULL, ADVERSE, FAIL-BUILD and INVALID-DOSE are not admitted; S3 does not wait for a relaunch unless the PI orders it.** Two dosed levers need Q6's joint calibration first | MM (reviewed code change to `R10S3_ADMITTED_S2`) | every S3 token |
| **R10S3-COSTCAP** | the s/step stop line, asked before the pins commit from the estimated pace; the gate refuses a MEASURED G-LIVE pace above it. Precedents (INHERITED): A1X-C 9.8, R10-WPS 10.5, R10-SCR 13.0 | **PI** | R10-H s0 fire (and each arm: one arm's approval does not extend to another) |
| **R10S3-STR-LABELS** | **CLOSED.** Built on Thor, md5 `18b3d237d90b68857bfe70682c237357`. Was: build the T_s = 10 s strategic label store on Thor (WP4 tool); its md5 into `_R10S3_STR_LABELS_MD5` | MM (WP10) | every S3 token |
| **R10S3-HIER-CONST** | **CLOSED.** Built on Thor, md5 `a48c80105681d64c57d3a75f5f327b8f`. Was: build `r10_hier_const.json` on Thor (WP3 tool, train-set marginals); its md5 into `_R10S3_HIER_CONST_MD5` AND `s3_premises.CONST_TABLE_MD5` | MM (WP10) | R10-F tokens, R10-F reads |
| **Q8** | is the tactical decoder's self-attention masked between the situation and action queries? | **PI (pending)** | see the note after this table |
| **R10S3-XTAC-A1** | **CLOSED.** Read: LOAD-BEARING (K-SHUF cost +11.06 / +10.41 PDMS, log CIs exclude 0 at both inference seeds; X-TACO NO-HEADROOM; K-CUT -15.07 / -15.53); Q9's ADVERSE branch does not apply. Was: the sealed X-TAC read on A1 EMA-12,478. Its X-TACK outcome decides Q9: if ADVERSE, R10-H is respecified with F1-F5 at `const` by a pre-fire amendment. It also sizes R10-F's step-0 handicap (K-CUT) | PI read go, then MM | the R10-H s0 fire, if Q9's branch is to be honoured |
| **R10S3-MECH** | **CLOSED 2026-12-14.** The kit and its amendment are built (`D-XTAC-A4-SEAL-1`, `D-R10S3-THORKIT-1`); the PI's read go is STILL OPEN. Was: extend the X-TAC kit for R10-H s0: an **O-TGP4** arm; the TGP feed (F6) in `FEED_NAMES` for K-SHUF; `tgp_xy` dumped. Plus its pre-data amendment fixing sec. 2.3's operational stop rule. Plus a PI read go | MM (build agent), PI (go) | the stop rule; hence R10-F s0 and the seed-1 launch (sec. 2.3) |
| **R10S3-STOP-NEXT** | **CLOSED 2026-12-14.** Fixed pre-data: the goal-nearest allowed candidate beats the own pick by >= 1.0 true PDMS at both inference seeds -> attached hierarchy features, else the goal-allocated group (`stop-next/GOAL_NEAREST.md`, `D-S3-STOP-NEXT-1`). Was: the measure that chooses between the two STOPPED-BY-RULE redesigns, e.g. a fan read of goal-consistent candidates near the GT 4 s pose | MM, before the mechanism check runs | STOPPED-BY-RULE's next arm |
| **R10S3-READKIT** | **CLOSED 2026-12-14.** Built (`D-S3-READKIT-1`, `D-S3-OUTCOME-1`, `D-S3-FAMINPUT-1`, `D-S3-TGPSEAM-1`). Was: the S3 read kit: `r10_read.ARMS` + `r10_reach.CHECKS` entries for `r10s3h` / `r10s3f`; an **H − F pairing mode** (today the kit pairs arm vs A1X-C); F_train / F_inf / H1-H4 / the guard; the sample reads at 18,717 / 21,837; **the run-finished check rewritten for `--stop-at-step` (C-RUN)** by a pre-data ruling; the `s3_premises` call; `tgp_xy` in both arms' seams; C-D1 and C-EQHF | MM (build agent) | every S3 read |
| **R10S3-ZG-F** | **CLOSED 2026-12-14.** The kit copied A1's list, which was wrong for BOTH arms; it now derives the list per arm (`D-R10S3-ZG-ALLOW-1`). Was: confirm the post-run zerograd allow-list of an `r10s3-f` run includes `_R10S3_F_DEAD_ROWS`; otherwise R10-F FAILs its gate by design | MM | R10-F done-marker |
| **R10S3-REHEARSE** | **CLOSED 2026-12-14.** Run on A1's real `ckpt.pt` for both arms (`D-S3-WARM-1`); re-run it on the launch tree if `refc_v3_train.py`, `refcv10_s3_resume.py` or `r10_s3_run.py` changed since. Was: the MM's rehearsal of the union warm restart and `--r10-reseed` on A1's real `ckpt.pt`. Neither the gate nor any test exercises them on a real checkpoint (`D-S3-GATE-1`) | MM | R10-H s0 fire; R10-H s1 fire |
| **PI read go's** | one per navtest read (D5) and one for the mechanism check (Q5) | **PI** | each read |

**Q8 and the masked R10-H.** This card is written for the **UNMASKED** R10-H. A PI ruling to mask becomes a pre-fire amendment, which:
* names `--r10-tac-sit-mask` (scope `all`; WP7 MEASURED on the tiny build that the `action` scope leaks through layer 2) in **both** arms' argvs, keeping the pair one-variable;
* adds its G-DVB entry;
* discloses that masking breaks A1's warm-restart identity.

If the ruling arrives after an S3 arm has trained, nothing trained is re-labelled (MM Q8), and a masked pair is a new pair.

**How this card is amended** (the R10-WPS pattern):
* `PREREG_R10S3_AMENDMENT<n>.md` + its sha256, written and sealed BEFORE the data it concerns;
* "what does not move" stated explicitly;
* never a bar moved after data (Rule Zero, CLAUDE.md:60).

**MM questions of the draft (answered in sec. 9):**
1. Do the proposed operational readings stand?
   * sec. 2.3: DECORATIVE at either seed AND O-TGP4 < 1.0 at both seeds (answer: at BOTH seeds);
   * sec. 3.1: H2's mean over four cells, F_inf as the max over the four reads, H3 at both seeds of both pairs;
   * sec. 3.2: slope = the window rise, per pair, trip at either pair, threshold = the S3 sample F_inf;
   * sec. 3.3: D-b at log AND drive, the CAP GUARD gating R10-DD.
2. Does the seed-1 pair wait for the mechanism check (sec. 2.3)?
3. If a dosed lever is admitted: per-arm controllers (the twins may diverge in dose), or a fixed dose in S3 so H and F differ in one flag only?
4. Should NULL (FAMILY-GUARD) name the uplink-OFF R10-H as its next arm (sec. 6.1)?

## 9. MM decisions on this draft (MM 4a3d05, 2026-12-11, pre-data: nothing trained, nothing read)

The card stays a **DRAFT** until the open items of sec. 8 close; these decisions are binding for the sealed text.

1. **The PROPOSED operational readings are ACCEPTED, with one change to the stop rule.** The stop rule fires only if K-SHUF on R10-H s0 reads
   DECORATIVE at **BOTH** inference seeds AND O-TGP4 reads < 1.0 PDMS headroom at both seeds. Stopping kills the programme's main experiment, so it
   needs the stronger reading; a split across inference seeds is reported to the PI and the chain continues.
2. **Yes: the seed-1 pair waits for the mechanism check**, and since 2026-12-13 so does R10-F s0 (sec. 2.3 item 2): the pod is gone and Thor does one
   thing at a time. Cost ~2.1 to 2.4 h, once.
3. **A dosed admitted lever gets a FIXED dose in S3, identical in H and F.** Its controller is OFF in both arms; the weight is the **time mean of its S2
   arm's weight in effect from its first step to the read step 21,837** (the step-weighted mean of `dcb_w_eff`, 3 significant digits, MEASURED from
   that arm's `metrics.jsonl`, stamped in the card before the fire). CHANGED 2026-12-14, pre-data and before any R10-BEV result: the earlier draft took
   the weight AT 21,837. One dose reading mostly measures its batch, so that value is whichever clamp edge the last batch pushed it to, not the dose the
   arm was trained and read at (`2026-12-05-r10bev-build/dose-noise/DOSE_NOISE.md`). H and F then differ in the L8 switch only. Each arm's dose share is reported beside, never a bar; a share outside the lever's band in BOTH arms is reported to the PI.
4. **Yes: NULL (FAMILY-GUARD) names the uplink-OFF R10-H as its next arm** (the planner gradient into `phi_tac` is the first suspect when PDMS rises
   while a TACTICAL / STRATEGIC cell falls).
5. **Admissibility wording (sec. 7):** "inference reads vision + nav (an input, PI) + MEASURED past ego motion incl. yaw rate (PI ruling 2026-10-17,
   GOALS `D-PI-YAWRATE-1`); no steering angle, no privileged channel; no goal input carries the situation classifier's output."
6. **NEW DESIGN FACT (MEASURED 2026-12-11, GOALS `D-S3-WARM-1`, retraction `R-S3-A1STR-1`): A1 trained under `--no-strategic`, so R10-H's strategic
   layer starts from INIT values** (`gstr_film`, `nav_to_str` exactly 0) with fresh Adam state, and must be learned within the ~9,359 warm-restart
   steps. Consequences for this card:
   * sec. 6.4 gains: a NULL HIER-1 cannot by itself separate "the hierarchy does not help" from "the strategic layer did not converge from init in
     9,359 steps";
   * reported beside, per arm: the strategic loss (`r10_str`) and the STRATEGIC family's S_GOAL on the navtrain sample at 18,717 and 21,837 (the same
     two snapshots as the convergence guard); a strategic loss still falling by more than its own step-to-step noise at 21,837 is flagged
     STRATEGIC-UNCONVERGED beside the outcome;
   * **named next arm for NULL with STRATEGIC-UNCONVERGED (HYPOTHESIS, PI to approve compute):** a strategic pre-fit -- the six re-opened modules trained
     on A1's frozen features against the strategic labels before the S3 warm restart, then the same pair.
7. **New open items (owners):** R10S3-READKIT and R10S3-MECH -> WP11 (an S3 read kit: accept a `--stop-at-step` run's `final_step` = its stop step,
   an H-F pairing mode, an S3 reach check; X-TAC's O-TGP4 arm and the TGP feed in `FEED_NAMES`); R10S3-ZG-F -> WP10 (R10-F's post-run zerograd
   allow-list names its dead-by-design goal-path groups, and R10-H's must NOT).
8. **C-EQHF and the run-finished record (MM, 2026-12-11, after WP11):** both arms of a training-seed pair launch from ONE commit where the chain
   allows it; if their launch commits differ, the Thor re-roll of R10-H's EMA-21,837 under R10-F's tree (open item `R10S3-EQHF`) runs before `pair_hf`.
   The run-finished check (C-RUN) needs the supervisor to finish a `--stop-at-step` run and keep the trainer's `r10_stop` record: the tip's supervisor
   does neither (`D-S3-SUP-1`, open item `R10S3-SUP`, WP12). The outcome logic (H1-H4, the guards, the outcome table) is open item `R10S3-OUTCOME`.
9. **The reads move to Thor (MM, 2026-12-13, pre-data; the A5000 pod ended).** Edited in this draft: the backend, the order in sec. 2.3, the costs in
   sec. 2.4, and the controls whose reference rows were the pod's (C-EQ, C-COUNT; X-TAC C1 -> C1-THOR in `PREREG_XTAC_AMENDMENT4.md`, sealed
   2026-12-13). **No bar, estimator, outcome row, arm, token set or seed changes.**
   * Every A1X-C number printed in this card (84.0609, 84.0963, 84.0254, F_inf 0.0709; sample F_inf 0.18363) is a POD number: context only. The Thor read
     of A1X-C replaces the navtest ones in R10-DD's D-b, the CAP GUARD and the beside rows. The sample F_inf stays "beside" and decides nothing, so it is not re-read.
   * C-D1 runs on the first 20 tokens of the navtrain sample with `--d1-scale 2.0`, not on SMOKE20.
   * Serial schedule (ESTIMATED): 103-109 h of training + ~12-13 h of reads and checks = **~115-122 Thor-h, about 5 days**.
   * Kit: `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-r10s3-thor-read/`. Go files: one per navtest read, one for the sample reads and C-D1, one for the mechanism check.
10. **The seal (MM, 2026-12-13):** the sealed card's FIRST LINE says SEALED with the date (no DRAFT, no NOT SEALED) and `PREREG_R10S3.sha256` beside it
   carries the sha256 of its bytes. `close_s3_pins.py` (`FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-r10s3-close-pins/`) refuses anything else.
11. **The text follows these decisions (MM, 2026-12-14, pre-data: before any S3 arm was bound and before the R10-BEV and R10-WPS reads).** PROPOSED is now ACCEPTED wherever items 1-9 accept it. Three body texts still said the
   opposite of a decision and are corrected: sec. 2.3's stop rule ("EITHER" -> BOTH inference seeds, item 1; `r10_s3_outcome.py` always had BOTH), the note under the outcome table (per-arm dose controllers -> one fixed
   weight, item 3; the gate profile already forbids the controllers), and C-D1's tokens (SMOKE20 -> the first 20 sample tokens, item 9). No bar, estimator, arm or outcome row moves. `seal_s3_card.py` (close-pins kit) fills
   the remaining facts at the seal and refuses any text before this section that still says PROPOSED or DRAFT.
