# PREREG R10-SCR — the joint online per-term PDM scorer (refcv10 L2b)  ·  **SEALED 2026-12-05 by the Master Mind (pre-data; §8 amendments bind)**

Drafted 2026-12-04 by the Architecture & Inference build agent for the Master Mind (MM). The MM seals it (writes its git blob into `launch_gate._R10_PREREG_BLOB`, closing open item `R10-PREREG`) before any launch. Nothing here has been run on Thor, a pod, or NAVSIM. Evidence classes: MEASURED (this build, `logs/`), INHERITED (plan / registry, not re-verified here), ESTIMATED, HYPOTHESIS.
Sources: `REFCV10_PLAN.md` §3 L2 and §4.1 row S2 (PI-approved 2026-12-04), `CAPABILITY_CRITERIA.md` §0.5 (GUARD), REFe P6 (`SPEC_P6_PAPER_FAITHFUL.md`, `online_labeller.py`).

## 1. Question and the ONE lever
Does a per-term PDM scorer trained **jointly, online, on the model's own fan** (labels from the pinned NAVSIM v1.1 scorer, lag 0, scorer context un-detached) and used as the **inference selector** (navsim_v1 aggregate of the heads) raise NAVSIM v1.1 navtest PDMS over A1X-C?

* Arm **R10-SCR** = `nt-a1x-cont-s0`'s argv + exactly ONE lever (`--online-pdm-scorer`, with its dose `--w-r10-scorer 1.0` and the lever's own plumbing flags). `ARGV_r10scr_s0.json` + `ARGV_DIFF_vs_A1XC.txt` show the whole difference (only `--out` and the lever's flags).
* **Control = A1X-C** (`nt-a1x-cont-s0`): same seed 0, same warm restart from A1's step-12,478 `ckpt.pt`, same schedule (24,956 steps, cosine re-spanned), same data, same EMA. R10-SCR trains the same number of steps from the same state.
* What the lever changes, and nothing else:
  1. five new per-candidate heads (NC, DAC, TTC, C, EP; 81,925 parameters at hidden 256, MEASURED) on `[q_k | phi_k | 8 geometry]`; q_k is the emitting pass's query, NOT detached, so the PDM loss reaches the decoder, the BEV/agent tokens and the trunk; the fan geometry fed to the heads is detached;
  2. one new pointwise BCE loss term (never a rank loss) on labels = NAVSIM v1.1 PDM sub-scores of all N = 149 candidates of each training token, scored online (`refcv10_labeller.py`: A1's `knots_to_navsim` spline, then REFe's `score_plans`);
  3. at inference (`model.eval()` only) the rank key is `log(NC·DAC·(5 TTC + 5 EP + 2 C)/12)` of the heads over the survivors (reach, ceiling and emit masks unchanged). In training the rank score `sel_score_v3` is **bit-identical** to A1X-C's (MEASURED, `tests/test_r10_scorer.py::test_lever_on_leaves_the_TRAINING_forward_of_A1XC_bit_identical`).
* DDC is an auxiliary in the plan and is **not** trained (stated, not silent).
* Inference inputs are vision + nav + measured ego motion. Labels are privileged and exist only at label time. No goal input, no situation-classifier output, no ego channel is added.
* Unavoidable cost the lever carries: the labeller CPU work (§7) and a new warm-restart route that admits the new heads (`refcv10_resume.py`, narrow and tested).

## 2. Bars (copied from the plan; PROPOSED, the MM seals)
**LEVER-PASS** (`REFCV10_PLAN.md` §4.1 row S2):
* navtest paired Δ vs A1X-C, CI-lo > 0 at **log AND drive level**, at **both inference seeds** (refc samples); and
* mean Δ ≥ max(1.0, 2 × F_inf), F_inf = the inference-seed floor of the rig (MEASURED on A1 at the read; ≈ 0.30 m ADE on the refav1 rig is a different quantity and is not this floor); and
* **guard:** none of NC, DAC, TTC, EP separated worse than A1X-C (paired CI-hi < 0).

**CAP GUARD** (`CAPABILITY_CRITERIA.md` §0.5, binding from S2): R10-SCR must not be **separated worse** than A1X-C on **any capability slice with n ≥ 50** (paired CI-hi < 0 at both inference seeds), CAP-1 … CAP-9. Slices with n < 50 are UNDERPOWERED and decide nothing. **CAP-7 (fan content) and CAP-8 (selected-trajectory quality: PDMS and sub-scores, selection regret, selected percentile, C, comfort/jerk) are the capabilities this lever is expected to move**; they are reported per capability, never pooled, with slice n, estimator and tier. ADE/FDE to the human are reported, never a bar.

Reporting rules that travel with the read (CLAUDE.md): all four metric families per eval (longitudinal, lateral, tactical, strategic: STRATEGIC reported per its status at the read, never silently omitted); estimator named (paired log-cluster bootstrap, B 2000, the question answered is *another draw of tokens*, not *another training run*); tier stamped (NAVSIM v1.1 navtest, non-reactive open loop = T1-family); **every separated-worse row goes to the PI**. The human-likeness trade (PDMS-best picks are further from the human log on every computable family, E-NS-HEAD, INHERITED) is reported beside PDMS.

## 3. Outcomes, both committed in advance
| outcome | rule | what follows |
|---|---|---|
| **PASS** | LEVER-PASS and the CAP GUARD both hold | the lever enters S3 (the refcv10 main run). The **claim** (H-R10-SCR-1) waits for a seed-1 replicate, which S3's two-seed design supplies (H-ESTIM-SEED-1: a separated CI from one training seed is necessary, not sufficient). |
| **NULL** | the guard holds but LEVER-PASS fails (Δ not separated, or Δ below the floor) | **not admitted. Named next arm: a LoRA scoring trunk (L7-NS-4 Stage C; REFe Level 3's verdict as the prior).** Before writing the verdict the agent answers Rule Zero 4: what is the cheapest experiment that could still make this work (candidates: a larger `--w-r10-scorer` dose, a pointwise-label subset restricted to the top-K survivors, the labelled-pipelined variant of §7), and whether it was run. |
| **ADVERSE** | the guard fails: any of NC, DAC, TTC, EP, or any CAP slice with n ≥ 50, separated worse | not admitted; every failing row goes to the PI. **Named next arm: Hydra-W style re-weighting of the per-term BCE (the safety terms up-weighted, EP down-weighted) for SCR.** |
| **FAIL-BUILD** | the run's own G-LIVE reading shows `r10_n_labelled` < the batch on any logged row, or any head group at exactly 0.0 gradient, or the labeller failure guard trips | the arm did not test the lever. It is a launch/ops failure, not a refutation; fix and relaunch (Rule Zero: a refutation is a waypoint). |

Rule Zero applies in both directions: a miss is reported as written and the next arm runs in the same turn; a bar is never moved after the data.

## 4. Controls that must read as registered (all built; CPU-checked here unless noted)
* **Reachability (CLAUDE.md "built, tested, unreachable"):** argparse → `_pin_r10` → `attach` → `decoder.r10_scr` → forward `out['r10_term_logits']` → `scorer_loss` → `loss + w·l10` → backward → every head tensor AND the decoder's own tensors (q not detached) read non-zero gradient (MEASURED, tests). Hop table with file:line in `README.md`. **Not run here:** the `compute_losses_v3` hop and the full-trainer step (the rig's tactical vocabulary refuses the CI corpus); it is exercised by G-LIVE on Thor.
* **Zero control:** the labeller-OFF arm (`REFCV10_LAB_MUTATE=no_labels`) reads loss exactly 0.0 and gradient exactly 0.0 on the heads and the decoder (MEASURED).
* **Deleted-line mutation:** removing the `out['r10_term_logits']` emission makes the loss raise by name (MEASURED). The core's key whitelist (`refc.py:5378`) silently dropped `r10_*` before the fix: found by this test, the class of defect this programme keeps paying for.
* **Label identity:** a stale fan (`REFCV10_LAB_MUTATE=stale`) is refused by the sha256 check (MEASURED).
* **Default disables nothing silently:** `--w-r10-scorer` defaults to 0.0 (the zero-default invariant) and the r10scr profile names both the switch and the weight; the pin refuses either without the other (MEASURED).
* **Warm restart:** only `core.decoder.r10_scr.*` may be missing from A1's `ckpt.pt`; optimiser moments re-keyed by position and verified equal; EMA shadow gains exactly the new tensors (MEASURED, CPU).
* **Open items the MM must close before a token can PASS:** `R10-PREREG` (this file) and `R10-LABEL-ENV` (§7).

## 5. Reads and replicates
One navtest read of R10-SCR and A1X-C on the same 12,146 tokens, B_POD backend with its K0-POD identity control, both inference seeds. A1X-C's read is the matched control (it is already the S1a read). The lever claim needs a training-seed replicate (S3).

## 6. What NOT to conclude
* A PASS says the lever moved navtest PDMS over A1X-C **at this one training seed**; it is not a lever claim before the replicate.
* The REFe precedents (+3.79 scorer-only, +2.38 online-label retrain) are MEASURED on REFe's architecture and are priors; their transfer to a diffusion fan is HYPOTHESIS (`REFCV10_PLAN.md` L2).
* Selection-by-heads changes the **pick**, not the fan: CAP-7 fan-content metrics move only through the un-detached trunk gradient.

## 7. Cost and the labeller environment (read before sealing)
* **Overhead, ESTIMATED** (`logs/smoke_cpu_r10.json`): the real PDM label cost is **INHERITED** (1.17 cpu-s/token on the pod, via the L7-NS-4 card) and NOT measured here (the dev-box navsim venv is v2: no `COMFORTABLE`; no navtrain token exists on this box). Measured: spline conversion 1.84 cpu-s per step (16 × 149 candidates), heads 0.02–0.03 s, pool round trip ≪ 0.1 s. At batch 16: ≈ 18.7 + 1.8 = 20.5 cpu-s per step ⇒ **+2.6 s/step at 8 workers, +3.4 s at 6, +1.7 s at 12**. Against A1's 9.146 s/step on Thor (MEASURED) ⇒ **≈ 11.7 s/step, ≈ 40.6 h** for 12,478 steps (8 workers), ≈ 43.6 h at 6. This **exceeds the 9.8 s/step cap** of the PI cost record that A1/A1X-C used ⇒ a new PI cost approval (≈ 12 s/step) is required. It also assumes the labeller workers do not slow the 6 data-loader workers and the trainer on Thor's CPU (UNVERIFIED; Thor was not touched).
* **Cheapest faithful variant if that is too slow (not built, the lever is unchanged):** hide the labeller behind the backward. Submit the labels right after the forward, run `backward` on the main loss, collect, then `backward` on the r10 term. Same lag-0 labels, same gradient (the sum of two backwards before the clip), ~60 % of the step is backward so most of the +2.6 s hides. It touches the trainer's step and the gradient-share/conflict readers (they read `losses["loss"]`), so it is a separate build, not done here. A labelled-subset variant (e.g. the top-32 survivors) cuts the label cost 4.6× but changes the lever; it is a different arm, not a silent edit.
* **Environment (open item R10-LABEL-ENV):** the labeller needs NAVSIM v1.1 + nuplan-devkit + REFe's `navsim_pdm_targets.py` importable on the launch host (the 12-02 read scored on the pod; whether the stack exists on Thor's aarch64 is UNVERIFIED) AND a NAVSIM v1.1 metric cache for **every** train token (99,824 tokens, ~328 KB/token ≈ 33 GB; ESTIMATED ≈ 87 CPU-h to build unless REFe's navtrain cache can be reused, UNVERIFIED; Thor `/` had ~23 GB free on 12-03, INHERITED). A token without a cache is counted and masked, and a failure share above 2 % raises: the arm cannot silently train on a subset, but it can refuse to start.
* One train-fan caveat (HYPOTHESIS to check at the first read): the labels are on the training forward's emitted fan (`anchor_traj`, the same tensor the existing X1h critics are trained against), while at inference the fan comes from the DDIM sampler. The G-EVAL / first-read pick-quality row (`r10_pick_pdms` vs `r10_oracle_pdms`, logged every step) is the in-run check.

## 8. MM seal amendments (2026-12-05, PRE-DATA: no R10-SCR step has run anywhere). Where these and §1–§7 differ, these bind.

**S1. The inference-seed floor `F_inf` is defined exactly, before data.**
- Read A1X-C's final checkpoint on the same 12,146 navtest tokens at inference seeds 0 and 1, on the same backend as the arm reads.
- `F_inf = |mean PDMS(seed 0) − mean PDMS(seed 1)|`, in PDMS points ×100, over all tokens.
- LEVER-PASS's `mean Δ ≥ max(1.0, 2 × F_inf)` uses the mean of R10-SCR's two inference-seed Δs against A1X-C's matching seeds. It does not use the better seed.
- If A1X-C's read at seed 1 does not exist when R10-SCR is read, it is run first. No R10-SCR verdict is written against an assumed floor.

**S2. The labeller environment is MEASURED; the §7 INHERITED cost is replaced** (`D-R10SCR-ENV-1`; `env/R10_LABEL_ENV_VERIFIED.md`, 7799e96f).
- Thor runs the production path. Settings:
  - `--r10-label-python /home/nvidia/venvs/navsim-cpu/bin/python`
  - `--r10-pdm-code-dir /home/nvidia/r8ns/nt/r10_code`
- That folder holds the REFe files, a pinned taniteval, and symlinks to NAVSIM v1.1 and the rasterio stub.
- **Label cost: 1.50 CPU-s per token for 149 candidates** (MEASURED), against the inherited 1.17.
- Per step (batch 16): 16 × 1.50 + 1.84 (spline, MEASURED) = **25.8 CPU-s**.
- **`--r10-label-workers 10`**, not 8 ⇒ +2.6 s ⇒ **≈ 11.7 s/step, ≈ 40.6 h for 12,478 steps (ESTIMATED)**. This is the same wall time the build estimated, now on the measured cost.
- Known-value scan: PDM-Closed's own path through A1's spline matches PDM-Closed's metrics. NC agrees on 104 of 105 tokens, DAC on 102 of 105, EP median 1.0.
- ⛔ Before the launch, the staged `taniteval/bench/navsim/bridge.py` must be byte-identical to the launch tree's copy.

**S3. Pace guard (pre-registered; it moves no bar).**
- G-LIVE logs the step time.
- If the median `step_s / log_every` over steps 200–1,200 exceeds **13.0 s/step**, the arm is STOPPED there and reported as an ops result, not a lever result. The cheapest faithful variant (§7, "hide the labeller behind the backward"; same lag-0 labels, same gradient) is built and gated, then relaunched from the same warm state.
- Both arms of the PI's ~70–80 Thor-h C1 envelope (R10-SCR plus R10-BEV) are tracked against that number. A projected overrun beyond 80 h goes to the PI before step 1,200, not after the run.

**S4. Still OPEN; the gate stays shut on them:**
1. **The navtrain metric cache** for the 99,400 pool tokens.
   - Size: ~42 GB (421 KB/token, MEASURED); build: ~38.9 CPU-h on Thor.
   - Thor has 37 GB free. The space needs a PI banking decision (the refcv9 E1/E2 checkpoints, asked 2026-12-05).
   - The cache is built niced into a NEW directory and verified at **rows == tokens, 0 missing**.
   - The failure guard is `n_no_parts / n_sets ≤ 2 %` (the build's own rule).
2. The full stack suite on the closure commit.
3. `launch_gate._R10_PREREG_BLOB` = this file's git blob. It lands with the stack copies after A1X-C launches.

**S5. Nothing in §2 or §3 is changed.** The bars, the guard, the CAP GUARD and the four outcomes are sealed exactly as drafted.
