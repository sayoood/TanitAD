# Driving push 2026-12-21: where R10-H and A1X-C lose their PDMS points, and the lever order with the hierarchy kept

MM 4a3d05, 2026-12-21. Zero GPU: everything below is computed on per-token navtest score files that already existed.

## 1. The PI ruling this package follows

PI, 2026-12-21, verbatim: *"We want to improve the driving performance so let skip R10F and focus only on measures to dramatically improve the driving while keeping the hirarchacy as must have"*

* R10-F s0, R10-H s1 and R10-F s1 are **not trained**. So **H-HIER-1 is UNDECIDED**: it is neither refuted nor passed, and no report may call it either (`PREREG_R10S3.md` sec. 3.1 needs all four runs).
* The live hierarchy (R10-H's build: TGP goal at 4 s, strategic -> tactical, tactical feeds F1-F5, uplink training) is now a **design constraint**, not a claim under test. Every driving arm keeps it.
* This is **not** a GPU go: the 2026-12-21 power pause still needs a fresh PI go for each GPU step.

## 2. Where the points go (MEASURED, T1-family, NAVSIM v1.1 PDMS x100, non-reactive, navtest 12,146 tokens, EMA 21,837)

Tool: `code/pdms_attr.py`. Formula `NC x DAC x (5 TTC + 2 C + 5 EP) / 12`, checked against every row's own score column (max abs diff 1.1e-16). For each failure class the term is set to its ideal on the tokens that fail it, every other term as measured. **These are CEILINGS per class, never capabilities, and they do not add.** No interval: a per-class ceiling is a deterministic count over fixed rows; the deciding read of any lever stays the paired log-cluster bootstrap.

| failure class | R10-H s0 (seed 0 / 1) | A1X-C (Thor, seed 0) | ceiling, PDMS points (R10-H s0 / s1) |
|---|---|---|---|
| **leaves the drivable area** (DAC = 0) | 782 / 807 tokens (6.4 / 6.6 %) | 803 | **+3.43 / +3.53** (EP as recorded) to **+5.72 / +5.87** (EP imputed at the clean median 0.895) |
| **too slow / too little progress** (EP) | EP 78.86 / 78.68 | 79.19 | **+2.58 / +2.57** (EP raised to the clean median where below it); +5.03 / +5.01 to EP = 1 |
| **too close to another agent** (TTC = 0) | 994 / 977 tokens | 937 | **+2.03 / +1.94** |
| **at-fault collision** (NC < 1) | 371 / 381 tokens | 357 | +0.49 / +0.50 (EP as recorded) to +1.45 / +1.47 (imputed) |
| comfort | 0 / 0 | 1 | 0.00 |

The pod copy of A1X-C's read (the score files banked under `2026-12-06-a1xc-read/results/read/navtest_scores/`) gives the same picture: DAC 801 / 812 tokens, ceilings +3.51..+5.84 / +3.58..+5.94, TTC +1.91 / +1.86, EP +2.57 / +2.58 (`results/attr_a1xc_pod.json`).

**Beside, PUBLISHED** (DiffusionDrive v1, arXiv 2411.15139 table p. 6, banked PDF sha256 `6ad4f8a379494eeb099c…`; **camera + LiDAR**, ours is camera-only): NC 98.2, DAC 96.2, TTC 94.7, C 100, EP 82.2, PDMS 88.1. R10-H s0 vs it, seed 0: NC -1.1, **DAC -2.6, TTC -2.9, EP -3.3**.

⇒ **The gap is safety-and-progress, not comfort, and the single largest class is drivable-area violations.** The R10-H vs A1X-C loss (-0.26 / -0.34) sits in the same classes (TTC 994 vs 937 tokens, NC 371 vs 357), which is what the sealed read's TTC / EP guard rows already said.

## 3. Levers, ranked by MEASURED effect, hierarchy kept

| # | lever | measured evidence | status | next step |
|---|---|---|---|---|
| **1** | **RL fine-tuning of the generator (L6)** | R10-RL (base A1X-C) in-run monitor at update 1,422, 1,000 held-out RL-HOLD tokens, log-cluster CI: **PDMS +0.86 [+0.13, +1.67]; NC +0.60 [+0.20, +1.10], DAC +0.90 [+0.31, +1.62], TTC +1.80 [+0.90, +2.81]** (LOOP_STATE 2026-12-21 07:55Z; a monitor, not the verdict). Its signature is exactly the three safety classes of sec. 2. Stage-0 oracle reach (best of 16 samples by the true score, a ceiling) +3.98 / +4.36 (`D-R10RL-STAGE0-READ-1`). PUBLISHED: DDv2's RL step +2.1 = TTC +2.6, NC +1.1, DAC +0.9, EP +0.7 (2512.07745 Tab. 9, `D-R10-SELLEDGER-2`) | **trained** (`nt-r10rl-s0`, done 02:18:54Z, zerograd PASS 34/34); its sealed stage-2 navtest read NOT run (pause) | (a) the stage-2 navtest read of R10-RL, ~1.5 h Thor GPU (R10-H's two-seed navtest roll took ~1.5 h, ESTIMATED) + its CPU read; (b) **the same recipe on R10-H** ("R10-HRL", keeps the live hierarchy): port inventory running now (zero GPU), training ~10 Thor-h (R10-RL: 5,688 micro-steps at a median 6.2 s, MEASURED) |
| **2** | **a better tactical goal point** | R10-H mechanism read, navtrain sample: the GT 4 s pose written into the TGP feed gives **+1.35 [+0.81, +2.09] / +1.20 [+0.68, +1.82]** PDMS (a T0 oracle ceiling, `D-R10S3-MECH-READ-1`); the planner leans on the tactical feed hard (shuffle costs -21) | the goal head is trained; 6 of 22 goal tokens are (`D-R10H-OUTPUTS-DIAG-1`) | after #1: which goal errors cost the most (zero GPU on the mechanism dumps), then a goal-quality arm |
| **3** | **drivable-area adherence beyond RL** | the largest class (+3.4..+5.7 ceiling); RL alone recovered DAC +0.90 in-run | R10-BEV (BEV supervision at a fixed dose) read ADVERSE (`D-R10BEV-READ-1`); the vision-map DAC veto on REFe was CAL-NULL (`H-VDAC-TRK-1`) | the RL reward already carries DAC as a multiplier (reward = PDMS from `refcv10_labeller.py`, `DESIGN_R10RL.md:110`); a heavier DAC weight in R10-HRL's reward is the cheapest next variant, named, not yet carded |
| 4 | longer schedule | A1 -> A1X-C (2x steps) +0.78 [+0.40, +1.15] (`D-A1XC-READ-1`) | known, slow | only as a carrier for #1-#3 |

**Not levers any more (MEASURED, do not re-open):** a better detector through today's wiring (+0.08 [-0.13, +0.29] with perfect agents, `D-EP2B-SCALE-1`); trained pointwise scorers (R10-SCR -2.18, EP -7.6, `D-R10SCR-READ-1`); ranking losses (`D-R10-SELLEDGER-1`).

## 4. What is run and what waits

* Done here: the attribution (sec. 2), zero GPU.
* Running (zero GPU): a read-only inventory of what the R10-RL kit hard-codes to A1X-C, for the R10-H port (`C:/Users/Admin/r10hrl_port/PORT_PLAN.md` when done).
* **Waits on the PI:** the R10-RL stage-2 navtest read (GPU, no training), then the R10-HRL training run.

## Files

* `code/pdms_attr.py` — the attribution (stdlib only).
* `results/attr_r10h_thor.json` — R10-H s0 seed 0 / seed 1 and A1X-C seed 0, all from the Thor reads of 2026-12-20.
* `results/attr_a1xc_pod.json` — A1X-C seed 0 / 1 from the banked pod read.
* Neither JSON holds a token; each names only its source CSV file.
