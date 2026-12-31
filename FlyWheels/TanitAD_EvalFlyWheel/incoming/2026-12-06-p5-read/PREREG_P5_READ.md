# PREREG P5-READ — static-obstacle collisions read INSIDE R10-SCR / R10-BEV / R10-WPS  (SECONDARY read)

Written 2026-12-06 by the Eval agent, pre-data: **no R10 arm has trained or been evaluated.** Sealed by sha256 (section SEAL).
Context: `D-R10-P5-HEAD-1` (landed 905c840f). The PI-ruled separate static-obstacle head is SUBSUMED by the three arms (R10-BEV `CLASS_SPEC[4]`
= czone_sign+barrier+traffic_cone+generic_object, `refcv10_bevsem_labels.py:54`; R10-WPS per-waypoint occupancy, all 7 classes kept; R10-SCR
trains NC/DAC/TTC/C/EP heads on PDM sub-scores, where a static at-fault hit is NC 0.5, `pdm_scorer.py:340`, P5_AUDIT §3). This file registers how that
measurement is read. Evidence classes: MEASURED (artifact named), INHERITED (sealed arm preregs / P5_AUDIT, not re-verified here), ESTIMATED, HYPOTHESIS.

## 0. This read is SECONDARY
It never changes, replaces or vetoes any arm's sealed LEVER-PASS, CAP GUARD or verdict (PREREG_R10SCR / _R10BEV / _R10WPS sec. 2-3, sealed as written).
An arm can PASS with this read NULL and FAIL with this read MOVES. It reads the arms' banked navtest CSVs only: no new inference, no GPU, no training.

## 1. The subset (MEASURED, token artifact banked)
* Artifact `p5_corridor_subset_navtest.json` (file sha256 `b331586c2442cbc9c2803479e47fd4a8e83e58c335a9269ce59117e248f64b06`).
* **CORRIDOR-2M = 341 navtest tokens** (of 12,146; 2.81 %) whose GT ego path (origin -> GT poses of frames k=1..8, 0.5 s) passes within **2.0 m** of the oriented box, at t0,
  of at least one STATIC object (czone_sign, barrier, traffic_cone, generic_object; ego-footprint centres x in (-1,4), |y|<1 dropped). **sorted-token-list sha256 =
  `082f5d7832af4af2db416f62490097fef11d4909176528f1738c89e5fbe0e461`.** Definition: `tools/p5_token_subset.py` `static_min_dist()` (`dmin <= 2.0`) + `scan_log()`;
  it is p5_count.py's `any_static4` x `tokens_path_t0box_2m` cell. **Reproduces the audit's 341 exactly** (run on the a5k pod, all 147 logs, 12,146 tokens, 0 skipped; P5_AUDIT §5 reads 341).
* **CORRIDOR-1M = 2 tokens** (`3e730f46f6f055a3`, `5a03ac06c53d5b19`; matches the audit's 2): n < 50 so UNDERPOWERED. Listed, never a decision cell.
* **COMPLEMENT = 12,146 - 341 = 11,805 tokens.**
* Clusters: the 341 fall in **58 OpenScene logs** (31 nuPlan drives by `navsim_ci.drive_of`); 13 logs hold one token; largest log 23; effective logs 29.0 (n^2/sum n_i^2). So the log-level floor `MIN_CLUSTERS=8` is met and the drive-level conjunction can rule (31 >= 8).
* The geometry is the audit's: it conditions on the HUMAN path, so "corridor" = *where the human drove, past a static*. It is not "where the planner collides". A planner that swerves off the human path may hit a static outside the corridor; that is read in the COMPLEMENT row, not lost.

## 2. What is read, per arm vs A1X-C, on CORRIDOR and on COMPLEMENT
Arms: **R10-SCR, R10-BEV, R10-WPS**, each vs **A1X-C** (`nt-a1x-cont-s0`), paired token for token, at **inference seed 0 and seed 1** (arm s0 vs control s0, arm s1 vs control s1), B_POD backend, the sealed 12,146-token read.
* **PRIMARY: NC (no_at_fault_collisions)**, mean over the stratum. **Plus** DAC, TTC, EP, C and PDMS, each with its own paired interval (never pooled into one score). NC per token takes {0, 0.5, 1}: 0.5 is a static-only at-fault hit; 0 is an agent hit (INHERITED, P5_AUDIT §3).
* **Headroom columns (counts, no interval):** tokens with NC = 0.5, NC = 0, per arm and seed, in each stratum.
* **Four metric families (CLAUDE.md, binding).** The navtest score CSV carries PDM sub-scores only. Per family: **LONGITUDINAL** (target speed / headway): computable on the 341 only if the arm's per-token T1 dump (seam npz keyed by token) exists; the CSV proxies EP and TTC are reported but are NOT the family. **LATERAL** (heading, curvature, yaw rate, cross-track): same dump condition; DAC is a drivable-area read, not the family. **TACTICAL** and **STRATEGIC**: STRATEGIC is reported per its PI status at the read (CLAUDE.md memory: unpaused 11-16), never silently omitted; both need the arm's decision outputs and are NOT in the CSV. Any family not computable is named in the report as `NOT COMPUTABLE: <reason>, n = 341` — a missing family is a work item, not a pass. ADE/FDE are reported, never a bar. (The sealed arm preregs already require all four families per eval on the full 12,146; this read repeats them on the 341 only where the dump exists.)
* **Estimator (named, per CLAUDE.md):** `paired_navsim_log_cluster_bootstrap` = `taniteval.adapters.navsim_ci.paired_log_cluster_bootstrap`, single-stage nanmean (PDMS v1 navtest), **resample unit = OpenScene `log_name`** (the unit the three arm preregs use), B = 2000, seed 0, alpha 0.05 (percentile CI), the drive-level (`nuplan_drive`) conjunction as in `navsim_ci` (separated = log level AND drive level). Resampling is WITHIN the stratum (the 58 corridor logs, resp. the complement's logs). **Question answered: "would another draw of LOGS give this delta?" It does NOT answer "would another TRAINING run" (H-ESTIM-SEED-1) nor, for the sampling planner, "another inference seed" — those are the floors below.** No `overlapping_holdout_se`, ever. Arms failing on different tokens are refused (RG-13).

## 3. The floors a delta must clear (pre-data definitions)
* **F_sub (inference-seed floor ON THIS SUBSET), per metric:** `F_sub = | mean_corridor(A1X-C seed 0) - mean_corridor(A1X-C seed 1) |`, from A1X-C's final checkpoint, read before any arm's corridor delta is opened (same procedure as PREREG_R10SCR §8 S1, restricted to the 341). The full-split `F_inf` is NOT reused: a floor measured over 12,146 tokens is ~6x tighter than one measured over 341 and would understate this stratum's noise. If A1X-C seed 1 does not exist, this read is not written against an assumed floor.
* **Training-variance floor:** none exists (no replicate arm). Therefore a MOVES outcome from one training seed is **necessary, not sufficient**: it is a pointer, never a lever claim (H-ESTIM-SEED-1: 9.5 % `separated` false-positive rate on the v7-tiny rig). The claim waits for the seed-1 replicate S3 supplies. With 3 arms x 2 seeds read, ~0.3 false MOVES are expected under pure noise; this is why MOVES requires BOTH seeds.

## 4. Power and the minimum n for a decision (ESTIMATED, Monte-Carlo on the real 341-token / 58-log layout)
Simulation: paired per-token NC with independent hit draws for arm and control (the WORST case: no pairing gain), cluster bootstrap B 300, 300 sims, one-sided CI-lo > 0. Control static-hit rate h on the corridor is unknown pre-data (swept).
| control hit rate h | NC delta 0.02 | 0.03 | 0.05 | 0.07 |
|---|---|---|---|---|
| 0.10 | 0.52 | 0.89 | - | - |
| 0.20 | 0.28 | 0.55 | 0.97 | 1.00 |
| 0.30 | 0.24 | 0.43 | 0.88 | 0.99 |
(rows: power; the "NC delta" is arm minus control in NC fraction, i.e. x100 = NC points.) A deterministic-fix model (arm removes a share of control's hits, never adds one) is far more powerful: 0.01 NC at h 0.1-0.2 reads at ~0.9. The truth lies between; the pre-registered bar uses the conservative column.
* **MIN-N rule (decides whether a read may CALL anything):** a corridor comparison is decidable only if (i) corridor n >= 50 (= 341, met), (ii) >= 8 log clusters (= 58, met), AND (iii) **>= 20 corridor tokens are DISCORDANT in NC** (|arm NC - control NC| > 0 on that token) at that seed. Otherwise the row is **UNDERPOWERED** and decides nothing, and its interval is printed beside the word.
* **HEADROOM GATE (read from A1X-C alone, before any arm is opened):** count A1X-C tokens in the corridor with NC < 1 (both seeds). If **< 20** at either seed, the corridor cannot show a lever moving it: outcome UNREADABLE (section 5, O3), regardless of any arm.
* **Dilution (why this read exists):** the corridor is 2.8 % of tokens, so a 0.04 corridor-NC gain moves all-token NC by ~0.001 and PDMS by well under the sealed 1.0 / 2 x F_inf bar. The sealed LEVER-PASS is blind to this mechanism by construction; this read is its only instrument.

## 5. Outcomes (BOTH committed; each with its named next arm, cheapest first — Rule Zero)
**Bar (per arm): MOVES** iff, at BOTH inference seeds, corridor NC delta vs A1X-C has paired CI-lo > 0 at the log AND drive level, **and** the mean of the two seeds' corridor NC deltas >= **max(0.04, 2 x F_sub_NC)** (0.04 = 4 NC points, ~0.8 power at h = 0.3 in the conservative column), **and** the MIN-N rule holds at both seeds.
**ADVERSE-C:** corridor NC delta CI-hi < 0 at both seeds (separated worse).
* **O1 — MOVES (>= 1 arm):** the static-aware content that arm supervises reaches NC on the corridor. Reported with the pre-replicate caveat; the arm's seed-1 replicate (S3) must reproduce it before it becomes H-R10-P5-1. **Next arm (cheapest first):** (1) read the SAME stratum on the S3 replicate (free, already scheduled); (2) if two arms MOVE, S3 keeps both levers and the corridor read is promoted from secondary to a registered S3 guard; the separate P5 static head stays DROPPED. A MOVES arm whose COMPLEMENT NC is separated worse is reported to the PI with the trade-off.
* **O2 — NO ARM MOVES, headroom real (>= 20 NC < 1 tokens in A1X-C's corridor):** the arms' supervision does not reach static avoidance. **Next arm, cheapest first, each run in the same turn as the verdict:** (a) **0-GPU attribution:** are A1X-C's corridor NC < 1 tokens a SELECTION failure or a FAN failure? Run `fan_headroom.py` (E-NS-HEAD, `2026-12-02-nt-a1-navtest-read/fanhead/code/`) on the corridor tokens: if oracle-in-fan NC on the corridor >> selected NC, the fan holds a static-free candidate and the lever is the SELECTOR — **next arm = R10-SCR with its NC term up-weighted on static-hit tokens (corridor-reweighted dose)**; if the oracle is not better, the fan never proposes one and the lever is generation — **next arm = P5 part 2 as the PI ruled it (2026-12-06: a SEPARATE binary static-obstacle head; the agent-slot / lead vocabulary at `agent_slots.py:163` stays unchanged), now given a path to the GENERATOR: separate static box queries on the trunk whose top-k reach the planner as extra box tokens beside `--r9-plan-box-tokens` (the route traced in `p5/P5_HEAD_SPEC.md`), behind a default-OFF flag with its own sealed prereg, G-DVB / G-LIVE entries and a replicate**. A static row in the slot vocabulary is NOT a named arm (ruled out by the PI). (UNVERIFIED: whether the fan-dump sample, 2,089 navtrain-sample tokens, overlaps the corridor; if it does not, the dump is re-rolled on the corridor, ~0.5-1 h GPU on the pod, ESTIMATED, a pod/compute go the PI owns.) (b) only if (a) is blocked: name each blocker and what unblocks it.
* **O3 — UNREADABLE (headroom gate < 20, or MIN-N fails for every arm):** the navtest corridor is too clean to measure statics, not evidence about the arms. **Next arm:** read the same arms on the NAVSIM harder / denser split where statics are not avoided by a human path (navhard two-stage warmup/val corridor built by the same `p5_token_subset.py` logic; availability and static counts there are UNVERIFIED, a work item) and, in parallel at 0 GPU, the navtrain 184-of-4,340 corridor (P5_AUDIT, training split: diagnostics only, never a result).
* **O4 — ADVERSE-C (any arm):** the lever makes the corridor worse; goes to the PI with every failing row. **Next arm:** the arm's own sealed ADVERSE next arm (lower dose, R10-BEV / R10-WPS prereg sec. 3), and the corridor row is added to that arm's first-read list.
Every separated-worse row, on either stratum, goes to the PI.

## 6. What this read does NOT claim
* Not a collision-rate read in the world: PDM NC is a non-reactive open-loop score on a human path-conditioned subset (tier: NAVSIM v1.1 navtest, T1-family, non-reactive).
* Not a verdict on any arm's mechanism: R10-BEV/WPS are training-only auxiliary heads read through the trunk; R10-SCR changes the pick. The read says whether corridor NC moved, not why.
* The subset conditions on the human path; `tokens_path_timematched_1m` is 0 for every class (floor control, P5_AUDIT §5), so no token here is a human-collision token.
* No eval was run to write this file; the powers in section 4 are simulation, not measurement.

> **MM amendment 2026-12-06, before landing and before any arm data exists:** the O2 generation-branch arm was rewritten to follow the PI's P5 ruling (separate head, no vocabulary change). The agent's original seal 7410f08f... is superseded by the seal below.


## SEAL
The sha256 below is the sha256 of every byte of this file ABOVE this SEAL section's last line (the file with the final `sha256:` line removed, ending at the line break before it). The same digest is written to `PREREG_P5_READ.sha256`. The read refuses to run if the recomputed digest differs, or if the subset artifact's sorted-token sha256 differs from `082f5d78...e461`.
sha256: 55c98255ff839c19b98a92377f2660ccd4faf32b5fca6d6f4858d38fcbc61db5
