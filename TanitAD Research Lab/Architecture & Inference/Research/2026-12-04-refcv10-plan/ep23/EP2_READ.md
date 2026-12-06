# E-P2 read: A1 with ORACLE agents, NAVSIM navtest (refcv10 P3). Written 2026-12-06 under the rule in README.md

**Rule (README.md, written 2026-12-05 before any oracle score existed).** Seed-mean PDMS x100 delta (oracle minus own, same 12,146 tokens):
< +1.0 => agent WIRING is the defect (supports P3); >= +1.0 => agent QUALITY limits A1 (P3 not the first lever). Sub-scores decide nothing; any sub-score separated worse goes to the PI.

**Result (MEASURED, `results/EP2_RESULT.json` sha256 4234a406..., `results/ep2_scores/*`).**
Tier: T1-family (NAVSIM v1.1 navtest PDM scorer, non-reactive, A1's own plan). The oracle arm is a CEILING probe, never a capability and never a driving claim.
Estimator: paired log-cluster bootstrap (`navsim_ci.paired_log_cluster_bootstrap`, 136 log clusters, B=2000, seed 0); a drive-level (44 clusters) interval is also in the JSON and agrees on every sign.
It answers "would another draw of LOGS say this?". The seed pair below is the only inference-variance information we have (n=2).

| PDMS x100 | own | oracle | paired delta [95 % CI, log-cluster] | W / T / L tokens |
|---|---|---|---|---|
| s0 (arm R8_LEGAL) | 83.3449 | 81.8262 | -1.5186 [-2.1915, -0.9047] | 3793 / 4242 / 4111 |
| s1 (arm R8_LEGAL_s1) | 83.2153 | 81.8310 | -1.3843 [-2.0470, -0.7720] | 3844 / 4224 / 4078 |
| seed mean | 83.2801 | 81.8286 | **-1.4514** (no seed-mean CI computed; per-seed CIs only) | |

(W/T/L = oracle better / equal / worse per token; the INHERITED own rows were re-read by the chain from the banked CSVs, `/workspace/r8ns/nt/x2x3/navtest/a1/scores_navtest`.)

**PDM sub-scores x100, delta oracle - own, with 95 % CI (log-cluster):**

| sub-score | s0 delta [CI] | s1 delta [CI] | both separated? |
|---|---|---|---|
| NC | -0.6545 [-1.0672, -0.3081] | -0.4734 [-0.8676, -0.0988] | worse, yes |
| DAC | -0.9797 [-1.5495, -0.4683] | -1.0291 [-1.6022, -0.5459] | worse, yes |
| TTC | -0.7822 [-1.3446, -0.3077] | -0.7575 [-1.2811, -0.2893] | worse, yes |
| EP | -1.5146 [-2.1411, -0.9399] | -1.3701 [-1.9845, -0.8107] | worse, yes |
| C | 0.0 [0, 0] | 0.0 [0, 0] | no (100 everywhere) |

Levels (oracle / own): NC 96.30/96.95 (s0), 96.34/96.82 (s1); DAC 92.05/93.03, 92.03/93.06; TTC 90.77/91.55, 90.72/91.48; EP 77.14/78.65, 77.10/78.47.
**Every sub-score that moves is separated WORSE in both seeds: this goes to the PI per the README clause.**

**Four metric families (CLAUDE.md, binding).**
- LONGITUDINAL: only PDM proxies are in a score file: EP (progress) and TTC. Both separated worse (above). Target-speed accuracy and headway/time-gap are NOT COMPUTED here; they need the plans in `*_rows.jsonl` vs the lead agent. Work item, not computed in this deliverable.
- LATERAL: only DAC (drivable-area compliance) as a proxy, separated worse. Heading, curvature, yaw-rate and cross-track error are NOT COMPUTED here (same source: `*_rows.jsonl`). Work item.
- TACTICAL: NOT COMPUTABLE from a PDM score file: no manoeuvre decision or tactical goal is scored by PDMS. n = 12,146 tokens affected.
- STRATEGIC: NOT COMPUTABLE from a PDM score file for the same reason (no route/strategic-decision output); also the strategic layer's status is per the PI's rulings, not re-derived here. n = 12,146.

**Reading.** The pre-committed rule, applied to the JSON numbers (-1.4514 < +1.0), gives "agent WIRING is the defect (supports P3)"; the JSON string matches. Read it narrowly:
1. The rule's two branches assumed the oracle would be neutral-to-better. The oracle made A1 measurably WORSE (about 1.45 PDMS, separated on four sub-scores). "Perfect agent boxes do not help" is established; "the planner ignores agents" is NOT what the data say, because the plan moved (smoke C2/C3/C4: the oracle path reaches and changes the plan on 20/19/20 of 20 tokens, up to 8.4 m).
2. The README's own off-distribution caveat is the leading alternative (HYPOTHESIS): oracle presence 1.0 versus A1's learned presence never above ~0.30, so A1 may be mis-scaled by the oracle tokens, which would hurt NC/TTC. The sensitivity arm (presence 0.3, seed 0) that tests this is PENDING (see below); until it reads, "wiring is the defect" is supported only in the weak sense of the pre-committed rule.
3. The oracle's visibility set (front stitch only, |bearing| <= 60 deg, <= 60 m, 7.25 agents/token, 13.4 % tokens with none; `results/gt_agents_navtest.npz.census.json`) is a limit of the readout.
Supports P3 only as the rule is worded; it does not show that a better A1 detector would not help, nor that an agent-conditioned head retrained on oracle tokens would not.

**Replicate / inference-seed floor.** The two seeds are inference replicates (own plan runs, same checkpoint). Own s0 vs s1 differ by 0.1296 PDMS; oracle s0 vs s1 by 0.0048; the paired deltas differ by 0.1343 (-1.5186 vs -1.3843).
The seed-mean delta (-1.45) is ~11x the own-arm s0-s1 gap and each per-seed CI excludes 0, and both seeds agree on sign and size, so it is clearly above the observed inference floor (n=2 seeds, so that floor itself is a crude estimate).
No training-seed replicate of A1 exists here (one checkpoint), so the training-variance question (`H-ESTIM-SEED-1`) is not answered: this is a statement about this A1, not about the lever across trainings.

**Provenance / crash note.** Chain `pod_ep2.sh` finished all stages (markers full0, full1, score, all; smoke PASS) at 08:06Z. Its own `ep2_read.py` then crashed (`BarsError: navsim_ci.py not found`, `results/pod_ep2.out`): it set `NAVSIM_CI_PATH` to a non-existent path (`.../taniteval/taniteval/adapters/...`). The MM corrected the path to `/workspace/r8ns/code/tree/taniteval/adapters/navsim_ci.py` (same git blob as tip, ecffa36c, per MM) in `ep2_read.py` and `ep2b_read.py` (verified present in `code/`), and re-ran the read at ~08:11Z (rc 0, `results/ep2_read_rerun.out`, EP2_RESULT.json). No score or roll was recomputed; only the CI/read step.
Scoring integrity: both arms status PASS, 12,146 valid rows, shard C1 max abs delta 0.0 in all 8 shards (`results/ep2_scores/*/*.counts.json`).

**Pending (not part of this deliverable).** Sensitivity arm `pod_ep2b.sh` (oracle at presence 0.3, seed 0) is queued for the GPU and not run; its read will use the fixed `ep2b_read.py`. README rule: if the two oracle arms differ by more than 1 PDMS, report "scale-dependent" and send both numbers to the MM.

**Next lever (RULE ZERO).** A refutation is not a deliverable: the cheapest next experiment is the pending presence-0.3 arm (~0.7 GPU-h ESTIMATED). If it also reads worse, the next lever is retraining/finetuning the agent-token path on oracle tokens (needs a PI go for compute).
