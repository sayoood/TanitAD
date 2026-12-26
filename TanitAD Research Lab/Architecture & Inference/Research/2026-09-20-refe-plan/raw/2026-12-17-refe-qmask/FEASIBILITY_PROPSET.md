# FEASIBILITY: the proposal-set lever for REFe (read-only, 0 GPU) - 2026-12-17

Repo read from mirror commit 458a64e6. PK = `TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan`. Evidence classes as stamped. GC = `Project Steering/GOALS_AND_CLAIMS.md` (row ids quoted; I read the rows, not every JSON they cite - those are marked "via GC").

## HEADLINE
The 99.4 "oracle" is the best-of-the-SAME-64 using true scores. It measures SELECTION headroom, not proposal-set headroom: a larger set can add at most 100 - 99.4 = 0.6 points to the oracle (arithmetic on the number below). The proposal set matters only if changing it makes the SELECTOR's job easier or removes the ~2 % of tokens with no good proposal. Card outcome B's "next lever is the proposal set" (`PK/raw/2026-12-12-refe-bce/AMENDMENT_2_REFE_BCE.md` outcome B, `PREREG_REFE_BCE.md:35`) is therefore a default-by-elimination, not something the oracle supports.

## 1. What C1's proposal set IS
- **Fixed count, learned fixed queries, no sampling.** `PK/refe/model.py:93` `n_proposals = 64` ("M, winner-takes-all"); `:542` `self.queries = nn.Parameter(zeros(1, 64, dec_width))` (trunc-normal init); `:772` `q = queries.expand(B) + ego_tok`; `:773-774` `dec_depth = 4` cross-attention blocks over scene tokens (`:99`); `:775-777` `traj_head` -> `[B, 64, 20, 3]` (x, y, yaw; 20 steps @ 5 Hz = 4 s; `:94-95`). Deterministic: C1 seam re-run identical, max |dpose| 0.0 (GC row D-REFE-P5C-READ-1, `PK/raw/2026-11-20-p5c-read/seam_determinism_c1.json`, via GC).
- **Scene-conditioned only through the query refinement.** The 64 query vectors are the same for every scene; they are shifted by one ego token (ego kinematics + command, or goal in goal mode, `:765-771`) and refined by cross-attention. So: fixed vocabulary of learned anchors, scene-conditioned offsets. Not a regression from a vocabulary of explicit trajectories, not sampled.
- **Training signal for proposals:** winner-takes-all L1 to the teacher rollout (`model.py:14`, `wta_loss` `:~795`); only `batch` of 64 queries get gradient per step (`train.py:1405-1409`). Scorer reads detached proposals (`model.py:775-780`).
- C1's label table = RJ5 -> Tc20s -> P5-R labels (GC D-REFE-P5C-READ-1).

## 2. What is MEASURED
| read | number | class / tier / path |
|---|---|---|
| 99.4 vs 94.6 (the card's pair) | oracle **99.405** vs C1 pick **94.635**, 7,760 tokens / 107 logs, C1's OWN cached 64 proposals, tracked navtrain labels, out-of-fold | MEASURED, T0, NOT navtest. `PK/raw/2026-12-12-sspool-read/headdiag.json` (`oracle_pdms`, `c1_oof_pdms`); pool def `PK/raw/2026-12-02-level2/PREREG_LEVEL2.md:34-36` |
| navtest counterpart | C1 pick 92.555, best-of-64 **99.353**; regret 6.798 | MEASURED, T1, 12,146 tokens, descriptive, snooped population. GC D-SELECTOR-LAB-1, `PK/raw/2026-11-29-selector-lab/PART_A.json` (via GC). EVAL half: oracle 99.41 vs pick 92.59, GC D-REFE-SRULE-1 |
| proposal with PDMS >= 0.95 exists | 97.8 % of tokens (arm C = C1 + 1,000 steps, not C1 itself) | MEASURED, T1. `PK/raw/2026-11-26-refe-next/PLAN_REFE_9455.md:20`, `oracle_decomp_C_T.out` |
| where regret sits (arm C, 6.67) | safety misses 4.20 (DAC 1.54, TTC 1.43, NC 1.08, DDC 0.15; 919 tokens), EP misses 2.47 (5,392 tokens); 1.31 pts tracker-induced, ~2.9 unsafe as planned | MEASURED, T1. GC D-REFE-SAFETYMISS-1, `PK/raw/2026-11-26-refe-next/safety_miss_split_C_T.out`. C1 itself: 1,222 safety misses with a passing proposal, 952 unsafe as planned (`PREREG_LEVEL2.md:25`) |
| C1 regret by cause / scene | NC/DAC zeros 2.72, EP shortfall 2.64 (SPEED 2.006 on 2,359 tokens, PATH 0.403), TTC+C 1.41; STRAIGHT/MID 2.485 (37 %) | MEASURED, T1, GC D-SELECTOR-LAB-1 |
| no safe proposal at all (PROP) | P2 (older base): of 509 zero tokens 64 have no non-zero proposal; full navtest only 64 / 12,146 tokens have no non-zero proposal; oracle 98.23 vs pick 88.82; ~62 % of selection headroom is ranking among NON-zero proposals | MEASURED, T1. GC D-REFE-ZEROTAIL-2, D-REFE-P2-FULLTABLE, `PK/raw/2026-10-16-p2-full-table/`. u400: 74 of 529 zeros PROP (D-REFE-ZEROTAIL-1). Not measured for C1 itself |
| RESULT_SFT4 ~l.205 | 64 proposals; pick ADE 1.186 m, random 1.471 m, oracle best-of-64 0.334 m; pick closes 25 % of the random-to-oracle gap. "Proposal set holds far better plans than the selector picks." ADE vs human, not PDMS | MEASURED (u400 base), `PK/eval/RESULT_SFT4.md` ~:197-206, `seam_report.json` |
| auxveto INVENTORY (P2 zero-tail table) | P2: 509 tokens' 64 proposals, not poolable with C3 set (343 shared, 166 not). C3 table: DAC = 0 on 22,443 / 67,712 proposals (33.14 %); 394 tokens all-64 DAC=1, 68 tokens all-64 DAC=0 (C3 over-represents failures; not a navtest rate) | MEASURED, `PK/raw/2026-10-16-auxveto-feasibility/INVENTORY.md` lines 29, 34 |
| zero-tail mechanism | 60.1 % of u400's DAC-only zeros are near-twin grazes (pick within median 0.29 m of a safe proposal); 42.0 % exist only in the LQR tracker | MEASURED, T1, GC D-REFE-ZEROTAIL-3 (`PK/raw/2026-10-17-zero-tail-mechanism/`) |

Verdicts of the rows that touch proposals / pool / oracle / veto / ensembles (one line each):
- D-REFE-SEL-1: proposals contain good plans, selector at chance (early snapshot, n=200) - selection-bound.
- D-REFE-ZEROTAIL-1/-2/-3: zero tail ~87 % selection, 13 % no-good-proposal; mostly near-twin DAC grazes.
- D-REFE-P2-FULLTABLE: oracle 98.23 vs pick 88.82; the scorer, not the fan, holds the gap.
- D-REFE-SRULE-1: no head re-weighting beats the pick (C1 -0.17 [-0.32, -0.01], T1 EVAL).
- D-REFE-SRERANK-1: learned re-rankers over outputs + proposal geometry: no signal (B switches 14/6,251).
- D-REFE-SAFETYMISS-1: regret is a safety-boundary problem first.
- D-SELECTOR-LAB-1: oracle-checker ceilings +2.3 to +2.8 (T1) but cheap tuned rules <= ~0.1 (T0); SPEED is 2.006 of the EP shortfall.
- D-REFE-P7-VETO-1 (`PK/raw/2026-11-16-p7-read/veto/P7_HEADVETO_READ.md`): VH-NULL; predicted-raster veto -0.117 [-0.602, +0.253]; oracle DAC veto +1.640 [+0.902, +2.531] (not deployable).
- H-REFE-AUXVETO-1 (l.16881): V-PRED -0.788 [-1.496, -0.197] = AV-HARM; V-GT +0.367; oracle +2.546.
- H-REFE-ENSSCORE-1 (`PK/raw/2026-11-27-ensscore/`): ENS1 -0.0187 [-0.1158, +0.0825] NULL; ENS-MIN +0.0524 [-0.0553, +0.1718], EP separated worse; the two-seed head-ensemble family is exhausted.
- H-REFE-TRKSCORE-1 (L1, tracker-consistent selection): ADVERSE on C1; H-REFE-SAFEHEAD-1, SHMLP-1, EPHEAD-1, LEVEL2-1, LEVEL3-1, SSPOOL-1: NULL / ADVERSE / NULL-CV; D-REFE-REFITLOSS-1 + H-REFE-BCE-1 outcome B: the scorer is at C1's level (+0.031 [-0.216, +0.260], T0 OOF).
- `FEASIBILITY_L2.md` section a: C1's own navtrain proposal sets are NOT banked (online labeller never persisted them); the 7,760-token pool with C1's props + logits + tracked labels is a later cache (`PREREG_LEVEL2.md:34-36`). Banked navtrain sets are P6's fan (not C1's).

## 3. Candidate levers (concrete in banked code or tables)
| lever | what changes | what makes it cheap | measurable ceiling | needs |
|---|---|---|---|---|
| L-A subset / dedupe study (set-size and near-twin pruning, at selection time) | pick over a subset (random m-subset, near-twin deduped, lowest-risk families) of the 64 | pool 7,760 x 64: C1 props, logits, `tr_*` labels (`PREREG_LEVEL2.md:36`, local `F:/safehead_cache`, `E:/Projects/TanitAD-artifacts/level2`; presence of the arrays not re-opened by me); navtest tables `E:/Projects/TanitAD-artifacts/trkscore/work/trk_c1/trk_c1.npz` (exists, 227 MB) | oracle of any subset <= 99.4; pick effect unknown (HYPOTHESIS) | dev-box CPU only |
| L-B union / ensemble fan (C1 + C0 + P7 + C1r proposals) | 128-256 candidates scored by C1's scorer | per-proposal tables for C1, C0, P7 on navtest exist (GC D-REFE-SRULE-1); `model.py:699` `score_trajectories` scores any set | oracle gain <= 0.6; pick gain depends on selector (selector already fails on 64) | CPU for the oracle; dev-box GPU to score foreign proposals with C1's scorer |
| L-C inference-time diversity (perturb the ego/command token, re-decode) | adds proposals without retraining | forward is inference-only | unknown; no existing measurement | dev-box GPU, ~0.94 s/token (ESTIMATED, `FEASIBILITY_L2.md` step 4) |
| L-D teacher margin (PLAN_REFE_9455 L4) | proposals less boundary-hugging: margin 0.37 -> >= 0.60 m, relabel, retrain C1 recipe | CPU rollouts exist (`PLAN_REFE_9455.md:61`) | not sized | ~30 L40-h (ESTIMATED); PI decision; C1's training inputs are lost (frames 77.5 GB, yaw table, twins; GC D-REFE-FRJ5-PREP-1) |
| L-E more queries (64 -> 128) / learned scene-conditioned generator | retrain generator | none for C1 (inputs lost) | oracle <= 0.6 headroom; WTA touches only `batch` of M queries per step (`train.py:1405`), so a larger M is under-trained | GPU days, data rebuild, PI + spend |
| L-F veto | filter proposals by predicted DAC | built and read | ALREADY NEGATIVE: P7 VH-NULL, AUXVETO AV-HARM, ZEROTAIL-3 (graze depth < 0.5 m vs raster error) | closed on current head quality |

## 4. Gates
- **F-RJ5** is not in `Project Steering/PI_DECISION_QUEUE.md` (grep for F-RJ5 and RJ5 in that file: 0 hits). It is defined at GC row D-REFE-FRJ5-PREP-1 (2026-12-05) and `PK/raw/2026-12-05-frj5/PREP_FRJ5.md`: "F-RJ5 (P7's full schedule with C1's label table from step 0) is SPECIFIED, 0 GPU, NOT launched ... BLOCKED ON DATA + a PI decision"; ~121 GB download, 9,075 steps, ESTIMATED ~214 h / ~73 USD; "Decision: PI, after the Level 2 read." `PREREG_REFE_BCE.md:32` ties the data lever to "the F-RJ5 download"; `AMENDMENT_1_REFE_BCE.md:11` says F-RJ5 "gets no support or refutation from this arm." Scope: it gates a full retrain on C1's labels (a data question). It does NOT gate L-A, and L-B's oracle step (CPU) or any inference-only measurement. It would gate L-D and L-E, which need a retrain.
- Other gates: navtest is closed ("Navtest NOT opened", GC l.18287) and is a snooped population for the selection tables (PLAN_REFE_9455 l.8) - fit nothing on it; GPU work and spend need PI go (PLAN_REFE_9455 levers L2/L4 "a GPU PI decision"); the binding launch gate (CLAUDE.md) for any training; the dev box hit C: 0 bytes on 2026-12-16 (GC l.18287) so disk must be checked before any run. Memory index titles "no additional pods" and "PI costs" suggest pod/spend limits (INHERITED titles, files not read).

## 5. Cheapest discriminating experiment (HYPOTHESIS class; dev-box CPU only, 0 GPU, no navtest)
**E1: does C1's pick improve or degrade as the proposal set changes size and redundancy?** On the 7,760-token OOF pool (T0, C1's own 64 proposals + cached logits + tracked `tr_*`), compute with the unchanged agg32 pick rule: (i) pick PDMS over random m-subsets m in {8, 16, 32, 64} (>= 50 draws per token) with the per-token oracle of the same subsets; (ii) pick PDMS after deleting near-twins (endpoint within 0.3 m and same speed band) keeping the highest-agg member. Paired log-cluster bootstrap, 10,000 draws, seed 20260927; controls: m = 64 reproduces 94.635 exactly; permuted-logit arm must read ~random.
- **Outcome A (set redundancy hurts):** dedupe or a smaller m gives a pick gain with CI-lo > 0 vs m = 64 => the generator should be made diverse / pruned; write the card on a selection-aware generator (L-D, L-C) and size it by this slope.
- **Outcome B (more proposals help):** pick PDMS rises monotonically with m with slope >= 0.1 / doubling, CI-lo > 0 => extrapolate to 128 (<= 2x range) and only then spend GPU on L-B / L-C (score a union with C1's scorer).
- **Outcome C (flat, CI spans 0):** the proposal set is not the lever for this selector; the 4.8-point gap is entirely ranking, and the card should say so and return to selection / label-quality levers rather than generation.
Caveat to state in the card: the oracle ceiling bounds proposals at +0.6; any proposal-set gain has to come through the pick.

## Deliverable manifest
| artifact | where | copies |
|---|---|---|
| this file | `C:/Users/Admin/refe_propset/FEASIBILITY_PROPSET.md` | one place; unstaged, outside the repo (read-only brief, per instructions) |
| scratch `_gc.txt` (register copy from git) | `C:/Users/Admin/refe_propset/_gc.txt` | re-creatable via `git show 458a64e6:"Project Steering/GOALS_AND_CLAIMS.md"`; deleted at end per user rule 1 |

UNVERIFIED: local presence of the 7,760-pool arrays; per-token share of C1 tokens with no safe proposal on the pool; that F-RJ5 is absent from every PI doc (checked only PI_DECISION_QUEUE.md, BACKLOG.md, register, RETRACTION_LOG).
