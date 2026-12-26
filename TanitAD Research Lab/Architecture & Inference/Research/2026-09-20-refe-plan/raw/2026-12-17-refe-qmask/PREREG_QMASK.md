# PREREG_QMASK: does a fixed mask over C1's 64 proposal queries raise C1's pick out of fold?

Frozen 2026-12-17 by the REFe Master Mind, before any masked pick was computed. Card `H-REFE-QMASK-1`.

## Why this card
`PK/raw/2026-12-12-refe-bce/AMENDMENT_2_REFE_BCE.md` closed with outcome B (`l2fu_lr_read/l2fu_read.json`): the scorer refit is at C1's level, so "the next lever is outside the scorer, in the proposal set". The feasibility survey (`FEASIBILITY_PROPSET.md`, this folder) found that the 99.4 oracle quoted there is the best of C1's OWN 64 proposals (`PK/raw/2026-12-12-sspool-read/headdiag.json`: oracle 99.405, C1 pick 94.635, T0, out of fold, 7,760 tokens). So enlarging the set can add at most 0.6 to the oracle, and the 4.8-point gap is in which proposal gets picked. Every veto and selection lever read so far is null or adverse (P7, AUXVETO, ENSSCORE, TRKSCORE, SRULE, SRERANK).

The one set lever not yet read, and testable without a GPU, is the set's COMPOSITION. C1's proposals are 64 fixed learned queries refined per token (`PK/refe/model.py:93, 542, 772-777`, per the survey). If some queries are systematically picked when they are wrong, then removing them from the set changes the pick on exactly those tokens. A query mask can be deployed on navtest with no retraining.

Not tested here, and why:
* **Near-twin dedupe.** Non-maximum suppression keeps the higher-scored twin, so it never removes C1's argmax and cannot change the pick.
* **Random subsets as a decision.** Under argmax selection, a random subset changes the pick only when it drops C1's own pick. The subset curve is therefore reported as descriptive only.

## Data and estimator
* **Pool:** `E:/Projects/TanitAD-artifacts/level2/build/index_l2/index_l2.csv` (7,760 tokens, 107 logs), loaded by `l2_common.Pool` with sha256 verification. Arrays: C1's cached `logits` (64 x 6), its cached `pick`, and the six tracked labels per proposal.
* **Folds:** the index's `fold` column (sorted log name, index mod 5).
* **Tier and labels:** T0, tracked labels from the rebuilt metric cache, NOT navtest.
* **Estimator:** the cv5m read, `safehead_cvm.build_table` + `decide`: paired log-cluster bootstrap over the 107 logs, 10,000 draws, seed 20260927, 95 % percentile.
* **Variance:** no training run and no sampling, so the only variance is the draw of logs. The fold split is the replicate.

## Arm QM
1. **Pick under a mask M** (a set of query indices). If C1's cached pick is not in M, keep it. Otherwise, take the float32 argmax of `safehead_data.agg32(logits)` over the proposals not in M (the planner's own rule).
2. **Mask for held-out fold f.** On the tokens of the other four folds only, run greedy backward elimination from M = {}. At each round, add to M the query whose removal most raises the mean tracked PDMS of the masked pick. Ties go to the lowest index. Stop when the best rise is below 0.0001 (0.01 PDMS points), or when M holds 16 queries.
3. Apply fold f's mask to the tokens of fold f. The five held-out folds together give the out-of-fold QM picks.
4. **Read:** picks {0: C1's cached pick, 1: QM} through `decide` with the cv5m rule. QM is **eligible** iff CI-lo(gain) > 0 AND no sub-score delta (NC, DAC, TTC, EP, C) has CI-hi < 0.
5. **Replicate split F2:** fold = int(sha256(log name)[:8], 16) mod 5, with steps 2 to 4 rerun unchanged.

## Controls (any failure = INVALID)
* **CTRL-ID:** the empty mask returns C1's cached pick on every token, and gain is exactly 0.
* **CTRL-LEAK:** each fold's mask is selected on token sets disjoint from that fold (asserted).
* **CTRL-AGG:** `select(logits)` agrees with the cached pick on at least 0.99 of tokens (CTRL-STEP0's tolerance).
* **Descriptive comparator, not a gate:** CTRL-RAND, 20 random masks per fold of the same size as that fold's mask (seed 20261217), with mean gain and range reported.

## Outcomes, committed
* **A. QM is eligible AND the F2 point gain is > 0.** Static set composition is a lever. The full-pool mask (step 2 on all 107 logs) is frozen by sha256. The navtest read then opens ONCE for C1 + that mask, under SSPOOL's bars unchanged. The training-seed clause does not apply (nothing is trained); F2 is the replicate. If per-proposal navtest scores for C1 are not on disk, scoring them is a named blocker that needs GPU approval.
* **B. Not eligible, point gain > 0.** NULL-CV: a static mask does not move the pick beyond log noise. The set lever that remains is a per-token change to the set, which means retraining the generator: GPU plus data, gated by F-RJ5 (`D-REFE-FRJ5-PREP-1`) and the PI.
* **C. Point gain <= 0.** Static composition is not a lever. Removing queries the scorer over-picks costs as much as it gains. The proposal set is closed as a static lever, and the same gate as B applies to anything further.

## Reported but never decisive
* Per-query pick frequency, and mean tracked PDMS when picked.
* The random-subset order-statistic curve: m = 8, 16, 32, 64, 20 draws each, seed 20261217.
* Each fold's mask and its size.
* Families: LONGITUDINAL, LATERAL, TACTICAL and STRATEGIC are not computed. The pool holds no human trajectory and no decision labels. PDMS sub-scores (NC, DAC, TTC, EP, C) are reported.

## Cost
0 GPU, CPU minutes on the dev box, no download, no spend. Reads 107 sha-verified npz files from F:.
