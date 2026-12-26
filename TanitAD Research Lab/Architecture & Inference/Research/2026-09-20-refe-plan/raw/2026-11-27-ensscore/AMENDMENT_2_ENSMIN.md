# PREREG_ENSSCORE AMENDMENT 2: the ENS-MIN read (card §7), frozen before any ENS-MIN number (MM, 2026-12-01)

**Status:** the read amendment that card `PREREG_ENSSCORE.md` (sha256 `7423cf9d…`) §7 requires for its committed next arm. It is frozen by sha256 in `AMENDMENT_2_ENSMIN.sha256` before `ens_min.py` exists.
- The arm, rule, bars, estimator, tier and population are those of the card. This amendment fixes only what §7 leaves open: the CPU pick route, the PDMS routes, the controls and R's timing.

## 0. Disclosure: what the MM has seen
1. **ENS1's harness CSV**, read with the card's estimator by `ens_m1_csv.py` (C1 rows vs C1 CSV: max |Δ| 2.5e-11).
   - **ENS1 − C1 = −0.0187 [−0.1158, +0.0825] → NULL** (T1, 12,146 tokens, 136 logs).
   - Sub-scores ×100: NC +0.0206 [−0.0263, +0.0675], DAC +0.0082 [−0.0667, +0.0834], TTC +0.0000 [−0.1265, +0.1297], EP −0.0760 [−0.1560, +0.0045], C +0.0000, DDC −0.0082 [−0.0889, +0.0668].
   - 1,065 tokens score differently from C1.
   - That NULL is what triggers this arm (card §5: NULL → ENS-MIN).
2. **ENS1's chain controls:** all 11 PASS (`ctrl_ENS1.json`, `ZZENS_CTRL … all_pass=True`).
3. **Not seen:**
   - no ENS-MIN pick, switch count or score;
   - none of ENS1's M5/M6 (switch rates, k_b_only, transitions, Brier);
   - ENS1r has not run (its seam waits for the GPU).
4. **Seen earlier and recorded in the card:** the 444-token descriptive switch count of the crashed attempt (AMENDMENT_1), and `PLAN_REFE_9455.md` §1–2. Navtest is snooped for this question, as the card already states.

## 1. The rule (card §7, unchanged)
Per token, from the ENS1 dump `ens_ens1.npz`:
- `s_a` holds C1's heads on C1's 64 proposals, with C1's own context. `s_b` holds C1r's heads on the same 64 proposals, with C1r's own context.
1. `p_A = sig(s_a)` and `p_B = sig(s_b)`, in float32 (`ens_ctrl.sig`).
2. Term index: 0 NC, 1 DAC, 2 EP, 3 TTC, 4 C, 5 DDC, the order of `ens_ctrl.agg_np` (`refe/planner.py:520`).
3. **Safety terms** NC, DAC, TTC: `p_t = min(p_A,t, p_B,t)`. **EP, C** (and DDC, which the aggregate does not read): `p_t = (p_A,t + p_B,t) / 2`. All in float32.
4. `k_min = argmax agg_np(p)`, where `agg_np` is the navsim_v1 rule NC·DAC·(5 EP + 5 TTC + 2 C)/12 in numpy float32.
   - It is the independent recompute that CTRL-REACH proved equal to the device aggregate to ≤ 1e-6 on every ENS1 token.
   - `np.argmax` takes the first index on a tie.
5. **Submission:** A's planned proposal at `k_min`. The seam row is `proposals[token, k_min]` from `stage2_ens_ens1.proposals.npz`, which by CTRL-DET equals C1's banked proposals bit for bit.
6. **Replicate ENS-MINr:** the same rule on the ENS1r dump (C1r primary, C1 member, C1r's set). Its comparator is C1r.
- Zero parameters. Nothing is fitted, nothing is tuned, and it is read once.

## 2. Inputs (sha256, recorded before the computation)
| file | sha256 |
|---|---|
| `ensscore/work/ens_ens1/ens_ens1.npz` | `81016ed4dc1ac02af7c301d154d08b6cc619756a781e12b37c3bb6cd38ba5ef1` |
| `data/refe_navtest/seams/stage2_ens_ens1.npz` | `26335407f69da749d3d65e6f44034f28e56ee9a8f68982dd1b56c1f2592ab3d1` |
| `data/refe_navtest/seams/stage2_ens_ens1.proposals.npz` | `346b059a9ccbe258091686529995286bf30a73c02bc8f564f6b59cc15665b86f` |
| ENS1 harness CSV `refe_stage2_ens_ens1.csv` | `cbcd113951459bbd0ca6517545b1d73e8d700aa2e3e5be9fee97639c201e21db` |
| C1 harness CSV `refe_stage2_p5c_c1.csv` | `7ae39f85d3c3dc875ccbbb43036f59b03fe953d09f47356ad134dd30e9a49d25` |
| banked C1 table `full_C1_s0of2.jsonl` | `9d1239a250c021b89480b0079f2d66ac7b319a3eaee73c80a3deac208b89b42e` |
| banked C1 table `full_C1_s1of2.jsonl` | `77588849ce5a3080e5ec941f71ba1b52f380fdc04d406849416e8c73c99a99d0` |

## 3. Routes to PDMS
- **Judged route:** the pinned harness. `eval/stage2_sft.py --name ensmin_ens1` scores a seam built from the proposals at `k_min`.
  - Seam `stage2_ensmin_ens1.npz`: token order, `fingerprint` and `sampling` copied from `stage2_ens_ens1.npz`, with `arm = REFe_ensmin_ens1`.
  - Proposals file: `stage2_ensmin_ens1.proposals.npz`, the ENS1 file with `pick = k_min` and `pick20` left out of the comparison.
  - The scorer runs only after the seam exists with 12,146 rows (AMENDMENT_1 rule 5), behind the card's memory gate.
- **Pre-check (table route):** tracked `tr` at `k_min` from the banked C1 tables. It becomes quotable only through CTRL-TH.
- **ENS-MINr:** the harness route only, because there is no C1r table.

## 4. Estimator, tier, population
Unchanged (card §3):
- T1, NAVSIM v1.1 PDMS, LQR-tracked;
- 12,146 tokens, 136 logs;
- paired log-cluster bootstrap (`p5c_read.Boot`), 10,000 draws, seed 20260927, 95 % percentile, `full_set` means.

## 5. Bars and outcomes (card §5, with ENS-MIN in place of ENS1)
**Bars:**
- **P1:** CI-lo(Δ) > 0.
- **P2:** Δ ≥ 0.2316.
- **G:** for no term among NC, DAC, TTC, EP and C is CI-hi(ENS-MIN − C1) < 0.
- **R:** Δ_r(ENS-MINr − C1r) > 0, and ENS-MINr shows no separated-adverse PDMS or sub-score.
- **Controls:** all §6 controls PASS, else **INVALID** and every number is descriptive.

**Outcomes and next arms:**
- **ADOPT** = P1 ∧ P2 ∧ G ∧ R.
  - ENS-MIN becomes a named REFe selection option: a SPEC amendment that the MM lands, plus a registry row. The goal status is printed as written.
  - Next arms: ENS-TRK-MIN (the composition with TRK-SCORE) under its own card; C1r2, the third seed (training: a PI decision); L2 SAFE-HEAD (GPU: a PI decision).
- **SEPARATED-SMALL** = P1 ∧ G, but P2 or R fails. Not adopted.
  - Next: L2 SAFE-HEAD (a PI decision). Meanwhile the D7 joint path (VDAC-TRK + VAGT) and the VAGT forecast arm stay the main line.
- **NULL** (the CI of Δ contains 0) or **ADVERSE** (CI-hi < 0, or G fails). Not adopted.
  - The two-seed head-ensemble family is then exhausted at this n on navtest for both combinations: mean and conservative min.
  - Next: L2 SAFE-HEAD (a PI decision), with the D7 joint path as the main line. An ADVERSE verdict names each separated-adverse sub-score.
- **R timing:**
  - If ENS-MIN's own interval already gives NULL or ADVERSE, the outcome is final. ENS-MINr is still reported once ENS1r exists, but it cannot change the outcome.
  - If P1 ∧ P2 ∧ G hold, the outcome waits for ENS-MINr, because ADOPT needs R.

## 6. Controls (any FAIL = INVALID)
- **CTRL-MIN-SHA:** every §2 input equals its recorded sha256.
- **CTRL-MIN-REPRO** (the CPU route picks as the device did):
  - `argmax agg_np((p_A + p_B) / 2)` equals the dump's `k_ens`;
  - `argmax agg_np(p_A)` equals the dump's `k_a_only`;
  - each holds on every token, except near-ties: top-2 gap ≤ 1e-6, measured on the device's `a_ens` for `k_ens` and on the numpy aggregate for `k_a_only`;
  - near-ties are counted, and they must be ≤ 12 tokens (0.1 %) per check.
- **CTRL-MIN-ID:** with `p_B := p_A`, the rule returns `argmax agg_np(p_A)` on **every** token, bit for bit (min(x, x) = x and (x + x)/2 = x in IEEE).
- **CTRL-MIN-RED** (deliberate regressions; each must change the pick on ≥ 1 % of tokens):
  - (a) max in place of min on the safety terms;
  - (b) the member's probabilities rolled by one proposal index before the combination.
  - A route that ignores the min, or ignores the member, FAILS.
- **CTRL-MIN-CONS:** `p_t ≤ (p_A,t + p_B,t)/2` for the safety terms, on every proposal of every token.
- **CTRL-TBL** (licenses the table route):
  - the table's tracked row at `k_ship` equals the C1 CSV, and at `k_ens` equals the ENS1 CSV (card CTRL-T c);
  - per token, all of NC, DAC, DDC, TTC, EP, C and the score, to ≤ 1e-6, on all 12,146 tokens.
- **CTRL-SUB-MIN:**
  - the built seam's poses equal `proposals[token, k_min]` bit for bit;
  - its tokens equal `stage2_ens_ens1.npz`'s tokens in order;
  - 12,146 rows.
- **CTRL-TH:** the ENS-MIN harness CSV equals the table at `k_min` per token, on every sub-score and the score, to ≤ 1e-6.
- **CTRL-SET:** the harness CSV has 12,146 valid rows plus the average row, and its token set equals C1's.

## 7. Four families (card M4, unchanged)
- LONGITUDINAL and LATERAL: `p5c_families.py`. TACTICAL: `p5c_tactical.py`. STRATEGIC: `strategic_family.py read`, in full.
- They run on ENS-MIN vs C1 in the same `ens_read.py` pipeline as ENS1: pass-1 re-scoring, then CTRL-T (b).
- Each family is reported with its CI and n, or with a per-family reason and n. A missing family is a work item, not an omission.

## 8. Descriptive only (nothing is fitted on these)
- The switch rates `k_min ≠ k_ship` and `k_min ≠ k_ens`.
- The sub-score transitions on switched tokens (table route).
- The unsafe-as-planned misses fixed and created, under the card's M5 definition.

## 9. Run plan
1. `ens_min.py`, CPU only:
   - checks the inputs (CTRL-MIN-SHA);
   - computes `k_min` with CTRL-MIN-REPRO, -ID, -RED and -CONS;
   - builds the seam (CTRL-SUB-MIN);
   - prints the table route under CTRL-TBL.
2. `stage2_sft.py`, detached, behind the commit and memory gates; then CTRL-SET and CTRL-TH.
3. The read: the bars of §5 on the harness CSV; then the families (`ens_read.py`). `GOALS_AND_CLAIMS.md` `H-REFE-ENSSCORE-1` is updated in the same turn.
