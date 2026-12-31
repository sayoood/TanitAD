# CONFIRM_REPORT: vagt_confirm.py (card PREREG_VAGT_TRK.md sha256 3379186499a17de2...1145; checked via the read driver)
Evidence: `[M]` measured here (logs/). Nothing below is a VA result: no head exists; C1's own picks stand in as the arm.

## What it does
| stage | card | mechanism |
|---|---|---|
| `seams` | 5 CTRL-T | `picks_navtest.npz` (read driver export; keys VA, VA_r) + C1's banked `stage2_p5c_c1{,.proposals}.npz` -> `seams/seam_{C1pick,VA,VAr}.npz` + `picks.npz`, same form as `safehead_read.py:272-278` (reused from the DATA-SCALE / SAFE-HEAD read, `run_fam_chain_ds.sh` consumes it). Refuses: seam != proposals-at-pick, picks outside [0,64), duplicates, non-navtest tokens, a subset (unless `--allow-subset`) |
| harness | 5, 10 | unchanged `run_fam_chain_ds.sh` (repo tip `raw/2026-11-28-datascale/`): convert, score (pinned harness, tracked + transparent), families, tactical, strategic |
| `confirm` | 5, 9, 10, 11 | CTRL-T, four families, 45-token subset -> `CONFIRM.json`, `external_ctrl_t.json`, `families_for_read.json` |
| `shifted_list.py` | 9 | regenerates the 45 tokens (rule of `agentlab/build/ctrl_obs_v2.py:100-107`; that script saved 10 examples only): 45 of 12,146, 4 logs; its 10 examples are inside it |

CTRL-T: harness `arms.<arm>.tracked` vs the banked table `tr[metric][pick]`, 7 metrics (nc dac ttc ep c ddc pdms) x C1pick/VA/VAr, tol 1e-6. A regression arm (table read at pick+1) must FAIL.
Families: LONGITUDINAL, LATERAL, TACTICAL (fam_ci tracked-frame components + command adherence), STRATEGIC (`strategic_family.py`), each with its own paired log-cluster bootstrap CI (10,000, seed 20260927), never pooled; guard on VA, VA-r reported.
Read-driver keys matched: `--external` -> `CTRL-T` (`vagt_check_run.py:1067`), `--families` -> `all_present_none_worse` (`:1067`).

## Test results `[M]` (`logs/pytest_confirm.log`: 12 passed; `logs/CONFIRM_smoke_*.json`)
- C1 vs C1 (VA = VA-r = k_ship, SMOKE=50): harness == table **max |diff| 0.0 exactly** on 50 tokens x 7 metrics x 3 arms; regression arm FAIL (max 1.0). Family deltas: **91 of 91 exactly 0, CI [0,0]**, for VA and VA-r. CTRL-T reads **PARTIAL**, not PASS (50 of 12,146).
- Altered set (VA picks -> (pick+7)%64 on the 50 smoke tokens): harness re-scored on the altered seam equals the table (0.0); family deltas **3 of 92 non-zero, VA only** (VA-r still 91/91 zero); C1's harness rows (not recomputed) against the altered picks: **FAIL**, VA max diff 1.0.
- 45 time-shifted: 45/45 in population, 4 logs, descriptive PDMS only (no interval: 4 clusters).

## Findings / stricter readings (FLAG)
1. **fam_ci's strategic block still says PAUSED** (2026-09-19 text, in every `famci_*.json`). Ignored and recorded as STALE; STRATEGIC comes from `strategic_family.py` (S_DEC, S_GOAL: 27 deltas). The card says never PAUSED.
2. **Tactical and strategic instruments read the FULL 12,146-token seams even under SMOKE=50** (only convert/score/fam_ci honour the subset). Smoke LONG/LAT n = 50 (49 on some lateral cells, 20 on longitudinal where a lead exists); TACTICAL fam_ci n = 50; command adherence + strategic n = 12,146 (rehearsal flag True).
3. CTRL-T is PASS only on all 12,146 tokens. `external_ctrl_t.json` OMITS CTRL-T when PARTIAL, because the read driver treats any non-PASS value in `--external` as a failed control (-> 1 INVALID).
4. `all_present_none_worse` is False unless the window is the full 12,146, all four families are present on VA and none is separated worse on any decided component (polarity = `p5c_read.fam_direction`; signed bias/offset and ratio cells are undecidable and listed, not counted).
5. Not computed by the instruments (reported per family, not hidden): tactical `selection_quality` (needs `--selq` tables; the chain does not pass them; 4-6 h by the instrument's own note, UNVERIFIED), tactical `goal_setting` block "NOT COMPUTABLE" (fam_ci still computes goal_setting geometry components). Under my reading these do NOT block `all_present_none_worse`; the MM may rule otherwise.
6. 2 of 30 LONG/LAT components are undecided (kind ratio, no usable interval): in `undecidable`.

## UNVERIFIED
- Full-run cost (12,146 tokens x 3 arms through the harness): smoke 50 took about 3 min end to end; not extrapolated.
- No real VA picks: CTRL-T and the families are untested on a head that differs from C1 beyond the 50 permuted tokens.
- Whether the DS-read's CTRL-T on the pinned `full_C1` table is itself run-to-run bit-stable at 1e-6 over 12,146 tokens: held on 50 only here.

## Addendum 2026-11-30 (MM ruling): tactical selection_quality is REQUIRED and BLOCKING
- Table: no existing selq table was found. Built from C1's banked 64 harness columns (`scorer_gym_20261107/p5c_next/propscore/full_C1_s{0,1}of2.jsonl`, sha256 9d1239a2...b42e / 77588849...99d0, 12,146 tokens x 64 `tr.pdms`) in the `eval/selection_quality.py table` npz form: `work/*/selq/selq_{C1pick,VA,VAr}.npz`. One pdms matrix (sha of the C1pick table 3038e1ac...f6d), three pick vectors. Valid for all arms because VA / VA-r choose among C1's own 64 proposals (seam poses == proposals[pick] is checked in `seams`), so the proposals and their scores are arm-independent; only `pick` differs.
- `vagt_confirm.py selq` builds the tables and runs `p5c_tactical.py --selq` (role mapping of run_fam_chain_ds.sh, C1 = arm, C0 = C1pick, base = other arm) into `<fam>/tactical_selq/`. `confirm` adds paired log-cluster bootstrap deltas arm - C1pick (actual PDMS, regret, top1 rate, zeroed rate, x100). Missing / not COMPUTED / INVALID selection quality => TACTICAL not present => `all_present_none_worse` False.
- `goal_setting` stays NOT COMPUTABLE (reason and n reported), explicitly non-blocking.
- Tests (14 pass): C1 vs C1 selection-quality deltas exactly 0, CI [0,0]; permuted picks move them (VA only; VA-r stays 0); blocking test (no selq => TACTICAL absent).
- INSTRUMENT DEFECT (not edited): fam_ci's strategic block in every `famci_*.json` still carries the superseded 2026-09-19 "PAUSED" text (PI_DECISION_QUEUE item 25), contradicting the 2026-11-16 unpausing. `vagt_confirm` ignores it and takes STRATEGIC from strategic_family.py. Work item for the fam_ci owner.
