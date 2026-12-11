# D7 final: outcome() fixes + the finalize step (2026-12-01)

## What changed
`joint_read.py` (backup `joint_read.py.before_d7final`):
- `outcome()` (line ~367): new kwarg `families_rows=None`. Rule 1 now also fires on `ctrl_t is False`: INVALID, why "CTRL-J-T failed" (card §5: a FAIL = INVALID). It outranks BLOCKED / ADVERSE.
- `outcome()` (line ~390): `families is False` returns UNNAMED, why "families fail (missing or separated worse on a binding component): no §6 outcome names this; reported as such", plus `families_rows`. It sits just before the ADOPT test, so INVALID / BLOCKED / ADVERSE / SHORT / SINGLE-SEED (and "X not read") keep precedence. `pending` is kept.
- `read_joint()`: accepts `families_rows`; its result now also stores `controls_ok` and `parents_blocked` (additive, existing keys unchanged). `cmd_read` writes them to `READ_JOINT.json` via `res`.

New: `d7_final.py` (`finalize`, `cmd`), `test_outcome_d7.py`, `test_d7_final.py`.

## Evidence
- Defect tests written first. RED on unfixed code: `logs/test_outcome_d7_RED.log` = 10 / 20 PASS (all 10 defect assertions FAIL; the precedence controls pass). GREEN after the fix: `logs/test_outcome_d7_GREEN.log` = 20 / 20.
- `test_adapters.py`: 64 / 64 after the change (`logs/test_adapters_after.log`).
- `test_d7_final.py`: 18 / 18 (`logs/test_d7_final_GREEN.log`). It covers: all absent -> ADOPT-CANDIDATE with both pending; CSV mismatch -> INVALID; a family missing -> UNNAMED; a worse binding component (longitudinal/lateral, command adherence, STRATEGIC) -> UNNAMED; all pass -> ADOPT; subset or rehearsal window -> PENDING; stored bars and parents_blocked honoured; an old READ json lacking `parents_blocked` is REFUSED.
- Mutation: deleting the `families_ok = ...` line crashes with NameError (RED). The more informative mutation, `families_ok = ... else True`, gives 12 / 18 with 6 FAIL (`logs/test_d7_final_MUTATED2.log`). Restored byte-identical (`cmp`), 18 / 18 again.

## Design notes
- Families use `vagt_confirm.families_report` -> `vdt_confirm.to_vdt_families` -> `vdt_read.check_families`, imported unmodified. J is label `VT`, J-r is `VTr`. `--fam-dir` is the chain's `$OUT/fam`; its parent must hold `seams/` and `selq/`. A `--tip` export is needed for the p5c polarity module.
- A families window not equal to 12,146 tokens, or a rehearsal, gives PENDING, never PASS.
- CTRL-J-T reads `joint_picks.npz` next to the READ json (or `--picks`). It loads the real C1 table only when `--csv` is given.
- The output records sha256 of the READ json, picks, CSV, the amendment, both code files, and every chain json plus seams/selq file.

## UNVERIFIED
- Not run on real data, as ordered: `test_controls.py` and `smoke_real_schemas.py` load the real navtest / HC40 tables. Nothing they call was edited except `outcome()` and the additive `read_joint` keys.
- `families_report` and the p5c polarity module were faked in the tests. Their real output shape was read from source only.
- `cmd` was printed, never executed. Chain cost is unknown.
- The `$OUT/harness_vt.csv` that `vdt_confirm confirm` writes is assumed to be J's seam rows. This follows the code (VT label = J).
- Real-READ-json compatibility: `cmd_read` was exercised by `test_adapters` (synthetic), so the new keys are written there.
