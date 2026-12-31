# PREREG_V8F_LEVER3_V2 Amendment 5, note 4: the aged frozen q3 read fails its window-count control by construction

**Written 2026-11-30 at about 15:30Z, after read attempt 4 stopped at its plumbing step and before any rollout or read of D3K or D9K.** The arms, the pairs, the estimator, the floors and the section-6 names do not change.

## What attempt 4 measured (`read/READ_SEQ_attempt4.json`, `read/plumb_result_attempt4.json`, `read/plumb_full_attempt4.json`, `read/plumb_read_attempt4/`)
* Tests: **82 passed, 0 skipped** at 15.51 GiB free commit.
* Plumbing (RH standing in for every arm, 440 s):
  * the aged read passes: `ALL_CONTROLS_PASS` true; every aged `D9K - D3K` cell reads `D` = 0.0, `NOT-SEPARATED`, and all four families, STRATEGIC included, read `NOT-SEPARATED`. This confirms on the real engines the n1 fix of note 3;
  * the fresh STRATEGIC pair reads 0;
  * the frozen readers: `hw_fresh`, `q3_fresh` and `hw_aged` pass their controls; **`q3_aged` exits 2**. Its only failing control is `q1_window_counts`: card 2,399 windows / 141 episodes, read **1,271 / 141**. Its pair cells are written.

## Why, and the change (`read/l3_read.py`)
The frozen q3 reader's q1 compares the windows it read with eval-141's fixed counts. The aged runs are on `grid_p30`, the 1,271 windows that carry a 30-step pre-roll (card section 5), so q1 fails on every aged read. That read is the frozen readers' aged read, which Amendment 5 prints beside and which names nothing.
* `q1_only_on_aged_grid` accepts exactly this: the reader `q3_aged`, exit 2, a single result file, q1 the only failing control, and its read count the grid's (1,271 windows, 141 episodes). Anything else stops the frozen step as before: a fresh reader, another reader, another exit code, another failing control, another count, or no result file.
* `l3_read.py frozen` writes `FROZEN_STATUS.json` (each reader's exit, accepted or not, and why) and runs all four readers.
* `l3_read.py decide` writes `reader_controls`, each reader's own `ALL_PASS` and failing controls, so the aged result file shows its q1 failure.

## The remaining chain on attempt 4's real reader output (`read/plumb_chain_check_attempt4/`)
`decide` (both ages) and `l3_names.py` were run on attempt 4's frozen-reader output and `plumb_full_attempt4.json`:
* fresh `D9K - D3K`: all six cells `D` = 0.0, `NOT-SEPARATED`; both readers' controls PASS. Floors (spread of the D3K stand-in, RH, over seeds 0 and 1): TACTICAL:ade_tac_m 0.174 m, HEADWAY:U 0.0089.
* aged beside: all six cells 0.0, `NOT-SEPARATED`; `reader_controls` shows q3 failing `q1_window_counts` only.
* names: **`LEVER3-NO-GAIN`**, every family computable at both ages, the beside read agreeing with the primary. This is the expected name when one model stands in for both arms.

## Controls (MEASURED 2026-11-30, dev box)
* `test_frozen_aged_q3_accepts_only_q1_failing_on_the_aged_grid`: accepted in the one case; seven other cases refused. Mutant accepting any reader's exit 2: **1 failed**.
* `test_frozen_command_continues_past_the_accepted_aged_q1_and_stops_otherwise`: all four readers run and the status file records the accepted exit; the same exit with a second failing control stops the step (exit 2).
* Whole file at 9.24 GiB free: **81 passed, 3 skipped** (the engine tests behind their 12 GB guard; the driver runs them again at 14 GiB).

## Read driver
Relaunched 2026-11-30T15:28:22Z, unchanged.

## Files (sha256)
| file | before | now |
|---|---|---|
| read/l3_read.py | be98f5405604381b0cf2c12d75d6be9166529c0e3299e99115f9efdc4b01d361 | 356b69330e32003d04f79b268ba29fad64d78ff9bd582095fc1ba49308cf5645 |
| read/test_l3_read.py | 37a9b54b7582106e8f8571b50804879eabbc0aa6427ddd416df27b477b5c52f2 | fa9da719e679995d6ab783c0562538fbd1ef617b524e45e66ea993927eff8c23 |
