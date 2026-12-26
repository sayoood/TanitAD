# PREREG_V8F_LEVER3_V2 Amendment 5: the fresh STRATEGIC read, and section 6 applied mechanically

**Frozen 2026-11-30 07:40Z, after the four arms trained and before any of their rollouts or reads.** Card of record: `PREREG_V8F_LEVER3_V2.md` (707c5225...), with Amendments 1 (64df96e4...), 2 (1b6af165...), 3 (11122f83...) and 4 (96eda506...). No rollout of D3K or D9K exists; no read of them has run. The arms, the banks, the tokens and the seven read inputs of Amendment 3 do not change.

## Why
Section 6 names `LEVER3-LONGER-B-HELPS` only if **no family is WORSE, fresh or aged**, and the binding eval rule asks for STRATEGIC in full. MEASURED 2026-11-30 by reading the read package as built:
* the fresh frozen readers (`headway_read_r2.py`, `q3_read_r3.py`) read LONGITUDINAL, LATERAL and TACTICAL; `l3_read.decide` writes STRATEGIC as `NOT-READ-HERE`;
* `l3_aged.aged_read` reads STRATEGIC for the aged pairs and for each arm's age cost, and for no fresh pair.

So the fresh STRATEGIC family of `D9K - D3K` had no instrument. A family with no instrument is a work item, so this amendment adds one.

## The changes
1. **The fresh STRATEGIC read.** `l3_aged.aged_read` adds one call of the same engine (`read_rhacc10k.strategic_engine` driving the frozen `strat_roll_read.py`, card ADD66):
   * pairs `fresh:D9K_minus_D3K`, and `fresh:D3K_minus_RH` beside (names nothing);
   * all of eval-141 (2,399 windows, 141 episodes), as the fresh frozen readers read the other three families;
   * s2 and s3 run (no waiver: fresh runs start at the logged state), s3 on `D3K` fresh seed 0;
   * floor = the spread of `D3K` fresh over the two seeds, as for every cell of the card.

   Its control result enters `ALL_CONTROLS_PASS`, so a failed control fails the read.
2. **The shared reader module is reset before that call.** Every restricted call (`strategic_engine` with keys; `read_longroll10k.strategic_grid`) writes its grid size and a restricted `load_ticks` onto the shared module `strat_roll_read` and never resets them. `full_grid_module()` re-executes the module and asserts its eval-141 constants, 2,399 / 7,197 / 141, before the fresh call.
3. **A fourth source replacement in the s5 control.** s5 groups "the runs of one model" by the first letter of the run name, the fork's naming convention. In this card `D3K` and `D9K` share the letter D, so a fresh call holding both would compare two different models. The group key becomes the model name (the part before `_`). Every call of this card holds at most one fresh run per model, so s5 has nothing to compare (`n_comparisons 0`, which the control labels "not judged"). The other three replacements, and the engine's own source, do not change.
4. **Plumbing.** `plumb_rh.py` (RH standing in for every arm) also requires the fresh STRATEGIC pair `D9K - D3K` to read `D` = 0 on every arc and `NOT-SEPARATED`.
5. **Section 6 applied mechanically.** `read/l3_names.py` reads `RESULT_AGED.json`, `RESULT_FRESH_DECIDE.json` and (beside) `RESULT_AGED_DECIDE.json`, and the read driver runs it last (`read/NAMES.json`). The MM checks its output against the result files before any report. The readings it commits, before data:
   * **Primary** = the aged pair `D9K - D3K`, cell `TACTICAL:ade_tac_m`, from `RESULT_AGED.json`: the note-N4 engine, which moves the pre-rolled runs' step-derived quantities to the track's own start. The frozen readers' aged read lacks that handling; it is printed beside and names nothing, with a flag when its verdict differs from the primary's.
   * **"A family WORSE"** = a family verdict `WORSE` (`rh_read.family_of`) at either age, over the four families. A `MIXED` family holds both a WORSE and a BETTER cell; it is listed in the output, but `family_of` does not call it WORSE.
   * **"U HIGHER"** = the `HEADWAY:U` cell verdict `WORSE` (D9K minus D3K above 0, separated) at either age.
   * **HELPS** also needs every family computable at both ages: a `NOT-COMPUTABLE` family cannot be shown "not WORSE", so the output then carries no name and says which family.
   * Section 6 has no name for an aged primary `WORSE`, nor for a failed read control. In either case the output carries no name and the result is reported as measured.

## Controls (MEASURED 2026-11-30, dev box)
* `test_l3_read.py`: **75 passed, 3 skipped** (the 3 are the engine tests behind their own 12 GB free-commit guard; the read driver requires them to run, see below). New tests, each with a mutation that went red:
  * the fresh call: exactly one call on all of eval-141, the card's pairs, s3 on fresh D3K, no waiver. Mutant with the fresh call on the grid: **2 failed**.
  * a failed fresh control fails the read.
  * `full_grid_module` restores 2,399 / 7,197 / 141 and the module's own `load_ticks`. Mutant without the re-execution: **1 failed**.
  * the s5 replacement applies once; with its target line gone, `make_strategic` refuses.
  * `l3_names.py` on 11 planted cases (HELPS; NO-GAIN; COST from a fresh LATERAL, an aged STRATEGIC, a fresh STRATEGIC, an aged U, a fresh U; no name for a NOT-COMPUTABLE fresh STRATEGIC, a WORSE primary, a failed control, a NOT-COMPUTABLE primary), a MIXED family listed and not counted, and the Amendment 5 read missing (no name).

## The read driver (operational, no change to what is read)
`read/read_seq.py` treats an attempt of the test file whose only skips carry the engine fixture's memory-guard reason as not yet run. It waits for 14 GiB of free commit and runs the whole file again, up to 24 times. The pass bar does not change: every test passes and none skips. Attempt 1 stopped this way at 06:36Z (`read/READ_SEQ_attempt1.*`): another session's training job took about 14 GB three seconds after the test file started.

## Files (sha256)
| file | sha256 |
|---|---|
| read/l3_aged.py | cfd06c4e7f43fae653f1b967067fa33b73b095a04b82e4a8416c52ac8cfb584a |
| read/l3_names.py | 148402f14a027726954087eae65f1c8bb9cd1a9c707049bb381a9e2d5755a026 |
| read/plumb_rh.py | 8a74d83cf1b34373222edc0920fcef6cea37b85f3541e8d25d77d2a62e63329a |
| read/read_seq.py | 2cb200de8e2380c6302900bed55536b5b900d30dd4a978245ecd3ca0601818e9 |
| read/test_l3_read.py | 4bd1bbed425e7ffae2e368d702bff116abd7f63c7e60fb34c8dc91e682b3c951 |
