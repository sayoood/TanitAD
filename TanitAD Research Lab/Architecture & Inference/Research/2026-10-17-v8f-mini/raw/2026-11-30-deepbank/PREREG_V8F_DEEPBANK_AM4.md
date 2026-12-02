# PREREG_V8F_DEEPBANK, Amendment 4 (execution only): k-reach's masked modes run under a coverage floor of 0

**Written 2026-12-02 ~18:37Z (UTC); run 3 launched 18:38:36Z. This comes after the freeze, AM1, AM2 and AM3, after both banks and k-bank-repro PASSED, and before any mint, training or read.** No arm, lever, argv, bank, gate check, read or name changes. The PASS criteria of k-reach's three modes (section 4) are unchanged. The only change is the coverage floor the k-reach probe process runs under in its two masked modes.

**What happened (MEASURED).** Sources: `run_logs/t6_kreach_run2/KREACH_only3.json` and `run_logs/T6_PRELAUNCH_run2.json`.
* Prelaunch run 2:
  * GPU smoke T6_s1 PASS at 18:33:43Z. T6_s0's PASS from run 1 was reused, on the same argv file.
  * k-reach T6_s0 `count` PASS: tick 1 drawn 23 times, tick 2 15, tick 3 7.
* k-reach T6_s0 `only3` then failed (rc 3) before any selfcheck ran. The trainer refused with: `COVERAGE 0.3091 < 0.5 (304480 of 985048 TRAIN windows have an eligible own state): the arm does not launch`.
* The cause is the mask itself.
  * `only3` marks every tick-1 and tick-2 record as cut in that process. Only the tick-3 records (ok share 0.4649) can then make a window eligible.
  * That drops the eligible fraction below the arm's launch floor `v8f_dagger.COVERAGE_MIN = 0.5`, which belongs to PREREG_V8F_DAGGER section 7.
* The real arm draws from all ticks. Its coverage is 0.807 (bank s0 header; T6_s0's selfcheck), well above the floor.
* The card's 8 synthetic tests did not reach this path: on their fixture bank, `only3` leaves 9 of 12 windows eligible.

**Change.** `kit3/db_kreach.py`:
* `probe_floor(mode)` returns None for `count` (the floor is unchanged) and 0.0 for `only3` and `drop3`.
* `lifted_floor(DG, mode)` sets `v8f_dagger.COVERAGE_MIN` for the trainer call in that process only, and restores it on exit, including after a raise.
* The result record gains:
  * `coverage_floor_arm` (0.5);
  * `coverage_floor_probe`;
  * `probe_coverage` (from the selfcheck);
  * `coverage_floor_restored`.
* Nothing on disk in the code tree changes. The arm's own launch, mint and training use the tree's floor of 0.5.

**Why this does not weaken the control.**
* The coverage floor is the arm's launch guard. It is not part of k-reach's question, which is whether tick-3 rows reach swapped batches and move loss and gradient.
* `count` still runs under the real floor, on the arm's real path.
* `only3` still requires three things: the selfcheck passes, including its dagger_probe (swapped rows move loss and gradient); more than 0 rows are drawn; and every drawn row is tick 3.
* `drop3` still requires that exactly 0 tick-3 rows are drawn and that the verdict function reads FAIL.

**Controls (`kit3/test_db_kreach.py`, 10 tests).**
* Green: 10 passed (`kit3/green_run_kreach_am4.txt`).
* New test `test_only3_low_coverage_runs_under_lifted_floor_only`, on a fixture where `only3` leaves 3 of 12 windows eligible (coverage 0.25):
  * under the stock floor, `coverage()` reads blocked, which reproduces the real refusal;
  * inside `lifted_floor(only3)` it does not;
  * the floor is restored afterwards, including after a raise inside the block;
  * `count` leaves the floor at 0.5;
  * the draw path still reads tick 3 only.
* New test `test_probe_floor_values`.
* Red (`kit3/red_run_kreach_am4.txt`):
  * the new mutant `floor` (masked modes keep the arm's floor) fails both new tests;
  * the earlier mutants `count` and `mask` still fail (4 and 2 tests).

**Execution.**
* Run 2's status files are kept as `C:/Users/Admin/deepbank/*_run2.*`, and its records in `run_logs/`.
* The prelaunch and train chain are relaunched as run 3. Both GPU smokes are reused (PASS, same argv). k-reach runs all six modes again, from `count` on T6_s0.

## AM4 revision (2026-12-02 ~18:43Z; run 4 launched 18:44:37Z): the lift wraps `DaggerBank.coverage`, never `COVERAGE_MIN`

**What happened (MEASURED).** Sources: `run_logs/t6_kreach_run3/KREACH_only3.json` and `run_logs/T6_PRELAUNCH_run3.json`.
* Prelaunch run 3:
  * k-reach T6_s0 `count` PASS again, with the same counts (1: 23, 2: 15, 3: 7).
  * `only3` was refused again before its selfcheck, for a new reason: `bank matching constants sha256 8f94b3b5e35f != this tree's eff62464da6c`.
* `COVERAGE_MIN` is one of the matching constants. `v8f_dagger.constants()` includes it, the bank header records the hash of those constants, and the trainer compares the two.
* So lowering the constant in the process changed the tree's hash and broke the bank match. The first AM4 test never computed that hash.

**Change.** `lifted_floor` now wraps `DG.DaggerBank.coverage` for the two masked modes, and restores the method on exit.
* The real fraction is computed as before.
* `blocked` is read against 0.0.
* The record keeps the arm's floor and verdict as `arm_min` and `arm_blocked`, and marks `probe_floor_lifted: true`.
* `COVERAGE_MIN` and `constants()` are never touched.
* The k-reach record adds `constants_sha256`. `coverage_floor_restored` now also requires that the method is restored and the constants hash is unchanged.

**Controls.**
* The fixture test now also asserts, inside the block:
  * the real fraction is 0.25;
  * `arm_blocked` is true;
  * `COVERAGE_MIN` is unchanged and `constants_sha256()` is unchanged.
* After the block, `coverage()` reads blocked again.
* Green: 10 passed.
* Red:
  * new mutant `const` (the first AM4 form, which lowers `COVERAGE_MIN`) fails;
  * `floor` fails 2 tests;
  * `count` fails 4;
  * `mask` fails 2.
* Results: `kit3/green_run_kreach_am4.txt`, `kit3/red_run_kreach_am4.txt`. The first form is kept as `run_logs/db_kreach_am4_first_form.py`.
* Prelaunch run 4 relaunched with the revision.
