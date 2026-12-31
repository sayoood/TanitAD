# AMEND A1 to PREREG_RIDGEHEAD (H-ST-RH-1): C1 on the full aged grid

Frozen before any RH rollout. Parent: `PREREG_RIDGEHEAD.md`, sha256 21805bcbd451c9c46fb1b84cbd4f2639451bd75adbf11ba2e461ff0888dfda3b (unchanged).

## What happened (MEASURED, 2026-12-18)
* C1 as written FAILED. The identity run (RH code path, BS's own `along_head` at the swap point, seed 0, aged, first 10 clips) against BS's banked
  aged dumps: max abs diff 2.99e-4 m (`C1_RH.json`), bar 0.0.
* Where (`C:/Users/Admin/deepbank/aside_chk/c1_diag.py`): episodes 0 to 7 are bit-identical on every array. The differences are in 3 windows only:
  episode 8 window 4 and episode 9 windows 7 and 8, i.e. global windows 76, 88 and 89 (every episode has 9 windows). The first-tick plan `ol`
  differs too (4.96e-5 m at window 76), so the forward pass itself differs there, not only the replanning that follows.
* The evaluator works in batches of 32 windows (its log counts 32, 64, ...). The banked run's third batch is windows 64 to 95 (full, 32); the
  10-clip smoke's third batch is windows 64 to 89 (26). Every differing window is in that batch; every window in the two full batches (0 to 63) is
  bit-identical. HYPOTHESIS: the float kernels depend on the batch shape, so a smoke whose last batch is partial cannot reproduce a full run
  exactly. The control's premise (a 10-clip smoke equals the first 10 clips of a full run, exactly) did not hold. Root-cause class: a control
  whose premise named a different computation than the one it checks (same class as CODECARRY's C3).
* Data seen before this amendment: the 10-clip identity smoke, the two training-clip fits (training clips only). No RH rollout has run;
  no RH number on eval exists.

## The amendment
* C1-A1 (replaces C1 as the required control): the identity run over the FULL aged grid of seed 0 (all 141 clips, 1,271 windows, the banked run's
  batch composition), written to `out/c1full/`, reproduces every array of all 141 of BS's banked aged dumps of seed 0, max abs diff 0.0.
  The bar is unchanged (exactly 0.0); only the run it is applied to changes, to the one with the banked run's batches.
* C1 as written is recorded beside, as FAILED, in every result file.
* Nothing else changes: primary, floor, names, C2 to C5, the beside block, the committed meanings and the stated guess.

## Committed before the run
* C1-A1 passes: the batch-shape hypothesis holds; the RH rollouts (full runs, the banked batches) proceed and the read is reported
  "under A1", with C1 as written FAILED listed beside.
* C1-A1 fails: every name reads BLOCKED. The next step is a line diff of the RH code path against the banked evaluator, and a BS
  re-roll through the banked evaluator on the same 10-clip smoke (it must equal the identity smoke bit for bit if the swap is the only
  change), before any rollout. No rollout runs on a failed C1-A1. (The thread count is not a candidate: the banked rollouts and RH both
  run `l3_roll.env()`'s environment, CPU, 2 OMP/MKL/OpenBLAS threads.)
* Guess (HYPOTHESIS): C1-A1 passes, max abs diff 0.0.
