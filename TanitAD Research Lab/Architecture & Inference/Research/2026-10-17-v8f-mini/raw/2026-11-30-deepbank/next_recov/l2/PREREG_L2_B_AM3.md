# PREREG_L2_B Amendment 3 (MM, 2026-12-08, after C1 failed, before any L2B rollout and before the full T6 re-roll's result)

Base: `PREREG_L2_B.md` (sha256 6244b05c...), `PREREG_L2_B_AM1.md` (0563778e...), `PREREG_L2_B_AM2.md` (83e8ddc2...).
State when frozen: both L2B arms are trained; no L2B rollout, replay or statistic exists. The full T6_s0 re-roll of section 3 is running
and its result has not been read.

## 1. C1 as registered: FAILED (reported as written; its bar and verdict are not changed)
`next_recov/l2b/C1_L2B.json`: all 64 windows found; `eid`, `g`, `v0`, `ha0` exact; `ol` max |diff| 2.04e-4 and `fl` 2.88e-4 within the
1e-3 bar; `cl` max |diff| 3.763e-3 m, above the bar; 53 of 64 windows exactly equal. Under the registered design every name reads
BLOCKED, and the driver stopped there (`L2B_SEQ.json`, STOP_C1_FAILED). The report carries this as a failed control.

## 2. Diagnosis (MEASURED, `next_recov/l2b/C1B_DIAG.json`, decides nothing by itself)
* T6's original read tree (`rollhist/read/tree`, no along code) vs `read_tree_l2b` (head off), the same 64-window re-roll: every array
  max |diff| 0.0, 64 of 64 windows exactly equal. The along-head code is not the cause.
* `read_tree_l2b` re-rolled twice: 64 of 64 exactly equal. The harness is deterministic.
* T6's original tree's 64-window re-roll vs the banked dump: the same misses as C1 (`cl` 3.763e-3, 53 of 64).
So the miss lies between a 64-window re-roll today and the banked full run of 2026-12-02: the subset's batching or the environment.

## 3. C1-full (new control; outcome rule fixed here before its result is read)
T6_s0 aged P30 re-rolled IN FULL (T6's banked argv, `--tree read_tree_l2b`, out / log / dump paths and tag changed, no
`--max-windows`; `next_recov/l2b/c1full_diag.py` -> `C1FULL_DIAG.json`), compared with the banked dump over all 1,271 windows on
AM2's bar (`eid` exact; float arrays exact or max |diff| <= 1e-3).
* **C1-full passes** -> the banked T6 dump is reproducible today; the C1 miss is the subset's batching. The read runs as registered with
  the banked T6 control. C1 stays FAILED in the report, with C1-full beside it as the reproduction control.
* **C1-full fails** -> the control side is re-rolled in today's environment: T6_s0 / T6_s1, aged and fresh primaries, through
  `read_tree_l2b` (argv rule of PREREG 3: equal to T6's banked argv except checkpoint-free paths, tag and `--tree`), and the two CPU
  replays of the aged runs (`offset_replay.py`, as for L2B) -> `replay/REC_T6r_s<k>.npz`. D_B and every read of PREREG_L2_B use
  T6r in place of the banked T6, with unchanged definitions, bars, F, names, blind reads and wording. The full re-roll of section 3 is
  T6r_s0 aged (it is not rolled twice). The banked-T6 D_B is reported beside, as information only.

## 4. Unchanged
Names and their bars, the primary, F 0.248 m, the blind reads and S_X, controls C2-C4, the fresh guard, the committed meanings, cost
class (CPU only, dev box).
