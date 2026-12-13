# Execution note: the replays of PREREG_L2_BS4 and PREREG_DVKEY keep their finished batches

Written 2026-12-13T13:18Z, before any W 4.0 replay, read or per-window head value exists. Neither frozen prereg file is changed.

**Why.** The seed-0 replay was stopped six times by the memory guard (free commit memory below 3.5 GiB) within 20 to 150 s of its
start, because other jobs on the machine take about 3 GB for seconds at a time. Each stop threw away every finished batch, and after
the sixth the driver ended (`STOP_MEMORY_6X replay_BS4_s0`, 13:12:41Z). All four rollouts were finished before that.

**What changes (execution only).**
* `next_recov/offset_replay_resume.py` runs the source of `offset_replay.py` (and, with `--key`, of `dvkey/dvkey.py`) and starts after the
  whole batches of 32 windows that an earlier run of the same argv and checkpoint recorded. The runner builds a fresh planner and fresh
  window states for every batch, so each remaining batch holds the same 32 windows as in an uninterrupted run.
* It refuses a record of another argv or checkpoint, a record whose windows are not the first windows of the grid, and keyed rows with a bad batch.
* A step may be stopped by memory 40 times, 120 s apart (6 times, 600 s apart, before). Start gate 8.5 GiB and stop floor 3.5 GiB are unchanged.
* The read driver itself holds 19 MB instead of about 740 MB (one BLAS thread for the driver; the variable is removed before a child starts).

**What does not change.** The argv of record, the checkpoints, the windows, the bars, the names, the controls and the statistics.

**Proof (`build/resume_proof.py`, B-s seed 0, no W 4.0 data).** A finished replay cut at 1,184 of 1,271 windows and resumed must equal the
finished replay bit for bit in every recorded column; a keyed replay stopped after two batches and resumed for one must equal a keyed replay
of three batches. If either differs, the resumed replay is not used. Result: see `build/resume_proof.out`.

**Baseline measured beside it.** A replay is not bit-identical to the rollout it repeats (the two use different thread settings):
B-s seed 0, 1,271 windows, largest difference 0.765 m in position, 4.08 degrees in heading, 0.322 m/s in speed. Measured for this one replay.
The read checks each replay it uses against its rollout (Pearson at least 0.99, median difference at most 0.01 m).
