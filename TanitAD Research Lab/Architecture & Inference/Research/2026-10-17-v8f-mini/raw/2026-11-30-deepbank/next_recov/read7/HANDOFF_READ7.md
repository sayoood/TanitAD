# HANDOFF_READ7 (read agent for recov_v1, 2026-12-03 ~20:10Z)

Everything lives in `F:/TanitAD-scratch/rollhist/deepbank/next_recov/read7/` (called `R7/`). Nothing staged, committed or pushed. No GPU used (CUDA hidden).

## State
* Read port done: `r7_common.py r7_roll.py r7_aged.py r7_read.py r7_names.py r7_zero_check.py r7_beside.py r7_gate.py r7_identity_run.py t7_read_seq.py test_t7_read.py`. Lever 3's package and `deepbank/read/` are imported read-only, never edited.
* Slots: A = T7 (`R7/out/t1`), B = T6 (banked `deepbank/read/out/t1`, read in place), beside = D3K (lever 3, in place). Floor F = spread of T6 over seeds. Pair names `aged|fresh:T7_minus_T6` (primary aged, `TACTICAL:ade_tac_m`) and `T7_minus_D3K`.
* REUSE of T6 dumps: decided YES (same box, venv, CPU, OMP 2 threads, T7 argv == T6 banked argv except names, tested; the 12-03 T6 replays reproduced banked dpos at median 5e-6 m). The driver re-checks at run time (`env_unchanged_since`: no venv package newer than T6's rollouts); if it fails it RE-ROLLS T6 into `R7/out/t1` (4 extra rollouts, recorded as `reroll_t6`).
* Controls (identity: T6 dumps in the T7 slot, every difference cell must be exactly 0, name not HELPS/COST/HARMS; mutant: +1e-9 on one window, aged s0 and fresh s0, must go RED) run by `run_identity.cmd` (WMI, PID chain 80600), log `R7/run_identity.out`, records `R7/identity/ZERO_CHECK.json` and `R7/identity_mutant/ZERO_CHECK.json`, rc files `run_identity.rc`, `run_mutant.rc`. They wait for free commit >= 12.5 GiB (two readings 60 s apart); the box was at 6-8 GiB at 20:05Z.
* Driver `t7_read_seq.py` launched detached (`run_t7_read.cmd`, WMI, cmd PID 67220, python 4372). Log `R7/t7_read_seq.out`, record `R7/READ_SEQ.json`, status `R7/READ_SEQ.done`, rc `R7/t7_read_seq.rc`. Order: wait for controls (both records, then check GREEN/RED) -> wait for `C:/Users/Admin/lever3/runs/T7_s0|T7_s1/ARM_DONE` + `train/ckpt_last.pt` -> reuse premise -> whole-file pytest (no skip; memory-skip is retried) -> 4 T7 rollouts (aged first, guarded) -> 2 CPU replays of aged T7 (`next_recov/offset_replay.py`) -> stage -> aged read -> frozen readers -> decide x2 -> `BESIDE_CELLS.json` -> `NAMES.json`.
* Outputs when done: `RESULT_AGED.json RESULT_FRESH_DECIDE.json RESULT_AGED_DECIDE.json BESIDE_CELLS.json NAMES.json`, rollouts `out/t1/I10T7_*`, replay records `replay/REC_T7_sK.npz`.

## Tests
`test_t7_read.py` (whole file). A dev run (deselecting the 3 tests that need the control records) gave 92 passed, 3 engine tests skipped on the 12 GB guard (free commit was 8 GB), 1 tolerance failure (1e-15 on a 1e-9 float64 difference) fixed to 1e-13 afterwards and not yet re-run. The whole-file run is the driver's step 1; the three control-dependent tests pass only after the controls finish.

## If something stops
* `READ_SEQ.done` says why (`STOP_*`). Memory stops are retried by the driver itself. To re-run: move `READ_SEQ.done` aside, `python launch_wmi.py run_t7_read.cmd` (kit3). Finished rollouts and replays are skipped.
* Controls red or missing = `STOP_CONTROLS_NOT_GREEN`: report it; the name would be BLOCKED (`r7_names.py --blocked-reason`).
* Re-run the controls alone: `run_identity.cmd` (needs `identity/` and `identity_mutant/` moved aside first if they hold old records).

## Scratch and deletions
Own scratch is deleted by literal path when finished and logged in `deepbank/DELETIONS.log` (identity stage copies, frozen work folders, replay out dirs, pytest basetemps). Banked inputs are snapshotted before and after the control runs (`banked_inputs_unchanged`).

## For the MM to check before reporting
Names come only from `NAMES.json`. Primary cell, floor and both seeds are in `RESULT_AGED.json` (`aged_pairs/aged:T7_minus_T6`). Beside cells (carried offset, pose-only ADE vs T6 8.25 m, T7 - D3K) name nothing. A beside control failure (T6 pose-only recompute, replay fidelity) is flagged in `BESIDE_CELLS.json`, not turned into a rename.
