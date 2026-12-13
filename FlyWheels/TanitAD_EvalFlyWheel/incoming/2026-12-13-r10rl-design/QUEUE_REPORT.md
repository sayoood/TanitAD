# QUEUE_REPORT: the R10-RL stage 0 queue script (built and tested on the dev box; nothing launched on Thor)

**What it is.** `thor/thor_r10rl_stage0.sh` (+ `thor/thor_r10rl_env.sh`). One bash script that runs the sealed stage 0 probe in the card's order and stops at a failed control. No go file is written by it. `--dry` needs no go file and launches nothing. How to use it: `RUNBOOK_STAGE0.md` sec. 0b (added; the card is unchanged).

**Order.** Refuse (go file, `SHA256SUMS`, commit, checkpoint and config sha256, 5 GB) -> wait for BEV training, the three chains, queue 1, queue 2 (S3 running or armed: marker and exit 0) -> GPU flock + token -> bank-check (0.5 s) -> A seed 0 (pace 1.5), C1 (stop unless PASS), C3 (not PASS: goes on, final row says R1 has no verdict) -> A seed 1, C1 swapped -> B 5k/10k/20k (pace 0.4) -> reader (`--expect-hold 108`), sha256 of all outputs, `ZZR10RLQ_DONE` with the reader's row. 3 h GPU cap over all attempts. Every step has a `.done` file written only after its marker or artifact was checked.

**Tests.** `tests/test_r10rl_queue.py`, run against a fake Thor root with stub python, flock, nvidia-smi and df. Probe, inputs and reader argv are parsed with the real argparse. 101 tests; 64 breaks of the script (each guard broken once), all caught; list in `tests/MUTATION_RESULTS.json`.

**Changed by the MM after a trial on real clips (dev box, CPU, 2026-12-13).** The first version was green on all its tests and could not have run on Thor:
1. The bridge needs `TANITAD_REPO`, `R8_LAUNCH_TREE`, `R8_EVAL_KIT`, `R8_BATTERY_CODE`. They were not set.
2. It pinned the run's own `config.json`. The bridge refuses that file (card Amendment 1).
3. The tree on Thor lacked the refcv6 and refcv7 suites that `boot8.py` imports. The tree is now checked file by file (`TREE_SHA256SUMS`).
4. The label workers shared the probe's `PYTHONPATH`. They now have their own (`thor/thor_label_py.sh`).
5. One failed GPU query ended the whole wait. It is now asked up to 10 times, 30 s apart.
6. New: a hold file stops the queue, also after a wait, if the base checkpoint changes.
7. The first real launch on Thor refused itself: the scan for a second copy found its own `$( )` subshell, which carries the same command line. The fake process list of the tests had no such entry. Fixed; the new test scans the real process list.

Dry run on Thor, 2026-12-13: `would_refuse=0`. **Launched 2026-12-13T19:05:48Z (pid 3263048); it waits behind the armed queue.** Script sha256 `c7cda71c...`.

**What only Thor can show.**
1. The label workers: `--label-python` is the navsim-cpu py3.9 interpreter and the script exports `PYTHONPATH` with the NAVSIM v1.1 tree first. Since 2026-12-13 through `thor_label_py.sh`, with its own path. The same workers ran on the dev box's NAVSIM python, not yet on Thor's.
2. The exact process names of S3 (`nt-r10s3*` in a supervisor argument, `runs.d/nt-r10s3*.env`, `thor_run_queue3.sh`). Taken from the kit text, not from a live S3 run.
3. That queue 1 and queue 2 end the way their markers say. The script waits on the processes; the markers are only quoted.
4. The probe itself on the real checkpoint (RUNBOOK sec. 8) and the pace numbers.

**Things in the card or runbook that look wrong or open.**
* The runbook gives `<navsim code>` for `--pdm-code-dir` without a path. The script uses the REFe subset `nt/r10_code` (as R10-SCR did), checked only for existence.
* `--bridge-code $P/code` has no `gpu_lock.py`; the script puts the arm tree's `navsim/code` on `PYTHONPATH` so the probe's lock check can import it.
* The card says "3 Thor GPU-h" but also counts the CPU controls inside it; the script counts all time since it took the GPU lock (probes, bank-check, controls).
* A pace stop cannot be rerun unchanged: the same guard trips again. A new limit needs an MM decision and a register line.
