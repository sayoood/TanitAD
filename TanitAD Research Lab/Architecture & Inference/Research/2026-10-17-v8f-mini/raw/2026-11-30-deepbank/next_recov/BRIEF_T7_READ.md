# Brief: port the DEEPBANK read to the recov_v1 pair T7 - T6, dry-check it, and launch its waiting driver

You are a TanitAD build agent for the Master Mind (MM). First read `Project Steering/AGENT_OPERATING_STANDARD.md` from the mirror tip:
`git -C C:/Users/Admin/tanitad-push show $(git -C C:/Users/Admin/tanitad-push ls-remote origin agent/arch-inf-20260803 | cut -f1):"Project Steering/AGENT_OPERATING_STANDARD.md"`.

## Authority
PI go, first-hand, 2026-12-03 ~19:40Z: "Go". It covers the recov_v1 training chain (another agent builds it), four CPU rollouts (T7_s0 and T7_s1, aged and fresh) and the read of T7 - T6.

## Rules
* Stage nothing, commit nothing, push nothing; the MM lands.
* No GPU: hide CUDA with `-1`.
* Never edit: `launch_gate.py`, `stack/tanitad/models/__init__.py`, anything under `E:/Projects/TanitAD/stack`, the sha-pinned `v8f_t1_eval.py`, any file in `deepbank/read/`, `kit*/`, `next_recov/*.md`, `../lever3/`, `../recov/`. Copy and port into `deepbank/next_recov/read7/`.
* The box is shared and its commit limit is tight. Every heavy step, including your test runs, waits for free commit (two readings 60 s apart). A memory kill or host OOM is "not yet run" and is retried, as `read/db_read_seq.py` `run_mem` does.
* Never touch another session's process or file.
* No secrets, IPs, ports or pod ids.
* Delete only your own temp, by literal absolute path, and log each deletion in `deepbank/DELETIONS.log`. Never delete anything in `C:/Users/Admin/AppData/Local/Temp/claude/`.
* Memory notes worth reading first (`C:/Users/Admin/.claude/projects/E--Projects-TanitAD/memory/`): t1-dump-thread-drift-and-done-file, cross-env-bit-identity-bars-fail, same-seed-replicate-is-bit-identical, t1-readers-prepend-origin, recompute-selection-in-planner-dtype, shared-eval-tools-sha-pinned, dump-memgate-stalls-on-commit, devbox-commit-limit-oom, new-test-whole-file-not-k, git-repo-tests-fail-on-f-drive, windows-empty-cuda-visible-devices, devbox-python3-is-store-stub, wmi-launch-needs-no-window-flag, bash-tool-heredoc-not-literal, python-subprocess-bash-is-wsl, failed-control-form-stays.

## Read first
* The card `deepbank/next_recov/PREREG_RECOV_V1.md` (section "Read" and "Names") and `PREREG_RECOV_V1_AM1.md`. They bind.
* The DEEPBANK read mechanics, which the card keeps unchanged: `deepbank/PREREG_V8F_DEEPBANK.md` and its amendments AM1 to AM5.
* `deepbank/read/`: `db_read_seq.py`, `db_roll.py`, `db_aged.py`, `db_read.py`, `db_names.py`, `db_common.py`, `test_db_read.py`, plus `NAMES.json`, `RESULT_AGED*.json`, `RESULT_FRESH_DECIDE.json` and `READ_SEQ.json`. T6's banked dumps are in `read/out/t1`.
* `deepbank/next_recov/offset_replay.py` and `offset_probe.py` (`pose_only_ade`), plus `RESULT_OFFSET_PROBE.json` (T6's pose-only ADE 8.25 m).

## What to build (`deepbank/next_recov/read7/`)
* **Pair**: A = T7, B = T6. Primary: aged `TACTICAL:ade_tac_m` on grid_p30.
  * Estimator: paired episode-cluster bootstrap, two levels, B 2000, seeds 0 and 1 pooled.
  * Tier T1-kin/hb0.2, readout K.
  * Floor F = T6's spread over seeds, by the definition DEEPBANK used for its B arm.
  * All four families on the aged grid and on the fresh grid (eval-141), STRATEGIC in full, plus U, C and F.
* **Beside cells, which name nothing:**
  * T7 - D3K, read from lever 3's dumps in place, as DEEPBANK did.
  * The carried offset at t0, T7 against T6, paired by window: `preroll_offsets`, model kind, dpos and dpsi.
  * T7's pose-only ADE from a CPU replay, as in `H-ST-OFFSETOBS-1`, next to T6's 8.25 m.
* **Names**, per the card's table, applied mechanically, written to `read7/NAMES.json`: RECOV-HELPS, RECOV-NO-GAIN, RECOV-COST, RECOV-HARMS, BLOCKED.
* **Reuse of T6's dumps.** Reuse T6's banked dumps only if the thread-drift memory note allows it for T7's rollouts on this box and env; state the reason in the result. Otherwise re-roll T6 in T7's env as part of the sequence; that is an execution step, so record it.
* **Driver** `read7/t7_read_seq.py` + `.cmd` (pattern: `db_read_seq.py`). It waits for `C:/Users/Admin/lever3/runs/T7_s0/ARM_DONE` and `T7_s1/ARM_DONE` and their `train/ckpt_last.pt`. Then, in order:
  1. pytest on the whole read7 test file, with no skip;
  2. the 4 T7 rollouts, guarded, aged first;
  3. the reads, the beside cells and the names.
  Record goes to `read7/READ_SEQ.json`, status to `read7/READ_SEQ.done`.
* **Controls**, which must work before launch:
  * **Identity:** the full read with T6's dumps in the T7 slot must give D exactly 0 on every cell, with the name not RECOV-HELPS, COST or HARMS.
  * **Mutant:** a 1e-9 change in one window of the A slot must make the compare go RED.
  * Both are run now, on the banked T6 dumps; no rollout is needed.
* **Tests**: `read7/test_t7_read.py`, run as a whole file, basetemp on C:, memory-gated.

## Priority order
1. The read port and its identity and mutant controls (bank the results).
2. The tests.
3. The driver: dry-run it with `--dry` (every input path exists or is awaited by name).
4. Launch the driver detached (WMI, CREATE_NO_WINDOW). It waits for ARM_DONE. Confirm it is alive.
5. Write `read7/HANDOFF_READ7.md` (2k tokens at most) and END. Do not wait for the training.

## Hand-back
At most 300 words:
* the control results (identity D values, mutant RED);
* test counts;
* the reuse decision and its reason;
* what was launched (PIDs, status files);
* blockers;
* a deliverable manifest.
