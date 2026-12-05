# Brief: build H-ST-OFFSETREPR-1 and run it on T6_s0 and T6_s1 (CPU, zero training)

You are a TanitAD build agent for the Master Mind (MM). First read `Project Steering/AGENT_OPERATING_STANDARD.md` from the mirror tip:
`git -C C:/Users/Admin/tanitad-push show $(git -C C:/Users/Admin/tanitad-push ls-remote origin agent/arch-inf-20260803 | cut -f1):"Project Steering/AGENT_OPERATING_STANDARD.md"`.

## The card binds
`F:/TanitAD-scratch/rollhist/deepbank/next_recov/PREREG_REPR_PROBE.md`, frozen and landed in 285d8a03 before any extraction.
Follow it exactly. If the source forces a deviation (for example, the head reads a tensor the card did not foresee), write
it as `PREREG_REPR_PROBE_AM1.md` BEFORE any fit sees a target, and say so in the hand-back.

## Rules
* Stage nothing, commit nothing, push nothing.
* No GPU: hide CUDA with `-1`.
* Never edit: `launch_gate.py`, `stack/tanitad/models/__init__.py`, anything under `E:/Projects/TanitAD/stack`, the sha-pinned `v8f_t1_eval.py`, the reader build, `offset_replay.py`, `offset_probe.py`, and any `*.md` in `next_recov/`. Copy and port into `deepbank/next_recov/repr/`.
* Two other agents are working in `deepbank/kit7/` and `deepbank/next_recov/read7/`; do not touch either.
* The box is shared and its commit limit is tight. Every replay and every test run waits for free commit (two readings 60 s apart), with a kill guard below 1.0 GiB and retries 600 s apart, as `next_recov/run_replays.py` does.
* Never touch another session's process or file. No secrets, IPs, ports or pod ids.
* Delete only your own temp, by literal absolute path, and log each deletion in `deepbank/DELETIONS.log`. Never delete anything in `C:/Users/Admin/AppData/Local/Temp/claude/`.
* Memory notes worth reading first (`C:/Users/Admin/.claude/projects/E--Projects-TanitAD/memory/`): windows-empty-cuda-visible-devices, devbox-commit-limit-oom, devbox-python3-is-store-stub, recompute-selection-in-planner-dtype, t1-readers-prepend-origin, bash-tool-heredoc-not-literal, python-subprocess-bash-is-wsl, wmi-launch-needs-no-window-flag, new-test-whole-file-not-k.

## Start from
* `next_recov/offset_replay.py`, which patches `PrerollRun.rebase` of the reader build
  (`F:/TanitAD-scratch/rollhist/lever3/read/inputs/build/v8f_t1_eval_reader_rule_rzgfhq.py`, imported unchanged) to record the
  own and logged tracks at the final re-base of the model kind.
* `run_replays.py` / `.cmd` (memory gate and launch).
* `offset_probe.py`: the targets, estimator and bootstrap to reuse.
* `RESULT_OFFSET_PROBE.json`.
* The banked records `next_recov/replay/REC_T6_s{0,1}.npz` (control C3).

## Build (`deepbank/next_recov/repr/`)
1. **Feature point.** Find, in the model source the reader build loads, the tensor(s) the planner / readout head consumes at
   the step after the final pre-roll re-base. Name each by file:line, with its shape. Add a forward hook (in your port, not
   in the source) that records, per window, that tensor at t0, next to the targets.
2. **Replay.** `repr_replay.py` writes `REPR_T6_sK.npz` (window keys, targets, features). Smoke it first on `--max-windows 3`
   and check the targets against REC_T6_sK for those windows.
3. **Probe.** `repr_probe.py` implements the card's estimator, controls C1 to C4 and names, and writes
   `RESULT_REPR_PROBE_T6.json`. Self-test it before the real read: on a synthetic set where the features carry the target it
   must name REPR-CARRIES, and where they do not, REPR-BLIND. Record both.
4. Make it re-runnable for T7 with one argument: the arm's aged argv file. The T7 argvs will exist only after training.

## Priority order
1. Feature point and smoke.
2. The probe's self-test.
3. Real replays of T6_s0 and T6_s1. Launch them detached; each takes about 10 min once memory allows.
4. The real probe read, once both replays are done.
   * If the replays are still waiting on memory after about 45 min of your time, write `repr/HANDOFF_REPR.md` (state, PIDs,
     exact next command) and END instead of waiting.
5. Write the result row text for the MM: `repr/ROW_DRAFT.md`, register-style, evidence class and tier stated, and the card's
   scope sentence included.

## Hand-back
At most 300 words:
* the feature point (file:line, shape);
* control values;
* the name, M with its CI, e_y and e_x;
* what is still running;
* a deliverable manifest.
