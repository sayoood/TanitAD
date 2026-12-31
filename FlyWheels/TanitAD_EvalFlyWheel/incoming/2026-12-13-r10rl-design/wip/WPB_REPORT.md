# R10-RL WP-B report (scratch tree, base ab251289, nothing committed)

Tree: `C:/Users/Admin/r10rl_wpb/tree/stack` (exported from the mirror at ab251289). Test logs: `out_test_*.txt` here.

## Changed / new files (repo paths)
1. `stack/tanitad/rl/ddv2_refcv10.py` (appended; nothing above touched; refcv7 `halt_check` untouched)
   - `k2_out_of_box_share(u_final, box=None)`: share of chains whose FINAL normalised a_lon (last-axis column 0) has |a_lon| > 1 in any slot (strict; NaN counts as out; empty input raises). The box mirrors `ddv2_rl.py:91-96` (clip_sample_range 1.0) and the clamp `ddv2_rl.py:196-198`; exposed as `K2_BOX = D.DDV2.clip_sample_range`.
   - `halt_check_r10(history, *, k1, k2, micro_step_s=None, window=20)`: K1 (median20 grad_norm > k1), K2 (median20 stat > max(k2, 0.02)), K3 (armed at update 40: halt at t >= 40 if d(t) > 3*d(40)*t/40), PACE (median over micro-steps 200..1200 > 8.5, judged once micro-step 1200 exists). k1/k2 are required keywords; missing, None, 0, negative, NaN, inf, non-number or bool RAISES `Ddv2V10Error`. Returns `None` or a list of `{rule, value, threshold, update, reason}`.
2. `stack/ops/sup_refcv7.sh`: latch = `<out>/HALT.json`, the file the refcv7 trainer already writes (`scripts/ddv2_rl_refcv7.py:776-780`, read back at `:638`). New `write_halted_marker` / `halted_exit`; startup check (after the ZEROGRAD_FAIL block, before the done-marker rule) and a post-launch check right after the trainer's exit line, before any completion check or relaunch. Writes `HALTED.json` (rule, value, reason, step, the latch body) and exits **8** (new; 4/5/6/7/2 unchanged). Rule/value come from `rule`/`value` keys if the latch has them, else parsed from refcv7's `reason` text ("K1 median20 grad_norm 6.0000 > 5" gives K1, 6.0); unreadable latch gives rule UNKNOWN.
3. `stack/tests/test_r10rl_halt_check.py` (new): 34 passed.
4. `stack/tests/test_sup_halt_latch.py` (new): 9 passed (imports the Rig of `test_sup_stop_at_step.py`; ~2.5 min, bash on Windows is slow).

## Mutations (each makes its target check go RED; the test asserts the mutant misbehaves while the real code does not)
- K2 inclusive boundary (`<=` to `>=`) reads 1.0 not 0.0; A_LON column 0 to 1 reads 0.0 not 0.5.
- positive-literal check `v <= 0.0` removed: k1=0 is accepted (real code raises).
- K2_FLOOR 0.02 to 0.0: k2=0.001 fires on a healthy 0.01 share (real: None).
- K3_ARM_UPDATE 40 to 10: fires on a healthy quadratic history before update 40 (real: None).
- PACE window start 200 to 1: slow head of the run fires PACE (real: None).
- supervisor after-launch latch check deleted: run is relaunched (3 launches, exit != 8, no HALTED.json).
- supervisor startup latch check deleted: a latched out-dir is launched.
Controls reading exact values: healthy 1,500-update history never halts at 10 lengths; K3 silent for any distance before update 40; exactly-at-literal K1 and pace 8.5 do not fire; no latch gives exit 0 and no HALTED.json; a crash without a latch is still relaunched (2 launches); zerograd FAIL still exit 6, bad stop still exit 5.

## Existing suites, unchanged, run as whole files
test_ddv2_refcv7 55 passed; test_ddv2_refcv10 42 passed; test_sup_stop_at_step 18; test_sup_refcv7_zerograd 17; test_sup_pause_at_step 30.

## Not built / notes for the MM
- The refcv10 trainer does not exist yet: nothing calls `halt_check_r10` or writes `rule`/`value` into HALT.json; WP-C must wire it (per-update stats, `micro_step_s` list, K3 history) and write HALT.json/STOP like refcv7. The K2 stat is per chain with any-slot-out; that definition is mine (row 5b says "share of chains"); the MM should confirm.
- K3 with d(40) = 0 gives threshold 0, so any later distance fires (strict, documented by construction, untested).
- Row 5d (G-DVB checking the three literals in argv) is launch_gate work, not built here.
- `test_launch_gate.py` and other tests that pin `sup_refcv7.sh` by sha (`_data/sup_refcv7_tip_*.sh` is a different pin) were NOT run; the launch-gate closure may move when the supervisor changes (see memory "pin edit moves profile fingerprints"). Run the ~69 launch_gate tests before landing.
