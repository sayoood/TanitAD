# HANDOFF_RC (build done; nothing launched, nothing committed)
RC/ = F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead_c/. Prereg sha fe1cf224... verified (P0 true). Nothing outside RC/ edited; ridgehead_w/ only imported/read (find -newer: no file changed).

## Built
1. make_rc_readout.py: checks RW's readout sha256 vs the prereg, writes out/readout_s{0,1}.npz = RW's with w = 0 (all other keys copied exactly). RUN: c_K 0.262185 / 0.190480, w all zero (out/readout_make.json).
2. rc_roll.py: imports ridgehead_w/rw_roll.py (sha bfa944b8..., unchanged), sets KIND RGC (grep: unused in statepart, bsr, ridgehead, ridgehead_w), HERE = RC. run() guards every write path (refuses ridgehead_w/, ridgehead/, anything outside RC/out), checks C1 before spawning, no identity mode. `--diff` RUN: RC argv vs BS and vs RW, all_pass True (RC_ARGV_DIFF.json).
3. rc_read.py: D_H = delta(RW blocks, RC blocks, "ra"); H-READS / H-OFFSET / H-HURTS / UNRESOLVED / BLOCKED as the prereg; P0, C1-C5; beside: D_C, additivity residual, fresh parts, four families, fresh guard RC - BS. Writes RESULT_RC.json.
4. rc_engine.py (pairs aged/fresh RC-BS and RW-RC; `--dry` ok, not run), run_rc.py + run_rc.cmd (memory guard 10.2 / 6.0 GiB, skip-done, lock rc_run.lock, writes out/rc.rc and out/run_rc.cmd.rc).

## Tests (basetemp C:/Users/Admin/deepbank/rc_bt/<x>), all pass
`C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -X utf8 -m pytest -q test_rc_roll.py --basetemp C:/Users/Admin/deepbank/rc_bt/a -p no:cacheprovider` -> 11 passed (0.5 s)
`... -m pytest -q test_rc_read.py --basetemp C:/Users/Admin/deepbank/rc_bt/b -p no:cacheprovider` -> 22 tests (about 260 s): 21 passed in the full run, the one failure (a test bug: aliased dict) fixed and re-run with -k "C3 or end_to_end": 2 passed.
Covered: every name and boundary, one synthetic dump per name, a mutant per control (each gives BLOCKED), end to end, no write into the test world's RW or RC folders, paths cannot point into ridgehead_w/out.
Smoke (3 clips, aged s0 and fresh s1, through rc_roll.run): rc 0, 3 dumps each, dv_hat equals c_K to 8.5e-9 and 3.9e-9 (float32), mode readout, n_bad 0. Not run: engine, the 4 full rollouts, the read.

## Launch (MM)
`C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I C:/Users/Admin/deepbank/sup/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead_c/run_rc.cmd`
Logs out/run_rc.out; rc out/rc.rc, out/run_rc.cmd.rc; result RESULT_RC.json. Each rollout ~6-8 min (RW's were 6-7 min, peak 3.2 GiB); 4 rollouts + engine + read.

## Deletions (own temp, by literal path)
C:/Users/Admin/deepbank/rc_bt 701 MB; RC/out/smoke 1.9 MB; RC/__pycache__ 212 KB; RC/tmp (empty dir).

## Manifest (all in RC/; staged: none, no git)
PREREG_RIDGEHEAD_C.md/.sha256 (frozen, untouched), make_rc_readout.py, rc_roll.py, rc_read.py, rc_engine.py, run_rc.py, run_rc.cmd, test_rc_roll.py, test_rc_read.py, RC_ARGV_DIFF.json, out/readout_s0.npz, out/readout_s1.npz, out/readout_make.json, HANDOFF_RC.md.
