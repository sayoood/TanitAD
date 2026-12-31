# HANDOFF: R10-BEV Amendment 2 dose pinned (CPU only, nothing committed, no gate ran on Thor)

## Deliverable 1: values confirmed from the file
`FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-05-r10bev-build/amendment2/R10BEV_AMENDMENT2_REDERIVE.json`, block `sealed`:
`w_cal_3sig` = 19.8 (`w_cal` 19.8196...), `bounds_3sig` = [16.5, 23.1], `clamped` false, `gate_A3_pass` true, `n` 12 (steps 14000..19500).
`amendment_sha256` ead3705103b5725ac889e83d0f897b5e7ba7c39a2f0814387044b82eef60aca3 equals `PREREG_R10BEV_AMENDMENT2.sha256`.

## Deliverable 2: what changed (2 files)
- `stack/scripts/launch_gate.py` (CRLF kept, 13386 CR before and after): `_R10B_DOSE_CAL` `{"w": "59.3", "bounds": "49.4,69.2"}` -> `{"w": "19.8", "bounds": "16.5,23.1"}`. Nothing else (8 bytes differ).
- `stack/ops/runs.d/nt-r10bev-s0.argv.json` (LF kept): `--w-r10-bev-sem` 59.3 -> 19.8, `--r10-bev-w-bounds` 49.4,69.2 -> 16.5,23.1, and `note` now cites Amendment 2 + its sha256. `@@FILL` placeholders untouched.
- The launch_gate comment block above the pin (lines ~1280-1292) still describes the original S2.2 calibration route; left as is (comment, would move no behaviour). MM may want a one-line note.

## Deliverable 3: pin sites (whole-repo grep of 59.3 / 49.4 / 69.2 in .py/.json under stack/)
| site | decision |
|---|---|
| `stack/scripts/launch_gate.py` `_R10B_DOSE_CAL` | LIVE, updated |
| `stack/ops/runs.d/nt-r10bev-s0.argv.json` | LIVE, updated |
| `stack/tests/test_g_box_overfit_r10_trainonly.py:23-24` (`R10_ARGV` fixture, 59.3 and 49.4,69.2) | LEFT: a literal argv fixture for `strip_r10`; it never reads the pin or the argv file, passes either value |
| every other R10 test (`r10_pin_state.py`, `test_r10_bev_gate.py`, `test_r10_bev_dose_ctl.py`, `test_r10bev_*`) | read the pin through `LG._R10B_DOSE_CAL` / `H.bev_cal`, so no edit needed; they pass on the new value |
Historical 59.3 values in results/run logs: untouched (banked records of the stopped run).

## Deliverable 3: tests (125 files whole: every file importing launch_gate + the listed R10 files)
Run with `PYTHONPATH=<export>\stack` (the venv's editable `tanitad` otherwise resolves to the G: tree, first run was discarded for that).
119 pass fully, incl. all test_launch_gate*.py, test_r10_bev_dose_ctl, test_r10_bev_gate, test_r10bev_calibrate/prelaunch/provider, test_g_box_overfit_r10_trainonly, test_r10wps*, test_r10_dose*.
`r10_pin_state.py` is a helper (rc 5, no tests). Six files fail, none related; each fails identically on the untouched files (swapped back in the same tree, or a pristine copy):
- `test_r9_e1_m3n20` (1 error), `test_r9_e1_t1v_gate` (14), `test_r9_map_f1_land` (21+1): `ImportError: cannot import name 'ci' from 'taniteval' (unknown location)`; same counts on the pristine copy.
- `test_ra1_hjepa` 4 failed, `test_v8f_lora` 14 failed (`pull_encode_pooled.py` under `TanitAD Research Lab/...` is not in this export): same counts with the two files swapped back to tip.
- `test_secret_scan`: `No module named 'secret_scan'`; same on the pristine copy.
Raw outputs: `orig/results.txt`, `orig/out_*.txt`, `orig/rerun*_results.txt`.

## Deliverable 4: deliberate regression (`orig/regress.py`, run with `python -I`)
- pin 19.8/16.5,23.1 + argv 19.8: 0 refusals (profile r10bev, `@@FILL` and PENDING-NT-CORPUS filtered as in the tests).
- pin set back to 59.3/49.4,69.2 + new argv: `--w-r10-bev-sem 59.3 is REQUIRED for a r10bev launch ... and the argv has ['19.8']` and `--r10-bev-w-bounds 49.4,69.2 is REQUIRED ... argv has ['16.5,23.1']`.
- pin 19.8 + OLD argv (59.3): both refused the mirror way.

## Not verified
No launch gate / G-DVB run on Thor, no token, no mint. The fill of the label paths (`@@FILL`) is the MM's. Prompt-time commit pin of `launch_gate.py` (the token binds to the commit) needs the MM's land.

## MM questions
1. Should the stale S2.2 comment block above `_R10B_DOSE_CAL` get an Amendment 2 line? I did not touch it.
2. Cleanup: removed `bt` (281 MB) and `orig/base` (158 MB) by literal path. `orig/` (outputs, `.orig_tip` copies, scripts) is left for you to read; delete when landed.
