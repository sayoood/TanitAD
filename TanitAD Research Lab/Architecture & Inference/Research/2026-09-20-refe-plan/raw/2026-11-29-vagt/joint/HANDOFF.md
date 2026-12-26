# HANDOFF: B-J1 (2026-12-01). Built; three items wait on parent output.

State: `joint_read.py`, `calib_d7.py`, tests all green (test_controls 23/23 real data; test_adapters 64/64; smoke_real_schemas 4/4). Details: `BJ1_REPORT.md`.
Run any python via `cgate.py 3500 1800 -- <driverl-eval python> -I <script>` (package scripts take no required args except the CLIs).

Next steps, in order:
1. MM decides the CTRL-J-C1 reading under R_G (report escalation 1: prog all-pass differs from C1's pick on 4,734 / 12,146).
2. When VDAC-TRK's `hc40.npz` + `hc40_cal.json` and VAGT's HC40 bits dir + `CALIB.json` exist: `calib_d7.py --vt-cal ... --vt-hc40 ... --va-calib ... --va-bits-hc40 ... --out <dir>/CALIB_D7.json`; register the printed sha256 (H-VTVA-TRK-1 row) BEFORE any navtest join.
3. When the navtest dumps exist: `joint_read.py read --calib-d7 ... --calib-d7-sha256 <sha> --vt-cal ... --va-calib ... --vt-nt <nt.npz> --va-bits <navtest bits dir> --out <dir> [--controls <json from test_controls CONTROLS_real.json controls>]`.
4. CTRL-J-T: `vdt_confirm.py seams --picks <out>/joint_picks.npz` (keys VT = J, VT_r = J-r) -> `run_fam_chain_ds.sh` -> harness CSV -> `joint_read.ctrl_j_t(csv, c1, picks["J"])`; families come from the same chain (not implemented here).
