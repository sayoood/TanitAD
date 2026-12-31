# HANDOFF: vagt/readchain (build agent, 2026-12-02)

State: chain written and syntax-checked; chain CONTROL FLOW verified with a stub driver (stub/); the REAL-driver fixture rehearsal and the bits commit/time measurement did NOT run: cgate refused for 30 min (free commit 5.1-5.5 GB, floor 5500; deepbank ~7 GB + a vdactrk process hold it).

Files: run_vagt_read.sh (+ .cmd), extras.py (preflight, CTRL-ID/PLAN/DET/MONO-ii, C-SHUF/C-SHIFT, quality), fixture_setup.py, commit_probe.py, stub/ (logic test).

Exact next step (needs free commit >= 5.5 GB, i.e. after the deepbank/vdactrk jobs):
`cd E:/Projects/TanitAD-artifacts/vagt/readchain && FIXTURE=1 CGATE_WAIT=14400 bash run_vagt_read.sh` -> then read `work/fixture/run/read/probe/bits_hc40_0.json` (tree_private_peak_mb, wall_s) and `logs/bits_hc40_0.log` for s/token. Delete `work/` afterwards (own scratch).
Real launch (MM): after DUMP_ALL / the dump runner is up, `run_vagt_read.cmd` (WMI, CREATE_NO_WINDOW). It waits by itself; MM writes the CALIB sha (only) into `F:/vagt_run/read/CALIB_REGISTERED`.
