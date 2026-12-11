# HC40 hook: launch steps for the MM

State: built and dry-validated (see HOOK_REPORT.md). Nothing real has run.

1. Land `E:/Projects/TanitAD-artifacts/vdactrk/hc40hook/` (not in git; only copy). It imports `build/b6/b6_lib.py` and `build/b6/b6_forward.py` read-only: do not move them.
2. Optional pre-check, CPU, any time (does not touch F:/vdactrk_run): `DRY=2 bash /e/Projects/TanitAD-artifacts/vdactrk/hc40hook/run_hc40_hook.sh` (~1 min) -> dry/dry_run.log, dry/glue.log.
3. Launch detached AFTER the main chain is started (the script waits for `F:/vdactrk_run/markers/CHAIN.DONE`, polling every 120 s with no model turns; it exits 3 on `CHAIN.FAILED`). Same WMI form as the chain (chain/wmi_launch.ps1.txt, CreateFlags 0x08000200): set `CMDFILE=E:\Projects\TanitAD-artifacts\vdactrk\hc40hook\run_hc40_hook.cmd`, run that ps1 body. Log: `F:/vdactrk_run/HC40.log`, stdout `F:/vdactrk_run/logs/hc40_stdout.log`, step logs `F:/vdactrk_run/logs/{hc40_job,dump_hc40,hc40_assemble,hc40_iou,hc40_cal}.log`.
4. Markers: `F:/vdactrk_run/markers/HC40_{JOB,DUMP,ASSEMBLE,IOU,CAL}.DONE`, then `HC40_ALL.DONE`. A step failure writes `HC40_<STEP>.FAILED` and exits (rc 4 = dump not bit-identical to the B6 forward). To resume after a kill: relaunch the same .cmd (per-log skip in the dump; DONE markers skip finished steps). After a FAILED marker: read the step log, delete the marker, relaunch.
5. Outputs: `F:/vdactrk_run/dump_hc40/<log>.npz` (40), `hc40.npz` (reader's HC40 dump), `hc40_iou.json` (+ `.detail.json`), `hc40_cal.json` (m* per head, CAL-NULL, controls). The navtest read then takes `--cal F:/vdactrk_run/hc40_cal.json` (vdt_read.py `read`).
6. The dump takes the dev-box GPU lock per log (about 1-1.5 h total, card sec. 11); ENS keeps priority through the `chain_active` mark. Memory gate: commit free >= 6 GB.
7. Put the D9 text from HOOK_REPORT.md into the calibration report.

Own temp after the real run: nothing besides `F:/vdactrk_run/tmp` (the chain's). `dry/` is small (16 MB) and can stay.
