# HANDOFF v3 (EvalFlyWheel E3 video v3, written 2026-12-05 ~11:10)
State: CODE DONE AND TESTED ON SYNTHETIC BANDED HEADS; THE PER-FRAME DUMP HAS NOT RUN (dev-box commit headroom 2.6-5.4 GB for the whole session; gate needs >= peak + 3 GB, smoke gate 7 GB).
Smoke attempt 1 (2 windows) was killed by my own floor at headroom 0.8 GB after 36 s: peak commit >= 3.13 GB, real peak UNMEASURED.

## Exact next step (one command, detached, resumable, gated, chunked)
    cd C:/Users/Admin/e3video_work/v3 && GATE_TIMEOUT=7200 nohup bash analysis/pipeline_dump.sh > work/pipeline.out 2>&1 &
It (1) waits for headroom >= 7 GB (override SMOKE_GATE_GB), runs the 2-window smoke under analysis/memwatch.py (writes work/smoke_peak.json, kills at 0.8 GB headroom),
(2) gates every chunk on smoke peak + 3 GB, runs 8 chunks (ep60 c0-c3, ep103 c0-c3; ~43 windows, ~12 min each; a chunk is skipped if its heads npz exists),
(3) merges chunks to work/heads_v3/ep{60,103}/ (heads + roll/{decisions,extras}.npz), writes work/dump.done. Log: work/pipeline.log.
Then: `bash analysis/finish_v3.sh` (renders both episodes at 10 Hz with frame-count verification, reel, 720p copy; sentinel work/finish.done), then fill README.md section "Measured".
Check the real banded draw once: `cd code; PYTHONPATH=<tree>/stack;<tree>/taniteval python test_banded_draw.py --heads ../work/heads_v3/ep60/heads_ep060.npz --j 40` (synthetic run: exact 0.958-0.972, within 1 fine cell 1.000).
Do NOT run anything else heavy beside it. Never touch the dev-box GPU (CUDA_VISIBLE_DEVICES=-1 everywhere).
Note: `python -I` ignores PYTHONPATH, so the tanitad-importing scripts run without -I (scripts that only need numpy/psutil use -I).

UPDATE 11:19: the gated pipeline timed out after 30 min (work/pipeline.log: "SMOKE GATE NOT MET"; best headroom seen 7.78 GB but not for 3 consecutive 10 s polls; typical 2.6-5.4 GB). Nothing is running. Relaunch with the command above when the dev box has >= 8 GB commit headroom for a stretch (or lower SMOKE_GATE_GB at your own risk: the smoke is watched and killed at 0.8 GB).
