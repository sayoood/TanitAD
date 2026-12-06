# HANDOFF ADD175 reads (box 2), written 2026-12-05 ~08:25 box-2 local time
## State
* Box-2 chain DONE (ZZENCDIST-DONE gpu_h 5.90). Lock `C:/Users/Admin/box2_ship/BOX2_BUSY.txt` still HELD by ADD175 (do not release).
* Read job LAUNCHED 08:20 box-2 time: `D:\tanitad\encdist\read.cmd` (detached via launch.ps1, log `D:\tanitad\encdist\logs\read.log`, launcher pid 6340). Sequential: read E0 -> E1_s0 -> E1_s1 -> EP_s0 (OMP 4, skips an arm whose `run\preds\<arm>_f1.npz` exists, so a relaunch resumes), then `assemble`. Markers: `D:\tanitad\encdist\READ_DONE.txt` or `READ_STOP.txt` (error + rc). Log lines: READ-<arm>-START / -RC, ASSEMBLE-RC, ZZREAD-DONE.
* Verified: E0 python alive, working set growing (loading rows/tokens), out dir run\read\E0 created. Box 2: 16 logical CPUs, ~20.7 GB free RAM at launch (one read peaked >8 GB in ADD173 stage 2), so one read at a time; 2 parallel is possible only if >= ~12 GB stays free.
* Shipped (md5 3717d87e... verified) `D:\tanitad\encdist\ship175r.tar` -> `readin\{refs,ctl,pyt}`: refs = RESULT_ADD169/170, add164/{POOL-MID,EVAL-FAR}/a1/RESULT_A1_s0.json, add171/ARM_{MID,FAR}-DEP-8x20.json; ctl = S2_SEL.json, KF_DIAG.json, RESULT_ADD173_S2.json, TRAIN_CLIPS.json; pyt = scikit-learn side folder (ADD173's). Dev-box copy of the staging: scratchpad `ship175r/`.
* Layout used: RUN=`D:/tanitad/encdist/run` (tokens at run\tokens\<arm>), WORK=`run\rwork` (ROWS2_*/LAB2_* copies, so `../tokens/<arm>` resolves), `run\controls\{i1,selfcheck_r1r2,TRAIN_CLIPS}.json`, `run\PULL2.json`; --code = `code\add173` + `readin\pyt`. Outputs: `run\read\<arm>\ARM173_{MID,FAR}-DEP-8x20.json`, `run\preds\`, `run\RESULT_ADD175.json`.
* Own-temp not yet deleted: `ship175r.tar`, `readin\`, `run\rwork` (small, delete after pull is md5-verified; log path+size).
## Next step (coordinator)
1. Run `bash F:/TanitAD-scratch/v8proof/encdist/watch_add175_read.sh` in the background (one EVENT DONE/STOP/DEAD line; tested with --once).
2. On DONE: `box2_chain_add175.py finish` style pull (md5) of `run\RESULT_ADD175.json`, `run\read\`, `run\preds\`; then BUILD_ADD175.md step F cleanup and release the lock.
3. On STOP/DEAD: read READ_STOP.txt and read.log tail, fix, relaunch the same launch.ps1 command (resumes).
- 2026-12-05 landed 77df6417 (hold_v8proof_182b); first build hold_v8proof_182 left in C:/Users/Admin/qland (delete refused, not retried; PI list)
