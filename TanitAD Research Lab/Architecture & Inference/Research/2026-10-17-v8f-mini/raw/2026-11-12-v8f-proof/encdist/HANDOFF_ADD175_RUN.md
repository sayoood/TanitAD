# HANDOFF ADD175 run (written 2026-12-04 ~23:00 box-2 local time)

## State
* Box-2 lock HELD: `C:/Users/Admin/box2_ship/BOX2_BUSY.txt` (taken by this agent, noclobber). `finish` renames it at the end. Never share box 2.
* Chain running on box 2, detached via launch.ps1 (pids seen: python `box2_chain_add175.py box2`), log `D:\tanitad\encdist\logs\chain.log` (step lines appear only when a step ends), per-step logs `D:\tanitad\encdist\logs\<step>.log`, STOP file `D:\tanitad\encdist\STOP.txt`, done files `D:\tanitad\encdist\done\<step>.done`, ALL marker `done\ALL.done`.
* Step order: s0_frames_read -> s0_frames_train -> s3a_rows -> s3b_i0_i1 -> s3c_selfcheck -> s4_smoke (STOP if projection > 8 GPU-h) -> s5_E0, s5_E1_s0, s5_EP_s0, s5_E1_s1 -> s6_reencode x3 -> ALL.
* s0 (new): `encdist_s0_frames.py`. read kind: 208 of 304 clips packed in place from train600-256 (no download), 95 built; train kind: 1,200 clips, all built (1,205 missing in total, 2 already done by the test). Builder = box 2's own `D:\tanitad\repo\stack\scripts\pod_build_b1_epcache.py`, sha256 d28006f1c82376a433ac2c5d0261a41f32510c22c7f0a24db431bceb5a875510 (equals the mirror tip blob content), recorded in `logs/s0_builder_sha.json`. Slim files verified pixel-identical to the v2ep at every packed step before the raw is deleted; deletions logged in `logs/s0_deleted.log`. D: guard 20 GB (STOP below).
* Home process still running: `python box2_chain_add175.py home --no-poll`, log `F:/TanitAD-scratch/v8proof/encdist/out/home_run.log`. It is shipping the raw mp4 + timestamps of 1,203 clips (15.05 GiB mp4, ESTIMATED from the ledger; mirror copies, scp) into `D:\tanitad\encdist\stage_in`, then writes `stage_in/SHIP_DONE`. Box-2 s0 waits for files (fails after 20 min without progress). If the home process dies, rerun the same command (resumable: it skips clips in `C:/Users/Admin/wua_work/add175/shipped/`; delete that clip's marker if a file is short).
* Volume: download from HF = 0 (box 2 has HF_HUB_OFFLINE=1 and no token route). Transfer dev box -> box 2 ~15.1 GiB, under the 40 GB limit.

* Rates MEASURED: scp ~3.6 MB/s (shipping ~70 min); builder ~28 s per clip per worker, 4 workers (s0 build ESTIMATED 3-4 h for 1,200 clips); in-place packing ~1 clip/s.

## Next step (coordinator)
1. `bash F:/TanitAD-scratch/v8proof/encdist/watch_add175.sh` in the background (exits with one EVENT STOP / SMOKE / DONE / DEAD line; tested with --once = EVENT NONE).
2. On EVENT SMOKE: read `D:\tanitad\encdist\run\smoke\smoke_report.json`; the chain itself STOPs if projected > 8 GPU-h. On EVENT STOP: read STOP.txt, fix, delete it, relaunch with `powershell -File D:\tanitad\launch.ps1 -Job D:\tanitad\encdist\chain.cmd -Log D:\tanitad\encdist\logs\chain.log` (resumes).
3. After DONE (or a STOP you want pulled): `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I box2_chain_add175.py finish` (pull + release lock; md5-verify the pull, then BUILD_ADD175.md step F, then the reads, step E).

## Not done / open
* The builder was not re-checked against the dev box's S4b control hashes in this run (ra1_full's `ctl_expected.json` route); only slim == v2ep was checked. The test builds (2 clips) matched the in-script pixel check.
* Chain edits (s0, home reorder, `--no-poll`, `finish`) are not covered by the 29-test file; the home layer was dry-run, the s0 step test-run on box 2 (2 clips built, 1 in place).
* Home `h2_bundle` md5: bundle ebad30e6... (md5 file `C:/Users/Admin/wua_work/add175/encdist.tar.md5`).
