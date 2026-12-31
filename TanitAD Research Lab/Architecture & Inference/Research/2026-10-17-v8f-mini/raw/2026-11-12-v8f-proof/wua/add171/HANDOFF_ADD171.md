# HANDOFF — card ADD171 (row 248, hold 177): trained lead-distance read (B2-style) on frozen DINOv3 tokens, mid and far

Allocation (coordinator local_d1b9de00-7d76-4030-8bc5-507afd36195b, 2026-12-01): card ADD171, row 248, hold 177. PI go relayed: "B2 trained distance read"; tele camera not chosen. Rows 249+ / holds 178+ are not ours.
Compute: dev-box CPU (GPU lock held at 99 % by another job); box 2 read-only pull only after BOX2_BUSY.txt is absent; ZeroGPU 0; $0. Gates need + 2 GB, never lowered. Landed files: zero hits on the banned-word list; say "true write time".

## State at 20:42Z
* Card `F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD171.md` frozen 20:40Z with `.sha256` (OK); TIMES_NOTE freeze line 20:40Z (clock).
* Tools `wua/add171/`: train171.py 4caec513, run_add171.sh 79ba4ce2; crop170.py (ADD170, c99a28d2, unedited) re-creates the token files in `C:/Users/Admin/wua_work/add170/` (that folder had been removed after ADD170).
* Chain: background task bqc5egdhx of session e037e47f, output `wua/add171/run_add171.out`, step logs `C:/Users/Admin/wua_work/add171/logs/`. rows -> encode (~3.3 h, resumable) -> box-2 wait -> pull -> ka -> synthetic -> 4 arms (resumable, ARM_<arm>.json) -> assemble. Markers ZZ171-DONE / ZZ171-STOP <step>. Relaunching the script resumes (encode via CROP_DONE.json, arms via ARM_*.json).

## On ZZ171-DONE
1. Read `C:/Users/Admin/wua_work/add171/RESULT_ADD171.json` and ARM_*.json; `wua_work/add170/` ROWS.json, CROP.json, PULL.json, KA.json; logs.
2. Bank to `wua/add171/results/`: RESULT, ARM_*.json, add170's ROWS/CROP/CROP_DONE/PULL/KA json (as `tokens/`), logs/ of both, run_add171.out. Not the .f16, ROWS_*.npz or dep_clips. cmp-verify.
3. Row 248 -> `GAC_ROWS_177.md` (6 fields = 5 pipes; no `|` in text; banned-word scan 0). Per-arm names, both seeds, EGO-read gate, perm max, controls (kL kR kM kA; kX c1 shuffled planted per arm), vision-only beside, tree counts, sha check vs ADD170, committed next lever (card section 7), cost actually spent. TIMES_NOTE result line (`date -u`). WUC summary "Update 2026-12-01 (5)".
4. Land hold 177 like hold 176: coordinator-scratchpad tools (`$CP=C:/Users/Admin/AppData/Local/Temp/claude/4ac3a056b343bb35/d1b9de00-7d76-4030-8bc5-507afd36195b/scratchpad`): `mk_mk_list.py 177 "TIMES_NOTE.md,PREREG_V8F_PROOF_ADD171.md,PREREG_V8F_PROOF_ADD171.md.sha256,GAC_ROWS_177.md,wua/WORLD_UNDERSTANDING_CARD_SUMMARY.md" "wua/add171" ""` (run from C:/Users/Admin/qland), `mk_list177.py C:/Users/Admin/qland/work/list177.txt`, prefix checks of TIMES_NOTE and WUC against `git show <ls-remote tip>`, msg file, `mk_hold_v8proof3.py hold_v8proof_177 <list> <rows> <msg>`, `scan_hold.py hold_v8proof_177 <rows>`, `bash $CP/land_v8proof.sh hold_v8proof_177 <rows>`; ls-remote; every landed blob LF-equal to the local file.
5. FYI MM (local_7718c5d9-da1d-4e01-bfe3-fb70778185a6); hand back <= 300 words to the coordinator.
6. Temp: delete by literal path `C:/Users/Admin/wua_work/add171/` and `C:/Users/Admin/wua_work/add170/` (re-created token files; DEP source stays on box 2, check it first), log sizes; a refused delete is not retried and goes on the PI list.

## On ZZ171-STOP <step>
Read `C:/Users/Admin/wua_work/add171/logs/<step>.log`. A fix after the freeze goes in TIMES_NOTE and the row; relaunch run_add171.sh (resumable).

## State at 18:48Z 2026-12-02 (chain done; planted diagnostic on box 2)
* ZZ171-DONE 05:31:32Z. All four arms computed NOT for both seeds; every arm's planted control FAILED, so `RESULT_ADD171.json` names all four `B2-<arm>-INSTRUMENT-LIMITED` (committed, stands). Global controls kL kR kM kA PASS; per arm kX (abs diff 0.0), c1, shuffled PASS; crop sha256 equal to ADD170. Banked: `wua/add171/results/` (21 files, cmp-equal, incl. tokens/ and logs/).
* Post-hoc diagnostic (beside, decides no name): `diag171.py` c8ca61e2. FAR-DEP done on the dev box (05:34:05Z, banked `results/DIAG_FAR-DEP-8x20.json`): even an oracle ridge on the planted feature s itself reads +0.119 (-0.405 to +0.477) at 25 clips; s is a clip-level quantity (between-clip share ~1) and its max |corr| with a read feature is 0.73 to 0.99 per fold. So on FAR the planted failure is power, not the read.
* MID-DEP, MID-CROP, FAR-CROP diag: moved to box 2 (coordinator request 18:40Z; dev-box gate closed 05:34Z to 18:40Z). BOX2_BUSY.txt taken 18:42:24Z. D:/tanitad/add171 = work/ (8 inputs, md5 equal), code/, pyt/ (sklearn 1.9.0 + joblib, threadpoolctl, narwhals, psutil copied from the dev-box venv), diag171.cmd, logs/diag171.log, out/. Launched 18:46:46Z, pid 17740 (launch.ps1). TIMES_NOTE line 18:47Z written.
* Watcher: background task bu6aeigjj of session e037e47f, `wua/add171/watch_diag_box2.sh` -> `watch_diag_box2.out`. On ZZDIAG-RC (or a box-2 reboot) it pulls out/DIAG_*.json and the log to `C:/Users/Admin/wua_work/add171/box2/`, md5-checks them, and renames BOX2_BUSY.txt to BOX2_BUSY.add171_diag171_queue-end_<stamp>.txt (lock released). Marker `ZZWATCH-<state> md5ok=<0|1>`.

## Next (after ZZWATCH-DONE md5ok=1)
1. Bank box2/DIAG_*.json + diag171.log + watch out + diag171_box2.py + watch script into `wua/add171/results/` (cmp).
2. Delete D:/tanitad/add171 on box 2 (literal path; log size; results banked first). If ZZWATCH-REBOOT: release already done; read the log, relaunch only after a new BOX2_BUSY take.
3. Row 248 (GAC_ROWS_177.md): names INSTRUMENT-LIMITED x4 as computed; per-arm cells both seeds; diag beside (oracle ceiling vs read => power vs read defect); committed next lever per card section 7 INSTRUMENT-LIMITED = power: mid label build on more of the 4,719 pool clips, far label build beyond 60 m (CPU, new cards); if MID oracle clears but the read does not, name the read defect as the cheapest next experiment (a read fix, new card).
4. TIMES_NOTE result line, WUC "Update 2026-12-02 (1)" (date of write), land hold 177, ls-remote, FYI MM, hand back <= 300 words, temp deletes (wua_work/add171, wua_work/add170, scratchpad b2ship171; check box-2 DEP source first).
