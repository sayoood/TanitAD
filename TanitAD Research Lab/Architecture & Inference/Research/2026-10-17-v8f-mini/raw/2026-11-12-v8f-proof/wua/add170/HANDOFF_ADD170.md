# HANDOFF — card ADD170 (row 247, hold 176): native-resolution crop read on ADD164's POOL-MID rows, plus the 16 x 40 grid on EVAL-FAR

Allocation (coordinator, 2026-12-01): card ADD170, row 247, hold 176. Rows 248+ and holds 177+ are not ours. The trained distance read and the tele camera stay with the PI.
GPU only under C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock and never beside training (held by another session's job at 100 %, so CPU only). Box 2: the DEP read only, after the ADD158 marker C:/Users/Admin/box2_ship/BOX2_BUSY.txt is absent; nothing launched there.
Gates from ADD169's measured peaks, need + 2 GB, never below 5.5 GiB; never lower a gate. Landed files: zero hits on the coordinator's banned-word list; say "true write time".

## State at 11:33Z
* Card `F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD170.md`, sha 4a9902badfbf22fb, written 11:32Z; `.sha256` beside it (OK). TIMES_NOTE freeze line stamped from the clock.
* Tools `wua/add170/`: crop170.py c99a28d26c741bf6, probe170.py 9eb628264d8bb363, run_add170.sh 8d8c13024bc67126.
* Chain: background task bx8jzokng of session e037e47f, output `wua/add170/run_add170.out`, step logs `C:/Users/Admin/wua_work/add170/logs/`. Steps rows -> encode (about 4.1 h, resumable via CROP_DONE.json) -> box-2 wait -> pull -> kA -> synthetic -> probe. Markers ZZ170-DONE / ZZ170-STOP <step>.

## On ZZ170-DONE
1. Read `C:/Users/Admin/wua_work/add170/RESULT_ADD170.json`, ROWS.json, CROP.json, PULL.json, KA.json, logs/synthetic.log.
2. Bank to `wua/add170/results/`: RESULT, ROWS.json, CROP.json, CROP_DONE.json, PULL.json, KA.json, logs/, run_add170.out. NOT the .f16 memmaps, ROWS_*.npz or dep_clips/ (re-creatable). cmp-verify.
3. Row 247 -> `GAC_ROWS_176.md` (6 fields = 5 pipes; no `|` inside text; banned-word scan 0). Include the row-246 sha note: RESULT_ADD169.json is 22e11d78b5a19a1a... as the CRLF file on F: and 122a09abf3da75ed... as the LF blob landed at 7e6b41cd; the content is the same. TIMES_NOTE result line with the clock (`date -u`). WUC summary "Update 2026-12-01 (4)".
4. Land hold 176 as hold 175 (mk_mk_list.py 176 "TIMES_NOTE.md,PREREG_V8F_PROOF_ADD170.md,PREREG_V8F_PROOF_ADD170.md.sha256,GAC_ROWS_176.md,wua/WORLD_UNDERSTANDING_CARD_SUMMARY.md" "wua/add170" ""; mk_list176.py; prefix checks vs the remote tip; mk_hold_v8proof3.py hold_v8proof_176 <list> <rows> <msg> from C:/Users/Admin/qland; scan_hold.py hold_v8proof_176 <rows>; land_v8proof.sh; ls-remote; compare every landed blob to the local file, LF-normalised).
5. FYI MM (local_7718c5d9-da1d-4e01-bfe3-fb70778185a6); hand back <= 300 words to the coordinator (local_d1b9de00-7d76-4030-8bc5-507afd36195b) with the committed next lever.
6. Temp: delete `C:/Users/Admin/wua_work/add170/` contents by literal path (memmaps, ROWS_*.npz, dep_clips/*.pt whose source stays on box 2, banked small files), log sizes.

## On ZZ170-STOP <step>
Read `logs/<step>.log`. pull: scp or md5 problem (box 2 reachable? marker?). kA failure = alignment: fix, record the change after the freeze in TIMES_NOTE and the row. encode is resumable.

## State at 16:57Z (stop at synthetic, resumed)
* ZZ170-STOP synthetic 16:55:01Z: a float64 draw (5.1 GiB) in the label-free synthetic check failed 17 s after its gate opened (14,299 MiB) while another process moved ~9.5 GB of commit. Done before it: rows (kL PASS), encode 12:57:12Z to 16:15:15Z, pull 16:15:16Z to 16:19:22Z (146/146 md5 equal, 3,049,175,034 B), kA 16:19:23Z to 16:22:09Z (40 frames, median 0.991 vs 0.934 shifted, PASS).
* Fix after the freeze, logged in TIMES_NOTE (16:55Z): probe170.py synthetic draws float32 directly (sha fac37bf8); run_add170_resume.sh (e207fcd8) runs synthetic then probe, same gates, two consecutive open reads. First failed log kept as logs/synthetic_stop1.log (bank it too).
* Resume: background task bhcxswacd of session e037e47f, appending to run_add170.out. Row 247 must name this stop and the change after the freeze.
