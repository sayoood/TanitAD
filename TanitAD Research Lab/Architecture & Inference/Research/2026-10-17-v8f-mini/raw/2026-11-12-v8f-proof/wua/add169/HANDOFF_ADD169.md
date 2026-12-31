# HANDOFF — card ADD169 (row 246, hold 175), frozen DINOv3 on a native-resolution centre crop, linear lead-gap probe per bin

Allocation (coordinator, 2026-12-01): card ADD169, row 246, hold 175. Rows 247+ and holds 176+ are not ours. B2 and the tele camera need the PI's go.
GPU only under C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock and never beside training (it was at 100 % with training, so the card is CPU only). Box 2 is held by ADD158 (BOX2_BUSY) until about 13:00Z: not used.
Commit rule: each step waits for free commit >= max(5.5 GiB, measured need + 2 GB); do not lower a gate.
In landed files: zero hits on the coordinator's banned-word list (as in its brief); say "true write time".

## State at 07:25Z
* Card `F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD169.md`, sha 89b33049402613d7, written 07:23:40Z; `.sha256` beside it (sha256sum -c OK). TIMES_NOTE: the true-write-time note for the ADD167/ADD168 lines and the ADD169 freeze line, both stamped 07:24Z.
* Tools `wua/add169/`: crop169.py 1ef1f942a0fed9db, probe169.py b021f81e8db0f613, run_add169.sh 37b40b173621b786.
* Pre-freeze, label-free: scratchpad t169speed.py (2.38 s/frame, 4 threads), `C:/Users/Admin/wua_work/add169/SMOKE.json` (cosine 0.993 to 0.996 against the cache; peak 2.48 GB), probe169 --synthetic (peak 4.76 GB).
* Chain: background task bejunewe0 of session e037e47f, output `wua/add169/run_add169.out`, step logs `C:/Users/Admin/wua_work/add169/logs/`. Steps rows -> ka -> encode (about 2.8 h, resumable per clip via CROP_DONE.json) -> probe. Markers ZZ169-DONE / ZZ169-STOP <step>.

## On ZZ169-DONE
1. Read `C:/Users/Admin/wua_work/add169/RESULT_ADD169.json`, ROWS.json, KA.json, CROP.json.
2. Bank to `wua/add169/results/`: RESULT, ROWS.json, KA.json, CROP.json, CROP_DONE.json, SMOKE.json, logs/, run_add169.out. NOT the .f16 memmaps or ROWS.npz (re-creatable). cmp-verify.
3. Row 246 -> `GAC_ROWS_175.md` (6 pipe fields, banned-word scan 0). TIMES_NOTE result line with the clock read at write time (`date -u`). WUC summary "Update 2026-12-01 (3)".
4. Land hold 175: mk_mk_list.py 175 "TIMES_NOTE.md,PREREG_V8F_PROOF_ADD169.md,PREREG_V8F_PROOF_ADD169.md.sha256,GAC_ROWS_175.md,wua/WORLD_UNDERSTANDING_CARD_SUMMARY.md" "wua/add169" ""; mk_list175.py; prefix checks vs the remote tip; mk_hold_v8proof3.py hold_v8proof_175 (from C:/Users/Admin/qland); scan_hold.py; land_v8proof.sh; ls-remote.
5. FYI MM (local_7718c5d9-da1d-4e01-bfe3-fb70778185a6); hand back <= 300 words to the coordinator (local_d1b9de00-7d76-4030-8bc5-507afd36195b) with the committed next lever.
6. Temp: try to delete `C:/Users/Admin/wua_work/add169/*.f16`, ROWS.npz, CROP_ROWS.npy by literal path (log sizes); if refused, list for the PI.

## On ZZ169-STOP <step>
Read `logs/<step>.log`. kA failure = alignment problem: fix the frame mapping, record the change after the freeze in TIMES_NOTE and the row, rerun from ka. encode is resumable.
