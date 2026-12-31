# HANDOFF — card ADD166 (row 243, hold 172), plan A1's temporal MLP on the lead gap in metres inside the distance bins

Allocation (coordinator): card ADD166, row 243, hold 170. Hold 170's name is already used in qland (`landed_hold_v8proof_170`, row 230, 2026-11-28), so the hold is **172**, the coordinator's named alternative. Hold 171 belongs to ADD158. Rows 244 and up are not ours.

## State at 13:20Z
* Card `F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD166.md`, sha 9552eb8641521c61, written 13:09:57Z. `.sha256` beside it. TIMES_NOTE freeze line is stamped 13:18Z.
* Tools in `wua/add166/`: mlp166.py e604d96db4f0b15e, card166.py eee98519bd1dc8cb, ctl166.py 178ca7f0468bc7db, run_add166.sh c1553de8996a4b6f.
* Pre-freeze steps read no target: `scratchpad/ttorch.py`, `tmlp.py` (synthetic noise timing), `mlp166.py --smoke` and `--smoke-full` (seeded noise labels) -> `C:/Users/Admin/wua_work/add166/smoke/` (temp; delete after landing).
* Chain: background bash task, output `wua/add166/run_add166.out`, logs `C:/Users/Admin/wua_work/add166/logs`. Markers ZZ166-DONE / ZZ166-STOP.

## On ZZ166-DONE
1. Read `C:/Users/Admin/wua_work/add166/RESULT_ADD166.json` (names, cells, controls, instrument validity).
2. Bank json + logs to `wua/add166/results/` (RESULT, KS_before/after, `<ARM>/MLP_s<k>.json`, logs, run_add166.out). No smoke folder.
3. Row 243 -> `F:/TanitAD-scratch/v8proof/GAC_ROWS_172.md` (check the file name is unused first; 6 pipe fields, banned-word scan 0). TIMES_NOTE result line with true times.
4. WUC summary: append "Update 2026-11-30 (2): the lead's distance, nonlinear read" to `wua/WORLD_UNDERSTANDING_CARD_SUMMARY.md` (do not rewrite).
5. Land hold 172: ls-remote; the lander fast-forwards; mk_mk_list.py 172 "TIMES_NOTE.md,PREREG_V8F_PROOF_ADD166.md,PREREG_V8F_PROOF_ADD166.md.sha256,GAC_ROWS_172.md,wua/WORLD_UNDERSTANDING_CARD_SUMMARY.md" "wua/add166" ""; mk_list172.py; tipcmp; prefix checks; mk_hold_v8proof3.py hold_v8proof_172; scan_hold.py; land_v8proof.sh; ls-remote.
6. FYI MM; hand back <= 300 words to the coordinator with the next lever (card section 4).

## On ZZ166-STOP
Read `logs/stop.txt` and the failing log; fix; rerun only that step.

## DONE 2026-11-30 (14:16:01Z ZZ166-DONE)
* Name: primary `MLP-INSTRUMENT-LIMITED` (kV1 near positive FAIL, kV2 ego speed FAIL); computed `MLP-FAR-NOT`, `MLP-MID-NOT` beside. kL, kR, kP, c1, kS PASS.
* Diagnosis (MEASURED, fit_info): the state MLPs stop at a median best epoch of 0 to 5 in the mid and far bins and 2 to 30 in the near bins; 673 to 1,313 inputs overfit almost at once.
* Banked `wua/add166/results/` (37 files, 357 KB, cmp-verified; RESULT_ADD166.json b607a4dd25dcf89e). Row 243 in `GAC_ROWS_172.md`; TIMES_NOTE result line; WUC summary "Update 2026-11-30 (2)". Hold 172.
* Next lever (card section 4): the same probe on a per-fold PCA(64) of the temporal state (97 inputs); needs its own card number from the coordinator.
* Temp, delete after landing: `C:/Users/Admin/wua_work/add166/smoke/`, scratchpad `ttorch.py`, `tmlp.py`.
