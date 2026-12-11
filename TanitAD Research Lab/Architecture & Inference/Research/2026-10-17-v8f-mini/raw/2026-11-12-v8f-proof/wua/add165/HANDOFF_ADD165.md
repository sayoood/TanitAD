# HANDOFF — card ADD165 (row 242, hold 169), 1/gap inside the distance bins

Allocation (coordinator): card ADD165, row 242, hold 169. Rows 243+ and holds 170+ are not ours. After row 242: the WUC summary update for the lead.

## State at 04:25Z
* Card `F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD165.md`, sha 1459f03475fccd00, written 04:19:41Z (before any inverse label or probe). `.sha256` beside it.
* TIMES_NOTE freeze line is stamped 04:24Z; true order: count 04:18Z, card 04:19:41Z, chain start 04:21:39Z. Record the true times in the result line.
* Tools in `wua/add165/`: count_inv.py 7758103eead2a1c1, inv.py 80679c2b945ca40d, a1_add165.py 0dd67dc6cb92477f, run_add165.sh b793b766c95473f6.
* Chain: background bash task, output `wua/add165/run_add165.out`, logs `C:/Users/Admin/wua_work/add165/logs`. Markers ZZ165-DONE / ZZ165-STOP.
* inv step PASS at 04:21:45Z: kI1 PASS on all five arms (1/gap x gap - 1 <= 1.1e-16; finite pattern equals ADD164's arm), kI4 before PASS. kM (deciding nothing): fold-mean predictor r2 -0.01 to -0.04 (see KM.json).

## On ZZ165-DONE
1. Read `C:/Users/Admin/wua_work/add165/RESULT_ADD165.json` (names, cells, inv_minus_metres_per_seed, controls kI2/kI3/a1).
2. Bank json + logs (no npz) to `wua/add165/results/` (INV_COUNTS, KI1, KI4_before/after, KM, RESULT, <ARM>/a1/*.json, <ARM>/labels/*.json, logs, run_add165.out).
3. Row 242 -> `F:/TanitAD-scratch/v8proof/GAC_ROWS_169.md`: 6 pipe fields (name | method | controls+numbers | What it means + Limits + families), banned-word scan 0. TIMES_NOTE result line.
4. WUC: append a dated section "Update 2026-11-30: the lead" to `wua/WORLD_UNDERSTANDING_CARD_SUMMARY.md` (do not rewrite the original): ENCODED lead_gap with distance scope (rows 221, 239, 240, 241, 242), lead_present ENCODED; IMAGINED as row 222 (A2 BLIND, A3 COPIES, A4 WRONG-SIGN), not re-read; USED rows 223, 235 (A5T1-USED at T1-kin, contact +0.015 separated worse), 236 (A5-LEAD-SPECIFIC-NEAR, settles AM2's centre question on lead windows).
5. Land hold 169 from C:/Users/Admin/qland: mk_mk_list.py 169 "TIMES_NOTE.md,PREREG_V8F_PROOF_ADD165.md,PREREG_V8F_PROOF_ADD165.md.sha256,GAC_ROWS_169.md,wua/WORLD_UNDERSTANDING_CARD_SUMMARY.md" "wua/add165" ""; mk_list169.py <list>; tipcmp.py (C:/Users/Admin/wua_work/a5t1/tipcmp.py); check TIMES_NOTE/summary are tip + appended; mk_hold_v8proof3.py hold_v8proof_169 <list> F:/TanitAD-scratch/v8proof/GAC_ROWS_169.md <msg>; scan_hold.py; land_v8proof.sh; ls-remote.
6. FYI MM (local_7718c5d9-da1d-4e01-bfe3-fb70778185a6); hand back <= 300 words to the coordinator, naming the next lever for the names reached (card section 4).
* Do not delete caches (PI decides). `C:/Users/Admin/wua_work/add164` (1.7 GB) and `add165` are temp for that list.

## On ZZ165-STOP
Read `logs/stop.txt` and the failing step's log; fix; rerun only that step.
* MM 04:3xZ: confirmed ADD165 unused at a0f7b60c and in every pending qland hold; lever 3 also lands on this branch, so ls-remote and fetch/fast-forward the C: mirror to the remote tip right before mk_hold (re-run tipcmp and the TIMES_NOTE and summary prefix checks against that tip).

## DONE 2026-11-30 (12:38:46Z ZZ165-DONE)
* Names: primary `INV-FAR-NOT`, secondary `INV-MID-NOT`; controls kI1 to kI4 all PASS (kI2 max difference 0.0, kI3 within 1.6e-14). Beside: POOL-NEAR five NOT-ENCODED in 1/gap, EVAL-NEAR TOK-GRID ENCODED-BEYOND-EGO.
* Chain 04:21:39Z to 12:38:46Z (8 h 17 min; the longest gate wait 5 h 12 min before EVAL-FAR s0).
* Banked: `wua/add165/results/` (75 files, 869 KB, verified by cmp; RESULT_ADD165.json 2c4266981c77c810).
* Row 242 in `GAC_ROWS_169.md`; TIMES_NOTE result line; WUC summary section "Update 2026-11-30: the lead" appended. Hold 169 built on tip e9a5b9dc.
* Next lever (card section 4): `wua_a1.py --mlp`, unedited, on the mid and far bins in metres (L1, L2, L3, TOK-MEAN); needs its own card number from the coordinator.
* Temp for the PI's delete list (not deleted): `C:/Users/Admin/wua_work/add165` (labels npz and gridpca npz) and `C:/Users/Admin/wua_work/add164` (1.7 GB).
