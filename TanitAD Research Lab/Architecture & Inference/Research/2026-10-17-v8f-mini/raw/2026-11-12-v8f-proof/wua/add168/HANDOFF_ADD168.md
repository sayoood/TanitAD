# HANDOFF — card ADD168 (row 245, hold 174), camera-resolution check of the lead per distance bin (zero training, geometry read)

Allocation (coordinator, 2026-12-01): card ADD168, row 245, hold 174. Rows 246+ and holds 175+ are not ours. Phase B lever B2 needs the PI's go: do not start it.
Commit rule: free commit >= max(5.5 GiB, measured need + 2 GB) before each heavy step; do not lower the gate (the REFe MM's training holds the dev box).

## State at 06:12Z
* Card `F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD168.md`, sha 9d64a16c6188d5ec, written 06:09:46Z; `.sha256` beside it (sha256sum -c OK). TIMES_NOTE freeze line 06:10Z.
* Tools in `wua/add168/`: camres.py 757217a6fc767bb2 (selftest kP PASS, peak 483 MB), run_add168.sh 883f6643ce247290.
* Chain: background task b02qmscfo of session e037e47f, output `wua/add168/run_add168.out`; it waits for free commit >= 5632 MiB (4.3 GiB at the freeze), then runs camres.py once -> `C:/Users/Admin/wua_work/add168/` (RESULT_ADD168.json, PER_FRAME_ADD168.json, camres.log). Markers ZZ168-DONE / ZZ168-STOP.

## Attempt 1 stopped 07:08:39Z (KeyError 'sensor_name', before any geometry or result)
* Fixed: extrinsic parquet index reset on read; camres.py 296907b8dbafa86e. TIMES_NOTE line 07:12Z. Attempt-1 output `run_add168_attempt1.out` (bank it). The row must state the post-freeze change.
* Attempt 2: background task b1akkv6xr of session e037e47f, output `wua/add168/run_add168.out`.

## Result (ZZ168-DONE 07:09:34Z)
* `CAM-FAR-SUBPATCH` (7.11 px median), `CAM-MID-SUBPATCH` (11.56 px); near 29.78 px; native far 21.7 px. All controls PASS. Banked `wua/add168/results/` (4 files, cmp-verified). Row 245 in `GAC_ROWS_174.md`.
* Next lever: frozen DINOv3 ViT-L/16 on a native-resolution centre crop + linear lead-gap probe per bin. Inputs MEASURED present: native front-wide mp4 for 141/141 eval clips, ViT-L/16 weights in the HF cache. Blocked only on a card number (rows 246+ are not ours) and on commit headroom.

## On ZZ168-DONE
1. Read RESULT_ADD168.json: names, per-bin medians with clip-bootstrap CI, kL/kP/kG/kM, native heights, peak_wset_MB in camres.log.
2. Bank to `wua/add168/results/` (RESULT, PER_FRAME, camres.log, run_add168.out); cmp-verify.
3. Row 245 -> `F:/TanitAD-scratch/v8proof/GAC_ROWS_174.md` (6 pipe fields; banned-word scan 0; state the layer of each input and that it is a geometry read). TIMES_NOTE result line; WUC summary "Update 2026-12-01 (2)" appended.
4. Land hold 174 with the coordinator scratchpad tools (mk_mk_list.py 174 "TIMES_NOTE.md,PREREG_V8F_PROOF_ADD168.md,PREREG_V8F_PROOF_ADD168.md.sha256,GAC_ROWS_174.md,wua/WORLD_UNDERSTANDING_CARD_SUMMARY.md" "wua/add168" ""; mk_list174.py; prefix checks against the remote tip; mk_hold_v8proof3.py hold_v8proof_174 from C:/Users/Admin/qland; scan_hold.py; land_v8proof.sh); ls-remote.
5. FYI MM (local_7718c5d9-da1d-4e01-bfe3-fb70778185a6); hand back <= 300 words to the coordinator (local_d1b9de00-7d76-4030-8bc5-507afd36195b) with the committed next lever (card section 3), and run that lever if it is zero-training and unblocked (Rule Zero).

## Temp (my deletes were refused 2026-12-01; list for the PI, do not route through the coordinator)
* `C:/Users/Admin/wua_work/add167/smoke/` (20,532 B), `C:/Users/Admin/wua_work/add167/labels164/` (18,707,204 B, re-creatable by rebuild164.py).
* Session scratchpad e037e47f: t167.py, t167b.py, list169/172/173.txt, msg169/172/173.txt, times167.txt, wuc167.txt, tmlp.py, ttorch.py, times168a.txt.
