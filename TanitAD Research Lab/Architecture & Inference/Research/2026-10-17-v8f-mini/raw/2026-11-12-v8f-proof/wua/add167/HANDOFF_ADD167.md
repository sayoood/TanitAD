# HANDOFF — card ADD167 (row 244, hold 173), card ADD166's temporal MLP on a per-fold PCA-64 of the temporal state

Allocation (coordinator, 2026-11-30): card ADD167, row 244, hold 173. Hold 171 is ADD158's; rows 245+ and holds 174+ are not ours.
Do NOT lower the 5.5 GiB gate (coordinator): another session's vdt_train.py holds about 14 GB of commit; let the chain wait.
Do NOT retry deletes; the delete list (add166 smoke, add164, add165, add163 list) is with the PI.

**Commit rule (coordinator, 2026-11-30 after the REFe MM's VDAC-TRK s1 died at 21:37Z near 1 GB free commit; ADD167 started after the crash):** before each heavy step, require free commit >= that step's MEASURED need + 2 GB, and never below the 5.5 GiB floor. While VDAC-TRK is training (its chain restarts s1 at >= 14,000 MB free, an 11 h run), do not start a step that would take free commit below need + 2 GB. Finishing ADD167 now is fine.
* MEASURED 21:42Z (Get-Process private bytes): an mlp167 POOL-MID unit peaks at about 2.0 GB (PIDs 53100, 79404). So need + 2 GB is about 4 GB, below the 5.5 GiB floor, and the running chain's gate already meets the rule for these units. The running `run_add167.sh` is deliberately NOT edited mid-run (bash reads its script incrementally).
* Any later step (re-runs, landing tools, a follow-up card) measures its peak first and gates on max(5.5 GiB, need + 2 GB).

## State at 20:52Z
* Card `F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD167.md`, sha 3308166f17458603, written 20:50:46Z. `.sha256` beside it. TIMES_NOTE freeze line 20:51Z.
* Tools in `wua/add167/`: mlp167.py 58088f547a261fe4, card167.py b9cff1e64ee584e5, ctl167.py 1580f52805278350, run_add167.sh a8ff1ee1d65543e2.
* Pre-freeze: only scratchpad `t167.py`, `t167b.py` on random arrays (identity with mlp166.fit_batch = 0.0; planted signal recovered).
* Chain: background bash task bndy3lv3x of session e037e47f, output `wua/add167/run_add167.out`, logs `C:/Users/Admin/wua_work/add167/logs`. It runs a noise-label smoke first (EVAL-FAR, EVAL-NEAR s0 -> `C:/Users/Admin/wua_work/add167/smoke/`, temp). Markers ZZ167-DONE / ZZ167-STOP.

## Attempt 1 stopped, 21:38:03Z (before any label read)
* The ADD164 working label files under `C:/Users/Admin/wua_work/add164` had been deleted (PI's delete list). `rebuild164.py` 5d3dc40a0d482752 re-created all five from the unchanged sources, bit-equal to the banked sha256 (`C:/Users/Admin/wua_work/add167/labels164/REBUILD164.json`, PASS). mlp167.py now reads them (sha 0ad3bfa6a52e0c49). TIMES_NOTE line 21:39Z.
* Attempt-1 output kept as `run_add167_attempt1.out` and `logs/attempt1_smoke_EVAL-FAR.log`. Bank both, plus REBUILD164.json, with the results. The row must state the post-freeze path change.
* Attempt 2: background task bnym8hq2g of session e037e47f, started 21:39Z, output `wua/add167/run_add167.out`.
* `labels164/` is temp (about 40 MB, re-creatable by rebuild164.py); list it for deletion after landing.

## Result (ZZ167-DONE 2026-12-01T05:55:07Z)
* `PCA-MLP-INSTRUMENT-LIMITED` (kV1 and kV2 FAIL); computed names PCA-MLP-FAR-NOT, PCA-MLP-MID-NOT; all withholding controls PASS. Banked to `wua/add167/results/` (41 files, cmp-verified). Row 244 in `GAC_ROWS_173.md`. Next lever: the camera-resolution check, which needs its own card number from the coordinator.

## On ZZ167-DONE
1. Read `C:/Users/Admin/wua_work/add167/RESULT_ADD167.json` (names, cells, controls incl. kE beside, lin_pca, pca_var_frac).
2. Bank to `wua/add167/results/`: RESULT, KS_before/after, `<ARM>/MLP_s<k>.json`, logs (no smoke folder), run_add167.out. cmp-verify.
3. Row 244 -> `F:/TanitAD-scratch/v8proof/GAC_ROWS_173.md` (check unused; 6 pipe fields; banned-word scan 0). TIMES_NOTE result line with true times.
4. WUC summary: append "Update 2026-11-30 (3)" (or the day's date) to `wua/WORLD_UNDERSTANDING_CARD_SUMMARY.md`; do not rewrite.
5. Land hold 173 from the coordinator scratchpad tools: ls-remote; mk_mk_list.py 173 "TIMES_NOTE.md,PREREG_V8F_PROOF_ADD167.md,PREREG_V8F_PROOF_ADD167.md.sha256,GAC_ROWS_173.md,wua/WORLD_UNDERSTANDING_CARD_SUMMARY.md" "wua/add167" ""; mk_list173.py; tipcmp; prefix checks; mk_hold_v8proof3.py hold_v8proof_173 (from C:/Users/Admin/qland); scan_hold.py; land_v8proof.sh; ls-remote.
6. FYI MM (local_7718c5d9-da1d-4e01-bfe3-fb70778185a6); hand back <= 300 words to the coordinator with the committed next lever (card section 4).

## On ZZ167-STOP
Read `logs/stop.txt` and the failing log; fix; rerun only that step. A tool change after the freeze is recorded in TIMES_NOTE and the row.
