# HANDOFF — card ADD161 (TRAIN-split read beside A1), 2026-11-29 ~05:00Z. Row 237, hold 165 (coordinator `local_d1b9de00-7d76-4030-8bc5-507afd36195b`).

## State
* Card `F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD161.md` sha256 41c34fd0… (frozen before any TRAIN data); Amendment 1 `PREREG_V8F_PROOF_ADD161_AM1.md` 09ec9c8f… (after kT2, before any TRAIN probe). TIMES_NOTE lines written (tool hashes included).
* kT1 PASS (train extraction reproduces ADD155's eval states exactly, all seeds, `C:/Users/Admin/wua_work/train/KT1.json`). **kT2 FAILED as committed** (presence agreement 0.916 < 0.95; gaps identical, median 3.8e-7 m; the 611 join-only frames are leads beyond the v9 rule's 60 m cap, the 562 v9-only frames are leads at 2-43 m the join marks none; `train/KT2.json`) -> the committed name is withheld; AM1 adds arm EVAL-V9 (eval-141 under the v9 rule) and the name `TRAIN-V9-AGREES` / `TRAIN-V9-DIFFERS`.
* TRAIN-200 selected (`train/SELECT.json`, clips sha256 e864819f…; 109 of 200 clips have a lead).
* **RUNNING (dev-box CPU, background):** `bash F:/TanitAD-scratch/v8proof/wua/train/run_add161.sh` -> `wua/train/run_add161.out` (markers `ZZ161-DONE` / `ZZ161-FAIL <step>`), logs `C:/Users/Admin/wua_work/train/logs/`. Steps: extraction (box-2 clips copied 25 at a time, sha256-checked, deleted after each chunk: `train/deleted.txt`), A1 x 3 seeds x 2 splits, permutation reference (lead_gap then lead_present) x 3 seeds x 2 splits, card -> `C:/Users/Admin/wua_work/train/RESULT_ADD161.json`. ESTIMATED 2-4 h.

## Next steps
1. When `ZZ161-DONE`: read `RESULT_ADD161.json` (name, differing cells, per-cell labels on TRAIN and EVAL-V9, row 221's label beside, TRAIN minus EVAL-V9 dR^2 per seed, controls). If `ZZ161-FAIL`, read the step's log, fix, and rerun only that step.
2. Copy results into `wua/train/results/` (RESULT_ADD161.json, KT1/KT2.json, SELECT.json, labels/*.json, ext/*.json, a1/RESULT_A1_s*.json and PERM_*.json of both splits, deleted.txt). Never the npz / npy arrays.
3. Row 237 into `F:/TanitAD-scratch/v8proof/GAC_ROWS_165.md` (6 fields; no `|` inside a field; banned-word scan 0; say kT2 failed as committed and the name comes from AM1). Land hold 165 as hold 164 was: coordinator scratchpad `mk_mk_list.py 165 <files> wua <left-out>`, `mk_list165.py`, drop files that equal the tip apart from CR (`C:/Users/Admin/wua_work/a5t1/tipcmp.py <list>`), `mk_hold_v8proof3.py hold_v8proof_165 …`, `scan_hold.py` RUN FROM `C:/Users/Admin/qland` (else it scans 0 files), `land_v8proof.sh`; verify `git ls-remote`. FYI to `local_7718c5d9-da1d-4e01-bfe3-fb70778185a6`.
4. Delete after landing (log each): `C:/Users/Admin/wua_work/train/ext` (re-creatable: train clips on box 2 + the tool), `train/a1/gridpca_*`, `evalv9/a1/gridpca_*`.

## Pending, needs the user
* ADD160's banked dev-box copies `F:/TanitAD-scratch/v8proof/wua/a5t1/pull` (221.5 MB) and `F:/TanitAD-scratch/v8proof/hfbank/tar_a5t1` (222.3 MB): banked on HF (9 of 9 LFS sha256 equal, `wua/a5t1/results/BANK_VERIFY.json`), but this session's permission settings refused the delete on F: twice. Ask the user to approve, or to run `rmdir /s /q` on those two folders in cmd.
