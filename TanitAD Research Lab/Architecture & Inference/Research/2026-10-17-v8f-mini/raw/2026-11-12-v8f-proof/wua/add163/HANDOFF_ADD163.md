# HANDOFF — card ADD163 (row 240, hold 167; coordinator `local_d1b9de00-7d76-4030-8bc5-507afd36195b`), 2026-11-29 ~12:46Z

## State
* **Card:** `F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD163.md`, sha 827cdc248787a4a2, frozen before data.
  * Arm POOL-400 = TRAIN-200 then TRAIN-B. Named cells: L3, TOK-MEAN, TOK-GRID lead_gap.
  * Names: POOL-RESOLVES / POOL-PARTIAL / POOL-NOT. Runs at 2 threads.
* **Tools** (hashes in TIMES_NOTE): `wua/add163/pool.py` f5d9fbd939a1d1b7, `a1_add163.py` eae5d88ed274d0d1, `run_add163.sh` 237dc048faa9b9ce.
  * pool.py was fixed once, a chunk-bounds bug, before any label or probe existed (logged).
* **Pool done, 12:44Z.** kP1, kP2 and kP4 PASS.
  * 40,370 frames, 400 distinct clips, 208 with a lead, 13,274 gap frames.
  * Folds 76 / 67 / 87 / 92 / 78.
* **RUNNING:** `run_add163.sh` → `wua/add163/run_add163.out`. Markers ZZ163-DONE / ZZ163-STOP.
  * Logs: `C:/Users/Admin/wua_work/add163/logs/`.
  * Order: a1 one at a time, then perm two seeds at once.
  * ESTIMATED several hours.

## Next
1. **On ZZ163-DONE:** read `C:/Users/Admin/wua_work/add163/RESULT_ADD163.json`.
   * Copy the json and logs, never npz or npy, from `pool400/{KP.json,ext/*.json,labels/*.json,a1/*.json}` into `wua/add163/results/`.
   * **On ZZ163-STOP:** read that step's log, fix it, and rerun only that step.
2. **Row 240** → `F:/TanitAD-scratch/v8proof/GAC_ROWS_167.md`: 6 pipe fields, banned-word scan 0.
3. **Land hold 167 as hold 166 was:**
   * `mk_mk_list.py 167 "TIMES_NOTE.md,PREREG_V8F_PROOF_ADD163.md,PREREG_V8F_PROOF_ADD163.md.sha256,GAC_ROWS_167.md" "wua/add163" ""`, then `mk_list167.py`;
   * `mk_hold_v8proof3.py`, then `scan_hold.py` (from `C:/Users/Admin/qland`);
   * `land_v8proof.sh`;
   * check `ls-remote`.
4. **After landing, delete my caches** (the coordinator asked) by literal path and log each.
   * The caches: `C:/Users/Admin/wua_work/{pool400,trainb,u60,u60r2,train,add162,add163}` plus the earlier ext/labels/a1.
   * First check that nothing is running, and that every result json is on F: and banked.
   * If permission settings deny a delete, do not retry it; report it.
5. **FYI** to the MM `local_7718c5d9-da1d-4e01-bfe3-fb70778185a6`; hand back <= 300 words.
