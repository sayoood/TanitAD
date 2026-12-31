# HANDOFF — card ADD164 (row 241, hold 168; coordinator `local_d1b9de00-7d76-4030-8bc5-507afd36195b`), 2026-11-30 ~00:17Z

## State
* **Card:** `F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD164.md`, sha 964e435224f5d7f0, frozen 00:13:27Z before any binned label or probe.
  * Five arms: POOL-NEAR, POOL-MID, EVAL-NEAR, EVAL-MID, EVAL-FAR.
  * Primary name FAR-*, on EVAL-FAR. Secondary name BINS-*, on the pool cells.
* **Tools** (hashes in TIMES_NOTE): `wua/add164/{count_bins.py,bins.py,a1_add164.py,run_add164.sh}`.
* **Bins step done:** kN1 PASS and kN4 before PASS.
* **RUNNING:** `run_add164.sh` → `wua/add164/run_add164.out`.
  * 15 units (A1, then the lead_gap permutation), two at a time.
  * Markers ZZ164-DONE / ZZ164-STOP. Logs in `C:/Users/Admin/wua_work/add164/logs`.

## Next
1. **On ZZ164-DONE:** read `C:/Users/Admin/wua_work/add164/RESULT_ADD164.json`.
   * Copy the json and logs, never npz, from `C:/Users/Admin/wua_work/add164/{*.json,logs,<ARM>/labels/*.json,<ARM>/a1/*.json}` into `wua/add164/results/`.
2. **Row 241** → `F:/TanitAD-scratch/v8proof/GAC_ROWS_168.md`: 6 fields, banned-word scan 0. Add the TIMES_NOTE result line.
3. **Land hold 168:**
   * `mk_mk_list.py 168 "TIMES_NOTE.md,PREREG_V8F_PROOF_ADD164.md,PREREG_V8F_PROOF_ADD164.md.sha256,GAC_ROWS_168.md" "wua/add164" ""`, then `mk_list168.py <list>`;
   * `mk_hold_v8proof3.py hold_v8proof_168 <list> F:/TanitAD-scratch/v8proof/GAC_ROWS_168.md <msg>`, with the ABSOLUTE rows path;
   * `scan_hold.py` with the same absolute path;
   * `land_v8proof.sh`;
   * `ls-remote`.
4. **Do not delete the caches:** the coordinator put the list to the PI.
5. **FYI** to the MM; hand back in at most 300 words.
