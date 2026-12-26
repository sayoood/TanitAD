# HANDOFF — card ADD158 (GRID8X20) with amendment 1, dev box (PI 2026-11-28 ~22:55Z: "Yes, run ADD158")

State at 2026-11-28 23:10Z (written by session leadacc-history):
* Card `PREREG_V8F_PROOF_ADD158.md` abcc34b7 + AM1 `..._ADD158_AM1.md` 705e395d (both in `F:/TanitAD-scratch/v8proof/`, not yet landed).
* Tools `F:/TanitAD-scratch/v8proof/rulefc/grid/`: `grid.py`, `build_store.py`, `train_grid_dev.py`, `smoke_grid.py`, `gpu_lock.py`, `fetch_ref.py`, `chain_grid.sh`, `test_grid.py` (10 passed on CPU, plus the build tests re-run after the sftp path fix). The reference K25D heads are in `ref/` (sha 40433c9b, f5dcc2f5, equal to row 219).
* **Chain running detached**: `bash chain_grid.sh`, output `rulefc/grid/chain_grid.out` (markers ZZGRID, ZZGRID-END).
  * Location rule: `C:/Users/Admin/grid8x20/RULE.json`, plan C, 87.5 GB free at the first start.
  * Step 1, the store build: `build_store.out`, `C:/Users/Admin/grid8x20/BUILD.json`. It started at 23:05Z with 4,568 clips. The first launch stopped at the box-2 sftp pull (a backslash in a batch path), fixed and relaunched, and the first relaunch wrote no store clip.
  * Step 2 waits for **`C:/Users/Admin/qland/work/refcv7/ADD158_GPU_TURN.txt`**. The coordinator, or card ADD156's chain, writes it once lever 3's arms and ADD156's 7 runs are done. Then the chain takes `devbox_gpu.lock` and runs the smoke job and the three runs.
* Results: `rulefc/grid/runs/{smoke/SMOKE.json, G25DC_s148/GRID.json, G25DC_s149/GRID.json, G25D_s148/GRID.json}`. Deletions are logged in `runs/DELETED_STORE.txt`. Banking writes `runs/<run>/BANK_VERIFY.json` (HF `grid8x20/add158_<run>/`).
* **If the chain stops early** (build error, a floor, smoke projection > 8 h), the store stays on C: (about 34 GB plus 2.95 GB of eval clips) for a resume. Deleting it then is by literal path `C:/Users/Admin/grid8x20/{train,eval,src/eval}`, and only once nothing reads it.

Next, when ZZGRID-END all-done appears:
1. Read the three GRID.json files: names by card ADD158 section 5. The card name comes from the G25DC pair. The consequence needs eval-141 A >= 0.30 with dA_floor LB > 0 at both seeds.
2. Write rows 231 (and 232 if needed).
3. Hold 171 with the card, AM1, tools, chain outputs and the GRID.json files. Never .pt or .npz. Strict scan; land with `land_v8proof.sh`.
4. LOOP_STATE line, FYI to `local_7718c5d9-da1d-4e01-bfe3-fb70778185a6`, report to the coordinator `local_d1b9de00-7d76-4030-8bc5-507afd36195b`.
