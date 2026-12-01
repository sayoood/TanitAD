# HANDOFF — card ADD158 (GRID8X20) with amendment 2, box 2 (written 2026-12-01 ~01:05 local box-2 time, 00:05Z; by the move session)

## State
* **AM2:** `F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD158_AM2.md`, sha256 `fb3c2d6c67973a498be88f941ab8e5195582e9af1f2e4c9dcd6310b3f834432b` (file `..._AM2.md.sha256`, written before the build read any clip). Card abcc34b7 and AM1 705e395d untouched.
* **Source decision:** box 2's own files, no pull. `D:\tanitad\cache_full\train` manifest sha 661f5d4578a462a0 equals the dev box's; 4,572 of 4,572 clips present, 0 size differences, 95,523,283,980 bytes (equal to the dev manifest sum); md5 of 12 sampled clips equal. Eval-141 (141 clips, manifest 78631f832d73afdb), the label file (25494fd9b490c2e4) and the join file (f0ea722f59c1a4d8) are local on box 2.
* **Tests:** the ported tools pass `test_grid.py` on CPU, 10 passed (`grid_b2/dev_pytest_b2.out`). On box 2: imports ok, CUDA True (RTX 4060), the safe-mode child launch probed.
* **Started 2026-12-01 00:59Z, detached:**
  * chain: python pid **20260** (parent python 25648, launcher cmd 16924), `D:\tanitad\grid8x20\tools\chain_grid_b2.py`, via `D:\tanitad\jobs\add158_grid8x20.cmd`. Log `D:\tanitad\logs\add158_grid8x20_chain.log` (markers `ZZGRID <step> <state> <utc>`, `ZZGRID-END <state> <utc>`).
  * step 1 build running: `D:\tanitad\grid8x20\build_store.out`, `BUILD.json` at the end. `RULE.json` holds the start rule (52.45 GB free, plan B2).
  * then smoke (`runs/smoke.out`, `runs/smoke/SMOKE.json`), then `runs/G25DC_s148`, `runs/G25DC_s149`, `runs/G25D_s148` (`<run>.log`, `GRID.json`, `head_{10000,20000,30000}.pt`).
  * lock: `D:\tanitad\grid8x20\BOX2_BUSY.txt` (chain's own, removed by it). Dev-box marker `C:\Users\Admin\box2_ship\BOX2_BUSY.txt`; the detached dev-box watcher (pid 79544, `grid_b2/watch_b2_marker.py`, polls every 5 min, log `grid_b2/watch_b2_marker.out`) removes it when box 2 has DONE or STOP. If the watcher died, remove that file by hand once DONE or STOP exists.
* **Done marker:** `D:\tanitad\grid8x20\DONE.txt` ("all-done"). **Stop marker:** `D:\tanitad\grid8x20\STOP.txt` with the reason: `busy`, `build-<status>`, `floor` (D: below 6 GB, see `runs/FLOOR_STOP.txt`), `smoke-stop`, `runs-incomplete`.
* Build reads about 56 GB and writes 33.9 GB on the same USB hard disk (Seagate); duration unmeasured, expect hours.

## Known risk to read first
D: is a **USB hard disk**, not NVMe. The card's uniform random window sampling may project over the 8 h cap at the smoke. If `STOP.txt` says `smoke-stop`: the store stays on D:, nothing else is lost, and the PI decides. Block sampling would be a new amendment (AM3), not part of AM2.

## Next, with short ssh calls only (no agent waits on this chain)
1. Poll: `Get-Content D:\tanitad\logs\add158_grid8x20_chain.log -Tail 5`; check `ZZGRID-END`. Write `.ps1` files and run them with `-EncodedCommand` (see the box-2 notes); sftp lines take forward slashes.
2. When `DONE.txt` exists: pull `runs/*/GRID.json`, `runs/smoke/SMOKE.json`, `BUILD.json`, `RULE.json`, `STORE_MANIFEST.jsonl`, `runs/DELETED_STORE.txt`, the chain and build logs, and the nine `head_*.pt` files (about 0.6 MB each) into `F:/TanitAD-scratch/v8proof/rulefc/grid_b2/runs/`.
3. **Bank to HF private** from the dev box (no token on box 2): token read in place (`grep -oE 'hf_[A-Za-z0-9]+' E:/Projects/TanitAD/Keys.txt`, never printed), `HF_HUB_DISABLE_XET=1`:
   `python -I F:/TanitAD-scratch/v8proof/hfbank/bank_leadspeed_ckpt.py <pulled runs/G25DC_s148> grid8x20/add158_G25DC_s148 head_10000.pt head_20000.pt head_30000.pt`, and the same for `G25DC_s149` and `G25D_s148`; repo `Sayood/tanitad-v8proof-fork-bank`; keep `BANK_VERIFY.json` beside each run.
4. Read the three `GRID.json` by card section 5: card name from the `G25DC` pair, consequence needs eval-141 A >= 0.30 with dA_floor lower bound > 0 at both seeds. Check `controls_all_pass` and the c5 control first.
5. **Land:** rows **231** (and **232** if needed) and **hold 171**: card, AM1, AM2 (+ `.sha256`), the tools in `rulefc/grid/` and `rulefc/grid_b2/` (not `ref/*.pt`, no `.pt`/`.npz`), the GRID.json files, SMOKE.json, BUILD.json, chain logs, this handoff. Strict scan; land with `land_v8proof.sh`. The coordinator lands; this session did not commit.

## Deliverable manifest
* `F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD158_AM2.md` and `.sha256`
* `F:/TanitAD-scratch/v8proof/rulefc/grid_b2/`: `grid.py`, `build_store.py`, `train_grid_dev.py`, `smoke_grid.py`, `box2_lock.py`, `chain_grid_b2.py`, `watch_b2_marker.py`, `test_grid.py`, `dev_pytest_b2.out`, `ref/K25D_s148.pt`, `ref/K25D_s149.pt`, this handoff
* box 2: `D:\tanitad\grid8x20\tools\` (copies, `ref\` with the two reference heads; tool shas in `BUILD.json`/`GRID.json`), `D:\tanitad\jobs\add158_grid8x20.cmd`, the log above, the store under `D:\tanitad\grid8x20\{train,eval}` (re-creatable, deleted by the chain after the last read when all three runs gave a result).
* Dev box: `C:\Users\Admin\box2_ship\BOX2_BUSY.txt` (temporary).
