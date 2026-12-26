# HANDOFF — card ADD172 (FINELABEL), box 2 (written 2026-12-02 19:03Z by session leadacc-history, for row 249 / hold 178)

## State
* **Card** `F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD172.md` sha256 d8f9336136be5ea4 (frozen 18:48:24Z, before any tool or label). **AM1** `..._ADD172_AM1.md` 5ac8853ed01d2367 (18:54:40Z; l2 failed as written, presence 0.960 < 0.99; the eval fine label takes the join's lead-validity flag). **N1** `..._ADD172_N1.md` cc38230f8a638b4c (19:00:56Z; label hashes and counts, before the chain). Each has a `.md.sha256` beside it. Not landed yet.
* **Labels (dev-box CPU):** `rulefc/finelabel/FINELABEL.json` dc7a38971f4e9af0: l1 to l4 PASS after AM1. Fine-label fit digest 67ad432220215a1b. `DIAG_L2.json` holds AM1's diagnosis.
* **Tests:** `test_finelabel.py`, 5 passed on CPU: identity, the validity rule, noise reduction, c8 with its deliberate-regression arm, and the read job end to end.
* **Box 2 chain started 2026-12-02 19:02:10Z, detached:** `D:\tanitad\finelabel\tools\chain_fl_b2.py` via `D:\tanitad\jobs\add172_finelabel.cmd`. Launcher pid 13572, chain python pid 20284. Log `D:\tanitad\logs\add172_finelabel_chain.log`; markers `ZZFL <step> ...` and `ZZFL-END <state>`.
  * build (`D:\tanitad\finelabel\build_store.out`, `BUILD.json`, RULE plan B2 at 52.44 GB free);
  * then `runs/F25DC_s148` (fine), `runs/F25DC_s149` (fine) and `runs/R25DC_s150` (coarse replicate), each with `GRID.json`, `head_{10000,20000,30000}.pt` and `<run>.log`;
  * then `runs/READ.json` (the five-head read: R1 record, R2 fine, label effect, floor N, k-repro, c9, `decision`) and `runs/read_heads.log`;
  * then the store is deleted (`runs/DELETED_STORE.txt`).
  * Expected at ADD158's pace: build done about 20:15Z; runs end about 11:30Z on 12-03; read and DONE about 12:00Z on 12-03.
* **Locks:** the box-2 lock `D:\tanitad\finelabel\BOX2_BUSY.txt` is the chain's own and is removed by it. The dev-box marker `C:\Users\Admin\box2_ship\BOX2_BUSY.txt` is removed by the detached watcher `rulefc/finelabel/watch_fl_marker.py` (pids 31412/53760, out `watch_fl_marker.out`) at DONE or STOP. If the watcher died, remove the marker by hand once DONE or STOP exists; its text must contain `add172_finelabel_b2`.
* **Done marker:** `D:\tanitad\finelabel\DONE.txt`.
* **Stop marker:** `D:\tanitad\finelabel\STOP.txt` with the reason: `busy`, `build-<status>`, `floor`, `pace: <run> ...` (store kept; the PI decides), or `runs-incomplete`.

## Next (short ssh calls only; no agent waits alive)
1. Poll: `Get-Content D:\tanitad\logs\add172_finelabel_chain.log -Tail 5`.
2. **Pull** into `F:/TanitAD-scratch/v8proof/rulefc/finelabel/runs/` with sftp, forward slashes:
   * `BUILD.json`, `RULE.json`, `STORE_MANIFEST.jsonl`, `build_store.out`;
   * `runs/*/GRID.json`, `runs/*.log`, `runs/READ.json`, `runs/read_heads.log`, `runs/DELETED_STORE.txt`;
   * the chain log;
   * the nine `head_*.pt` files.
3. **Bank** (token read in place from `E:/Projects/TanitAD/Keys.txt`, never printed; `HF_HUB_DISABLE_XET=1`): `python -I F:/TanitAD-scratch/v8proof/hfbank/bank_leadspeed_ckpt.py <pulled runs/<run>> grid8x20/add172_<run> head_10000.pt head_20000.pt head_30000.pt` for `F25DC_s148`, `F25DC_s149` and `R25DC_s150`. Check `BANK_VERIFY.json` all_equal, then delete the pulled .pt files by literal path.
4. **Read the outcome from `READ.json`, not from this file.**
   * Check first: `controls_all_pass`, k_repro (ADD158's A reproduced to 1e-4), c9, and each GRID.json's c1 to c8.
   * The names and the consequence (a) to (d) come from card section 5, through `decision`. Re-derive them by hand from R1, R2, `label_effect` and `floor_N`.
5. **Row 249, hold 178.** Hold the card, AM1 and N1 (with their `.sha256` files), `rulefc/finelabel/*` (tools, tests, FINELABEL.json, DIAG_L2.json, this handoff, the pulled JSON and logs; no .pt or .npz), and the GOALS_AND_CLAIMS append. Use `mk_hold_v8proof3.py`, then `scan_hold.py` (strict, 0 hits), then `land_v8proof.sh`. Verify with ls-remote. The row states:
   * the tier (T0);
   * AM1 (l2 failed as written, then fixed before any run);
   * the label facts of N1 (r 0.957 coarse against fine);
   * the replicate at seed 150 (same seed is bit-identical on box 2);
   * the four families as in card section 6;
   * the next lever named by the consequence.
6. Confirm that box 2's `D:\tanitad\finelabel\train` and `eval` are gone (the chain deletes them), or delete them by literal path after the read, logging their sizes. Leave `D:\tanitad\finelabel\tools`.
7. Send the FYI to the MM (`local_7718c5d9-da1d-4e01-bfe3-fb70778185a6`) and the report, of at most 300 words, to the coordinator (`local_d1b9de00-7d76-4030-8bc5-507afd36195b`).

## Deletions already done (2026-12-02 19:02Z, own temp, by literal path)
* Scratchpad: `fl_pt` (754 MB, pytest temp), `fl_src` (13.8 MB, copies of box 2's two label files, sources checked present), `fl_ship` (1.6 MB, two ADD158 heads banked on HF and copied to box 2), `hfcache` (1.6 MB), `fetch_c_heads.py`, `probe_lead.py`.
* `rulefc/finelabel/__pycache__` (8 KB).
* Box 2: `D:\tanitad\grid8x20\probe_lead.py` (540 B).

## Deliverable manifest
* F: `PREREG_V8F_PROOF_ADD172{,_AM1,_N1}.md` + `.md.sha256`; `rulefc/finelabel/`: `finelabel.py`, `build_labels.py`, `build_labels.out`, `FINELABEL.json`, `diag_l2.py`, `DIAG_L2.json`, `train_grid_fl.py`, `read_heads.py`, `chain_fl_b2.py`, `box2_lock_fl.py`, `watch_fl_marker.py`, `test_finelabel.py`, this handoff.
* Box 2: `D:\tanitad\finelabel\tools\` (the tools above, plus ADD158's `grid.py` and `build_store.py`, `ref\K25D_s14{8,9}.pt`, `add158\G25DC_s14{8,9}\{head_30000.pt,GRID.json}`), `D:\tanitad\jobs\add172_finelabel.cmd`, the chain log, and the store while it runs.
