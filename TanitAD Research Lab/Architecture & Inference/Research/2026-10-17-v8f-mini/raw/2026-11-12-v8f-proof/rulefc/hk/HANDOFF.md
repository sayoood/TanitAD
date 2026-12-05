# HANDOFF — card ADD154 (HEADCONST10K)

State: card frozen 901b339e; K = -0.956 m/s (table/CONST.json); CONST_TABLE fc2625f4; queue box2_headconst_queue.py 3e7e99bd shipped; waiter
`rhacc10k/chain/wait_headconst.sh` (out wait_headconst.out, chain out chain_headconst_qall.out) launches after LEADACC frees box 2.

Next, when the waiter ends with ZZRHACC-END queue-end:
1. Box 2 log D:\tanitad\logs\headconst_qall.log; a STOP ends the card (successor frozen).
2. sha list of H_RQ50KK_P30_s* dumps on box 2 -> rulefc/hk/PARTNERS_RQ50KK_P30_BOX2_SHA.txt (same PowerShell as rulefc/hc).
3. Pull H_RQ50KK_s*, H_RQ50KV1_s* into rulefc/hk/pull (+ copy rulefc/e1r/pull/H_RQ50KE1_s*); pull H_RQ50KK_P30_s*, H_RQ50KV1_P30_s* into
   rulefc/hk/pullp30 (+ copy rulefc/e1a/pull/H_RLcA_P0_s*). Python with -I -B; CUDA_VISIBLE_DEVICES=-1.
4. read_headconst10k.py --pull hk/pull --read-dir hk/read --out hk/read/READ_VK.json --partners-sha hc/PARTNERS_RQ50KE1_BOX2_SHA.txt --tracks rhacc10k/inputs/tracks/native_tracks.pt
   read_headconst10k_p30.py --pull hk/pullp30 --read-dir hk/readp30 --out hk/readp30/READ_VKP30.json --partners-sha hk/PARTNERS_RQ50KK_P30_BOX2_SHA.txt --tracks (same)
   combine_headconst.py --grid ... --p30 ... --out hk/HEADCONST10K_RESULT.json
5. Row 220 (GAC_ROWS_157.md, 6 pipe fields, four families, tier, CIs, K and its source), hold 157 after LEADACC's 156:
   mk_mk_list.py 157; mk_list157.py; mk_hold_v8proof3.py hold_v8proof_157; scan_hold.py C:/Users/Admin/qland/hold_v8proof_157 (FULL PATH); land_v8proof.sh; ls-remote.
6. Message the coordinator local_d1b9de00-7d76-4030-8bc5-507afd36195b (it holds the spec line) and the MM local_7718c5d9-da1d-4e01-bfe3-fb70778185a6.
7. Delete hk/pull, hk/pullp30, hk/logs copies after the land (sources on box 2); log path and size.

## Amendment 1 (2026-11-28, frozen 9c88b4fb) — this replaces the steps above where they differ
* Arms: H_RQ50KKH (held-out constant K_HO), H_RQ50KM1 (-1.000), H_RQ50KHB (head - B), grid141 + _P30, 18 runs. Arm K (-0.956) dropped.
* Driver `rhacc10k/chain/drive_headconst.sh` (out drive_headconst.out) does it all by script: waits for box 2, held-out job -> heldout/HELDOUT.json,
  tables (table/AM1_TABLES.json), queue with pins, ships, then 3 chunks; pulls each run to rulefc/hk/pull or pullp30, sha-verifies, deletes the box-2 copy.
  Ends ZZDRIVE-DONE or ZZDRIVE-STOP <why>. Copy the DELETED-ON-BOX2 lines (path, bytes) into TIMES_NOTE.
* READS NEED UPDATING before they run (read_headconst10k*.py still have the dropped arm K):
  grid: NEW_ARMS (KKH, KM1, HB, V1), pairs VK=(V1,KKH) primary, VM=(V1,KM1), HE=(HB,E1), HV=(HB,V1); TABLES per arm (table/*_TABLE.npz, pins kho/km1/hb);
  c_k1 -> rebuild each table from HEAD_TABLE + HELDOUT.json (mk_am1_tables.tables) and check HELDOUT controls; drop the CONST checks.
  P30: the age read reads one pair per run: run it 4 times (NEW/PART = V1_P30/KKH_P30, V1_P30/KM1_P30, HB_P30/E1_P30, HB_P30/V1_P30) with a --pair
  argument; partner sha lists from box 2 BEFORE deletion are the driver's *.box2sha.txt files (list = dump files of the partner run).
  V1 runs: pull H_RQ50KV1_s*, _P30_s* again from box 2 (still there); E1 from rulefc/e1r/pull, rulefc/e1a/pull; H_RLcA_P0 from e1a/pull.
* combine: name from VK and VK-P30 (combine_headconst.name_of); M1, HE, HV words beside.
* Row 220 -> GAC_ROWS_157.md, hold 157 AFTER LEADACC's hold 156 (check the tip). Messages: coordinator local_d1b9de00-7d76-4030-8bc5-507afd36195b.

## State 2026-11-28T10:40Z (after AM1 read build)
* Reads UPDATED for AM1 (the 'READS NEED UPDATING' note above is done); tests 12 passed; smoke clean. V1 runs re-pulled and verified into pull/ and pullp30/; E1, E1_P30, H_RLcA_P0 copied in.
* Background: drive_headconst.sh (box 2, waits for LEADACC) -> follower rhacc10k/chain/after_drive_headconst.sh runs rhacc10k/chain/reads_headconst.sh on ZZDRIVE-DONE (out reads_headconst.out; logs hk/read_grid.log, hk/read_p30_<P>.log, hk/combine.log; result hk/HEADCONST10K_RESULT.json).
* Next when ZZREADS-DONE: check every rc 0 and controls_all_pass; copy DELETED-ON-BOX2 lines from drive_headconst.out into TIMES_NOTE; row 220 (K_HO, L_HO, B from heldout/HELDOUT.json; VK name + consequence; VM/HE/HV beside; four families; tier; CIs); hold 157 after LEADACC's 156; ls-remote; message the coordinator; delete pull/, pullp30/, sha/ copies after the land, logging path and size.

## State 2026-11-29T00:20Z
* drive_headconst.sh DIED silently after chunk 1 (seed 0 pulled+verified, box-2 copies deleted). Resume: rhacc10k/chain/drive_headconst_resume.sh (out drive_headconst_resume.out) runs jobs headconst_r2 / r3 (queue 4fa56efb, --skip-runs) then reads_headconst.sh. after_drive_headconst.sh is STOPPED (not used).
* If the resume dies too: check which s1/s2 runs are in pull/ and pullp30/ and which are still on box 2 (D:/tanitad/rhacc10k/runs); a run folder on box 2 without RUN_DONE.json stops the queue (OUTPUT-EXISTS-WITHOUT-DONE).

## State 2026-11-29T01:40Z
* Resume finished: chunks 2 and 3 VERIFY-OK, box-2 copies deleted (TIMES_NOTE 01:40Z); reads all rc 0, controls_all_pass. Name HEADCONST10K-SCENE-CARRIED; beside M1-CONSTANT-EXPLAINS, HB-U-LOWER, HV-U-NOT-SEPARATED. Row 220 in GAC_ROWS_157.md.
* Next: land hold 157; message the coordinator; bank the 18 new runs (pull/, pullp30/: the only copies) to HF tanitad-v8proof-fork-bank, sha256-verify, then delete local pulls and the box-2 inputs by literal path, logged.
