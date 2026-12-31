# HANDOFF ADD157 (ACTCONS-RH) reads, build agent, 2026-12-07. Card PREREG_V8F_PROOF_ADD157.md + AM1 + N1, unedited. Nothing committed, staged or pushed; no pinned file edited; new files only.

## State
* Pulled: 10 runs to C:/Users/Admin/v8proof_runs/A157_<RUN>/ (8 files each: RUN_RECORD, train.log, selfcheck, PASS, argv, summary, train_log.jsonl, train/ckpt_last.pt), sha256 equal to the pod's sha256sum; ckpt sha = RUN_RECORD. No stripped ckpt exists (term adds no parameter).
* Banked: private HF repo Sayood/tanitad-v8proof-fork-bank, prefix `actcons_rh/<RUN>/`, 80 of 80 files hub-verified (XET off); BANKED.txt = PULLED.txt per run (next_arms/pull_a157.log, ends PULL_BANK_DONE).
* Pinned-class load (V8FMiniConfig + strict load_state_dict): all 10 load DIRECTLY. Dropped cfg fields: NONE (cfg keys equal RH_s0's). Evaluated ckpt = trained ckpt. Records: C:/Users/Admin/v8proof_reads_a157/exports/<RUN>/CFG_EXPORT.json.
* RUNNING (launched 2026-12-07T04:26:52Z by `bash next_arms/run_a157_reads.sh`, pids in next_arms/a157_reads.pids: reads=49768, fam=10160; both alive at 30 s and ~3 min):
  * reads driver `anticopy/read2/ac_reads_driver_a157.py` (2 lanes, cgate floor 5500 MB, C: guard 5 GB): per run cfg check -> extract -> plain imag (A3/A4: L2 k=5 and L1 k=10) -> r1 on that arm; r3 = RH_s0 re-read. Pseudo seeds 9019..9028 (grep of every read file: unused). Log C:/Users/Admin/v8proof_reads_a157/driver.log, stdout driver_a157.out, markers state/, STOP.txt on failure, done marker A157_READS_DONE.txt. Resumable (same command: `cmd /c F:\TanitAD-scratch\v8proof\next_arms\run_reads_a157.cmd` via WMI, CreateFlags 0x08000200).
  * box 2 `anticopy/b2fam/drive_a157.sh` (job a157_q, queue box2_a157_queue.py, A157_SHA.json = 10 shas): waits BOX2_BUSY.txt absent 15 min, takes it, ships, dry-run must list 10 runs, runs chain, pulls to C:/Users/Admin/v8proof_reads_a157/fam/pull/AC_<RUN>, verifies, deletes box-2 copies. Log anticopy/b2fam/drive_a157.out (ZZA157-DONE / ZZA157-STOP). BOX2_BUSY.txt was absent at launch.
* NOT run: watcher `bash next_arms/watch_a157_reads.sh` (one EVENT: A157READS_STOP / _DEAD / _ALLDONE), the assembler on real data.

## Exact next steps
1. Run watch_a157_reads.sh in the background. On STOP/DEAD read driver.log or drive_a157.out and relaunch the same command.
2. On ALLDONE: `bash next_arms/run_assemble_a157.sh` (steps: read_acfam_a157.py families; headway_read_r2.py beside; assemble_a157.py). Output C:/Users/Admin/v8proof_reads_a157/RESULT_A157.json + VERDICT_A157.md.

## Instrument decisions (flag to coordinator)
1. Evaluated = trained ckpt; no cfg export needed (nothing dropped). 2. r1 is run on every arm's own extraction (work dir anticopy_r1); r2 (c9 zero offset, must be 0) per arm; r3 on RH_s0; no kB1/near-bin/head read (not in this card). 3. Bar 2 second clause (A3 L2 k=5 lead_gap skill not separated worse than C0): the frozen output holds per-cell intervals only, so X is separated worse when its copy-minus-imag interval lies entirely below C0's at a base. 4. Interaction: point estimates only; the card asks for an interval and the readers keep no raw rows: NOT computed. 5. Headway cells are read but sit beside; bar 3 = the family cells (card text). 6. Name suffix -L1 applies to every name except INVALID. A name is written only when no earlier check is pending. 7. Family reader: base-0 pairs FLOOR C0R0b-C0R0 and NEG-C0R1 are read on seed 0 only. Its engines are the AXC1D ones, unrun on these dumps.
## Not done
Frozen probe's own eval-141 reading (beside); read_acfam_a157.py and the headway step untested on real dumps (tests cover tables, import, --help, pin refusal); no real-data assembler run.

## Tests
`next_arms/test_assemble_a157.py`: 20 passed (2 s), run whole, `-p no:cacheprovider`, basetemp on C:. Known inputs give known names; each of bars 1-5, the name order (5 > 3 > 2 > 1/4), pending states, all run controls and r1-r3 have a deliberate regression that goes red; queue dry-run 10 runs; .cmd byte checks; bash -n; banned-word/address scan.

## Files (sha256), under F:/TanitAD-scratch/v8proof/
| file | sha256 |
|---|---|
| anticopy/b2/read/wua_a157.py | 5fb47011723e2b80e0aabeec5a086c2ecb061c6250bf1935589b795b6ac892fa |
| anticopy/read2/ac_reads_driver_a157.py | d5957662e8a682c3bfb09a3874fbd9f827d1041e3b9aaecb3c96fdc85e52f4ef |
| anticopy/read2/assemble_a157.py | 763e5fbfaa982a412c697958d47ffb434983c8ccd3aa99bf0426102eeadac140 |
| anticopy/read2/read_acfam_a157.py | b39a3b94b35a4c8bc29c4d26b4c993167938f66b430cf6f333b0c83c8df5f4ce |
| anticopy/read2/a157_cfg_export.py | 81b3574b17630fa5ac2900de7d65c958ce5fd83982a648f0e3117805046de77a |
| anticopy/b2fam/box2_a157_queue.py | e0e20902b6eb80de8916b4e2d7692e526188143c536c473c0b01d6761a733a64 |
| anticopy/b2fam/mk_a157_sha.py | 309bc5b16428e466aa17770817fbfe8a74e9fc5f3a84404b62b0438aa63c70f4 |
| anticopy/b2fam/drive_a157.sh | 1439ec4823db9d95e4615b7673461abe3af298e2fb712f436261e48e1e8f7372 |
| anticopy/b2fam/run_drive_a157.cmd | be0662ff3f5fe33071a1ce6d83941a26f0caf786e0b7fceff8ec3059810666ac |
| anticopy/b2fam/a157_q.cmd | 51e714d1d1cb743cbf4b42710f255ba20666d363722ad6691c255bcaa0290836 |
| anticopy/b2fam/A157_SHA.json | a0d9236915c438bb5f61e87ae693a8413ee521917b1b9aa0c8db80bd420fd635 |
| next_arms/pull_a157.sh | fa403eb0277ba9273e9947b00f480c46d7ad24383813b80c6567059984c4f9dc |
| next_arms/run_a157_reads.sh | c5f43bd2041f8c0c8db0711a9d9cb789ef58e615799cc455c417e3d64b1e828c |
| next_arms/run_reads_a157.cmd | c164fd3c8fb43c88b20502bee21bd0bdda51c9e9ea9e30a06ab90be97494263b |
| next_arms/watch_a157_reads.sh | 412b14b18152ce7ddf5ea0a26dd8fb29a6bb2389002d1a710fe0f2b53b329b46 |
| next_arms/run_assemble_a157.sh | 4e4241d85b082b4f02a51924791d0907ff824a5ddf822e800300cc1d29237a58 |
| next_arms/test_assemble_a157.py | 56afafaec54e1cfd66b98f9acf533a8074d8e448295a5c43e5e92dbcf56e66eb |

(The test file hash moved if edited later; the repo-tracked copy is the file on disk.) Generator helpers (gen_read_acfam_a157.py, mkcmd2_a157.py, fix157.py) sit in the coordinator's session scratchpad; not touched afterwards.

## Deletions (own temp, literal paths)
C:/Users/Admin/pytest_a157_bt (423 KB), C:/Users/Admin/pytest_a157.out (4 KB), C:/Users/Admin/cfgdiff_a157.py (4 KB). The reads driver deletes each extraction's tokgrid .npy by itself (logged in driver.log as DELETED). Box-2 copies are deleted by drive_a157.sh (log anticopy/b2fam/DELETIONS_A157.log). C: free 17.5 GB, F: 23 GB, E: 3 GB at the end. Nothing else removed; the pulled runs (87 MB each) are banked and kept for the reads.
