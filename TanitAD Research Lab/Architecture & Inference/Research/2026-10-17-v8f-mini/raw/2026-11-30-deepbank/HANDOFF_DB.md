# HANDOFF — DEEPBANK (T6 arms), MM

## 2026-11-30 ~21:00Z — PI go "Deeper bank first" (memory pi-go-deepbank.md)

**State**
- Generator tree: `C:/Users/Admin/deepbank/tree_db` = copy of `C:/Users/Admin/lever3/tree_cdb` with the kit patch applied (`deepbank/kit/apply_patch.py`); `stack/scripts/v8f_dagger_bank.py` sha256 ed65cdb3… equals `kit/tree_patch`; `diff -rq` vs tree_cdb: that one file only.
- Inputs re-hashed equal to lever 3's bank s0 provenance: join 4d3d5169…, tracks 938bc572…, UE_s0/A 2fd4b747….
- kit2 (MM + agent): `db_bank_gen.py` (bank_gen.py with tree_db, required `--ticks`, 5.0 GiB/shard; derived by `mk_db_bank_gen.py`), `db_repro.py` (k-bank-repro; `--pilot` mode by chunk composition), `db_pilot_chain.py`, `db_bank_chain.py` (wait commit 6.6 GiB → bank s0 → repro s0 → bank s1 → repro s1; done files `C:/Users/Admin/deepbank/done_db/`), `run_db_chain.cmd` + `launch_db_chain_wmi.py` (detached). Agent gate port: `db_argv.py`, `patch_db.py` → `dscale10k_check_db.py` (T6 kind; C-BANK refuses T6 unless `common.ticks == [1,2,3]`; T6↔D3K pair check), `db_chk.py`, `db_arm_run.py`, `test_db_gate.py` 10 passed, mutants red.
- kit3 (agent): `db_kreach.py` (in-process trainer `--selfcheck-only`, modes count / only3 / drop3; keeps the argv's device = cuda, so it needs the GPU lock), `test_db_kreach.py` 8 passed, mutants red. Not run on real data.
- Read port: Sonnet agent writing `deepbank/read/` (identity control: T6 := D9K dumps must reproduce lever 3's numbers).

**Blocked on memory and GPU (not mine):** another session's VDAC-TRK training (`vdt_train.py`, seed 1, 10,000 updates at ~4 s, started 20:39Z) holds the GPU lock and ~14 GB; box free commit 0.6–4 GiB. Expected end ~07:40Z 12-01.
- Pilot (`db_pilot_chain.py`, background task in the MM session) waits for free commit ≥ 3.4 GiB twice, then 20 clips × 4 shards ticks 1,2,3 → `C:/Users/Admin/deepbank/pilot/s0_t123`, then `db_repro.py --pilot` vs lever 3's bank s0 → `pilot/PILOT_REPRO.json`, status `pilot/PILOT_CHAIN.done`.

**Next, in order**
1. On PILOT_DONE: read `pilot/s0_t123/BANK_CHECK.json`, `L3_BANK_CHECK.json` (both must PASS with the `ticks` key), `PILOT_REPRO.json` (tick-1/2 rows bitwise equal in chunks of identical composition; tick-3 ok share). Write the build facts into the card and FREEZE it as `deepbank/PREREG_V8F_DEEPBANK.md` + `.sha256` (sections 4 k-reach = db_kreach count/only3/drop3; gate = dscale10k_check_db). Land kit2, kit3, the card in one hold.
2. Launch `launch_db_chain_wmi.py` (banks, ~7.5 h per seed at max-par 2; starts when free commit ≥ 6.6 GiB).
3. After both banks + repro PASS: render T6 argv (`db_argv.py render`), GPU selfcheck per arm (l3_gpu_smoke path, `--sc-dir runs/T6_sK/selfcheck`), k-reach 3 modes per seed, mint (`db_chk.py mint T6_sK`), train (`db_arm_run.py T6_sK`), then delete lever 3's banks (`C:/Users/Admin/lever3/bank/s0`, `s1`, 2.0 GB each; tick-1/2 rows are inside the T6 banks bitwise) — log in DELETIONS.
4. Rollouts + read with `deepbank/read` against D3K's dumps; names; four families; registers; land.

**Temp left by agents (not deleted on their behalf):** `deepbank/kit/tmp_basetemp`, `kit/__pycache__`, `kit2/tmp_gate_basetemp{,2,3}`, `kit2/tmp_mutant/`, `kit3/tmp_basetemp`.

## 2026-11-30 ~21:40Z — read port done (Sonnet agent), chain extended
- `deepbank/read/`: thin wrappers over lever 3's read package (db_common, db_roll, db_aged, db_read, db_names, db_read_seq, db_identity_run, db_identity_compare, snap_l3); test_db_read.py 86 passed, 3 skipped (engine tests, 12 GB guard). Identity compare machinery checked on lever 3's real files (5,173 fields exact; a sign flip goes RED). The identity READ itself and its engine mutant are NOT run (free commit 2.8-3.3 GiB; the readers need more).
- `kit2/db_bank_chain.py` now also runs, after both banks and repro: identity read (wait 12.5 GiB) → swap-pair mutant (must be RED, checked by `db_chain_checks.py mutant-red`) → whole test_db_read.py with no skip (`db_chain_checks.py pytest-noskip`). All compile; not launched (waits for the pilot and the card freeze).
- T6 read, once the checkpoints exist: `cd deepbank/read; python -I db_read_seq.py` (4 rollouts aged-first, 12 GiB gate).

## 2026-11-30 21:50Z — pilot PASS, card FROZEN, banks launched (waiting for memory)
- Pilot PASS (records `pilot_records/`): BANK_CHECK (all but the by-design partial check) and l3_bank_check accept the `ticks` key; tick-3 ok share 0.513; tick-1/2 rows bitwise equal to lever 3 in every chunk of the same composition.
- Card frozen: `PREREG_V8F_DEEPBANK.md` sha256 0441c68d (21:45Z). AM1 (execution only, sha256 29da2f1a): the driver sheds even a lone shard below 2.5 GiB free.
- VDAC-TRK s1 (another session) died of commit exhaustion at 21:37:12Z (their commit 04c6b1ed); our pilot shards and the read agent's tests ran then: likely contributors by timing. Their chains now need 14 GB free to start an arm.
- Chain launched detached 21:45Z (`launch_db_chain_wmi.py`, pids 53020/51360); it waits in `wait_commit` for 6.6 GiB free (box at ~3-4 GiB while VAGT s0 trains, started 21:41:59Z, holding the GPU lock). Watcher: `kit2/watch_db_chain.sh` (MM background task) wakes the MM at repro_s1.done or chain end.
- Landing: hold_deepbank_a built on a8113dad (card, pilot records, kit2, kit3, read port); first try refused ZZABORT-TIP-NOT-REMOTE (mirror behind: 2c5f98e2 ancestor of a8113dad), CAS fast-forwarded, re-landing. AM1 + patched db_bank_gen.py go in the next hold.
- Pilot npz (`C:/Users/Admin/deepbank/pilot/s0_t123/shard_*.npz`, small) can be deleted once the hold is verified: records are landed, the npz is re-creatable.

## 2026-12-01 06:06Z (UTC, date -u)
- bank_s0 started 02:55:20Z after 18,601 s at the commit gate. Shard 0 was SHED once (free commit 2.4 GiB < 2.5), re-queued, and restarted 05:51:52Z (gen_0.log 9,600/246,239 windows at 524 s, about 18 windows/s, so about 3.8 h per shard).
- Only one shard runs: free commit about 4.6 GiB, below the 6.5 GiB start gate for a second one. At one shard at a time seed 0 needs about 4 x 3.8 h; at two in parallel about 7.6 h (card estimate).
- Deleted this session's agent test temp (7 folders, about 87 MB), logged in DELETIONS.log. Kept: read/selfcheck, read/identity/stage (identity control needs it), read/identity/frozen (empty, chain writes it).
- Next unchanged: chain continues to repro_s0, bank_s1, repro_s1, identity steps; the watcher fires on repro_s1.done or chain end.

## 2026-12-01 07:21Z (UTC, file time) -- AM2: chunk-level resume
- Shard 0 was SHED a second time at 83,200/246,239 windows (~1.2 h lost). Chain stopped by me at 07:16Z (no shard running; cmd tree 73608 killed, no db_chain.rc written; the watcher keeps polling).
- AM2 written (`PREREG_V8F_DEEPBANK_AM2.md`, not landed yet): generator `--resume-dir/--resume-every` (tree_db sha 242f91be, before ed65cdb3; backups `C:/Users/Admin/deepbank/*.before_am2`), driver `--resume-every`, chain passes `--resume-every 100`. Patch script `kit2/patch_resume.py`; kit copy synced to `kit/tree_patch/...`.
- Control running in background: `kit2/test_resume_equiv.py` -> `C:/Users/Admin/deepbank/amtest/RESULT.json` (A straight vs B stop-at-2 + resume, mutant M must differ).
- NEXT on PASS: (1) rerun `kit/test_deepbank.py` against the new kit copy (default path unchanged); (2) relaunch the chain: `python kit2/launch_db_chain_wmi.py` (done_db is empty, bank/s0 has m2b_argv.json + gen_0.log only); (3) land AM2 + patched files with a new hold (mk_hold_deepbank_b.py pattern, hold name _c); (4) delete `C:/Users/Admin/deepbank/amtest` and the `.before_am2` backups once landed, logged.
- 07:24Z AM2 control PASS (`kit2/RESUME_EQUIV_RESULT.json`): resumed == straight on every field, mutant RED.
- `kit/test_deepbank.py` against the AM2 generator: 6 passed (`kit/green_run_am2.txt`) after two edits: the trace/mutation text now reads `..., ticks=ticks, resume=resume)`, and `gen_args` pins `--device cpu`. Without that pin the generator's `--device auto` picked the visible GPU while test_b's reference ran on cpu (4.3e-7 m off at atol 1e-9; it failed the same way on the pre-AM2 generator; the 2026-11-30 green run had the GPU hidden). Three such test runs this morning put the tiny test model on the GPU for seconds WITHOUT the shared GPU lock.
- 07:34:35Z chain relaunched with `--resume-every 100` (marker line in db_chain.out); run-1 logs banked in `run_logs/`.

## 2026-12-01 19:16Z (UTC) -- AM3: an out-of-memory shard exit is re-queued as a shed
- bank_s0: shards 0 and 1 done (738,717 / 738,798 records; K-B0 0 mismatches; K-B1 0/39 mismatch chunks each; resumed at chunk 7300 / 4700 under AM2).
- Shard 2 crashed rc 1 in AM2 `resume_load` (`ArrayMemoryError: Unable to allocate 8.00 MiB`, box at its commit limit); log banked `run_logs/bank_s0_gen_2_oom_run2.log`. The pre-AM3 driver counts that as a failure, so bank_s0 would have failed when shard 3 finished.
- AM3 (`PREREG_V8F_DEEPBANK_AM3.md`): `kit2/db_bank_gen.py` `oom_exit()` + `--oom-retries 6`: an out-of-memory exit is re-queued like a shed. Control `kit2/test_oom_exit.py` PASS (`kit2/OOM_EXIT_TEST_RESULT.txt`); a mutant that returns False goes RED. Generator unchanged (242f91be).
- 19:12Z run 2 stopped by me (cmd tree 3696; no db_chain.rc). Shard 2 had banked chunk 2700, shard 3 chunk 3700 (118,400 windows, nothing lost). Relaunched with the patched driver (marker line in db_chain.out): shards 0/1 skipped, shard 2 resumed at chunk 2700.
- Pre-AM3 backup deleted after a blob check against 73c937d4 (DELETIONS.log).
- Next unchanged: the watcher (bmyyrgpef) fires on done_db/repro_s1.done or db_chain.rc; then T6 render, selfcheck, k-reach, mint, train, read.

## 2026-12-02 14:33Z (UTC) -- both banks + k-bank-repro PASS; T6 prelaunch and train chain launched
- bank_s0 DONE 03:32:45Z, sha256 416b8733...; bank_s1 DONE 14:27:04Z, sha256 1b377293... Both: 2,955,144 records, coverage 0.807, stock BANK_CHECK PASS, L3_BANK_CHECK PASS.
- k-bank-repro PASS both seeds (`bank/sK/K_BANK_REPRO.json`): 1,970,096 tick-1/2 rows per seed compared with lever 3's bank, 0 not bitwise equal on all 12 fields; tick3_bad_j 0; tick-3 ok share 0.4649 (s0) / 0.4508 (s1).
- T6 argvs rendered + `db_argv.py verify` PASS (`C:/Users/Admin/lever3/runs/T6_sK/argv.json`).
- Detached (WMI) `kit3/run_t6_prelaunch.cmd` -> `C:/Users/Admin/deepbank/prelaunch.out`, `prelaunch/PRELAUNCH.json`, `prelaunch.rc`: GPU smoke per arm (`--sc-dir runs/T6_sK/selfcheck`), then k-reach count/only3/drop3 per seed under one GPU lock. At launch the lock was held by another session's `vdactrk-dump` (it re-takes it between dumps); the smoke waits up to 7,200 s.
- Detached `kit3/run_t6_train_chain.cmd` -> `t6_chain.out`, `done_t6/`, `t6_chain.rc`: waits for prelaunch.rc, requires PASS, mints T6_s0/T6_s1 (`db_chk.py mint`), trains T6_s0 then T6_s1 (`db_arm_run.py`, takes the lock itself).
- The bank chain (db_chain) is in `wait_commit("identity", 12.5 GiB)`; then identity, identity mutant, pytest_read.
- Watcher `kit3/watch_t6_chain.sh` (background) fires on t6_chain.rc or db_chain.rc.
- NEXT after t6_chain DONE: delete lever 3's banks (`C:/Users/Admin/lever3/bank/s0`, `s1`), logged; check identity controls; then `cd deepbank/read; python -I db_read_seq.py` (12 GiB gate; not concurrently with the identity step); four families + U, C, F; registers; land.

## 2026-12-02 18:35Z (UTC) -- T6 prelaunch run 1 BLOCKED on the GPU lock; run 2 polls every 2 s
- Run 1: T6_s0 GPU smoke PASS at 16:23:46Z (57.6 s, peak 64 MiB allocated; selfcheck declared_vs_built PASS, dagger and acc probes PASS) after ~1.9 h waiting for the lock. T6_s1's smoke waited its full 7,200 s and ended BLOCKED (rc 3) at 18:23:47Z. The lock holder was another session's `vdactrk-dump`, which releases between logs and re-takes within seconds; a 30 s poll missed the gaps. Train chain ended `ZZ T6 CHAIN FAIL ZZ prelaunch not PASS` (nothing minted or trained). Logs banked in `run_logs/t6_*run1*`, `T6_PRELAUNCH_run1.json`, `T6_s0_GPU_SMOKE.json`.
- Fix (execution only; no arm, argv, control or read change): `kit3/fastlock_run.py` runs a script with lever 3's `l3_gpulock` polling every 2 s (FASTLOCK_POLL_S). Lock file, O_EXCL create, chain marker, wait limit and release rule are unchanged; nothing on disk in lever 3's kit is edited. Test `kit3/test_fastlock.py` on a mock lock held by another job: fast gives up after 6.0 s at wait 5, the stock control after 30.0 s; a free lock is taken at once and release removes only our own (`kit3/FASTLOCK_TEST_RESULT.txt`).
- `run_t6_prelaunch.py`: smoke and k-reach take the lock through the fast poll; lock wait 43,200 s; a smoke already PASS on the same argv (selfcheck.json newer than argv.json) is reused, so T6_s0's is reused; run 1's record kept as `prelaunch/PRELAUNCH_run1.json`. `run_t6_train_chain.py`: `db_arm_run.py` runs through `fastlock_run.py`.
- 18:29:41Z run 2 launched (WMI, detached): prelaunch (pid 47272 cmd) and train chain (pid 80080 cmd). Status files of run 1 renamed `*_run1.*` in `C:/Users/Admin/deepbank/`. Watcher restarted (fires on t6_chain.rc or db_chain.rc).
- NEXT unchanged: after t6_chain DONE, delete lever 3's banks, logged; identity controls; read; four families + U, C, F; registers; land.

## 2026-12-02 18:40Z (UTC) -- run 2: both smokes PASS, k-reach only3 refused by the coverage floor; AM4; run 3 launched
- Run 2 (fast lock poll): T6_s1 GPU smoke took the lock 1 s after the dump released it (18:32:41Z; `run_logs/lockgap_2026-12-02.out`, a 0.2 s probe of the lock file) and PASSED at 18:33:43Z. k-reach T6_s0 `count` PASS (drawn by tick: 1: 23, 2: 15, 3: 7). k-reach T6_s0 `only3` refused before its selfcheck: COVERAGE 0.3091 < 0.5, because the mask leaves only tick-3 states eligible. Records in `run_logs/t6_kreach_run2/`, `T6_PRELAUNCH_run2.json`, `T6_s1_GPU_SMOKE.json`.
- AM4 (`PREREG_V8F_DEEPBANK_AM4.md`): `kit3/db_kreach.py` runs its two masked modes under a coverage floor of 0.0 in its own process (restored on exit); `count` keeps 0.5. k-reach's PASS criteria unchanged. Tests 10 passed; mutants count / mask / floor RED (`kit3/green_run_kreach_am4.txt`, `red_run_kreach_am4.txt`). Pre-AM4 files kept as `run_logs/db_kreach_pre_am4.py`, `test_db_kreach_pre_am4.py`.
- Deleted lever 3's banks `C:/Users/Admin/lever3/bank/s0` and `s1` (2.13 GB each) at 18:32Z per the go (DELETIONS.log). Neither the identity control nor the read reads them (grep of `read/`).
- 18:38:36Z run 3 launched (prelaunch + train chain, WMI detached). Both smokes reused. At launch the lock was held by another session's `vdactrk-hc40-dump`. Watcher restarted.
- NEXT unchanged: after t6_chain DONE, identity controls, read, four families + U, C, F, registers, land.

## 2026-12-02 18:46Z (UTC) -- run 3: only3 refused on the bank's constants hash; AM4 revision; run 4 launched
- Run 3: k-reach T6_s0 `count` PASS (1: 23, 2: 15, 3: 7); `only3` refused before its selfcheck: "bank matching constants sha256 8f94b3b5e35f != this tree's eff62464da6c". AM4's first form lowered `v8f_dagger.COVERAGE_MIN`, which is one of the matching constants hashed into the bank header.
- AM4 revision (appended to `PREREG_V8F_DEEPBANK_AM4.md`): the lift wraps `DaggerBank.coverage` (real fraction; blocked read against 0.0; arm floor and verdict kept as `arm_min` / `arm_blocked`); `COVERAGE_MIN` and `constants()` untouched. Tests 10 passed; mutants count / mask / floor / const RED (const = the first form). First form kept as `run_logs/db_kreach_am4_first_form.py`; run-3 records in `run_logs/t6_kreach_run3/`, `T6_PRELAUNCH_run3.json`.
- 18:44:37Z run 4 launched (both smokes reused; k-reach waits for the lock, held by another session's `vdactrk-hc40-dump`). Watcher restarted.

## 2026-12-02 18:52Z (UTC) -- the lock gap is 2.0 s; poll 0.05 s; run 5 launched
- Run 4's k-reach waited from 18:44:37Z; another session's `vdactrk-hc40-dump` re-took the lock at 18:48:55Z and our 2 s poll missed the gap. A 5 ms probe of the lock file (`run_logs/lockgap_fast_2026-12-02.out`) measured that job's release-to-retake gap: **2.0016 s** (18:50:36 -> 18:50:38). Its per-log loop writes the log's npz, loads the next log and passes a 1.5 GB commit gate between `release` and `take_lock`.
- I stopped run 4 (cmd trees 39780 and 45696; it had done no GPU work, no rc written; partial log `run_logs/t6_prelaunch_run4_stopped.out`), set `FASTLOCK_POLL_S=0.05` in `kit3/run_t6_prelaunch.cmd` and `run_t6_train_chain.cmd` (lock semantics unchanged), and relaunched at 18:50:52Z as run 5.

## 2026-12-02 19:05Z (UTC) -- run 5: prelaunch PASS; mint + training started; read driver launched
- Run 5 (0.05 s poll) took the lock at 18:53:13Z, 0.026 s after the other session's dump released it. k-reach PASS in all six runs (`run_logs/T6_PRELAUNCH_run5.json`, `run_logs/t6_kreach_run5/`): s0 count 1: 23 / 2: 15 / 3: 7, only3 3: 17 (probe coverage 0.3091, constants sha256 unchanged), drop3 1: 27 / 2: 18; s1 count 25 / 19 / 8, only3 3: 24, drop3 32 / 20. Lock released 19:02:45Z.
- 19:02:52Z the train chain read PRELAUNCH PASS and started `mint_T6_s0`; then mint_T6_s1, train_T6_s0, train_T6_s1 (`db_arm_run.py` through `fastlock_run.py`, poll 0.05 s).
- 18:56:44Z launched `kit3/run_t6_read_after.cmd` (detached): waits for t6_chain DONE + both ARM_DONE, then db_chain DONE with done_db identity / identity_mutant_red / pytest_read, then runs `read/db_read_seq.py` (cwd read, CUDA hidden) -> `C:/Users/Admin/deepbank/read_seq.out`; status `read_after.out` / `read_after.rc`.
- GOALS_AND_CLAIMS progress row appended (hold h).

## 2026-12-02 19:07Z (UTC) -- mint_T6_s0 failed on a deleted merge input; restored from its source; chain relaunched
- 19:03:30Z `mint_T6_s0` rc 1: the checker's C-MERGE re-hashes every input of `C:/Users/Admin/lever3/merged/merge_record.json`, and lever 3 had deleted its own copy `F:/TanitAD-scratch/rollhist/lever3/labels/in/corpus/v9_labels_train.npz` on 2026-11-30 (its DELETIONS.log line 73) after checking the source. Log banked `run_logs/T6_s0_gate_mint_run5_fail.log`. The read driver stopped on that chain end, as designed (`read_after_run1.*`).
- Restored the file by copy from its recorded source `F:/TanitAD-scratch/strat1/ckpt120build/labels/rec/v9_labels_train.npz`: sha256 b2efe864... and md5 83e30bd3... both equal the merge record and the pinned CORPUS_V9_MD5. Every other merge-record input exists. Logged in DELETIONS.log as a restore.
- 19:05:46Z train chain relaunched (done_t6 empty, so it starts at mint_T6_s0) and the read driver relaunched. Watcher restarted.

## 2026-12-02 19:30Z (UTC) -- mint_T6_s0 PASS (21/21); mint_T6_s1 out of memory; chain gains a memory gate + OOM retry
- 19:22:38Z `mint_T6_s0` rc 0, TOKEN-WRITTEN; every gate check True (21: C-ARGV, C-RH-PAIR, C-MERGE, C-MD5, C-STEPS, C-NCLIPS, C-CHUNK, C-TRAIN-SHA, C-DISJ, C-HOLD, C-MASK, C-JOIN-EQ, G-HYG, G-LIVE, C-BANK, G-DAGGER, C-RH-BANKGEN, G-CLOCK, G-EVAL, G-CKPT, G-SUITE; `run_logs/T6_s0_gate_checks.json`). Wall 16.9 min, mostly C-MERGE's rebuild.
- 19:28:15Z `mint_T6_s1` rc 1 inside C-MERGE's rebuild (`merge_v9`): `_ArrayMemoryError: Unable to allocate 22.0 MiB` with the shared box at its commit limit (another session's 5.3 GB suite run and 6.2 GB dump). Log `run_logs/T6_s1_gate_mint_run6_oom.log`.
- `kit3/run_t6_train_chain.py`: each step waits for two readings 60 s apart at or above its free-commit need (mint 6.0 GiB, train 8.0 GiB); a step whose log ends in a host MemoryError is retried after 600 s, at most 6 times; a CUDA out-of-memory is not retried. Detector checked on the real s1 log (True), the s0 pass log (False) and a CUDA OOM line (False). Pre-change file `run_logs/run_t6_train_chain_pre_memgate.py`.
- 19:29:06Z chain relaunched (mint_T6_s0 skipped as done; mint_T6_s1 waits for 6.0 GiB) and the read driver relaunched. Watcher restarted.

## 2026-12-02 19:40Z (UTC) -- mint_T6_s1 out of memory again (masked); gate 10 GiB, detector widened; run 8 launched
- Run 7: the 6 GiB gate opened at 19:34:06Z (11.5 GiB free), but `mint_T6_s1` died at 19:36:33Z: a host `MemoryError` inside zipfile while C-MERGE wrote the rebuilt 2.04 GB v9 union into memory, masked in the log's last line by `ValueError: I/O operation on closed file`. So the last-line OOM detector did not retry. Log `run_logs/T6_s1_gate_mint_run7_oom_masked.log`.
- `run_t6_train_chain.py`: mint gate 10.0 GiB; `host_oom(log, start)` reads only the current attempt's bytes and finds a host MemoryError anywhere in its traceback chain (not CUDA). Checked: run 6 and run 7 logs True; T6_s0 pass log and the run-5 missing-file log False; a CUDA OOM False; a later attempt with a different error False.
- 19:38:26Z run 8 launched (mint_T6_s0 skipped; mint_T6_s1 waits for 10 GiB; free 6.3) plus the read driver. Asked the v8proof coordinator to hold its next job start until the mint starts (its need+2 gates sit below 10 GiB).

## 2026-12-02 20:08Z (UTC) -- mint_T6_s1 PASS; T6_s0 training; identity control failed on inventory only; AM5; bank chain relaunched
- 19:49:26Z `mint_T6_s1` started at 12.5 GiB free (the v8proof coordinator held its jobs; the REFe MM accepted one ~17-min memgate delay); rc 0 at 19:59:36Z, TOKEN-WRITTEN, gate checks `run_logs/T6_s1_gate_checks.json`.
- 20:00:36Z `train_T6_s0` started (14.4 GiB free); lock `db_T6_s0` taken 20:01:08Z; TOKEN-OK. Agreed with the REFe MM (owner of the vdactrk dumps): lock only in the gap between their logs, reads at the 12.5 GiB gate, tell them if a training runs past ~45 min.
- The bank chain's identity control (started 19:49:25Z at 13.2 GiB) failed at compare (rc 1, 20:00:50Z): 0 numeric differences; differences only in run inventory (`runs` 4 vs 3, `n_dumps` 8/16 vs 6/12, `n_files` 8 vs 6) and `note` text, because the identity read stages D9K both in the T6 slot and as the beside arm. AM5 (`PREREG_V8F_DEEPBANK_AM5.md`): inventory = exact or lever 3's plus exactly the D9K arm (never per run), `note` skipped. On the run-1 outputs: ALL_EXACT (4,703 / 223 / 232), 6 inventory paths accepted; 1e-9 mutant rc 1; new test PASS.
- 20:06:01Z bank chain relaunched (done_db: banks and repros skipped; identity re-runs from scratch at its 12.5 GiB gate, then the swap-pair mutant, then the whole read test file no-skip). The read driver keeps waiting for both chains. Watcher restarted.

## 2026-12-02 21:16Z (UTC) -- both T6 arms trained; T6 chain DONE
- train_T6_s0: 3,000 steps, 1,277 s (D3K_s0 1,419 s); swaps 15,644 of 191,664 rows (D3K_s0 15,416); ARM_DONE. train_T6_s1: 3,000 steps, 1,150 s (D3K_s1 1,747 s); swaps 15,542 of 191,687 (D3K_s1 15,379); ARM_DONE; its chain step 38 min including the lock wait (under the REFe MM's 45-min line). `ZZ T6 CHAIN DONE ZZ` 21:14:08Z.
- Records `run_logs/t6_train/` (summary, train.log, train_log.jsonl, train_chain.log, argv, passing mint logs). ckpt_last.pt sha256 T6_s0 cf58e435..., T6_s1 61169575... (`run_logs/t6_train/CKPT_SHA256.txt`, 86,971,541 B each), on C: only: banking them off-box is a publish (PI card), not done.
- Next: bank chain identity re-run (12.5 GiB gate, 13.7 free at 21:15Z), its mutant RED, pytest no-skip; then the read driver runs `read/db_read_seq.py`. Watcher on read_after.rc.

## 2026-12-02 22:26Z (UTC) -- identity re-run killed by memory; memory retry added; both drivers relaunched
- 22:18:01Z identity started at 13.8 GiB free (gate 12.5, two readings 60 s apart). Within 103 s free commit fell to 0.02 GiB and the run's own guard (kill below 1.0 GiB) killed its aged step (`read/identity/IDENTITY_RUN_before_*.json` after the next attempt renames it). Cause: other sessions' jobs started 11 s to 3 min after it (a vdactrk dump, three TanitBot sim jobs), not a defect in the read. The bank chain stopped (`ZZ DB CHAIN FAIL ZZ identity rc=1`), and the read driver stopped on it, as designed.
- Fix (driver plumbing only, no read computation and no pass bar changed; originals `run_logs/db_bank_chain_pre_memretry.py`, `run_logs/db_read_seq_pre_memretry.py`; patcher `kit3/patch_memretry.py`): a step stopped by memory is "not yet run". `kit2/db_bank_chain.py` mem_step: identity, identity_mutant_run and pytest_read retry up to 6 times, 600 s apart, each passing the 12.5 GiB gate again; the previous IDENTITY_RUN.json is renamed first; any other failure still stops. `read/db_read_seq.py` run_mem: aged_read and frozen_read run guarded and retry the same way on a guard kill or a host OOM in their own log.
- Test `kit3/test_memretry.py`: 10/10 green (`kit3/green_run_memretry.txt`); mutants MEM_TRIES 1 and memory-check-off both RED on case 1 (`kit3/red_run_memretry_*.txt`).
- 22:24:44Z bank chain and read driver relaunched (`kit3/launch_wmi.py`). Old status files kept: `C:/Users/Admin/deepbank/db_chain_identity_memkill.rc`, `db_chain_run_to_identity_memkill.out`, `read_after_run4.*`. Watcher on read_after.rc.

## 2026-12-02 22:41Z (UTC) -- NO-GAIN branch checked blind
- Census of the card's NO-GAIN next lever (`H-ST-RECOVERYLABEL-1`) by a Sonnet agent: `next_recov/CENSUS.md` (+ `census_t6_shard.py/.json`, `census_run.log`, `labeller_V1_from_tip.py`). MM read the three load-bearing facts in source; note `next_recov/NEXT_LEVER_NOTE.md`: the T6 trainer has no label route; the offset the label recovers reaches no input in training (re-anchor, `v8f_dagger.py:564-567`; MM ruling 2026-11-22) nor at eval (`v8f_t1_eval.py:5-14, 359-360`). If the read is NO-GAIN, the first step is a CPU probe of whether the carried offset is recoverable from the model's inputs (with a shuffled control and a planted positive control); only then a recovery build (needs a go).
- Identity control still waiting for 12.5 GiB (3.8 free at 22:40Z).

## 2026-12-03 00:45Z (UTC) -- DEEPBANK READ: DEEPBANK-NO-GAIN; next lever's precondition registered and replaying
- Chain: identity control PASS 23:29Z (free 18.2 GiB after 3,600 s of waiting), swap-pair mutant RED at compare, 90 read tests with no skip; read sequence 23:39Z-00:23Z. T6_s1 aged rollout was killed by the memory guard once (0.62 GiB) and refused once (8.73 GiB); the third attempt passed (`read/READ_SEQ.json`, partial deleted and logged).
- Name `DEEPBANK-NO-GAIN` (`read/NAMES.json`): aged T6 - D3K ade_tac_m D -0.031 m [-0.187, +0.135], F 0.701; every family NOT-SEPARATED on the aged grid; fresh LATERAL MIXED (yaw rate BETTER -0.205 deg/s); age cost unchanged (+13.30 vs +13.32 m). Register rows appended (hold m).
- Next lever (card): recovery label. Its precondition is tested first: `next_recov/PREREG_OFFSET_PROBE.md` (H-ST-OFFSETOBS-1), zero training. CPU replays of the aged T6_s0/s1 runs record own and logged pre-roll tracks: `next_recov/run_replays.py` (launched 00:34Z by `run_replays.cmd`, WMI), records `next_recov/replay/REC_T6_sK.npz`, status `next_recov/run_replays.rc`. Smoke (2 clips, 18 windows): C1 exact, replay against banked max abs d dpos 1.9e-4 m.
- Then: `next_recov/offset_probe.py` on the two records, name per the prereg; land; report.

## 2026-12-03 01:22Z (UTC) -- H-ST-OFFSETOBS-1 READ: OFFSET-RECOVERABLE
- Replays: T6_s0 00:34-00:46Z, T6_s1 00:46-01:00Z, CPU, 1,271 windows each (`next_recov/run_replays.out`). Records `next_recov/replay/REC_T6_sK.npz` (3.1 MB each, F: only, re-creatable by `run_replays.cmd`).
- Probe `next_recov/offset_probe.py` -> `next_recov/RESULT_OFFSET_PROBE.json`: OFFSET-RECOVERABLE. M = e_psi R2 0.767 [0.722, 0.817]; e_y 0.480, e_x 0.890. D_15 with no fit explains 0.79 / 0.49 / 0.88. All controls PASS. Pose-only ADE 8.25 m [7.30, 9.30] (beside).
- Self-tests (`next_recov/selftest/`): the first run exposed a rounding-noise leak in exactly-equal synthetic tracks (R2 0.23 on an independent target); fixed in the synthetic (curving paths plus jitter) before the real read, recorded in Amendment 1.
- Next (prereg): port the label route (agent/v8f-rollhist-cdb-20261120 cf27dbb7..4097a89e) and pre-register recov_v1; training needs a PI go (about 2 x 0.45 GPU-h, dev box). Open sufficiency question first, cheap: do T6's frame features carry the logged motion over the window? (replace the oracle logged odometry with a frame-feature estimate, cross-fitted by clip).

## 2026-12-03 01:28Z (UTC) -- next lever: recov_v1 build started (CPU); card drafted; training needs a PI go
- Sonnet build agent (background): `tree_recov` = T6 tree + label route 97fe0a56..4097a89e + `--dagger-label recovery_v1` (the verbatim `recovery_label`, human polyline moved into the own NOW frame), tests (zero-offset identity, planted offset, reachability with an exact-zero control, mutation RED, default), kept fraction on bank s0, a DRAFT G-DVB entry. Output under `F:/TanitAD-scratch/rollhist/recov/`, note `recov/BUILD_NOTE.md`.
- Card draft `next_recov/PREREG_RECOV_V1_DRAFT.md`: T7_sK = T6_sK argv + recovery_v1; primary aged T7 - T6 tactical; names RECOV-HELPS / NO-GAIN / COST / HARMS / BLOCKED.
- On the agent's return: review the diff and tests (the MM checks the install line and the frame convention in source), freeze the card with the tree and cache sha, land, then ask the PI for the training go.
- Deleted own replay outputs (DELETIONS.log). Kept: `next_recov/replay/REC_T6_sK.npz`.

## 2026-12-03 02:05Z (UTC) -- recov_v1 built and reviewed; card frozen for design; waiting on the PI go
- Build (Sonnet agent): `F:/TanitAD-scratch/rollhist/recov/tree_recov/` (re-creatable: tree_db + the 20 files of 4097a89e + the 5 files in `recov_kit/tree_files/`, sha256 in the card). All route and recov_v1 tests pass (counts in the card); mutation RED. Kit banked: `recov_kit/` (BUILD_NOTE, DRAFT_GDVB_recov_v1.md, census, logs).
- MM review in source: the label frame is right (own frame = sample frame after the re-anchor); `swap_rows` unchanged. D1 decided: labels on ok + off-route (`RECOV_REASONS = (0, 1, 2)`).
- Card `next_recov/PREREG_RECOV_V1.md` (renamed from the draft): T7_sK = T6_sK argv + `--dagger-label recov_v1 --dagger-label-cache <cache_sK>`.
- On the PI go, the launch steps (CPU first, then GPU under the lock): (1) the recov_v1 label caches for banks s0 and s1 (trainer load path, or a standalone call of `recov_label_bank` + the cache writer), (2) the gate patch from `recov_kit/DRAFT_GDVB_recov_v1.md` (checker pins only; run all launch-gate test files after it), (3) a G-SUITE run on tree_recov, (4) mint via the lever-3 kit as T6 was minted, (5) train T7_s0 / T7_s1 3,000 steps, (6) 4 CPU rollouts + the DEEPBANK read with the pair T7 - T6.
- The tree is NOT in the repo's stack/: it is a trainer tree like tree_db. Landing it on a branch is a separate integration step; the kit holds every changed byte.

## 2026-12-03 19:55Z (UTC) -- PI go for recov_v1; AM1 written; two Sonnet agents building the T7 chain and the read
- PI go first-hand ~19:40Z: "Go" (caches, gate pins, G-SUITE on tree_recov, mint, T7_s0/T7_s1 3,000 steps, 4 CPU rollouts, read T7 - T6). Logged in memory pi-go-log.
- `next_recov/PREREG_RECOV_V1_AM1.md` (execution only): the go; flag value `recov_v1` where the card writes `recovery_v1`; caches via the trainer's own load path on CPU. Card sha256 411d792f... unchanged.
- Agent A (brief `next_recov/BRIEF_T7_LAUNCH.md`) -> `kit7/`: caches, checker kind T7, pod-side records re-made on tree_recov, tests, chain, detached launch, `kit7/HANDOFF_T7.md`.
- Agent B (brief `next_recov/BRIEF_T7_READ.md`) -> `next_recov/read7/`: the T7 - T6 read, identity + mutant controls on T6 dumps, tests, waiting driver, `read7/HANDOFF_READ7.md`.
- Box at 19:50Z: free commit 4.3 GB; GPU lock held by another session's ac156 smoke. C: 33 GB, F: 24 GB free.
- NEXT: on both hand-backs, check their controls and logs in source, land kit7 + read7 + AM1 + briefs in one hold, and watch t7_chain.rc / read7 READ_SEQ.done.
- 20:05Z `next_recov/PREREG_REPR_PROBE.md` (H-ST-OFFSETREPR-1) frozen: does the model's own state at t0 carry the carried offset (PCA-64 of the head's input, GBM OOF R2 by clip, B 2000; names REPR-CARRIES / PARTIAL / BLIND / BLOCKED on heading R2). Runs now on T6 (CPU), later on T7. Scope stated for every report: T1-kin replays logged frames, so the offset is sensed only as an odometry vs frame-motion mismatch; a positive recov_v1 or probe result is a T1-kin result (re-perception T2 is not provisioned).
- 20:50Z `next_recov/PREREG_REPR_PROBE_AM1.md`: fit per network (PCA + GBM per seed), score pooled OOF, clip bootstrap over both seeds; REPR-UNRESOLVED name; C2 column made explicit. Written before any real replay (only a 27-window smoke exists).

## 2026-12-03 20:55Z (UTC) -- T7 chain, read7 driver and repr probe all launched (detached, WMI); nothing trained yet
- kit7 (agent A; `kit7/HANDOFF_T7.md`): argv selftest 26 checks, `test_t7_gate.py` 15 pass, 4 mint mutants refused, G-EVAL (3 regression arms RED) and G-CKPT on tree_recov PASS. MM read C-T7-PINS (`dscale10k_check_t7.py:1055`) in source: bank = T6 pair's and hashes, tree pins, cache sha = selfcheck's levers sha, label recov_v1, cache READ. Chain `C:/Users/Admin/deepbank/t7_chain.out` / `t7_chain.rc` (cmd 2796); caches s0 (cmd 79688, retry 1 from 20:43Z) and s1 (cmd 76016, from 20:46Z) after host OOMs at 20:17Z. Still to run in the chain: resume smoke, G-SUITE (both trees on this box, file by file), checker mutants, GPU smokes + build check (rel 1e-6, non-bit-equal floats reported), dry mint, mint, train s0 then s1.
- Accepted as T6 had it: token commit string `TREE_RECOV@4097a89e+recov_v1` with the tree manifest sha bound (every byte is in git: 97fe0a56, 4097a89e, kit patch, recov_kit 13c42c1e); G-HYG / G-LIVE / G-CLOCK inherited, with G-DAGGER on tree_recov from the GPU selfcheck.
- read7 (agent B; `read7/HANDOFF_READ7.md`): identity + mutant controls wait for 12.5 GiB (cmd 80600); driver (cmd 67220) waits for the controls, then T7 ARM_DONE. T6 dumps reused (same box, venv, threads; package check in the driver).
- repr (agent C; `repr/HANDOFF_REPR.md`): AM1 implemented; selftests running (PIDs 79076 carries, 66088 blind); T6 replays wait for 12.5 GiB (PIDs 49168/56540). After both REPR_T6_s*.npz: run the probe command in the handoff.
- Agent A was stopped by the MM after hand-back (its own monitors would have re-woken a 394k context); all T7 jobs are WMI-detached and were checked alive after the stop.
- Temp to delete after G-SUITE: `C:/Users/Admin/deepbank/tree_base97` (agent A's copy), logged.
- 22:10Z repr selftests PASS (carries -> REPR-CARRIES M 0.634 [0.615, 0.651]; blind -> REPR-BLIND M -0.071; C1/C2/C4 pass in both). MM background task runs the real T6 probe after `ZZ REPLAYS DONE ZZ` in repr/run_repr.out (the npz records are rewritten per window, so file presence is not completion).

## 2026-12-04 ~00:55Z (MM): T6 repr probe BLOCKED on C2; T7 caches failed on memory and are relaunched; chain stopped at the mutant run
* H-ST-OFFSETREPR-1 on T6 (`next_recov/repr/RESULT_REPR_PROBE_T6.json`): BLOCKED, failing control C2 planted 0.821 < 0.90. C1 upper CI -0.106 (pass), C3 exact (pass), C4 <= 0.003 (pass). Beside, names nothing: M (e_psi R2) -0.096 [-0.280, 0.002]; e_y -0.058, e_x -0.033; both seeds on the BLIND side. Post-hoc C2 diagnosis: `repr/diag_c2.py` -> `diag_c2.json`.
* T7 caches: both FAILED at 21:21-21:22Z on host memory (s0: build_data _ArrayMemoryError, then on retry ZZDVB-REFUSEDZZ SystemError readinto; s1: _ArrayMemoryError, then rc 3221225477). Cause: the two caches, G-SUITE's 3 workers and the repr replays met at the commit limit (all MM streams). The retry detector missed both second failures (no MemoryError line). Fix: `kit7/t7_cache.py` now samples free commit during each attempt and retries a failure seen below 1.0 GiB. Relaunched ~00:50Z: s0 now (WMI pid 50252); s1 via `kit7/run_t7_cache_s1_after.cmd` (pid 64008), which waits for `t7_cache_s0.rc` or `t7_chain.rc` newer than epoch 1796345349 (`kit7/wait_any_newer.py`).
* Chain (`run_t7_chain.py`, pids 80692/37104) logged `ZZ T7 CHAIN FAIL ZZ records: t7_mutants rc=1` at 22:49Z: mutant M4 (root-basename check removed) passed every test, since each tree mutant also failed the code-file sha pins. Added `test_pins_tree_basename_isolated` (tree_recov's three files under another tree name; only the basename check refuses it). Check of green + M4: `C:/Users/Admin/deepbank/t7_m4check/m4check.py` (own temp; delete after). The chain process stays alive until its G-SUITE thread ends (320/770 files at 00:39Z), then writes `t7_chain.rc`. Relaunch after that: `python kit3/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/kit7/run_t7_chain.cmd` (done steps skip; it reruns the mutants and waits for both cache done files).
* ~01:15Z: M4 check PASS: unmutated checker 16 passed; under M4 only `test_pins_tree_basename_isolated` fails (rc 1). Chain relauncher armed: `kit7/relaunch_after_suite.py` via `run_relaunch_after_suite.cmd` (log `C:/Users/Admin/deepbank/t7_relaunch.out`): waits for `t7_chain.rc` newer than epoch 1796345349, then relaunches `run_t7_chain.cmd` only if `done_t7/suite_run.done` exists, else prints `ZZ RELAUNCH HELD ZZ`. Pending own-temp delete: `C:/Users/Admin/deepbank/t7_m4check` (1.9 MB; the rm was refused by the permission layer, not yet deleted).
* ~02:45Z: H-ST-OFFSETREPR-2 card (c8510059) + AM1 (49a0e1b5) + self-tests (all PASS after AM1) + T6 v1 BLOCKED result + diag + kit7 + read7 + 3 register rows LANDED in 2ee4e398 (ls-remote equal). Real T6 read under v2 started after the land: `repr/repr_probe_v2.py ... --out RESULT_REPR_PROBE_V2_T6.json`. T7 under v2 (after training): `repr_run.py T7_s0=<argv> T7_s1=<argv>`, then `repr_probe_v2.py --rec REPR_T7_s0.npz REPR_T7_s1.npz --keys-from ../replay/REC_T6_s0.npz ../replay/REC_T6_s1.npz --out RESULT_REPR_PROBE_V2_T7.json --arm-label T7`; the first card's repr_probe.py on T7 too, reported beside.
* ~03:05Z: H-ST-OFFSETREPR-2 on T6 = REPR-BLIND (M_L -0.024 [-0.076, +0.020], M_N -0.096; C1 <= 0.005, C2 1.000, C3 exact, C4 <= 0.003, C5 0.468), landed 8729a3cf (ls-remote equal) with its register row. Next for this stream: wake on the old chain's exit (`t7_chain.rc`) -> check `t7_relaunch.out` reads ZZ RELAUNCHED (else RELAUNCH HELD: read `t7_logs/suite_run.log`); caches s0 (labelling, ~6k rec/min) and s1 (starts on that exit). After ARM_DONE x2: the read7 driver runs itself; then repr_run on T7 + both probe cards on T7; registers; land kit7/read7/repr outputs; report with all four families.
- 2026-12-04 ~04:18Z MM: G-SUITE PASS on tree_recov (0 regressions; new 15,981 tests, 13,880 pass; the 352 fail + 98 error are present on base too; kit7/records/gsuite_t7.json). Old chain exited rc 1 (stale t7_mutants record from before the M4 fix); relauncher fired 04:14:48Z, new chain: argv_verify rc 0, t7_mutants re-running. Caches s0/s1 DONE (sha256 d0b19add.../4798d14c...). GPU lock is held by another session's l2-train (2,000 steps, started 03:27Z): the T7 smokes and training queue behind it (fastlock_run, no cap; never force). Deleted tree_base97 (466 MB) + t7_suite_tmp (DELETIONS.log). Kept t7_suite (18 MB junit, G-SUITE raw) and t7_cache_work (cache sha records). Watcher: new t7_chain.rc (mtime > 1796357802) or READ_SEQ.done. Next: on chain exit, check ARM_DONE x2 + post-train checks; read7 runs itself; then repr_run.py on T7 + both probe cards; register rows; land; report.
- 2026-12-04 ~05:55Z MM: chain run 2 stopped at buildcheck_cmp_T6_s0 (7 of 345 fields; 154 floats bit-equal): argv_sha (only --out differs, both recompute) + 6 lever records added by the route commits at their bit-for-bit defaults. PREREG_RECOV_V1_AM2 (instrument only, pre-training) admits exactly those; self-test 18 cases, 3 mutants RED, kit tests 16 pass; compare PASS. Chain relaunched 05:39Z, buildcheck_cmp rc 0. Landed 55eaa7b8 (AM2, comparator, BUILDCHECK_s0, gsuite_t7, CACHE_s0/s1, mutants run 2 + run 1 kept verbatim, 1 register row). Watcher: t7_chain.rc mtime > 1796362768 or READ_SEQ.done. Next: on chain exit check ARM_DONE x2 + post-train checks; read7 runs itself; then repr_run.py on T7 + both probe cards; land; report.
- 2026-12-04 ~08:15Z MM: chain run 3 passed both build checks (s0, s1 PASS under AM2) and stopped at dry_T7_s0: the dry mint returns rc 1 by design (no --merge-record, so C-MERGE and C-MD5 cannot pass; T6's real mint accepted union md5 9881b170 through C-MERGE), but step() let a check decide only on rc 0, so dry_ok never ran. Every other required check passed (20 of 22). Fix in kit7/run_t7_chain.py: step(ok_rc=...), the dry step passes ok_rc=(0, 1); dry_ok now also requires a checks.json written by this attempt and admits C-MERGE / C-MD5 failures only in their no-merge-record form. kit7/test_chain_dry_rc.py: 14 cases PASS on the real dry record; 4 mutants RED (M0 = the step as it was reproduces the production stop) -> kit7/MUTANTS_CHAIN_DRY_RC.txt. Relaunched 08:06Z (pid 65600 via cmd); dry_T7_s0 accepted 08:10Z. Watcher: t7_chain.rc mtime > 1796371427 or READ_SEQ.done. Next unchanged: mint x2 (10 GiB commit), train x2 (GPU lock), ARM_DONE x2 + post-train checks, read7 runs itself, repr_run + both probe cards on T7, land, report.
- 2026-12-04 ~08:35Z MM: chain fix landed 432353b6 (remote verified; the mirror's local branch was fast-forwarded f64ff1b5 -> b0efaa46 by CAS first, it lagged GitHub). Dry mints T7_s0/T7_s1 accepted (08:10Z/08:12Z); real mint T7_s0 PASS 08:19:57Z (token runs/T7_s0/gate/gate_gatetok.json); mint T7_s1 waits for 10 GiB free commit (5.6 GiB at 08:30Z, REFe L2 training). GPU: REFe L2 seed 0 holds the lock from 08:14Z, ~11 h (ESTIMATED end ~19:30Z). AGREED with the REFe MM (option a): T7 gets the slot between their seed 0 and seed 1; their gate F:/l2_run/inputs/HOLD (theirs: never create or delete under F:/l2_run) clears on runs/T7_s1/ARM_DONE, on t7_chain.rc newer than 08:16:53Z, or 4 h after their seed 0 ends. T6 arms took 34 and 38 min (MEASURED, chain log 12-02). Watcher false alarm 08:13Z: threshold taken from stat %Y (integer) of the old rc, whose float mtime is larger; re-armed at 1796371428.5.
- 2026-12-04 ~22:30Z MM: T7 CHAIN DONE 22:16:01Z (rc 0). ARM_DONE T7_s0 20:05:56Z, T7_s1 22:16:01Z; summary.json: steps 3000 done, dagger_label_replaced 13,101 / 12,779, eligibility widened 1,948,062 -> 2,027,384 / 1,922,194 -> 2,004,623 (label recov_v1). Training seconds (train_log 'sec', cumulative) T7 1,022 / 1,421 vs T6 1,277 / 1,150. read7 driver (pid 3236): controls green, reuse premise PASS (no venv change since T6's rollouts), arms_ready 22:16:50Z; now waiting for 14 GiB free commit for its pytest (11.1 GiB at 22:17Z; REFe L2 seed 1 + an l7ns4 pytest on the box). Repr probes started beside it: next_recov/repr/run_repr_t7.py (cmd run_repr_t7.cmd, log run_repr_t7.out, status REPR_T7.done): per arm waits until no read7 heavy step runs, then repr_run (12.5 GiB gate), then repr_probe_v2 (named, H-ST-OFFSETREPR-2) and repr_probe v1 (beside) with --keys-from T6's records. Its argv files repr/argv_T7_sK_aged.txt come from read7's own builder (r7_roll.py --dry; mk_t7_argv.py: 56 tokens, 6 differ from T6's banked argv, all names / out root). TODO once read7's rollouts write out/t1/I10T7_RR50E1P30_sK/argv.txt: python -I repr/mk_t7_argv.py --verify (must be token-identical). Watcher: READ_SEQ.done or repr/REPR_T7.done (any newer than 22:30Z).
- 2026-12-05 ~03:35Z MM: H-ST-OFFSETREPR-2 on T7 = REPR-BLIND (M_L -0.032 [-0.084, +0.008], M_N -0.090 [-0.283, +0.005]; all controls pass; v1 beside BLOCKED on its C2 0.818, as on T6); repr/run_repr_t7.py DONE 03:25Z (replays 1,271 windows per arm, never killed). The cell T6 BLIND + T7 CARRIES did not occur. Register row + repr outputs landed in hold x. read7: the driver had waited since 22:16Z for 14 GiB free (floor of its pytest; the tests skip below 12 GB) and its memory wait is capped at 12 h, whose TimeoutError is NOT caught (no READ_SEQ.done, only t7_read_seq.rc). Restarted 03:27Z with --wait-mem-s 172800 (run_t7_read.cmd edited; floors unchanged); old record kept as read7/READ_SEQ_run1_2026-12-03.json; the restart re-passed controls_green + reuse_premise at 03:27:02Z. Watcher: READ_SEQ.done or read7/t7_read_seq.rc newer than 03:35Z. Then: repr/mk_t7_argv.py --verify; the four families; names; outcome map; land; report.
- 2026-12-05 ~03:55Z MM: read7 run 2 got its 14 GiB at 03:40Z and STOPPED at its pytest: 3 failed, 107 passed (read7/read_seq_pytest_run2_FAIL3.log). These three tests were never run green: the dev run in HANDOFF_READ7 deselected tests, and the working files were byte-identical to the 2ee4e398 blobs. Plumbing only, no estimator, card or name touched: (1) r7_gate.wait_free re-read at once after a low SECOND reading; it now pauses gap_s, as its test states; (2) r7_gate.run_mem counted host OOM on any non-zero rc, now only on rc 1 (test: an ordinary failure is returned, never retried); (3) the step-order test indexed the whole file, where the docstring and inputs_table() name r7_roll.py / offset_replay.py / names first; it is now scoped to main(), whose order is right. read7/mutants_gate_fix.py: fixed GREEN; each fix put back goes RED; the old unscoped check fails on the unchanged driver (MUTANTS_GATE_FIX.txt). Whole file 110 passed, 0 skipped. Run 2 records kept (READ_SEQ_run2_2026-12-05.json, READ_SEQ_run2_STOP_PYTEST.done, t7_read_seq_run2.rc). Run 3 launched 03:44Z: pytest 110 passed; roll T7_s0 aged started 03:49:46Z. Watcher: READ_SEQ.done or t7_read_seq.rc newer than epoch 1796442262. TODO: repr/mk_t7_argv.py --verify once out/t1/I10T7_RR50E1P30_sK/argv.txt exist.
- 2026-12-05 ~05:50Z MM: read7 READS_DONE 05:13Z: H-ST-RECOVERYLABEL-1 = RECOV-NO-GAIN (aged tactical D +0.062 m [-0.078, +0.234], F 0.719; all four families NOT-SEPARATED aged and fresh, STRATEGIC included); argv verify PASS (read7 == repr argv, token-identical). With REPR-BLIND on T6 and T7 the outcome map points to a mismatch input (architecture, PI): next_recov/PI_CARD_AFTER_RECOV.md (options A/B/C; MM recommends B; the mismatch is a T1-kin-only signal). Zero-training next step pre-registered: next_recov/PREREG_STATEPART.md (H-ST-STATEPART-1), landed before any of its statistics; implementation delegated to a Sonnet agent (next_recov/statepart/). Register row landed.
- 2026-12-05 ~06:30Z MM: H-ST-STATEPART-1 = STATE-PART on T6 (S +6.56 m [5.62, 7.58], tactical band; all-30 +3.93 [3.27, 4.63]; controls pass; T7 beside +6.58), Sonnet agent, MM re-run bit-identical except wall_s. PI card updated (B recommended, reachable part +6.6 m). PI question open: A / B / C. NEXT (zero training, MM design): card H-ST-STATEPART-2 splitting REL into along / cross-track and against |v_own - v_logged| at t0 (dumps: cl, g, v0; REC_T6_sK own/logged tracks), pre-registered before reading. Context of this MM session is large: start the next step from this handoff.
- 2026-12-05 05:26Z (UTC, from date -u) MM: PREREG_STATEPART2.md (H-ST-STATEPART-2) landed 29687102 before any statistic; Sonnet agent running it into next_recov/statepart2/. TIME NOTE: the labels ~06:25Z / ~06:30Z / ~06:40Z written in this file, the STATEPART-1 register row, the PI card update line and the PREREG_STATEPART2 header are Berlin time (UTC+1); in UTC they read ~05:21Z / ~05:25Z. The commits d05d19a2 and 29687102 carry the authoritative times. Put this note into the STATEPART-2 register row. On the agent's report: re-run statepart2.py (must be bit-identical except wall_s), register row, land, update PI_CARD_AFTER_RECOV.md, report. PI question still open: A / B / C.
- 2026-12-05T05:28Z MM: H-ST-STATEPART-2 = ALONG-DOMINATED on T6 (along +5.90 m [5.01, 6.86], cross +1.35 [0.95, 1.83]; controls pass; speed gap at t0 explains R2 0.51 of the along excess); Sonnet agent, MM re-run bit-identical. Register row (carries the Berlin-time note) + PI card update landed. NEXT, zero training (fresh MM context recommended; this session is large): apply statepart/statepart2 to the banked ROLLHIST speed-label arms RL (speed_v1, RECLAB) and RK (kin_v1, KINLAB) vs RH on the aged P30 grid; first find whether aged P30 dumps exist for them (register rows near GOALS_AND_CLAIMS line 17883-17909 name their packages), else whether CPU rollouts of their checkpoints are possible; pre-register before reading. PI question open: A / B / C.
- 2026-12-05T05:40Z MM: census of the ROLLHIST speed-label arms (next_recov/statepart2/CENSUS_SPEEDLABEL_ARMS.md, Sonnet agent, read only; MM spot-check: the RL/RK checkpoints exist, an MM ls | head had cut the listing at 10): no RR50E1 / RR50E1P30 dump and no replay record for RH, RL, RK, RA; all 8 checkpoints are local (F:/TanitAD-scratch/rollhist/read/ckpts/<ARM>_s<k>/ckpt_last.pt); their existing dumps are form R0 (no pre-roll), which does not substitute. NEXT (fresh MM context; design is Opus work): pre-register H-ST-STATEPART-3 = does a speed label lower the aged along part? Primary RL - RH (speed_v1), beside RK - RH (kin_v1), RA - RH; instrument statepart2 unchanged; names fixed before rollouts. Then 16 CPU rollouts (RR50E1 + RR50E1P30, reader TK16, grid_p30) + 8 offset_replay records, ~5 h CPU ESTIMATED from T7 (8-10 min per rollout, ~17 min per replay), memory floors as read7. Trap to check first: each arm's checkpoint must load in ITS build (RH/RL on the cf27dbb7 line, RK on 1a8b11a1); mirror the trainer build (memory replays-must-mirror-trainer-build); RL has no stored argv.json (regenerate with raw/2026-11-22-reclab/pod/rl_argv.py and verify against the checkpoint's own args).
- 2026-12-05T06:01Z MM: census amended by its agent and MM-checked: RH's aged and fresh RR50E1(P30) dumps EXIST locally (F:/TanitAD-scratch/rollhist/lever3/read/rh_dumps/I10RH_{RR50E1P30,RR50E1}_s{0,1}, 141 ep npz each, run on box 2 2026-11-25). So RH needs only the CPU replay records (offset_replay.py on its aged argv, D:/tanitad paths remapped, ckpt F:/TanitAD-scratch/rollhist/read/ckpts/RH_s{k}); RL, RK, RA need 12 CPU rollouts (fresh + aged) plus replays. Plan for STATEPART-3 otherwise unchanged.
- 2026-12-05T06:47Z MM: PI DECISION "B" (verbatim, in chat). Recorded: EVAL_DOCTRINE.md amendment 2026-12-05 (own-pose cells added to every aged read; pose part a tier limit; levers aim at the state part), register row, PI card DECIDED line, memory pi-ruling-b-own-pose-cell. PREREG_STATEPART3.md (H-ST-STATEPART-3: RL speed_v1 vs RH on the aged along-track own-pose cell; RK, RA beside) landed before any rollout. Execution: a Sonnet agent builds an unattended CPU driver (next_recov/statepart3/) for 16 rollouts + 8 replays, smoke-tests it, launches it detached and ends; the read follows when the driver writes its done file.
- 2026-12-05T07:08Z MM: STATEPART-3 driver launched by a Sonnet agent (next_recov/statepart3/run_statepart3.py; cmd PID 4044, python 27600/75892), WAITING in the memory gate (free commit ~6.7 GiB, floor 12.5, wait cap 172800 s; another session holds the commit). MM-checked: ARGV_DIFF all_pass (only ckpt/tag/out paths/device differ from RH's box-2 argv and from read7's T7 argv), C2_BUILD all_pass (8 ckpts, 276/276 keys), C1_T6 pass (S_along 5.900737 equal). Not yet tested end to end: rollouts, replays, C3, C4, s3_engine.py (four families, beside), statepart3_read.py on real arms; the smoke could not run (l3_roll refuses < 12 GiB). Done file statepart3/STATEPART3.done, rc statepart3/statepart3_seq.rc. On wake: read STATEPART3_SEQ.json + RESULT_STATEPART3.json, re-run statepart3_read.py (bit-identical except wall), register row, land, report all four families.
- 2026-12-05T22:12Z MM: STATEPART-3 run 1 was killed from outside at 19:07:53Z while waiting in the memory gate (rc 1, empty log; no script on the box kills python by name; cause unknown). Relaunched 22:05Z (run 1 record kept: statepart3/STATEPART3_SEQ_run1_killed.json, statepart3_seq_run1.rc). At 22:05Z the weekly-limit reset woke other sessions: REFe l2_train oof (7.3 GiB) + v8proof anticopy extracts took the commit (free 1.9 GiB); the driver waits in its gate (cap 48 h). Watcher: statepart3/STATEPART3.done or statepart3_seq.rc newer than epoch 1796508760.
- 2026-12-06T06:20Z MM: H-ST-STATEPART-3 = SPEEDLABEL-NO-EFFECT (statepart3/RESULT_STATEPART3.json; D_RL along -0.041 m [-0.122, +0.033], F 0.139; C1-C4 pass; RK, RA beside also NO-EFFECT; four families NOT-SEPARATED aged and fresh; read re-run bit-identical except wall_s, check copies in statepart3/tmp/rerun_check). Register row + PI card update landed with PREREG_STATEPART4.md (H-ST-STATEPART-4: kinematic floor of the along state part from the model's own speed, LP under the human acceleration envelope; names ALONG-REACHABLE / ALONG-FORCED), before any of its statistics. NEXT: statepart4/statepart4.py (imports statepart2, unedited), run, re-run bit-identical, register row, land; then the longitudinal PI card sized by REACH. Dumps statepart3/out (RL/RK/RA rollouts) and statepart3/replay kept: STATEPART-4's beside reads RH from them.
- 2026-12-06T06:30Z MM: H-ST-STATEPART-4 = ALONG-REACHABLE (statepart4/RESULT_STATEPART4.json; REACH +5.10 m [4.40, 5.86], FLOOR 0.80 [0.45, 1.26], human envelope -2.64/+2.74 m/s^2; beta 0.946: the model keeps 95 % of its speed gap; C1-C4 pass; run 2 = run 1 in every number; MUTANTS_STATEPART4.json PASS). New card PI_CARD_LONGITUDINAL.md (L1 = speed_v1 on T6's deep bank, arms T8_s0/s1, PREREG_SPEEDDB.md landed before any T8 step; asks the PI for the GPU go). Running: a Sonnet build-check agent writes kit8/ (label identity vs RL, tick-3 coverage, reachability with zero control + mutant, t8_argv.py, G-DVB entry); CPU only, no mint. NEXT on its hand-back: MM-check kit8/BUILDCHECK_T8.md, land kit8; on the PI's go: label cache if needed, G-SUITE, mint, train T8_s0/s1 on the dev box under the lock (kit7's chain pattern), then 4 CPU rollouts + 2 replays + the read.
- 2026-12-06T06:35Z MM: T8 build check back (kit8/BUILDCHECK_T8.md, Sonnet agent; MM-checked: cf27dbb7's three file hashes a94d2b52 / 6a9d50be / 48cbec97 re-hashed equal; t8_argv.py verify --out-dir kit8 PASS and selftest PASS; test_t8_speed_v1.py re-run by the MM 5 passed). Verdicts: speed_v1 in tree_recov = RL's labeller byte for byte (2,400-record bit-identical run); tick 3 labelled 97.9 % of ok records; reachable (gradient difference 2.025, human-vs-human exactly 0.0, install-line mutant RED); no cache flag needed. Blocker named by the agent: the arm checker has no T8 kind (an argv without the label would run T6 unchanged). A second Sonnet agent now builds the T8 launch kit in kit8/ (checker kind via patch_t8.py, per-tick C5 recorder, tests + mutants, run_t8_chain.py that refuses to start without kit8/records/PI_GO_T8.json, which only the MM writes). Deleted C:/Users/Admin/deepbank/recov_cache (1.5 GB, re-creatable). Waiting on the PI's go for L1 (PI_CARD_LONGITUDINAL.md).
- 2026-12-06T06:36Z MM: PI GO, verbatim "Yes run L1." (in chat): T8_s0 + T8_s1 per PREREG_SPEEDDB.md (memory pi-go-t8-speeddb; PI_CARD_LONGITUDINAL.md DECIDED line). Launch waits for the T8 launch-kit agent's hand-back (kit8/KIT8_LAUNCH.md); then MM-check, write kit8/records/PI_GO_T8.json in the kit's format, launch run_t8_chain.py detached, arm a watcher on the ARM_DONE markers.
- 2026-12-06T07:08Z MM: T8 launch kit back (kit8/KIT8_LAUNCH.md, Sonnet agent). MM-checked: test_t8_gate.py first read 2 failed (two tests used C:/Users/Admin/t8kit_tmp, deleted by the agent: the chain's test step would have failed); fixed to pytest's tmp_path, 22 passed; test_t8_chain_dry.py PASS (incl. the real chain refusing without the go record, rc 3); go record validated by run_t8_chain.go_problems() = []. PREREG_SPEEDDB_AM1.md (C5 per tick from the trainer's own selfcheck run via t8_c5.py; training total > 0) and kit8/records/PI_GO_T8.json written. NEXT: land, then launch run_t8_chain.cmd via kit8/launch_wmi.py; watcher on C:/Users/Admin/deepbank/t8_chain.rc. After both ARM_DONE: a fresh read agent per KIT8_LAUNCH.md 'Read side' (needs a small port of statepart3's reader for arm kind T8).
- 2026-12-06T07:18Z MM: T8 chain launched 07:10Z (kit8/run_t8_chain.cmd via kit8/launch_wmi.py; log C:/Users/Admin/deepbank/t8_chain.out, rc t8_chain.rc; watcher on the rc, epoch 1796541007). T8 read built by a Sonnet agent (next_recov/speeddb/, READ_SPEEDDB.md; MM re-ran test_speeddb.py: 16 passed; names table checked against the card; C1 on T6 exact). Read driver launched 07:18Z, waiting for both T8 ARM_DONE + checkpoints (poll 60 s, cap 72 h), then 4 CPU rollouts, 2 replays, sd_engine (four families), speeddb_read.py; done file speeddb/SPEEDDB.done, rc speeddb/run_speeddb.rc. NEXT on wake: if the chain failed, diagnose from C:/Users/Admin/deepbank/t8_logs and the step log, fix, relaunch (the driver keeps waiting); if it passed, arm a watcher on speeddb/run_speeddb.rc; on the read: re-run speeddb_read.py (bit-identical except wall), register row, land, report all four families + the route read.
- 2026-12-06T07:46Z MM: the PI restarted the app and the computer (boot 07:41:25Z). It killed the T8 chain at 07:38Z, 50 s into smoke_T8_s0 (rc 1073807364; tree, argv, gate tests, T7 gate on the T8 checker and the 14 mutants had passed, done markers kept), and the waiting read driver. My smoke's GPU lock (job t8-smoke-T8_s0, pid 74128, acquired 07:37Z) stayed on disk; moved to devbox_gpu.lock.stale_t8-smoke-T8_s0_74128 (logged). Relaunched both 07:46Z: chain (skips its 6 finished steps), read driver (waiting for both ARM_DONE). Watcher on t8_chain.rc, epoch 1796543187.
- 2026-12-06T12:45Z MM: T8 chain DONE rc 0 at 12:38Z. Both arms 3,000 steps (trainer clock 1,556 s / 2,490 s), C5 PASS both (per-tick replaced > 0 in the trainer's selfcheck; training dagger_label_replaced 15,229 / 15,147). Arm records + chain logs copied to kit8/records/arms/ and kit8/records/chain/. Land hold an refused: the chain's re-run of the gate mutants rewrote kit8/MUTANTS_RESULT_T8.txt, and in that re-run M9..M14 read rc 1 with NO pytest summary (cannot tell caught from crashed); the build-time run (landed, same checker blob) has all 14 with real failure counts. Restored the tip's MUTANTS_RESULT_T8.txt on F:, banked the re-run as kit8/records/chain/MUTANTS_RESULT_T8_chain_rerun.txt, and running kit8/recheck/recheck_m9_m14.py (stdout+stderr) to settle it. Read driver: argv check all_pass at 12:39Z; rollouts wait on its 12.5 GiB free-commit gate (9.7 GiB at 12:40Z; another session's three python processes hold ~11.5 GB). Watcher on speeddb/run_speeddb.rc + SPEEDDB.done. NEXT: recheck result into the hold, rebuild hold an (mk_hold_deepbank_an.py), land; on the read: re-run speeddb_read.py, register row, land, report.
- 2026-12-06T12:50Z MM: recheck_m9_m14.py: ALL CAUGHT (green 22 passed; M9..M14 each rc 1 with 1 named failing test, matching the build-time run; kit8/recheck/RECHECK_M9_M14.json). The chain re-run's empty summaries are a capture defect of that run, not a missed mutant. Own temp t8_recheck_tmp (3,567,469 B) deleted, logged. Landing hold an.
- 2026-12-06T12:55Z MM: landed b3866549 (hold an: T8 arm records, chain logs, M9..M14 recheck, register row 'BOTH ARMS TRAINED, READ RUNNING'); TREE_OK_T8.json old-ts seconds waived in allowdrop. Watcher on speeddb/run_speeddb.rc + SPEEDDB.done is armed.
- 2026-12-06T14:20Z MM: SPEEDDB read DONE (READS_DONE 13:59Z): SPEEDDB-NO-EFFECT, D_T8 +0.0375 m [-0.0272, +0.1008], per seed +0.0529/+0.0221; C1-C5 PASS; second run of speeddb_read.py identical except wall_s (run 1 kept as RESULT_SPEEDDB_run1.json); beta T8 0.9467 vs T6 0.9462; four families all NOT-SEPARATED. Register row written (scratchpad GC_ao.md, from tip d90e6a8b). PI card sections appended (PI_CARD_LONGITUDINAL.md: result, next lever D1 vs L2, question). Train-row fit probe started by a Sonnet agent: package next_recov/trainfit/ (PREREG_TRAINFIT.md before data; RESULT_TRAINFIT.json, TRAINFIT.done, run.rc; HANDOFF.md). NEXT: land hold ao; delete speeddb/out, replay, tmp, work after the land (re-creatable from the checkpoints); on the probe: MM-check prereg timestamp vs data, controls, name, then card answer.
- 2026-12-06T14:35Z MM: landed bfe4f0c8 (hold ao: SPEEDDB read records, register row SPEEDDB-NO-EFFECT, PI card next-lever question). The mirror's branch ref lagged the remote (REFe pushed b48db9d8, d90e6a8b without moving it); CAS fast-forward 6a417543 -> d90e6a8b after an ancestor check. Demotion guard flagged 'was wrong' in the row; reworded to 'did not hold'. speeddb/out (116 MB), replay (6.1 MB), work kept until the trainfit agent hands back, then deleted (re-creatable from the T8 checkpoints). PI question open: PI_CARD_LONGITUDINAL.md 'The question' (approve the arm the probe picks).
- 2026-12-06T14:20Z MM: trainfit agent handed back. MM-checked: PREREG_TRAINFIT.md saved 14:07:20Z (sha256 c02d2d77...9b9e, file matches), first run output 14:16:53Z (T6-vs-T6 smoke); names and bars as briefed, plus BLOCKED if tick-3 kept rows < 500 per seed. Controls on the smoke: C-A exact 0.0, C-B label bit-identical + c5_t8 s0 probe reproduced 4,580/3,011/1,170, C-C mutant RED. Real run launched detached 14:17:09Z (run_trainfit.cmd; seeds in sequence, ~9 min labelling each). Watcher on trainfit/run.rc + TRAINFIT.done. NEXT on wake: read RESULT_TRAINFIT.json (verdict, by_tick.3.D_fit_speed_v1, controls), re-run the read part if it has one, register row, land (trainfit + delete its tmp/ and speeddb/out, replay, work after landing, logged), answer the card.
- 2026-12-06T14:57Z MM: trainfit DONE rc 0 (14:52:47Z): LABEL-NOT-LEARNED, tick-3 D_fit +0.283 m [+0.192, +0.368] vs E(T6) 12.48 m; controls all PASS. Register row H-ST-TRAINFIT-1 (scratchpad GC_ap.md from tip 360efc11). PREREG_DOSE.md written (T9 = T8 with --dagger-p 0.5; DOSE-* names, trainfit secondary, fresh guard); card sections appended, question 'Run D1 (T9 at p 0.5)?'. trainfit/tmp (1,849,685,245 B) deleted, logged. Sonnet agent building kit9/ (checker kind T9, chain refusing without kit9/records/PI_GO_T9.json) and next_recov/dose/ (read port); CPU only, no launch. speeddb/out, replay, work kept until that agent hands back. NEXT: on its hand-back MM-check tests/mutants, land kit9 + dose; on a PI go write PI_GO_T9.json and launch kit9/run_t9_chain.cmd + the dose read driver.
- 2026-12-06T15:00Z MM: PI go for D1, verbatim 'Yes, run D1' (card DECIDED line appended; memory pi-go-t9-dose). PI_GO_T9.json is written only after the kit9 agent hands back (its dry test checks the refusal without it).
- 2026-12-06T15:37Z MM: kit9 + dose port back (Sonnet agent). MM re-runs: test_t9_gate.py 25 passed, test_dose.py 23 passed; argv diff exactly tokens 7 (--out) and 47 (--dagger-p 0.1 -> 0.5); 21/21 mutants RED (summaries + stderr recorded). PI_GO_T9.json written (go_problems [] ), chain launched 15:33:18Z (kit9/run_t9_chain.cmd; log C:/Users/Admin/deepbank/t9_chain.out, rc t9_chain.rc; done markers done_t9/), read driver launched (next_recov/dose/run_dose.cmd; waits for both ARM_DONE). Watcher on t9_chain.rc + dose/run_dose.rc, epoch 1796571198. Landed b17bf21c (kit9, dose port, go record, build-time TREE_OK/MUTANTS under kit9/records/build/, register row H-ST-DOSE-1). Deleted speeddb out/replay/work/tmp (126.5 MB), logged. NEXT on wake: chain FAIL -> diagnose from t9_logs, fix, relaunch; chain PASS -> check ARM_DONE, C5 + share >= 0.30, copy arm records to kit9/records/arms, land (chain-rewritten TREE_OK_T9/MUTANTS as records/chain copies), re-arm on dose/run_dose.rc; on the read: re-run dose_read.py (identical except wall), register row, land, report four families + route read + fresh guard + trainfit secondary.
- 2026-12-06T18:05Z MM: T9 chain DONE rc 0 (17:58:17Z; ZZ T9 CHAIN DONE ZZ). Both arms ARM_DONE, 3,000 steps; dose share dagger_label_replaced/dagger_rows s0 74,878/191,664 = 0.3907, s1 75,554/191,687 = 0.3942 (bar 0.30); C5 per tick > 0 in both selfchecks (probe replaced s0 4,580/3,011/1,170, s1 5,178/3,025/1,758). Chain re-run of the mutants: 21/21 RED, control green. Records banked to kit9/records/arms/T9_sK and kit9/records/chain/ (chain-rewritten TREE_OK/MUTANTS as *_chain_run copies); ckpt sha256 in kit9/records/arms/CKPT_SHA256.txt (s0 a9ed140d..., s1 33b73a2d..., on C: only, off-box banking = publish card). Read driver picked up both arms 17:59:20Z (dose_roll --diff first). NEXT: watcher on next_recov/dose/run_dose.rc; on the read: re-run dose_read.py (identical except wall), register row H-ST-DOSE-1, land, report four families + route read + fresh guard + trainfit secondary; apply PREREG_DOSE meaning table.
- 2026-12-06T18:12Z MM: landed a67e229a (hold ar: T9 arm + chain records, ckpt sha256s, handoff); remote verified. Watcher on next_recov/dose/run_dose.rc (epoch 1796580075). Read at 18:00:25Z: rollout T9_s0 aged. Side stream (read-only, Sonnet): L2 attach-point survey -> next_recov/l2/L2_SURVEY.md (what --speed-train supervises, where ego speed enters the planner, sitclf paths, minimum build options, reachability plan). Prep only: L2 itself needs its own PI card.
- 2026-12-06T18:10Z MM (times above: the 18:12Z line was written at ~18:05Z): L2 survey back (next_recov/l2/L2_SURVEY.md, Sonnet, read-only). MM-checked in source: --level-head/--w-level default off/0.0 with G-DVB entries (v8f_mini_train.py:200-205, 1511-1525); plan = upsample_prior(p30) + res, p30 = frozen P10 prior on the model's own p10f (v8f_mini.py:990-995), head_o zero-init (:844), res_scale_m 2.0, nb 12. Register: the level head was trained and read 2026-11-05 (H-LEVELHEAD-1/2): O-INSENSITIVE (l2/MM_NOTE.md). New pre-registration PREREG_PRIORSPLIT.md (sha256 e637f496..., 18:06:30Z, before any prior output): G = beta_prior - beta_plan on T6 aged; names PRIOR-NOT-OWN / PRIOR-BOUND / RESIDUAL-CORRECTS / UNRESOLVED / BLOCKED. Instrument build by a Sonnet agent in next_recov/priorsplit/ (driver waits for dose/run_dose.rc, then runs). NEXT: on its hand-back MM-check tests/C2; on the dose read as planned.
- 2026-12-06T18:40Z MM: PRIORSPLIT build agent back (stopped after hand-back: its driver is detached). MM checks: test_priorsplit.py 16 passed, 2 skipped (they need the deleted dev scratch; DEV_RERUN_CHECK.json carries C2 0.0, C3 1.85e-6, C4 0.0 on 64 T6_s0 windows); name order and bars match the prereg; without the re-roll controls the name is BLOCKED. The agent ran a development read of the primary on banked dumps (beta_prior 0.9538 [0.837, 1.048], G +0.0076 [0.0018, 0.0128] -> UNRESOLVED) and a tick-0-only print (plan 0.9785, prior 1.0014, O-only 1.0546) before the object was fixed. PREREG_PRIORSPLIT_AM1.md records the object (tick-by-tick prior, as C1 pins cl) and discloses both reads; bars unchanged. Driver run_priorsplit.py (cmd 16072) waits for dose/run_dose.rc, then re-rolls T6 s0+s1 (and T9 if dumps exist). NEXT: on run_dose.rc: dose read steps, then arm a watcher on priorsplit/run_priorsplit.rc.
- note (date -u): the MM lines stamped 18:10Z and 18:40Z above were written at about 18:06Z and 18:28Z; stamps from here on come from date -u.
- 2026-12-06T18:28:44Z MM: the dose read is waiting on its 12.5 GiB start gate (free commit 5.9 GiB; held mostly by other sessions' jobs: a G-SUITE-PINNED check under F:/ntgate and two simscale ss_label shards; not touched). Stopped my own idle PRIORSPLIT driver (cmd 16072, python 49120; it held 1.5 GB while polling; no rc written). NEXT: when dose/run_dose.rc appears, launch priorsplit with kit7/launch_wmi.py next_recov/priorsplit/run_priorsplit.cmd and arm a watcher on priorsplit/run_priorsplit.rc.
- 2026-12-06T18:31:10Z MM: landed 928a1c75 (hold as: PRIORSPLIT prereg + AM1 + instrument, L2 survey + MM note, register row H-ST-PRIORSPLIT-1 PRE-REGISTERED, T9 aged roll logs); remote verified.
- 2026-12-06T19:23:19Z MM: D1 read run 1 STOPPED at roll T9_s0 fresh (19:10:05Z, rc 1): OSError Errno 28 while saving the rule log, F: at 0 B (another session's pinned suite under F:/ntgate; F: back to 18.5 GB by 19:21Z; not touched). Run-1 records kept as dose/*_run1.* (DOSE_run1_STOP_ROLL.done, DOSE_SEQ_run1.json, run_dose_run1.out/.rc, roll_T9_s0_fresh_run1.log + _t1.log). Partial deleted (logged). dose/out moved to C:/Users/Admin/deepbank/dose_c/out (310 files sha256-verified) and junctioned; dose/replay, dose/tmp, priorsplit/rerun, priorsplit/tmp junctioned to C:/Users/Admin/deepbank/{dose_c,ps_c}/. Driver relaunched 19:22Z (cmd 23544); both aged rollouts skip on T1_DONE. Watcher on run_dose.rc (epoch 1796584973). PRIORSPLIT driver NOT running: launch kit7/launch_wmi.py next_recov/priorsplit/run_priorsplit.cmd after the read (its idle driver holds 1.5 GB against the read's 12.5 GiB gate).

## 2026-12-07T19:27Z MM (date -u)
* D1 read (run 2, driver pid 23544/35268/47348, start 2026-12-06T19:22:52Z): both fresh rollouts PASS (T9_s0 445.1 s, T9_s1 470.0 s after one memory-guard refusal). Since 19:55Z Dec 6 it waits at the memory gate before replay_T9_s0 (needs 12.5 GiB free commit, two reads 60 s apart; gives up 48 h after the wait began, ~19:55Z Dec 8, and writes run_dose.rc).
* MEASURED 19:30Z Dec 7: commit limit 58.1 GB, free 3.5 GB; process commit 43 GB = chrome 10.7 (56 procs), claude 7.1 (18), language_server 6.6 (52) + Antigravity 5.6 (121) = 12.2, python 1.4 (my driver 0.76; the rest colab-mcp). Nothing else of mine runs. Pagefile 26.9 GB allocated, C: 7.3 GB free, so it cannot grow far. Asked the PI to close Antigravity / Chrome tabs.
* Watcher 1 (24 h cap) timed out rc 3 at 19:23:01Z Dec 7; watcher 2 armed on dose/run_dose.rc.
* Disk: C: 7.3 GB, E: 3.0 GB, F: 9.5 GB. My own E: items (mm/land deepbank_*, msgs, holds) total ~0.1 GB, so a sweep there cannot lift E: over 5 GB; the rest is other streams' (x2pod, seq, a1x...). Not touched.
* Unblocked work started: Sonnet read-only survey -> next_recov/l2/L2_PRIOR_PATH_SURVEY.md (options: target speed into the frozen prior's p10f speed input, or a vision-only along-gain residual after the prior; reachability plans). For the L2 card after D1 + PRIORSPLIT.
* Next: on run_dose.rc -> handle per the 19:22Z entry (re-run dose_read.py, register row H-ST-DOSE-1, land, report); then launch PRIORSPLIT (kit7/launch_wmi.py next_recov/priorsplit/run_priorsplit.cmd) and watch priorsplit/run_priorsplit.rc.

## 2026-12-07T21:28Z MM (date -u)
* PI closed apps (reply "Closed some apps"); free commit 8.65 GiB at 21:26Z, still under the driver's 12.5 default.
* The 12.5 GiB start gate is the driver default (run_dose.py:50), not in PREREG_DOSE.md (grep 12.5/GiB/memory: 0 hits). Run 2 stopped by literal PID (cmd 23544 first, then python 47348; 35268 was already gone), no rc written; its record kept as dose/DOSE_SEQ_run2.json.
* Run 3 launched 21:26:48Z via kit7/launch_wmi.py dose/run_dose_g8.cmd = run_dose.cmd + `--start-gib 8.0` (the programme's 8 GB CPU-job floor; kill guard 1.0 GiB unchanged). argv_diff started 21:27:48Z at 9.49 GiB. Rollouts skip by T1_DONE; replays next.
* Watcher bcdg1xw1t (armed 19:24Z Dec 7) still waits on dose/run_dose.rc.

## 2026-12-08T00:54Z MM (date -u)
* D1 READ DONE (run 3, rc file "RC 1" = the trainfit step only): primary **DOSE-NO-EFFECT**. Controls C1-C5 pass. D_T9 -0.542 m [-0.828, -0.285], per seed -0.547 / -0.536; S_along T6 5.90 -> T9 5.36 m; beta 0.946 -> 0.931. `next_recov/dose/RESULT_DOSE.json`; MM re-run of dose_read.py identical except wall_s (run-3 copy RESULT_DOSE_run3.json, BESIDE_FAMILIES_run3.json).
* Fresh guard WORSE-CELLS-LISTED: speed_mae +0.063 m/s, along_mae +0.200 m, ade_tac +0.264 m (all separated worse beyond the T6 seed floor). Fresh families: LONG MIXED, LAT MIXED, TAC WORSE, STRAT NOT-SEPARATED.
* Trainfit secondary: STOP_MEMORY_6X (each attempt started >= 8 GiB, killed at < 1.0 GiB after 5-17 min, so it holds ~7 GB+). Chain `dose/run_trainfit_after.cmd` (pid cmd 26464) waits for priorsplit/run_priorsplit.rc, then runs trainfit_t9.py with the same command at a 12 GiB start gate and dose_trainfit_read.py; records dose/trainfit_after.json, rc dose/run_trainfit_after.rc.
* PRIORSPLIT launched 00:51:53Z (cmd 64556); waits at its 8 GiB gate (5.8 GiB free at 00:53Z).
* Register: H-ST-DOSE-1 -> DOSE-NO-EFFECT with numbers; H-ST-PRIORSPLIT-1 launched note. Hold at (from tip b4dcd42c).
* Next: on run_priorsplit.rc -> check C1-C5, name, consistency with the disclosed dev read, register row, land; then the L2 card (option B: vision-only along-gain residual after the prior; l2/MM_NOTE.md). On run_trainfit_after.rc -> register the secondary name, land.

## 2026-12-08T01:17Z MM (date -u)
* Landed 6c5e21eb (hold at): D1 result + register H-ST-DOSE-1 DOSE-NO-EFFECT; ls-remote verified.
* L2 probe (PREREG_L2_PROBE.md sha 8a032a66, frozen 00:57:31Z): **VISION-CARRIES** as named. dR2 0.308 [0.202, 0.409] for the 6 s logged speed change from h (O's read) over own kinematics (R2 kin 0.018 / 0.013 -> 0.315 / 0.333). Controls pass; re-run identical. SCOPE: h includes nav (route from the ego's future path on PhysicalAI), limit, and T's code (lat/lon decision softmaxes; T6 o-interface full), so the source is not shown to be vision. Register row H-ST-L2PROBE-1 (scratchpad GC_au.md from tip 6c5e21eb).
* Attribution (PREREG_L2_ATTR.md sha 15bcdd3f, frozen 01:05:05Z): attr_replay.py = repr_replay.py + a read_o pre-hook (cond tokens, scene mean); attr_probe.py; self-test PASS both ways (nav plant -> SCENE-BLIND with nav lo 0.95; scene plant -> SCENE-CARRIES). Chain l2/attr_run.cmd launched 01:17Z: waits for priorsplit rc, smoke (3 clips, check vs banked feat) -> T6_s0/T6_s1 dumps at 12 GiB -> attr_probe.py -> RESULT_L2_ATTR.json; rc l2/attr_run.rc. Heavy outputs on C:/Users/Admin/deepbank/l2_c.
* Trainfit chain relaunched 01:17Z (old driver killed by literal PID, no rc written): now waits for priorsplit rc AND l2/attr_run.rc, then 12 GiB gate.
* Order on the box: PRIORSPLIT (running, T6_s0 re-roll) -> attribution -> trainfit.
* Next: on priorsplit rc: check C1-C5, name, dev-read consistency, register, land. On attr rc: name + beside per block, register, land; then write the L2 card (option B source per the committed meaning). On trainfit rc: secondary name, register, land.

## 2026-12-08T01:21Z MM (date -u)
* PRIORSPLIT READ: **UNRESOLVED**, controls C1-C5 pass; MM re-read identical (REREAD_CHECK.json). beta_prior 0.954 [0.837, 1.048] (PRIOR-BOUND needs lower >= 0.85), G +0.0076 [0.0018, 0.0128] (RESIDUAL-CORRECTS excluded). Beside: G_O -0.0011 [-0.0039, 0.0013], all of G is the lead rule's. Equals the disclosed AM1 dev read.
* run_priorsplit.rc "RC 1" / PRIORSPLIT.done FAILED = its step-5 scratch delete refused the junction (OSError rmtree on a symbolic link) after RESULT was written. MM deleted C:/Users/Admin/deepbank/ps_c/rerun/T6_s0, T6_s1 (24,244,643 + 24,244,654 B) by literal path, logged in priorsplit/DELETIONS.log; junctions priorsplit/rerun, priorsplit/tmp and C:/Users/Admin/deepbank/ps_c removed (rmdir, empty).
* Lesson (traps class): Python 3.12 shutil.rmtree refuses a junction, and os.path.islink() is False on one; a junction I add under a driver that deletes its own scratch breaks that step. Check a driver's delete step before junctioning its folder.
* Register: H-ST-PRIORSPLIT-1 result (reg_tmp/GC_av.md from tip 9a7863de). Hold av.
* Running: l2/attr_run (smoke next), then trainfit.

## 2026-12-08T07:34Z MM (date -u)
* Landed av = 1d0c7edb (PRIORSPLIT). Attribution chain l2/attr_run.rc "RC 0" 07:28Z; T6_s0 attempt 1 was killed by the 1.0 GiB guard at 512 windows (min 0.59 GiB), attempt 2 complete; the dumps waited 5.5 h at the 12 GiB gate overnight.
* L2 ATTR READ: **UNRESOLVED**. dR2_scene -0.033 [-0.105, 0.038]; controls C1-C4 pass. Beside: lim +0.093 [0.026, 0.151], ck +0.136, code +0.142, nav +0.073 [-0.001, 0.145], all +0.228; leave-one-out unique share: lim +0.057 [0.024, 0.088] only; dropping the scene mean improves the fit by 0.068.
* Source check (MM): lim = per-clip speed band from speed_union.jsonl (v_hi_ms = the ego's own max speed ahead, containing-window bucket; build_refcv6_speed_max_window.py); the PI kept it as an input 2026-10-27 (D-R9-SPEED-INPUT) with camera-blind and ego-only-floor controls binding. nav = route from the ego's future path. ck, code computed from both.
* Committed meaning: option B reads h. Card next_recov/PI_CARD_L2.md: B-h, 4 arms (B on / head off x 2 seeds, 3,000 steps from T6), plus camera-blind and band-blind zero-training reads; ~1.5 dev-box GPU-h. OPEN, needs the PI (architecture change).
* Register H-ST-L2ATTR-1 (reg_tmp/GC_aw.md from tip e562fdde). Hold aw.
* Running: dose/run_trainfit_after (waits at its 12 GiB gate; free commit 11.9 GiB at 07:29Z).
* Next: on trainfit rc: secondary name, register in H-ST-DOSE-1, land. On the PI's L2 answer: prereg + build per the card. Clean-up after trainfit: dose_c scratch + junctions, C:/Users/Admin/deepbank/l2_c, reg_tmp GC_a*.md and PIQ_aw_tip.md.

## 2026-12-08T07:54Z MM (date -u)
* Landed aw = f8174bab (L2 attribution UNRESOLVED + PI_CARD_L2.md + H-ST-L2ATTR-1). Card OPEN: B-h (head on h) vs B-v (scene only), 4 arms, ~1.5 dev-box GPU-h.
* Trainfit chain: the 12 GiB start gate held at 11.8 GiB free; MM killed its own waiting driver (cmd 64292, python 39236/58660, no child running, no rc written), lowered START_GIB to 11.0 (comment in run_trainfit_after.py), run-1 record trainfit_after_run1.json, relaunched 07:36Z. trainfit 860 s, min free 2.61 GiB; rc RC 0, TRAINFIT_DONE.
* TRAINFIT SECONDARY: **UNRESOLVED**. D_fit -2.549 m [-2.793, -2.314] tick 3 vs E(T6) 12.478 (LEARNED <= -3.12; NOT-LEARNED CI inside +-1.25). Ticks 1/2: -1.836 / -2.220. T8 at p 0.1 gave +0.283. Naming re-run identical. Meaning table: every row -> L2. Register H-ST-DOSE-1 (reg_tmp/GC_ax.md from tip 3ef9b2a9). Hold ax.
* Deleted (logged in DELETIONS.log): reg_tmp GC_a{v,w}*.md + PIQ_aw_tip.md; land/deepbank_{h,i,j} register copies (git blobs present).
* Next: after ax lands, delete D1 scratch (dose trainfit/tmp 1.8 GB label cache; C:/Users/Admin/deepbank/dose_c, l2_c) by literal path. Then wait for the PI's L2 answer; on yes: PREREG_L2_B + build + reachability + gate.

## 2026-12-08T07:57Z MM (date -u)
* Landed ax = c030884d (D1 trainfit UNRESOLVED, H-ST-DOSE-1). D1 complete. Deleted D1/L2-attr scratch (~2.06 GB, DELETIONS.log).
* Drafted next_recov/l2/PREREG_L2_B_DRAFT.md (NOT frozen, not landed): arms L2B/L2C x 2 seeds from T6, names B-LOWERS/NO-EFFECT/RAISES, camera-blind + band-blind reads, reachability R1-R6. Freeze after the PI answers PI_CARD_L2.md (B-h or B-v); fix the argv of record from source at freeze.

## 2026-12-08T11:27Z MM (date -u)
* PI go 2026-12-08 ~11:10Z "Yes build L2" (B-h). Fixed from source: T6 = UE + 3,000 steps, so L2B_sK = T6_sK argv + --out + "--along-head on"; control T6 (2 arms, ~0.75 GPU-h).
* PREREG_L2_B.md frozen 11:23:25Z sha 6244b05c; AM1 11:25:36Z sha 0563778e (T6's banked rollouts already use --limit causal + --nav deadreckon, so band-blind = --limit off; camera-frozen = --scene frozen).
* Built tree F:/TanitAD-scratch/rollhist/deepbank/tree_l2b = tree_recov + kit10/patch_l2b.py (model 976803ae, trainer 1a815f22, new test). --check PASS. test_v8f_along_head.py 13 passed (R1-R5, end to end through main).
* Neighbour tests: first run hit C: full (my basetemps 2.2 GB, C: at 35 MB) -> 51 badbit errors; deleted my temps (logged), re-running with temp on F:.
* Briefs written: kit10/BRIEF_KIT10.md (launch kit + G-SUITE/G-EVAL/G-CKPT on tree_l2b), next_recov/l2b/BRIEF_READ_L2B.md (read port). Next: spawn both (Sonnet) once the neighbour re-run shows no regression.

## 2026-12-08T11:37Z MM (date -u)
* Landed ay = 57427b1b (PREREG_L2_B + AM1 + shas, draft, patch_l2b.py, test_v8f_along_head.py, the two briefs, neighbour logs, H-ST-L2B-1 PRE-REGISTERED); ls-remote verified. Land files now on F:/TanitAD-scratch/mm_land_db (E: is at 0 B free, not this session's data).
* Neighbour re-run with temp on F:: 151 passed, 0 failed (the 52 first-run errors were C: full from my basetemps).
* Running (Sonnet agents, background): kit10 launch kit (G-SUITE detached on both trees on F:, tree identity, G-EVAL/G-CKPT on tree_l2b, argv, checker kind L2B, arm runner, chain, tests, mutants); next_recov/l2b read port (read tree with the along head, rollouts + blind rollouts, read, controls, tests).
* Next: on the kit hand-back: check its records, then write kit10/records/PI_GO_L2B.json (MM only) and launch run_l2b_chain.cmd. On the read hand-back: check, then launch run_l2b_read.cmd (C1 + T6 blind rollouts first). Land each as a hold (mk_hold builder on F:).

## 2026-12-08T12:03Z MM (date -u)
* Read port built (next_recov/l2b, agent): 31 tests pass, ARGV_DIFF 13/13, C1 comparator 64/64 equal on T6_s0's banked dump vs itself, read_tree_l2b built (only v8f_mini.py differs, READ_TREE_L2B.json pass). Its 23 mutants run detached (mutants_run.rc pending).
* AM2 frozen 12:01:32Z sha 83e8ddc2: C1 bar = eid exact, float arrays exact or max|diff| <= 1e-3 (batching noise); six read-port decisions recorded. TODO after mutants_run.rc: edit l2b_read.c1_compare to that bar, add AM2 sha to P0 (PREREG dict), update test_l2b_read C1 test (1e-9 passes, +0.01 fails, eid change fails), re-run tests + mutants.
* Kit10 built (agent): 22 gate tests, 30/30 mutants RED, dry mint green, chain dry 29/29. Pending detached: G-SUITE (l2b_suite.out, ~13:00-13:30Z), records rest (records_resume.log). Then kit10/HANDOFF_KIT10.md for compare + assemble.
* Kit hyg: inherited UE hyg asserts 7,214,495 params, false for L2B (+262,657 ALONG = 7,477,152). Sonnet agent adding a MEASURED G-HYG clause in C-L2B-PINS (BRIEF_KIT10_HYG.md).
* Next: G-SUITE compare + records gate -> PI_GO_L2B.json (MM) -> launch run_l2b_chain.cmd; read driver launch after C1 edit. Land kit10 + l2b as a hold.

## 2026-12-08T12:23Z MM (date -u)
* Kit hyg clause landed in kit10 (agent): l2b_hyg_problems in C-L2B-PINS (params = T6's six groups + ALONG 262,657; n_trainable 7,477,152); checker sha 966768cd; mutants 32/32 RED; gate tests 22 pass.
* G-EVAL / G-CKPT records PASS on tree_l2b (manifest c81acc5a). G-SUITE at 140/771 (l2b_suite.out); waiter kit10/wait_compare_l2b.py (detached) runs compare after l2b_suite.rc = RC 0 -> records/gsuite_l2b.json.
* PI_GO_L2B.json written by MM (granted 2026-12-08T11:10:00Z); chain launched 12:22:27Z (log C:/Users/Admin/deepbank/l2b_chain.out, rc l2b_chain.rc). It waits at records_gate (<= 12 h) before the GPU smoke.
* C: fell to ~777 MB (not this session's writes as far as found; stable). Check C: before training writes (~84 MB per arm).
* Pending MM: C1 tolerance edit in next_recov/l2b (after its mutants_run.rc), add AM2 sha to P0; then land kit10 + l2b + AM2 as a hold; launch run_l2b_read.cmd.

## 2026-12-08T13:17Z MM (date -u)
* C: drain found: three ~250 MB task outputs of looping empty-stdin python REPLs (one MM, two agents) in this session's Temp\claude tasks folder; deleted (logged); C: 1.4 GB.
* AM2 applied in next_recov/l2b (C1_TOL 1e-3, eid exact, AM2 sha in P0): test_l2b_read 31 passed; M9 replaced, RED; full 23-mutant record kept + AM2 note.
* Landed az = a0bdd399 (kit10, next_recov/l2b, AM2); ls-remote verified. .before_am2 backups deleted (logged).
* Detached now: G-SUITE (480/771 at 13:13Z) -> kit10/wait_compare_l2b.py runs compare -> records/gsuite_l2b.json; chain l2b (12:22Z) waits at records_gate, then smoke/dry/mint/train x 2; next_recov/l2b/wait_launch_read.py starts run_l2b_read.cmd only after l2b_chain.rc = RC 0 and both ARM_DONE.
* Next MM: on the chain reaching the smoke, check C: (>= 0.5 GB) and the smoke selfcheck numbers; after ARM_DONE x2 update H-ST-L2B-1 (arms trained) and land; after the read: name, register, land, report.

## 2026-12-08T14:35:08Z MM (date -u)
* G-SUITE PASS (records/gsuite_l2b.json, 0 regressions; base 15,981 / new 15,994 tests). Records gate rc 0 at 14:31:57Z.
* smoke_L2B_s0 rc 0 (14:34Z): along_head_probe pass (identity 0.0, 1 m/s -> 6.0 m at 6 s, y/p10/prior 0.0, last-layer grad 2.35, controls 0.0); G-LIVE pass, 256 tensors (T6 252) none dead; n_params_trainable 7,477,152.
* Deleted own temp (logged): l2b_records_work (176 MB), l2b_kit_tmp (10.5 MB), l2b_suite_tmp. Keep l2b_suite/ junit and tree_recov_f until the next hold banks the gsuite record.
* Wrote next_recov/PI_CARD_L2B_NEXT.md: pre-approval of the committed next arm per read name (B-v / B-a / third seed), asked in chat.
* Next: waiter on chain reaching train_L2B_s0; then ARM_DONE x2 -> register H-ST-L2B-1 (arms trained) + land gsuite record + card; read auto-starts.

## 2026-12-08T16:18:19Z MM (date -u)
* Chain L2B DONE rc 0 (15:36:10Z): smokes PASS (kit10/records/smoke_L2B_s*.json), tokens minted, L2B_s0/s1 trained 3,000 steps (838 s each), ARM_DONE x2. along_trained_l2b.json PASS (last layer non-zero, 256/256 opt state; T6 control none).
* Read started 15:36:49Z; C1 FAILED as registered (cl 3.763e-3 > 1e-3, 53/64 exact) -> STOP_C1_FAILED (markers kept as *.c1failed). Diagnosis C1B_DIAG.json: orig tree == l2b tree bit for bit on 64 windows, deterministic, same miss vs banked -> subset batching.
* PREREG_L2_B_AM3 frozen 15:55:57Z sha c04f0ecc (before C1-full result, before any L2B rollout): C1-full gates. C1-full PASS bit for bit (1,271/1,271). Port edited (C1 reported, C1_full gating): 33 tests pass, M24/M25 RED. Read relaunched 16:12:30Z (WMI pid 41484); past its gate, T6 blind rollouts running.
* Two accidental stdin python REPLs this hour (285 MB and 26 B outputs, killed, deleted/logged); memory note extended.
* Pending PI: PI_CARD_L2B_NEXT (pre-approve the committed next arm per name). Next MM: on RESULT_L2B.json -> name, four families, blind reads, fresh guard, register, land; then the committed next arm if approved.

## 2026-12-08T21:35:43Z MM (date -u)
* PI: "Yes, pre-approve" -> next arm per L2B name pre-approved (card PI_CARD_L2B_NEXT.md, answer appended; memory pi-go-log). Same message: screen and free C:, a progress report with visual evidence.
* READ STALL: run_l2b_read.py waited 16,741 s (16:48-21:27Z) at its 11 GiB free-commit gate. Cause MEASURED 21:15Z: commit 62.1/63.5 GiB, Antigravity IDE ~22.3 GiB (208 procs + 94 language_server + 187 cmd), Chrome 10.2, Claude 7.7; C: 0.58 GB free so the page file could not grow. Memory was released by 21:27Z (commit 43.4/54.7, page file 32.4 -> 23.4 GB, C: 11 GB free); the read resumed with L2B_s0 aged at 21:27:12Z.
* C: deletions (logged in DELETIONS.log): C:/Users/Admin/deepbank/tree_recov 454 MB, C:/Users/Admin/deepbank/tree_db 451 MB, C:/Users/Admin/lever3/tree_cdb 451 MB; each first verified file by file (sha256, excl. __pycache__) against its F: copy (tree_recov_f, c_moved/tree_db, c_moved/tree_cdb): kit10/move_c_trees.py -> kit10/records/move_c_trees.json. Kept on C. (live inputs of the next arm): lever3/merged 2.4 GB, lever3/init, deepbank/bank 6.1 GB, lever3/runs (L2B ckpts = only copies). Found, not ours: C:/Users/Admin/r10_bindpf 8.2 GB (refcv10 MM test scratch, PI-approved delete 12-08, still present), .cache ~34.7 GB, .claude ~15.7 GB.
* REPORT: report_20261208/ (build_report_data.py -> report_data.json, template.html + make_report.py -> index.html), 8 figures from banked artifacts; artifact https://claude.ai/artifact/GpLP3JCNDu1bEp6Zdppsh2 (private).
* NEXT: when L2B.done appears (waiter bf3rbb62j), read RESULT_L2B.json, report the name + four families, register H-ST-L2B-1, land; then build the pre-approved arm (kit11 from tree_l2b / tree_recov_f, not the deleted C: trees).
2026-12-09T17:57:07Z relaunched run_l2b_read.cmd after the 12-09 04:47Z reboot (rc 1073807364 = shutdown; it had waited on the commit gate since 22:32Z)

## 2026-12-09T18:29:37Z MM (date -u)
* L2B READ DONE 18:23Z (rc 0, READS_DONE): **B-NO-EFFECT**, D_B -0.035 m [-0.108, +0.037], seeds +0.022 / -0.092; controls PASS; four families aged all NOT-SEPARATED, fresh LATERAL MIXED (yaw-rate BETTER), fresh guard none worse. RESULT_L2B.json, BESIDE_FAMILIES.json.
* Note: the relaunch rewrote L2B_SEQ.json with the post-reboot steps only; the full step history is in run_l2b_read.out (append-only). The pre-reboot rc is kept as run_l2b_read.rc.reboot_20261209.
* DIAGNOSIS (next_recov/l2b/diag/: dvhat_replay.py, gap_stats.py -> DVHAT_L2B_s0/s1.json, DIAG_DVHAT.json; replays dv_s0/, dv_s1/ are own temp): head near-silent, median |dv_hat| 0.019 / 0.013 m/s vs median speed gap 1.33 / 1.29 m/s (1 %); dagger-p 0.1 = ~9 % own-state rows.
* Register H-ST-L2B-1 updated (GC_bc.md). Card next_recov/PI_CARD_L2B_AFTER.md: recommend B-hd (L2B head at T9's dose 0.5, control T9, no code) over the pre-approved B-a; asked the PI.

## 2026-12-10T06:08:34Z MM (date -u)
* PI 2026-12-10 ~06:00Z: "B-hd (head at dose 0.5)" -> go for B-hd (card PI_CARD_L2B_AFTER.md answer appended; memory pi-go-log).
* PREREG_L2_BHD.md frozen 06:05:46Z sha 7705a553 (next_recov/l2/). BHD_sK = T9_sK argv + --out + --along-head on; control T9 RE-ROLLED as T9r (T9 dumps + REC_T9 deleted 12-08 as re-creatable); C1 = D_T9r reproduces RESULT_DOSE per-seed D_T9 within 0.05 m; names HD-*; registered secondary r = median abs(dv_hat)/median abs(dv) -> HEAD-SPEAKS/SILENT/PARTIAL; blind reads only after HD-LOWERS.
* Register: mm_land_db/edit_gc_bd.py -> GC_bd.md from tip 7f637476 (H-ST-BHD-1 PRE-REGISTERED row; L2B row points to it). Not landed yet.
* Running (Sonnet agents, background): kit11 launch kit (brief kit11/BRIEF_KIT11.md); read port next_recov/bhd (brief next_recov/bhd/BRIEF_READ_BHD.md).
* Next MM: on the kit hand-back check records, write kit11/records/PI_GO_BHD.json (granted 2026-12-10T06:00:00Z), launch run_bhd_chain.cmd via kit10/launch_wmi.py; on the read hand-back launch run_bhd_read.cmd (T9r steps run at once, BHD steps wait for ARM_DONE x2). Land prereg + kit11 + bhd + GC_bd as hold bd before the chain reaches training.

## 2026-12-10T06:37:19Z MM (date -u)
* Read port next_recov/bhd built (agent): test_bhd_read 48 passed; PORT_CHECK_L2B.json reproduces RESULT_L2B D_B -0.035026 + CI + per-seed with max abs diff 0.0; r on banked L2B 0.0143 / 0.0101 (HEAD-SILENT); ARGV_DIFF 16/16 pass; 2-window T9r smoke rc 0. Mutants (48) running detached (cmd PID 39212) -> MUTANTS_RESULT_BHD.txt, mutants_run.rc.
* Read driver launched 06:37:02Z (WMI cmd PID 34504): P0 PASS; T9r rollouts + replays + C1 run now; BHD steps wait for BHD_s0/s1 ARM_DONE + bhd_chain.rc RC 0. Log run_bhd_read.out, record BHD_SEQ.json, rc run_bhd_read.rc.
* Waiting on: kit11 agent (launch kit). Then PI_GO_BHD.json + chain launch + land hold bd.

## 2026-12-10T06:54:14Z MM (date -u)
* kit11 built (agent): bhd_argv selftest 72; test_bhd_gate 28 passed; mutants 53/53 RED; dry mint green + 14 mutants refused; chain dry PASS. MM decision: the t7/t8/t9_gate_on_bhd_checker steps run kit11/shim_tests (paths only) with TREE_RECOV = kit11/shim_tree/tree_recov, an NTFS junction over tree_recov_f (verified copy); re-run 16/22/25 passed (SHIM_T*_ON_BHD_JUNCTION.txt); chain dry PASS after the edit. Recorded in KIT11_LAUNCH.md.
* PI_GO_BHD.json written (granted 2026-12-10T06:00:00Z). Chain launched 06:51:15Z (WMI cmd PID 39668; log C:/Users/Admin/deepbank/bhd_chain.out, rc bhd_chain.rc).
* Landed bd = aa5bb38f (PREREG_L2_BHD + sha, kit11, next_recov/bhd without its in-progress logs, H-ST-BHD-1 PRE-REGISTERED, card answer); ls-remote verified.
* Not deleted (top-level F: delete refused by the tool): F:/TanitAD-scratch/kit11_tmp (1.7 MB, shim re-run basetemps) and F:/TanitAD-scratch/kit11_chain_before_shim.py (18 KB); asked the PI to remove them.
* Next MM: on bhd_chain.rc -> check smokes (records/smoke_BHD_s*.json: along_head_probe, C5), ARM_DONE x2, C3; register H-ST-BHD-1 arms trained. On BHD.done -> RESULT_BHD.json name + head name + four families, register, report, land; then the committed next arm.

## 2026-12-10T08:54:21Z MM: B-hd arms trained; read C1 PASS; read port mutants 48/48 RED
* bhd_chain.rc RC 0 at 2026-12-10T08:52:59Z. Every CPU step rc 0 (tree identity, argv, test_bhd_gate, t7/t8/t9/l2b gate tests on the BHD checker, bhd mutants, records gate); dry mints rc 1 accepted by their check; real mints rc 0.
* GPU smokes PASS (RTX 4060, peak 88 MiB reserved): along_head_probe pass on both real argvs (zero_init, identity 0.0, bias_x 6.0 at 6 s, control_y_head_grad 0.0, control_prior_grad 0.0, last-layer grad 2.35 / 5.07); C5 label reach pass (replaced by tick s0 4580/3011/1170, s1 5178/3025/1758).
* Training: BHD_s0 965 s, BHD_s1 962 s, 3,000 steps each, ARM_DONE 08:18:49Z / 08:52:58Z; summary along_head on, ALONG 262,657 params, 7,477,152 trainable, dagger_p 0.5, label speed_v1. Checkpoints C:/Users/Admin/lever3/runs/BHD_sK/train/ckpt_last.pt (single copies, re-creatable from the kit).
* Read: C1 PASS: T9r reproduces the dose read's per-seed D_T9 exactly (-0.5472 / -0.5363, diff 0.0 on both seeds; D_T9r -0.5418, CI [-0.8278, -0.2846], 141 episodes). C1 runs the primary path on the new out/t1/I10T9r_* dumps.
* Read port mutants: ALL RED 48 of 48, control green (next_recov/bhd/MUTANTS_RESULT_BHD.txt, mutants_run.rc RC 0).
* Chain cleanup deleted its own test basetemps on C: (bhd_test_bt 4.46 MB, _t7 0.86 MB, _t8 0.40 MB, _t9 0.40 MB, _l2b 4.44 MB).
* Next: the read continues by itself (BHD rollouts, replays, dv_hat, engine, read) to next_recov/bhd/BHD.done. C3 is checked inside the read.

## 2026-12-10T09:45:05Z MM: B-s built in scratch tree_bs (CPU only, nothing trained; needs a PI go to train)
* Agent (Sonnet) built B-s per next_recov/bs/BRIEF_BS_BUILD.md. tree_bs/stack = copy of tree_l2b/stack, only stack/scripts/v8f_mini_train.py patched (+ tests/test_v8f_along_sup.py). Diff: next_recov/bs/TREE_BS_DIFF.json.
* Flags --w-along-sup (default 0.0), --along-sup-windows {swap,all} (default swap); loss key along_sup = w * masked mean smooth_l1(dv_hat, dv_tgt); dv_tgt = logged speed minus own speed at NOW = -dv of the read (offset_replay.py:61 -> pre_offsets own_v). Unswapped rows: target 0.0, masked under swap.
* MEASURED: 24 passed (11 new + 13 along_head); w 0.0 equals the L2B trainer bit for bit; mutants 7 of 7 RED, control GREEN (MM checked MUTANTS_RESULT_BS.txt; restored sha 53c953b9 == original).
* Agent recommendation (ESTIMATED): w 1.0 (term ~1.45 at dv_hat 0, about 6 % of BHD_s0's last total 22.7), swap windows first. Open: the term also trains O's trunk (no h.detach variant built).
* UNVERIFIED: bank kin3[:,0] equals the read's own speed on the real bank (a launch-kit check). Launch kit still needs: G-DVB entries for both flags, GPU smoke probe extended, pinned-file update + launch_gate tests.
* All single copies on F: scratch (re-creatable from tree_l2b + next_recov/bs/apply_patch_bs.py).

## 2026-12-10T09:50:16Z MM: B-hd read crashed at its last step (import under python -I); fixed and relaunched
* 09:47:08Z STOP_READ rc 1: bhd_read.py:583 'import bhd_roll' -> ModuleNotFoundError. python -I drops the script's own folder from sys.path; pytest adds it, so the 48 tests and 48 mutants could not see it (TRAPS: an analysis-time import that fails after the rollout). Every data step before it passed (BHD rollouts x4, replays x2, dv_hat x2, engine).
* Fix: bhd_read.py:27 path loop gains HERE (one line; analysis unchanged). Backup next_recov/bhd/tmp/bhd_read.before_syspath.py.
* Relaunched run_bhd_read.cmd via launch_wmi (relaunch skips finished steps; failed BHD.done moved aside by the driver).
* Beside: the aged four-family read's q3 rc 2 is q1 (eval-141 window count) failing by construction on the 1,271-window grid, accepted as in L2B; fresh and aged engines otherwise PASS.
* dv_hat diag (first 20 clips): s0 abs_p50 0.0254, s1 abs_p50 0.0288 m/s (L2B r was 0.0143 / 0.0101; r itself comes from the read).

## 2026-12-10T10:02:17Z MM: B-hd READ = HD-NO-EFFECT + HEAD-SILENT; landed ea641933 (ls-remote verified)
* RESULT_BHD.json: controls P0, C1-C5 PASS. D_HD +0.0146 m [-0.0529, +0.0814], seeds +0.0122 / +0.0170 -> HD-NO-EFFECT. r 0.0187 / 0.0213 -> HEAD-SILENT. Blind reads not run (not HD-LOWERS). Four families aged + fresh all NOT-SEPARATED (STRATEGIC aged + fresh arcs 30/50/80 m); fresh guard none separated worse.
* Committed next: B-s (needs a PI go). Card next_recov/PI_CARD_BHD_AFTER.md (option 1 B-s w 1.0 swap; option 2 all windows; option 3 not now). Register H-ST-BHD-1 READ.
* Land notes: the first hold (C:/Users/Admin/qland/hold_deepbank_be, 7.4 MB, copies only) was refused by the superset check on kit11/MUTANTS_RESULT_BHD.txt (the chain's own mutant run overwrote the agent's record). Fixed by restoring the tip's record and keeping the chain's as kit11/MUTANTS_RESULT_BHD.chain_20261210.txt (53 of 53 RED). Deleting the refused hold was denied by the permission hook, so it stays for the PI to remove. Rebuilt as hold_deepbank_be2; TREE_OK_BHD.json ts re-stamp waived with a reason (allowdrop, as TREE_OK_T8 on 12-06).

## 2026-12-10T10:37:45Z MM: kit12 (B-s launch kit) built by agent; tests pending in detached after_suite.py
* Built under kit12/ (single copy, F: only): bs_argv (W, K params, selftest 110 PASS), checker kind BS (patch_checker_bs.py, 32 asserted replacements on the BHD checker; C-BS-PINS pins W and K; G-DVB from levers.along_sup), along_sup probe incl. real-bank label check, records gate (prereg sha + PI_GO_BS W/K = argv), chain run_bs_chain, dry mint. G-EVAL and G-CKPT redone on tree_bs (7,477,152 params, resume bit-identical). tree_bs manifest d5ed2cac (taniteval + Research Lab copied from tree_l2b, sha-checked).
* Hash fix: trainer v8f_mini_train.py = 53c953b9, test_v8f_along_sup.py = 9be49cfa (MM sha256sum). PI_CARD_BHD_AFTER.md (landed in ea641933) and kit12/BRIEF_KIT12.md had them swapped; the card line is fixed in place (lands next); kit12's pins use the right values.
* PENDING: kit12/after_suite.py (G-SUITE ~12:30Z, test_bs_gate whole file, 101 mutants, dry mint, shim T9, kit10/kit11 gate tests) -> kit12/after_suite.rc. Then read the result files listed in kit12/HANDOFF_KIT12.md.
* At the PI go the MM writes next_recov/l2/PREREG_L2_BS.md + .sha256 and kit12/records/PI_GO_BS.json (keys incl. w_along_sup, along_sup_windows).
* Delete refused by the permission check (agent-owned temp, for the PI): kit12/tmp/bt_q (0.2 MB), bt_asup2 (81 MB), bt_asup3 (81 MB).

## 2026-12-10T19:01:00Z MM: PI go for B-s; prereg frozen; suite unstuck; read port briefed
* PI 2026-12-10 "Yes, run B-s" (card option 1, W 1.0, swap). `next_recov/l2/PREREG_L2_BS.md` sha256 da9f8c0d frozen 18:58:17Z; go record `kit12/records/PI_GO_BS.json` (granted_utc 18:58:17Z). Register row H-ST-BS-1 PRE-REGISTERED (hold bf). Memory pi-go-log appended.
* Control files frozen before any B-s data: `next_recov/bs/t9r_manifest.py` -> `T9R_CONTROL_MANIFEST.json` (T9r 616 files, block 8d1ea658; BHD block b1e23bc8, beside only); check reads EQUAL.
* kit12 G-SUITE had stalled 11:23Z-18:50Z at 560/772: its F: floor (15 GB) held while other sessions kept F: at ~6 GB. MM edit to `kit12/bs_suite.py` (backup C:/Users/Admin/deepbank/bak_kit12/bs_suite.before_lowf.py): TMP -> C:/Users/Admin/deepbank/bs_suite_tmp, NEED_F_GB 3.0, free_f_gb() = min(F free, C free - 2). Killed the stalled run (cmd tree, no bs_suite.rc written), relaunched run_bs_suite.cmd via launch_wmi; done files skipped; 600/772 at 18:59Z. after_suite.py (pid 43140) still waits for bs_suite.rc.
* B-s read port: brief `next_recov/bsr/BRIEF_READ_BS.md`, Sonnet build agent running (writes only next_recov/bsr/; HANDOFF_READ_BS.md on hand-back).
* Next: when kit12/after_suite.rc exists, read every result row (KIT12_LAUNCH.md PENDING table), fix red; then launch the chain: `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I F:/TanitAD-scratch/rollhist/deepbank/kit12/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/kit12/run_bs_chain.cmd`. Do NOT launch before gsuite_bs.json exists (test_bs_gate asserts it).

## 2026-12-10T19:13:31Z MM: landed 03a1c2c9; an accidental partial chain run, found and fixed
* Landed 03a1c2c9 (hold bf): PREREG_L2_BS + sha, PI_GO_BS.json, T9R_CONTROL_MANIFEST + t9r_manifest.py, BRIEF_READ_BS.md, card sha line, H-ST-BS-1 PRE-REGISTERED, handoff. ls-remote == local.
* DEFECT (kit12 test_bs_gate.py): `test_entry_script_runs_under_dash_I[run_bs_chain.py]` ran the REAL chain bare, expecting REFUSED; with the go record present it STARTED the chain. My CPU re-run of the test file at ~19:05Z ran tree_identity, argv_render (wrote C:/Users/Admin/lever3/runs/BS_s{0,1}/argv.json), argv_verify, then failed at the chain's own test_bs_gate step (nested test file run). No GPU, lock, token, mint or training. The same test runs inside every one of the 101 mutants and inside the chain's own test_bs_gate step, so it had to be fixed before either ran.
* FIX (backup C:/Users/Admin/deepbank/bak_kit12/test_bs_gate.before_dashI_fix.py): the param removed; new `test_run_bs_chain_under_dash_I_refuses_without_a_go_and_runs_no_step` loads the real chain under -I via a wrapper, GO_PATH -> missing tmp file, DONE/LOGS -> tmp, step() -> exit 99. Control: real chain rc 3 REFUSED, no step. Mutant (go check -> `bad = []`): rc 1 -> RED. Whole file now: only the gsuite-dependent records test fails (expected until compare). test_bs_chain_dry.py already skips its subprocess case when the go exists.
* Removed the accidental run's 3 markers in C:/Users/Admin/deepbank/done_bs/ (logged); the argv.json files stay (the real chain re-renders them, render overwrites).
* Auto-launch: `deepbank/mm_bs/mm_autolaunch_bs.py` (outside kit12: a kit test refuses any kit .py naming the go record) polls 120 s; launches run_bs_chain.cmd when gsuite_bs.json reads pass and a newer TEST_BS_GATE_RESULT.txt is green; else exits with the reason.

## 2026-12-10T19:45:35Z MM: G-SUITE refused B-s (1 regression); fixed by PREREG_L2_BS_AM1 before any data
* kit12 tail (after_suite) DONE 0/8: compare rc 1. One confirmed regression: tests.test_v8f_t2bank::test_reachability_from_the_caller_source (pins `declared_vs_built(..., t2b)` verbatim; the B-s trainer call appends `, asup`). The launch script exited NO LAUNCH (pass false). Nothing launched.
* Fix (AM1, sha 22fa0c27, frozen before data): tree_bs/stack/tests/test_v8f_t2bank.py pins the call by regex `...rcv, t2b(, asup)?\)$` (check_t2b_pin.py: matches both trainers, rejects t2b dropped / extra arg; file 11 passed). sha 8df32500 -> cce01ef3. tree_bs manifest d5ed2cac -> b9ea2046 (bs_tree.py now expects THREE differing files, key expected_files; TREE_OK_BS ok).
* Re-pinned d5ed2cac -> b9ea2046 in kit12 bs_chk.py (COMMIT), bs_records_gate.py (EXPECT_PREFIX), dry_mint_plumbing_bs.py, test_bs_gate.py (+ expected_files), run_bs_chain.py (doc). Backups C:/Users/Admin/deepbank/bak_kit12/*.before_am1.*. Old junit of that file kept in deepbank/bs_suite/new_before_am1/.
* Detached redo `mm_bs/run_am1_redo.cmd` (rc mm_bs/am1_redo.rc): run_bs_records.cmd (G-EVAL/G-CKPT on b9ea2046) -> bs_suite run --only test_v8f_t2bank.py -> after_suite.py (compare, tree, test gate, asup probe, 101 mutants, dry mint, records gate).
* Launch script relaunched with `mm_autolaunch_bs.py 1796931890` (ignores records older than 19:44:50Z): launches run_bs_chain.cmd when the fresh gsuite_bs.json reads pass and a newer TEST_BS_GATE_RESULT.txt is green.
* Read agent told about AM1 (P0 checks both shas; manifest b9ea2046).

## 2026-12-10T19:59:14Z MM: B-s chain LAUNCHED 19:58:54Z
* AM1 landed 1365cd33 (ls-remote == local). Fresh G-SUITE (records/gsuite_bs.json): pass true, 0 regressions, tree b9ea2046, 11 of 11 new tests, regression arm red. TEST_BS_GATE_RESULT.txt: 45 passed. G-EVAL / G-CKPT re-run on b9ea2046 (eval PASS, ckptproc PASS; resume was still running at launch, assembled after it).
* mm_autolaunch_bs.py launched run_bs_chain.cmd (pid 33848). Log C:/Users/Admin/deepbank/bs_chain.out, rc bs_chain.rc, markers done_bs/, arm markers runs/BS_sK/ARM_DONE. MM waiter (background) wakes on bs_chain.rc.
* after_suite.py (redo) still runs its tail (asup probe, 101 mutants, dry mint, records gate) beside the chain; rc mm_bs/am1_redo.rc.
* Not deleted (refused by the permission check): two idle stdin python processes of this session from 06:44Z (pids 42880 / 41572), no files or locks.
* Next on bs_chain.rc RC 0: check C3 quickly (ARM_DONE, along_sup in train logs), launch the B-s read when the port agent hands back (next_recov/bsr/HANDOFF_READ_BS.md).

## 2026-12-10T20:02:27Z MM: B-s read port verified and launched (waiting on the arms)
* Read port (Sonnet agent, next_recov/bsr/, single copy, not yet landed): 62 tests pass; port check on BHD vs T9r reproduces RESULT_BHD D_HD +0.0146193, CI and per-seed exactly (PORT_CHECK_BHD.json, max abs diff 0.0); real C1 EQUAL + D_T9r diff 0.0 (C1_BS.json); 66 of 66 mutants RED; P0 checks PREREG_L2_BS and AM1. UNVERIFIED until the arms exist: the C2 / C3 along_sup rules on real BS records (built from kit12 source, synthetic tests; both fail on BHD's real folder as negative controls).
* Launched run_bs_read.cmd at ~20:00Z (out bsr/run_bs_read.out, rc bsr/run_bs_read.rc); it waits for runs/BS_s{0,1}/ARM_DONE + ckpt and bs_chain.rc RC 0. MM waiters: bs_chain.rc and run_bs_read.rc.
* Chain at 20:02Z: tree_identity, argv_render, argv_verify rc 0.
* Land after the chain: kit12 (incl. AM1 edits, records), next_recov/bs/TREE_BS_DIFF update note, next_recov/bsr/, mm_bs/; skip kit12/tmp, bsr/tmp, bsr/out, bsr/replay.

## 2026-12-10T20:07:59Z MM: chain attempt 1 stopped on a stale log; relaunched
* Attempt 1 (19:58Z): test_bs_gate step's pytest rc 0 (45 passed in 22.21 s), but tail_green read the last 600 chars of the APPENDED log C:/Users/Admin/deepbank/bs_logs/test_bs_gate.log, which still held the accidental 19:05Z run's "2 failed, 43 passed" -> ZZ BS CHAIN FAIL ZZ, rc 1 at 20:03:23Z. No GPU step. The read driver then stopped by design (STOP_CHAIN_RC bad 'RC 1').
* Renamed aside (not deleted): bs_logs/test_bs_gate.attempt1_upto_2003Z.log, bs_chain.attempt1_2003Z.rc, bsr/run_bs_read.attempt1_2003Z.rc. Relaunched run_bs_chain.cmd (20:05Z; skipped the 3 done steps; test_bs_gate rc 0 and green at 20:07:05Z) and run_bs_read.cmd (20:07Z, waiting).
* Kit fragility noted, not changed: tail_green reads the whole appended log's tail, not this attempt's bytes (step() already records the start offset). Safe direction here (a false FAIL); fix it in the next kit port by checking only bytes after start.

## 2026-12-10T20:34:27Z MM: chain attempt 2 stopped at bs_mutants (94 of 101); 7 test gaps closed; attempt 3 launched
* Attempt 2 (20:05Z): every gate test step green, then bs_mutants 94 of 101 RED (20:28:39Z). after_suite's own mutant run read the SAME 7 survivors (deterministic gaps; the kit agent never finished a full 101 run): N10 lever windows value, N22 asup n_swapped > 0, N27 mint hands the read asup record to the pins check, A16 log without the term, R01 prereg, R02 go argv, R04 manifest prefix. R01/R02 were world-state tests (asserted refusal only while the prereg / go were absent) -- the same class as the bare-chain test.
* Fix: 6 tests appended to kit12/test_bs_gate.py (backup bak_kit12/test_bs_gate.before_mutgap_fix.py; source C:/Users/Admin/deepbank/mm_am1_check/mutgap_tests.py), each asserting its check's specific message; N27 is a source pin of the mint call (behavioural proof would need a mint run; the dry mint step covers it behaviourally). Unmutated 51 passed; the 7 mutants alone 7 of 7 RED.
* Renamed aside: bs_chain.attempt2_2028Z.rc, bs_logs/bs_mutants.attempt2_upto_2028Z.log, bsr/run_bs_read.attempt2_2028Z.rc, bak_kit12/MUTANTS_RESULT_BS.chain_attempt2_94of101.txt.
* Attempt 3 launched 20:33:48Z: skipped test_bs_gate (done marker predates the new tests); the bs_mutants step's unmutated control runs the whole 51-test file, so the new tests run inside the chain. Read relaunched (waiting).

## 2026-12-10T21:44:10Z MM: attempt 3 reached training; BS_s0 died on host memory; relaunch waits for room
* Attempt 3 (20:33Z): bs_mutants 101 of 101 RED (20:48Z), records_gate rc 0, smoke_BS_s0 / _s1 rc 0, dry mints accepted, mint_BS_s0 / _s1 rc 0 (tokens minted by the checker), train_BS_s0 started 21:21Z and FAILED 21:40:48Z rc 1: numpy ArrayMemoryError (1.25 MiB) in v8f_mini_data.item during data loading, before the first log line, no checkpoint. Other sessions' jobs (TanitAstra experiments, EvalFlyWheel xtac smoke, wp1/wp7 pytest) held ~40 GB of the 52.9 GB commit limit. The chain's OOM retry did not fire: the MemoryError is in runs/BS_s0/train.log, the step's own log is train_chain.log.
* Moved aside: runs/BS_s0/train -> runs/BS_s0/train_attempt1_oom_2140Z (argv, selfcheck, empty log). Read stopped again by design (STOP_CHAIN_RC, 21:41Z).
* mm_bs/relaunch_when_mem.py 18 (background): waits for free commit >= 18 GB on two readings 300 s apart (cap 8 h), moves both rc files aside, relaunches the chain (all gates done -> train_BS_s0 fresh) and then the read.
* Kit note for the next port: the train step's OOM retry should also read the trainer's own log.

## 2026-12-11T05:44:34Z MM: 18 GB relaunch never fired (8 h cap); relaunched at 14 GB
* relaunch_when_mem.py 18 polled 21:43Z-05:43Z: free commit never reached 18 GB (min 2.8, max 16.9). At 05:44Z no heavy job runs (largest process 1.1 GB; visible private total 30 GB across ordinary processes). B-hd trained cleanly with 19.1 GiB free at start (bhd_chain.out 07:45Z).
* relaunch_when_mem.py 14 started 05:44Z (two readings 300 s apart). If BS_s0 dies on host memory again: move runs/BS_s0/train aside again and ask the PI to pause a heavy job, or to approve a pagefile increase (system setting: PI's call).

## 2026-12-11T05:51:43Z MM: chain attempt 4 relaunched 05:49Z; train_BS_s0 started 05:50:32Z (15.5 GiB free); read relaunched 05:51Z; waiter on bs_chain.rc

## 2026-12-11T07:06:38Z MM: B-s arms TRAINED (chain RC 0, 07:02Z); kit landed 85d96bfd; read running
* train_BS_s0 05:50-06:24Z rc 0, train_BS_s1 06:25-07:02Z rc 0; both ARM_DONE (run-record check incl. along_sup). along_sup on all 60 log lines: s0 1.905 -> 0.639 (min 0.259), s1 0.842 -> 0.801 (min 0.309); along_sup_n ~1,240-1,360 per interval; levers.along_sup {1.0, swap} both. ckpt sha256 s0 f69f784e..., s1 16cf3766... (run_logs/bs_train/CKPT_SHA256.txt; checkpoints stay on C: as T6/T9/BHD).
* Smoke probe on the real bank (asup_bs.json): n_swapped 45/64 and 52/64; term at init 8.91 / 15.85 (heavy tail: median abs(dv_tgt) 0.56 / 1.22 m/s, mean dv_tgt +1.02 / +1.65); head gradient from the term alone > 0; prior and head_o.2 controls exactly 0.0; zero mask exactly 0.0. The SCOUT estimate (~1.45 at dv_hat 0) came from eval-time gaps, not the training swap: the training swap carries larger gaps.
* Landed 85d96bfd: kit12 (71 files incl. AM1 edits, mutant-gap tests, records, status note in KIT12_LAUNCH.md), mm_bs, register H-ST-BS-1 ARMS TRAINED. run_logs/bs_train/ (31 records + CKPT_SHA256) prepared, lands with the read.
* Read relaunched 07:03:38Z (bs_roll --diff, then 4 BS rollouts + 2 replays + 2 dv_hat replays + the read; ~3-4 h CPU). Waiter on bsr/run_bs_read.rc.

## 2026-12-11T12:34:18Z MM: B-s READ done (12:29:45Z, READS_DONE): S-NO-EFFECT + HEAD-PARTIAL; PI card written
* RESULT_BS.json (next_recov/bsr): controls P0, C1-C5 PASS. D_S = BS - T9r -0.363 m [-0.521, -0.194] (s0 -0.467, s1 -0.260) => whole CI inside +/-1.0 m => S-NO-EFFECT (lowering beyond F 0.248 m, both seeds < 0, a third of the bar). r 0.143 / 0.036 => HEAD-PARTIAL. Stated guess matched both names.
* Beside: BS - BHD -0.378 m; BS - T6 -0.905 m [-1.216, -0.619]; beta 0.894 (T9r 0.931); aged LONGITUDINAL speed MAE -0.097 m/s and along MAE -0.315 m BETTER beyond floor; other families NOT-SEPARATED (aged STRATEGIC NOT-SEPARATED; fresh arcs 30/50/80 NOT-SEPARATED); fresh guard none worse; trunk cost ade +0.145 / +0.093 vs BHD.
* Read wall: rollouts 07:04-07:29Z, then BS_s1 fresh waited 4.4 h on the memory gate (other sessions), done 12:29:45Z.
* Committed meaning: next B-s at a larger W or on all windows (PI card next_recov/PI_CARD_BS_AFTER.md; MM recommends W 4.0, swap windows). Needs the PI go.
* Landing (hold bi): next_recov/bsr (no tmp/out/replay; out/t1 116 MB + replay 6.1 MB stay on F:, re-creatable from the C: checkpoints), run_logs/bs_train, mm_bs, card, register READ.

## 2026-12-11T12:38:36Z MM: read landed 2afbd0c1; backups banked 2c6c44b7 and deleted; oracle-ceiling agent started
* Landed 2afbd0c1 (read port, RESULT_BS, run records + CKPT_SHA256, card, register READ) and 2c6c44b7 (kit12/history_am1, mm_bs/am1_check); ls-remote == local both times.
* Deleted (DELETIONS.log): C:/Users/Admin/deepbank/bak_kit12 (250,744 B), mm_am1_check (5,198 B), bs_suite_tmp (5,930 B). C: 4.8 GB free (others' load; own temp now negligible).
* 0-GPU item while the PI card waits: a Sonnet agent builds a PRE-REGISTERED post-hoc oracle ceiling in next_recov/ceil/ (PREREG_CEIL_BS.md frozen before data; T9r plans + g * dv_tgt * t_k, g 0.25/0.5/1.0; names CEIL-CLEARS / CEIL-SHORT / CEIL-STRADDLES; controls C0-C3). If it reads CEIL-SHORT, PI_CARD_BS_AFTER's W 4.0 recommendation must change before any go is acted on.

## 2026-12-11T12:43:00Z MM: oracle ceiling CEIL-CLEARS (verified); card + register updated
* next_recov/ceil (Sonnet agent; MM checked the prereg sha 6af6a370 and that it was frozen at 12:41:01Z before RESULT at 12:41:50Z): D_ceil -4.356 m [-5.253, -3.468]; g 0.25 -1.506, g 0.5 -2.794; controls P0, C0-C3 pass; 8 tests pass. Post-hoc, pre-roll fixed, NOT a rollout.
* Meaning for the card: the lever has headroom; B-s falls short on the head saying the gap. Recommendation stays W 4.0. Waiting on the PI's choice (PI_CARD_BS_AFTER.md).

## 2026-12-12T22:41:48Z MM: PI go "B-s at W 4.0" (2026-12-12); prereg frozen, kit13 built, pre-launch checks running
* PREREG_L2_BS4 sha 56b77cac (frozen 22:22:03Z), go record kit13/records/PI_GO_BS4.json. Arms BS4_s0, BS4_s1 = BS_sK argv, only --out and --w-along-sup 4.0 differ (token diff checked). Same tree b9ea2046, control T9r (manifest EQUAL after the 02:30 restart); B-s files frozen in next_recov/l2/BS_BLOCK_MANIFEST.json (614 files, 20a79f63...).
* Two B-s statements of mine are fixed in RETRACTION_LOG (RETR-2026-12-12-BSLOSS): the 8.91 / 15.85 smoke values came from a randomised copy of the head, not from the gaps (the 2026-12-11 entry above says otherwise: read this one); along_sup by 15-line means is 1.067 -> 0.899 (s0), 0.951 -> 0.959 (s1), so the head hardly fitted in training.
* kit13 = kit12 via mm_bs/mk_kit13.py + edit_kit13*.py (KIT13.md). Gate tests 54 (51 + 3 chain fixes), mutants 105 (101 + 4), argv selftest 110, dry chain + its mutants green.
* Running detached: mm_bs/run_prelaunch_bs4.cmd (G-EVAL, G-CKPT, probe tests, dry mints, records gate -> waits for mm_bs/BS4_PREREG_LANDED.txt -> launches run_bs_chain.cmd). Out C:/Users/Admin/deepbank/bs4_prelaunch.out, rc bs4_prelaunch.rc; chain bs4_chain.out / .rc.
* Read port + head-fit script: a Sonnet agent in next_recov/bs4r (HANDOFF_READ_BS4.md); launch run_bs4_read.cmd once it reports.
* Disk: E: 0 B, F: 1.8 GB, C: 12 GB free. Free commit 2-9 GB (other sessions and desktop apps).

## 2026-12-12T23:48:35Z MM: read port for W 4.0 built; head-fit and keyed head check; pre-launch driver fixed
* next_recov/bs4r (Sonnet agent): 80 tests pass, port check on the B-s files exact (D_S -0.363429476373526), mutants M01-M59 RED; the full 92-mutant pass runs detached (mutants_run.out / .rc, UNVERIFIED until it ends 92 of 92). Launch line in HANDOFF_READ_BS4.md; NOT launched yet.
* HEADFIT on training rows: BS_s0 g 0.657, Pearson 0.734, skill 0.488; BS_s1 0.641 / 0.802 / 0.549. So the earlier entry's "hardly fitted in training" is not right (RETR-2026-12-13-BSFIT).
* r (0.143 / 0.036) pools six model calls per window, three in the pre-roll (gap 0 at the first). next_recov/dvkey: PREREG_DVKEY sha ad3dfb65 (frozen 23:46:02Z, before any keyed number), dvkey.py, dvkey_read.py, detached run_dvkey.cmd: smoke first, the six replays after run_bs4_read.rc exists.
* prelaunch_bs4.py matched "1455" inside an ordinary number and retried a real test failure as a memory one (23:12-23:43Z). Fixed (WinError 1455), and kit13/test_bs_asup_probe.py's W fixture set to 4.0; relaunched 23:44Z, asup_probe_tests ok 23:46Z.
* 2026-12-12T23:51:43Z MM: landed d9c29e7a (bs4r, dvkey, register, RETR-2026-12-13-BSFIT); read driver run_bs4_read.cmd launched detached, it waits for both ARM_DONE and bs4_chain.rc RC 0.
* 2026-12-13T00:06:28Z MM: all pre-launch checks green, chain launched 00:03:19Z. dvkey smoke ok (6 calls per window; pairing error 0.0); its thread cap removed to match the replays K0 compares with, driver restarted, waits for run_bs4_read.rc.

## 2026-12-13T07:11:29Z MM: PC restarted 00:29:44Z; W 4.0 chain relaunched 07:09Z
* Chain attempt 1 stopped 00:28:06Z, before any training, at bs_mutants: 104 of 105 RED, N09 (the built weight compared with BS_W) survived. At W 1.0 only the value True (== 1.0) reached that check alone; at W 4.0 G-DVB refuses every wrong weight first. New test test_mm13_lever_w_value_is_its_own_check, shown RED on the N09 mutant and green on the real checker; gate file now 55 tests (55 passed 07:1xZ).
* The restart killed the read driver, dvkey driver and the mutant pass. No file damage (159 text files checked), T9r / BHD / BS blocks EQUAL, both prereg shas right, records gate PASS. All relaunched 07:09-07:12Z; old rc files renamed *.attempt1_*.
* bs4r mutants: 79 RED; M72 survived (nothing tested that the BS4 - BS reads are gated by the block check; the code is gated): test added (build/edit_mm1.py). M82-M85 were killed by the restart. M72 + M82-M92 run again: run_mutants_rest.cmd -> mutants_rest.out / .rc.
* Also seen: E: 0 B free. Free commit 30 GB after the restart.

## 2026-12-13T07:36:28Z MM: bs4r mutants complete; chain past its mutants; GPU handover agreed
* bs4r read tool: M72 and M82-M92 RED (12 of 12, 07:2xZ, with the added gating test; 81 tests). With the 79 RED of the pass the restart cut (M01-M71, M73-M81 = 80 names; see mutants_M01_M82_reboot.out) every one of the 92 is RED at least once.
* kit13 chain: bs_mutants passed, records_gate passed, smoke_BS4_s0 rc 0 (07:34:54Z), smoke_BS4_s1 running.
* REFe session (refe-l2bce, ~11 h + up to 5.5 h GPU, not resumable) takes the dev-box GPU after the BS4 chain: asked to key on bs4_chain.rc RC 0 + both ARM_DONE and to hold 30 min on a failure. BS4's read and dvkey are CPU only.
* 2026-12-13T07:43:52Z MM: the count above is 91 of 92, not 92: M63 runs last in the dict, the restart cut it and my re-run list (by number) missed it. It runs now: run_mutants_m63.cmd -> mutants_m63.out / .rc. No BS4 number is reported before it reads RED.
* 2026-12-13T07:44:14Z MM: REFe agreed (starts on bs4_chain.rc RC 0 + both ARM_DONE; after a failure 30 min, or the file C:/Users/Admin/l2bce/inputs/HOLD_BS4 holds it longer). Its training holds 8-9.3 GB commit and cannot survive an OOM: my CPU jobs keep a gate of >= 11 GiB; dvkey's gate raised from 10 to 12 and its driver restarted.

## 2026-12-13T09:57:33Z MM: BS4_s0 and BS4_s1 TRAINED (3,000 steps each); read running
* Chain attempt 2: smokes, dry mints, mints, train BS4_s0 (08:13-09:10Z, 1,520 s of training) and BS4_s1 (09:11-09:52Z, 1,259 s) all rc 0. It then stopped in cleanup(): its literal-prefix guard still read "/bs_" while the kit's temp folders are named bs4_*. The dry-chain test replaces cleanup by a recorder, so no test saw it. Guard set to "/bs4_", new test test_mm13_cleanup_guard_accepts_every_own_temp_path_and_nothing_else (RED on the old guard). Attempt 3 skipped the 19 done steps, cleaned up and ended RC 0 at 09:55:55Z.
* Arms: 60 / 60 log lines with a finite along_sup and along_sup_n > 0 in both; built levers.along_sup {4.0, swap}; checkpoints 89d6336e... (s0), 2e905263... (s1), 90,128,789 B each, on C: only (run_logs/bs4_train/CKPT_SHA256.txt).
* The term's own loss (un-weighted), mean of the first 15 / last 15 lines: s0 0.922 / 0.762, s1 0.883 / 0.910. No statement about fit follows from it (RETR-2026-12-13-BSFIT); the head fit is read by headfit.py.
* bs4r mutants: M63 RED (mutants_m63.out), so 92 of 92 are RED at least once. The set was run in four parts (first pass, pass cut by the restart, rest12, m63); M72 is RED only with the gating test added this morning.
* dvkey had started on the read driver's STOP (rc 1). Its processes stopped by pid (all mine), the wait now needs RC 0 or RC 2; relaunched behind the read. The GPU was handed to the REFe session at 09:56Z.
* 2026-12-13T09:58:31Z MM: deleted own finished test scratch (no links inside, no process using it): C:/Users/Admin/deepbank/bs4r_bt (18 MB), bs4_tmp_gate (5 MB), bs4_bt_asup (79 MB), bs4_bt_asup2 (79 MB), F:/TanitAD-scratch/rollhist/deepbank/kit13/tmp (172 MB, re-creatable by kit13/bs_records.py).
* 2026-12-13T10:06:28Z MM: REFe's L2_BCE trains since 09:57:03Z (8.5 GB commit, ends near 21:40Z, scoring until about 03:15Z on 12-14, its estimates); no GPU job of ours until it says so. Memory floors set so that the read does not stall: read driver --start-gib 8.5 --kill-gib 3.5 (defaults 11.0 / 1.0), restarted by bs4r/build/relaunch_low_floor.sh after roll BS4_s0 aged; dvkey start 8.5 with the same 3.5 guard (it had none). The floors only decide when a step may start.

## 2026-12-13T14:35:06Z MM: second PC restart today (14:27Z); the replays now keep their finished batches
* Read driver attempt 4: all four BS4 rollouts done (T1_DONE, 141 episodes each), then STOP_MEMORY_6X at replay_BS4_s0 (13:12:41Z): six stops by the 3.5 GiB guard, 20 to 150 s after each start, while other jobs took about 3 GB for seconds at a time.
* Change (execution only, bs4r/EXEC_NOTE_RESUMED_REPLAY.md): next_recov/offset_replay_resume.py runs offset_replay.py's (or dvkey.py's) own source after the whole 32-window batches already recorded; 40 memory stops allowed per step, 120 s apart; the read driver holds 19 MB instead of about 740 MB. Three tests added (test_mm13_*resume*). Proof build/resume_proof.py on B-s seed 0.
* Windows restarted 14:27:35Z (event 1074): my proof was waiting for memory and had run no model. 305 text files checked, 0 damaged; both prereg shas and both BS4 checkpoints match. REFe's L2_BCE training is gone (its lock still names it; not touched); told 14:3xZ.
* 14:34:44Z: build/run_resume_chain.cmd launched detached: proof, then the tests, then run_bs4_read.cmd, each only if the one before passed (build/resume_chain.state / .rc). dvkey driver relaunched; it waits for run_bs4_read.rc RC 0 or 2.
* 2026-12-13T14:39:13Z MM: REFe's L2_BCE runs again since 14:37Z from step 0; its ESTIMATE for the free GPU is now about 07:45Z on 12-14 (training to 02:15Z, then up to 5.5 h of scoring). Memory limits unchanged: our CPU steps start at 8.5 GiB, stop below 3.5 GiB.
* 2026-12-13T14:44:45Z MM: proof DONE, 0 bad (build/resume_proof.out): the resumed plain replay equals the finished B-s seed-0 record bit for bit on the resumed 87 windows; the keyed replay stopped after 2 batches and resumed equals the unstopped one (96 windows, record and keyed rows). Tests: first run 83 of 84 (test_driver_refuses_... asked that the real rollout folder does not exist, true only before the rollouts ran; it now compares the folder before and after), second run 84 passed 14:44Z. Read started 14:44Z by build/run_tests_then_read.cmd. Second verified copy of both BS4 checkpoints: run_logs/bs4_train/ckpt_copy/ (F:).
* Not deleted (the delete was declined): own scratch C:/Users/Admin/deepbank/resume_tmp and C:/Users/Admin/deepbank/bs4r_bt/full.

## 2026-12-13, after 14:54Z (no shell, so no clock reading) MM: drives dropped out; read stopped, resumable
* Read attempt 5 stopped 14:53:39Z: STOP_REPLAY BS4_s0, rc 120 (Python could not write its own log). Windows mounted F: again at 14:53:32Z (System log, Ntfs id 98), so F: dropped out for a moment. 640 of 1,271 windows are kept and agree with the rollout (largest difference 0.07 m, 0.10 m/s).
* E: was present with 3.6 GB free a minute or so later and then went missing as a whole. The read needs it (argv of record: native_tracks.pt and the cache under E:/Projects/TanitAD-artifacts/sfresh_inputs). The shell tools of this session are blocked as well: their PreToolUse hook E:/Projects/TanitAD/.claude/hooks/dagland_guard.py cannot be opened.
* Edited without a shell, NOT TESTED: run_bs4_read.py and dvkey/run_dvkey.py go on after a non-memory failure when the try added whole batches, and stop when it added none.
* Next step once E: is back: run the tests, then build/run_tests_then_read.cmd (move run_bs4_read.rc, pytest_run.rc, build/resume_chain.rc and .state aside first); restart the dvkey driver (pids 18908 / 5192, started 14:34:44Z) so that it loads the edit; add a test for both edits.

## 2026-12-13T15:38:14Z MM: E: is back ("Full Repair Needed"); read attempt 6 running
* E: (USB, exFAT, 3.6 GB free) came back; this session reads it without errors so far. Nothing repaired; a repair is the PI's call. The read's E: inputs: E:/Projects/TanitAD-artifacts/sfresh_inputs (3.7 GB), second copy not checked.
* lever3/cache_union is not the only copy: box 2 D:/tanitad/cache_union has the same 14,512 clips, an identical manifest (it lists an md5 per E: file), 10,002 files of equal size and 4,512 larger ones that also hold pool8x20; 22 of 22 sampled clips hold every E: field byte for byte. The v8 and refcv9 sessions were told.
* The two edits made without a shell now have a test (test_mm13_a_broken_replay_goes_on_only_while_it_adds_batches, 3 cases): green on the driver, 2 of 3 red when the driver never goes on. Whole file 87 passed 15:37Z. The same edit in dvkey/run_dvkey.py has no test of its own.
* Launched 15:35:50Z: build/run_tests_then_read.cmd (read started 15:37Z; the seed-0 replay goes on from window 640) and the dvkey driver (waits for run_bs4_read.rc RC 0 or 2).

## 2026-12-13T15:47:35Z MM: F: dropped out again (15:40:48Z); the drivers now run under a supervisor on C:
* Read attempt 6 (15:38Z) died with RC 1 and no marker: F: was mounted again at 15:40:48Z (System log, Ntfs id 98) and the driver's own log was open on F:. It had started no replay; the seed-0 record still holds 640 windows.
* C:/Users/Admin/deepbank/sup/sup.py (copy: next_recov/bs4r/sup/) starts run_bs4_read.py and then dvkey/run_dvkey.py with their logs on C:, waits for a missing drive, relaunches a driver that died or stopped at a replay, and ends after three launches in a row without progress. 4 tests pass. Launched 15:45:57Z. State: sup.log, read.out, dvkey.out, read.state, sup.rc in that folder.
* F: health (MEASURED, System log): id 153 (I/O retried) 102 times since 2026-11-29, all on disk 1; id 7 (bad block) 15 times on Harddisk1 on 12-07, 12-08 and 12-11. Disk 1 is F: today; disk numbers can change between starts, so the older entries are very likely F:, not proven. SMART counters need admin rights. F: needs a backup of what exists only there; the PI was told.
* Copy of next_recov/{bs4r,bsr,bhd,dvkey,l2}, kit13, mm_bs and the handoff on C:/Users/Admin/deepbank/f_copy_20261213 (0.47 GB, no copy errors).
* 2026-12-13T15:49:37Z MM: landed 24aedd21 (resumable replay, driver edits, supervisor, proof, handoff); ls-remote verified. BS4_SEQ.json was left out (a live file). The seed-0 replay goes on from window 640 since 15:49Z.

## 2026-12-13 18:55Z drive inventory (PI: "Yes, both drives")
* Read-only listing of E: and F: (names, sizes, dates), matched by size + name with C:, Google Drive, box 2, Thor, HF and git. Kit, listings and result: C:/Users/Admin/deepbank/drive_inventory (only_on_E_and_F.html, only_on_E_or_F_by_folder.csv, trained_models_only_here.csv).
* MEASURED: own files 867 GB (423 GB each file once), Audi recordings 1,603 GB, TanitAD work 467 GB, other projects 307 GB have no copy elsewhere; public data 797 GB. Contents were not compared.
* Deleted own temp: drive_inventory/{Fpart,F1,F2,F3}.tsv.gz, selftest.* and folder t (partial listings, about 45 MB, all kept in F.tsv.gz).
* W 4.0 read: BS4_s0 replay done, BS4_s1 at 800 of 1,271 windows; three memory stops since 15:46Z; supervisor still running. No W 4.0 result.

## 2026-12-14T03:18Z memory gates raised at the request of the REFe session

- L2_BCE (REFe) stopped at 03:09Z, step 1,837 of 2,000, out of commit memory; it restarts from step 0. GPU on the dev box: hold until REFe says it is free.
- My heavy jobs were idle 21:16Z to 03:10:57Z (read.out: waited 21302 s). measure_r10_e5.py (pid 10200, started 03:07:58Z, peak 9.05 GB, not mine) started just before the stop; timing only, not a proof.
- Measured: headfit peak 8.38 GB of private commit. Replay peak below 6 GB (bound, not measured). Engine and read step: peak not measured.
- New gates: read driver start 14.5 GiB, stop below 6.0 (were 8.5 and 3.5); per-window replays start 12.0, stop below 6.0. Files: C:/Users/Admin/deepbank/sup/sup.py, next_recov/dvkey/run_dvkey.py; earlier versions in C:/Users/Admin/deepbank/sup/old_gates.
- sup/swap_gates.py waits for HEADFIT_BS4_s0.json, stops my supervisor and driver (PIDs 42884, 43532, 43612, 35476) and starts the supervisor again. Finished steps are skipped.
- Next: headfit BS4_s1, BS block check, engine, RESULT_BS4.json, then the dvkey replays. No result is read yet.

## 2026-12-14T03:28Z gates swapped; early read started

- 03:24Z: headfit BS4_s0 done (HEADFIT_BS4_s0.json); supervisor and driver running again with 14.5 / 6.0.
- headfit BS4_s1 waits for 14.5 GiB free. It is a beside read and never blocks the name, so C:/Users/Admin/deepbank/sup/early_read.py runs the block check, the engine and bs4_read.py first (same scripts, same environment; own cap + 6 GiB free). Output also copied to sup/early/. The driver repeats the three steps after the head fit; compare the two RESULT_BS4.json then.

## 2026-12-14T04:16Z W 4.0 read: S-NO-EFFECT, HEAD-PARTIAL (MEASURED, next_recov/bs4r/early/RESULT_BS4.json)

- D_S4 -0.413 m [-0.664, -0.134], seeds -0.406 / -0.421; r 0.214 / 0.061; controls P0, C1 to C5 pass. BS4 - BS -0.050 m [-0.184, +0.095].
- Fresh guard: along MAE worse against T9r (+0.090 m) and against BS (+0.071 m), speed MAE worse against BS (+0.025 m/s). BS4 is not a candidate; W 1.0 stays the best B-s.
- Own peaks (MEASURED): block check 0.77, engine 2.63, read 2.57 GiB.
- HEADFIT_BS4_s1 is open (needs 14.5 GiB free; beside only). The driver then repeats engine and read; compare with early/.
- run_dvkey.py --early runs since 04:13:55Z (log C:/Users/Admin/deepbank/sup/early_dvkey.out, rc early_dvkey.rc): replays BS, BHD, BS4, then the names. One copy at a time (dvkey.lock); start with own cap + 6 GiB free.
- Next: the dvkey names, then the PI card (no larger W; input with a held-out probe first, or generalisation if HEAD-LOST).

## 2026-12-14T05:50Z per-window check read (BLOCKED by K2); code test registered and waiting for memory

- dvkey ended 05:30:52Z, all six replays, 1,271 windows each. Names BLOCKED on BS, BHD, BS4: K2 (one shuffle) misses 0.10 on seed 0 in each. K0, K1, K3 pass. k2_null.py and k2_influence.py: the shuffles centre on 0, 4 to 8 % of single shuffles miss the bar, one shared draw, two or three episodes carry it. The name stays BLOCKED.
- Numbers: g_eval BS4 0.055 / 0.041, BS 0.036 / 0.033, BHD 0.005 / 0.004, against g_fit 0.724 / 0.657 / 0.641 on training rows (read at p_gt 0.5).
- Source read: model.loss hands O the true tactical code on a share p_gt of the rows; its speed cells hold the logged speed and the swap does not rebuild them. Test: next_recov/codecarry/PREREG_CODECARRY.md (sha 77794e05, 05:40Z, before any number).
- Driver run_codecarry.py launched 05:42Z (log C:/Users/Admin/deepbank/sup/codecarry.out, rc codecarry.rc): smoke on 3 clips with an exact check against the dvkey rows, then BS4_s0, BS4_s1, BS_s0, BS_s1, reads. Starts at 11 GiB free, stops itself below 6. Free commit was 4.1 to 4.8 GiB (REFe l2_train since 05:31Z holds 8.7 GB, one Antigravity window 15.1 GB), so it waits.
- Own replay peak: 4.1 GiB (MEASURED; the 2.9 given earlier was a reading early in a run). REFe told.
- Head fit BS4_s1 and the driver's repeat still wait for 14.5 GiB.
- Next: on codecarry.rc check C0 to C3 and the names, register H-ST-CODE-1, PI card by the committed meaning. CODE-NOT: the aged replay on 141 training clips.

## 2026-12-14T05:58Z probe of O's read registered; everything waits for memory

- Landed 67726fa6 (dvkey result, PREREG_CODECARRY). codecarry.py now also records O's read h and the codes per window (out/<arm>_h.npz); the registered conditions are unchanged.
- PREREG_HPROBE.md (sha 5bd77dc5, 05:44Z, before any recorded h) and hprobe.py: self-test PASS (both synthetic cases named right, one-pass solve equals single fits to 1.3e-15). It is not in the driver: run it by hand after codecarry.rc, at 6 GiB free or more: hprobe.py BS4 BS4_s0 BS4_s1, then BS.
- Free commit 2.7 to 4.0 GiB at 05:55Z; my self-test (05:47Z to 05:55Z) ran below the agreed 6 GiB floor, REFe told. Nothing of mine starts below the floor, small jobs included.
- PI asked: restart Antigravity (15.3 GB)? Open: upload of the 40 models.

## 2026-12-14T16:10Z both waiting jobs stopped so that REFe's scoring gets the memory

- 16:07Z: stopped my own run_codecarry (tree of PID 47852) and sup.py with run_bs4_read.py (tree of PID 58240). Both were only waiting for memory, no child was working; every finished step is skipped on a restart. No rc file was left behind.
- Reason: run_codecarry starts at 11 GiB free, REFe's L2 scoring at 11.8; mine would have taken the memory first. Agreed with REFe: no new job above about 1 GB on the dev box until REFe writes that scoring is done (about 5 h of GPU time once it starts). No GPU job either.
- Restart after that message, in this order, each with `python -I C:/Users/Admin/deepbank/sup/launch_wmi.py <cmd>`: 1. C:/Users/Admin/deepbank/sup/run_codecarry.cmd (first, 11 GiB); 2. C:/Users/Admin/deepbank/sup/run_sup.cmd (14.5 GiB, head fit BS4_s1 and the repeat).
- F: clean-up: two lists ready (DELETE_LIST_PROPOSED_20261214.txt; 33.3 + 33.6 GB), all searches clean, nothing deleted, waits for the PI's yes. F: had 44 GB free at 14:37Z, not from this session.

## 2026-12-16T16:20Z held jobs wait behind REFe's training; F: at 3.6 GB

- REFe's L2_BCE scoring is done (OUTCOME 3, landed by REFe in 48b1e3d1). REFe's next run (l2fu_lr) waits at its memgate since 09:01Z: needs 13,500 MB free commit, the dev box gives 1.7 to 10.5 GB. The GPU is idle for that reason. Running programs hold 24 GiB of the 42 GiB committed; the rest is not held by any process I can see.
- PI 2026-12-16: "Not now" to restarting Antigravity (it holds 1.7 GiB now, so it would not unblock REFe either).
- C:/Users/Admin/deepbank/sup/after_refe.py runs detached (run_after_refe.cmd, log after_refe.log): it starts run_codecarry.cmd only when REFe's chain is not waiting at a memgate for 3 checks 10 min apart AND free commit >= 11 GiB; after codecarry.rc it starts run_sup.cmd the same way at 14.5 GiB. Stop: create sup/after_refe.stop. Tested on scratch files (waiting / passed / no chain).
- F: 3.6 GB free at 16:13Z (44 GB on 12-14); the growth is in other sessions' folders (ntgate, v8proof, thorread), not in mine. My two delete lists (66.9 GB) still wait for the PI's yes.

## 2026-12-17T12:20Z REFe done, GPU free; training-clip read frozen; dev-box memory cause found

- REFe 11:53Z: its chain ended, GPU lock released, nothing queued. R10-H dev-box half over 12-16 20:34Z (rc 1, RefCV9's). My held jobs are CPU-only; no GPU job of mine has a go.
- after_refe.py still gates the code test: 11:56Z free 11.8 GiB ok 1/3, then free fell back below 11.
- next_recov/trainclip/ built by a Sonnet helper (inputs: cache_union corpus part, join_union.npz, native_tracks_union.pt; 141 clips, 1,271 windows; clip copy C:/Users/Admin/deepbank/trainclip_tmp/cache, 587 MB, delete after the read). Self-test re-run by the MM: PASS. PREREG_TRAINCLIP.md FROZEN 12:18:01Z, sha 46af8799 (MM rulings 1-7 inside). Runs only on CODE-NOT / CODE-PART. Smoke not run (needs 12 GiB free). Launch: launch_wmi.py next_recov/trainclip/run_trainclip_smoke.cmd, then run_trainclip.cmd.
- MEASURED 12:16Z (aside_chk/pooltags.py, read-only NtQuerySystemInformation class 22): kernel nonpaged pool 13.7 GiB of 31.8 GiB RAM; tag NtFC (NTFS) 12.7 GiB in 60.86 M live allocations; all processes' private memory 27.0 GiB of 49.7 committed; total handles 349k (so not open files). Uptime since 12-13 15:27Z. This is the dev-box memory blocker. Growth rate: pool_rate.log. Fix candidates are the PI's (restart, Norton filter driver, Windows build 26300).
- E: 0 B free (df and WMI). Not this session, not REFe. Writer search running (aside_chk/e_new_20261217.txt).
- 12:27Z: NtFC grows 12.709 -> 12.737 GiB in 10 min (0.17 GiB/h, about 4 GiB/day; aside_chk/pool_rate.log). Memory note devbox-nonpaged-pool-ntfc-leak; REFe told.
- 12:28Z: code-test start bar 11.0 -> 10.2 GiB free (measured own replay peak 4.1 + 6, the REFe agreement's form); stop floor 6.0 and kill cap 5.0 unchanged. Edited by aside_chk/set_start_bar.py: run_codecarry.py (START_GIB) and sup/after_refe.py; backups *.before_20261217. after_refe restarted 12:28:29Z (ok 1/3 at 10.6 GiB); launch due about 12:48Z.
- 13:54Z: E: writer found (read-only search, aside_chk/e_new_20261217.txt): E:/TanitAstraResearch/experiments/e509_sweep/real (tar + mp4, 12-16 20:18Z to 12-17 03:09Z) and e549_scale; the 40 largest new files alone are 6.00 GB. TanitAstraResearch is another project: not touched, reported to the PI.

## 2026-12-18T10:45Z code test read: BLOCKED by C3 on both pairs (premise named the wrong time); hprobe running
* codecarry.rc RC 0 at 2026-12-18T10:37:06Z (after_refe launched it 2026-12-17T19:48:31Z; four arms, own peak 4.12-4.14 GiB, ~430 s each, bad []).
* RESULT_CODECARRY_BS4.json / _BS.json: name BLOCKED. C0, C1, C2, P0 pass; C3 fails: median |v_a - logged v(NOW)| 0.602 m/s (bar 0.10).
* Cause (C3_DIAG.md): v_a_ms = logged v(NOW + 2 s) per V9_SCHEMA.md:52. Measured: join v_a at row t0-10 (2 s, rows 0.2 s) vs logged v(t0): median 0.0072 m/s.
* Beside, names nothing: G = g(GTALL)-g(OWN) BS4 0.354 [0.324,0.388] / 0.276 [0.230,0.330]; BS 0.345 [0.292,0.402] / 0.220 [0.164,0.282];
  Pearson(GTALL)-Pearson(SHUF) 0.66-0.73; GTSPEED share 0.49-0.59; GTREST share <= 0.03; LABELS ~ GTALL.
* TRAINCLIP stays held (MM ruling 6: CODE-NOT / CODE-PART only). hprobe: C:/Users/Admin/deepbank/aside_chk/run_hprobe.sh (selftest, BS4, BS), log run_hprobe.log.
* Next: read RESULT_HPROBE_{BS4,BS}.json, register H-ST-CODE-1, PI card next_recov/PI_CARD_CODE_AFTER.md, land hold_deepbank_bt (builder mm_land_db/mk_hold_deepbank_bt.py).

## 2026-12-18T11:01Z landed de4bbbbc (code test BLOCKED + HPROBE H-PART + PI card); next lever RH pre-registered and recording
* HPROBE H-PART on both pairs, controls pass (RESULT_HPROBE_{BS4,BS}.json). PI card: next_recov/PI_CARD_CODE_AFTER.md (mask recommended; needs a go).
* PREREG_RIDGEHEAD frozen 2026-12-18T10:57:30Z (sha 21805bcb...), H-ST-RH-1: ridge readout of own-code h, fitted on the 141 training clips, replaces the head at inference; CPU only.
* Step 1 recording: sup/run_rh_rec.cmd launched 10:58:17Z (WMI pid 73764), driver next_recov/ridgehead/run_rh_rec.py, start bar 10.2 GiB free, out ridgehead/out/rec, rc C:/Users/Admin/deepbank/sup/rh_rec.rc.
* Build (fit, rollouts with readout swap, read, driver) delegated to a Sonnet helper per ridgehead/BRIEF_RH_BUILD.md; its handoff: ridgehead/HANDOFF_RH.md.
* Temp to delete after the read: C:/Users/Admin/deepbank/rh_tmp, C:/Users/Admin/deepbank/trainclip_tmp (587 MB clip copy, source on E:).

## 2026-12-18T11:27Z RH build done (helper), MM re-ran its tests: 46 passed; driver launched
* Helper built ridgehead/fit_rh.py, rh_roll.py (meta-path swap of _along_shift; --identity for C1; folder kind I10RGH_*), rh_read.py, rh_engine.py, run_rh.py/.cmd; HANDOFF_RH.md.
* MM re-run: pytest test_fit_rh.py test_rh_read.py test_rh_roll.py -> 46 passed in 206 s. Not yet run on the real model: C1 identity smoke, the fit, the rollouts (all inside run_rh.py, C1 first).
* run_rh.cmd launched 11:21:54Z (WMI pid 51300): waits for out/rec/BS_s{0,1}.ok, fits, C1, 4 rollouts, engine, read -> RESULT_RH.json, out/rh.rc, out/run_rh.cmd.rc.
* Memory 11:21Z: free commit 6.8-8.8 GiB (NtFC pool 14.0 GiB nonpaged; RefCV9's ntgate pytest 2.9 GiB). run_rh_rec.py still waits for 10.2 GiB.
* Own temp pending deletion (delete refused by the permission mode 11:3xZ, not retried): C:/Users/Admin/deepbank/rh_bt (432 MB, pytest basetemp of the re-run).
* Slips: the MM (10:58Z) and the helper each ran one python with stdin by mistake; no code ran; no process left.

## 2026-12-18T14:26Z RH: fits done; C1 as written FAILED (batch shape); AMEND A1 frozen; driver relaunched on C1-A1
* Recording done 14:08:49Z (sup/rh_rec.rc RC 0; BS_s1 needed 8 attempts, own memory guard at 6.0 GiB). Fits (training clips only): s0 lambda 1000, oof skill 0.167; s1 lambda 10000 (grid top), oof skill 0.075.
* C1 as written FAILED 14:12:37Z: identity smoke (10 clips) vs banked BS aged s0, max abs diff 2.99e-4 (ridgehead/C1_RH.json). Driver stopped before any rollout (out/run_rh.c1fail.out, out/rh.c1fail.rc).
* Diagnosis (C:/Users/Admin/deepbank/aside_chk/c1_diag.py): ep0-7 bit-identical; windows 76, 88, 89 differ (ol too), all in the smoke's partial third batch (26 vs banked 32). Threads equal (both l3_roll.env(), 2).
* ridgehead/AMEND_A1_RIDGEHEAD.md frozen 14:16:23Z (sha 3c45c78c...): C1-A1 = full aged grid identity run (out/c1full), bar 0.0; C1 as written stays FAILED on record.
* Code: rh_read.py (c1_a1, a1_sha_ok, --c1-full, C1 required = C1-A1, as-written recorded beside); run_rh.py C1 step -> full grid; test_rh_read.py + full-grid world and A1 mutant test. MM run: 47 passed (245 s).
* run_rh.cmd relaunched 14:25:41Z (WMI pid 13124); watcher on out/run_rh.cmd.rc. Waits for 10.2 GiB free (9.3 now).
* Temp: pytest basetemp in the session scratchpad (rh_bt_a1); C:/Users/Admin/deepbank/rh_bt still pending (delete refused earlier, not retried).

## 2026-12-18T15:56Z RH READ (R-LOWERS under A1; a fresh loss, not an aged gain); H-ST-RH-2 pre-registered and building
* Driver ended RC 0 at 15:46:28Z. C1-A1 PASS (0.0 over 141 dumps, 431 s). 4 rollouts ~6-7 min each, own peak 3.1 GiB. All controls pass.
* ridgehead/RESULT_RH.json: D_R -1.464 m [-2.391, -0.482], seeds -1.671 / -1.257: R-LOWERS. RH - T9r -1.827 [-2.786, -0.808]: UNRESOLVED under the 1.0 m rule, not cleared.
* Post-hoc split (ridgehead/rh_parts.py -> RH_PARTS.json, names nothing): aged part +0.511 [-0.558, 1.734]; fresh part +1.975 [1.570, 2.414]. The excess fell by a fresh loss. Readout b +0.757 / +0.550 m/s (aged-only rows); eval skill -0.038 / -0.130.
* Same split for BS - T9r (bs_parts.py -> BS_PARTS.json): aged -0.351 [-0.521, -0.163], fresh +0.012 [-0.046, 0.073]: BS's gain holds.
* Four families RH - BS fresh: LONG MIXED (along MAE +1.77 WORSE), LAT n.s., TAC WORSE +2.10, STRAT MIXED (30 m WORSE); aged: LONG MIXED, LAT n.s., TAC WORSE, STRAT not computed on the aged grid.
* PI card (next_recov/PI_CARD_CODE_AFTER.md): R-LOWERS meaning kept (option 1 to the PI first) with the substance stated: no measured floor.
* ridgehead_w/PREREG_RIDGEHEAD_W.md frozen 15:52:48Z (sha 6ebcd450...): RW = readout fitted on aged + fresh first calls of the training clips; primary D_A = aged part, fresh non-inferior clause; names W-LOWERS / W-TRADES / W-NO-EFFECT / W-RAISES / UNRESOLVED.
* Build agent (Sonnet, background) on ridgehead_w/BRIEF_RW_BUILD.md; it builds and tests and does not launch. MM launches run_rw.cmd after review.
* Temp kept for now: ridgehead/out/c1full and out/t1 dumps (re-creatable from the landed code; RW compares with BS's banked rollouts, not these) -> delete after RW's read lands.
* Stamp note: the heading above first read 16:05Z (a local-clock slip); date -u at writing was ~15:56Z.
* Deleted 15:58:34Z: C:/Users/Admin/AppData/Local/Temp/claude/4ac3a056b343bb35/bfe78918-15e8-439b-8566-593ca3297bd8/scratchpad/rh_bt_a1 (my pytest basetemp of the 47-test RH run; size not measured; results landed in bcee3199).

## 2026-12-18T16:25Z RW (H-ST-RH-2) built, reviewed, launched
* Build agent (Sonnet) done: ridgehead_w/ fit_rw.py, make_fresh_grid.py (FIT_GRID_FRESH.json: training fresh grid 2,399 windows by the eval fresh rule, rule reproduces eval exactly), rw_roll.py (kind RGW, form fresh_train identity recording, first-call h + dv_hat on aged and fresh), rw_read.py, rw_engine.py, run_rw.py/.cmd, memfree.py, tests. HANDOFF_RW.md has the detail.
* C1 (identity, full aged grid, seed 0): PASS, max abs diff 0.0 over 141 files (ridgehead_w/C1_RW.json); the driver skips it.
* MM review: name_of matches the prereg table; primary = BR.delta(ra), fresh clause = BR.delta(fa) ci hi < 0.248. Fresh targets are exactly 0.0 at every fresh row (own = logged at tick 0), recorded as is.
* MM test rerun (whole files, basetemp in the session scratchpad rw_bt_mm): test_fit_rw 7 passed, test_rw_roll 22 passed, test_rw_read 25 passed (266 s). A first rerun errored on every test because the basetemp's parent folder did not exist (pytest does not create parents); not a code fault.
* Agent's deletions (literal paths, logged by it): C:/Users/Admin/deepbank/rw_bt (570 MB), ridgehead_w/out/smoke (3.1 MB), ridgehead_w/__pycache__ (288 KB), empty ridgehead_w/tmp. It reports one `python -` call started by mistake and stopped at once (ran nothing).
* run_rw.cmd launched 16:22:43Z (WMI pid 68464); log ridgehead_w/out/run_rw.out; result RESULT_RW.json; rc out/rw.rc, out/run_rw.cmd.rc. Watcher on out/run_rw.cmd.rc. Sequence: argv_diff, fresh recording s0/s1, fits, 4 rollouts, engine, read; each step waits for 10.2 GiB free commit.
* On the end: name as written; split beside is now the primary itself; then register H-ST-RH-2 READ, PI card, land, and the mask-arm question per the committed meaning.
* Landed ee3642f3 (RW build; parent 5b16c72e, another session's R10-RL commit); ls-remote equals local.
* Stale hold C:/Users/Admin/qland/hold_deepbank_by (built on 4d4376ae before the remote moved): delete denied by the permission mode, not retried; landed instead as hold_deepbank_bz. It holds copies only (16 RW files + the handoff); safe to delete with the PI's yes.
* Deleted 16:25:25Z: C:/Users/Admin/AppData/Local/Temp/claude/4ac3a056b343bb35/bfe78918-15e8-439b-8566-593ca3297bd8/scratchpad/rw_bt_mm (my pytest basetemp of the RW test rerun, 571 MB).

## 2026-12-18T17:20Z RW READ: W-LOWERS; H-ST-RH-3 (constant-offset control) pre-registered and building
* Driver RC 0 at 17:12:12Z (fresh rec ~5.5 min/seed, fits 3 s, rollouts 6-7 min, engine 58 s). All controls pass.
* ridgehead_w/RESULT_RW.json: D_A (aged part) -0.747 m [-1.215, -0.270], seeds -0.561 / -0.932; D_F +0.027 [-0.167, 0.227] non-inferior: W-LOWERS. RW - T9r aged part -1.098 [-1.646, -0.530]: does not clear the 1.0 m rule.
* Aged families RW - BS: speed MAE -0.240 BETTER, along MAE -0.890 BETTER, yaw-rate -3.515 BETTER, ade_tac -0.992 BETTER; heading and headway n.s.; fresh: all n.s., no worse cell.
* Fits: lambda 1e4 both (grid top), OOF skill -0.025 / -0.050, b' +0.262 / +0.190; eval aged Pearson 0.281 / 0.187. Readout = positive constant + small h part.
* ridgehead_c/PREREG_RIDGEHEAD_C.md frozen 17:14:31Z (sha fe1cf224...): RC = RW readout with w zeroed (constant b'); primary D_H = RW - RC aged part; names H-READS / H-OFFSET / H-HURTS / UNRESOLVED.
* Build agent (Sonnet, background) on ridgehead_c/BRIEF_RC_BUILD.md; builds and tests, does not launch. MM reviews, reruns tests, launches run_rc.cmd.
* PI card: RW section + the control; committed meaning W-LOWERS = option 1 has a measured floor and goes to the PI first. Mask question stays open with the PI.
* Temp to delete after RC lands (re-creatable): ridgehead/out/c1full + out/t1 dumps, ridgehead_w/out/c1full dumps, ridgehead_w/out/t1/*RR50E1TR* dumps.
* Stamp note: the 17:20Z heading above was written at date -u 17:15:51Z. Landed 499ef467 (RW read + H-ST-RH-3 prereg); ls-remote equals local.

## 2026-12-18T17:37:20Z RC (H-ST-RH-3) built, reviewed, launched
* Build agent (Sonnet) done: ridgehead_c/ make_rc_readout.py (ran: c_K 0.262185 / 0.190480, w zeroed, other keys exact), rc_roll.py (imports ridgehead_w/rw_roll.py sha bfa944b8 unchanged, kind RGC, refuses write paths outside RC/out), rc_read.py, rc_engine.py, run_rc.py/.cmd, tests. Agent: no file changed in ridgehead_w/, ridgehead/, bsr/ (find -newer). Smoke 3 clips: dv_hat = c_K to 8e-9.
* MM review: name_of matches the prereg table; primary = BR.delta(RW blocks, RC blocks, ra) = RW - RC; C2 tol 1e-6. MM full rerun: test_rc_roll 11 passed, test_rc_read 22 passed (268 s).
* Agent's deletions (logged in HANDOFF_RC.md): C:/Users/Admin/deepbank/rc_bt (701 MB), RC/out/smoke (1.9 MB), RC/__pycache__ (212 KB), RC/tmp (empty). MM deleted C:/Users/Admin/deepbank/rc_bt_mm (555 MB, my test rerun basetemp).
* run_rc.cmd launched 17:35:57Z (WMI pid 49612); log RC/out/run_rc.out; result RESULT_RC.json; watcher on out/run_rc.cmd.rc.

## 2026-12-18T18:13:11Z RC READ: H-READS (the gain needs the h part; the constant alone hurts)
* Driver RC 0 at 18:11:56Z (rollouts 6.5-7.5 min each). All controls pass (C2 8.5e-9 m/s).
* ridgehead_c/RESULT_RC.json: D_H = RW - RC aged part -1.328 [-1.929, -0.741], seeds -1.335 / -1.322: H-READS. RC - BS aged +0.582 [0.130, 1.011] WORSE; additivity residual 0.0.
* RC - BS families: aged LONG WORSE, LAT n.s., TAC WORSE; fresh LONG MIXED, LAT WORSE, TAC n.s., STRAT WORSE (30/50/80 m). RW - RC aged: LONG BETTER, LAT MIXED (yaw -6.3), TAC BETTER (-2.26).
* Register H-ST-RH-3 READ; PI card: option 1 stays first, needs the PI's go (2 dev-box arms ~35 min + launch kit).
* Temp to delete after this lands (re-creatable from landed code): ridgehead/out/c1full + out/t1 dumps; ridgehead_w/out/c1full; ridgehead_w/out/t1 + ridgehead_c/out/t1 dumps only after the mask arm's read no longer needs RW/RC as references.

## 2026-12-18T18:15:55Z H-ST-RH-4 (every-call readout) pre-registered; build agent running
* ridgehead_e/PREREG_RIDGEHEAD_E.md frozen 18:15:01Z (sha c8ac8c0f...): readout fitted on every scored call of the training clips (aged + fresh), lambda 1e-2..1e6, folds by clip; primary D_E = RE - RW aged part; fresh clause RE - BS; bar clause RE - T9r < -1.0 m. Names E-CLEARS / E-LOWERS / E-TRADES / E-NO-EFFECT / E-RAISES / UNRESOLVED.
* Why: RW - T9r aged part -1.098 [-1.646, -0.530] is past 1.0 m on the point but does not clear; RW's first-call fit criterion scored below 0 while the h part carries the gain (H-READS).
* Build agent (Sonnet, background) on ridgehead_e/BRIEF_RE_BUILD.md; it builds and tests, does not launch. MM reviews, reruns tests, launches run_re.cmd.
* The mask arm (card option 1) waits for the PI's go.

## 2026-12-18T18:47:43Z RE (H-ST-RH-4) built, reviewed, launched (waits for memory)
* Build agent (Sonnet) done: ridgehead_e/ re_roll.py (imports rw_roll.py sha bfa944b8 unchanged, patches 5 names in the child; every-call record re_calls.npz; forms aged_train / fresh_train; kind RGE), fit_re.py (9 lambdas, 5 folds by clip), re_read.py, re_engine.py, run_re.py/.cmd.
* Scored calls (agent): the forward_infer calls of the planner in the main rollout loop (v8f_t1_eval.py rollout(), for n in range(H // m), H 30, m 10): 3 per window. Expected rows 3,813 aged + 7,197 fresh per seed.
* Not run on real data by the agent (free commit 8.0-8.3 GiB < 10.2): C1 and the aged_train recording path. One fresh_train smoke (3 clips, 153 rows) ran at 8.2 GiB, below its own guard (agent's slip, finished clean). The driver runs C1 (full aged grid identity, 0.0) before any eval rollout and stops on failure.
* MM review: name_of follows the prereg table in order; driver order argv -> RW present -> recordings -> fits -> C1 -> 4 rollouts -> engine -> read. MM full rerun: 10 + 28 + 25 passed.
* Agent's deletions: C:/Users/Admin/deepbank/re_bt (704 MB), RE/out/smoke (4 MB), RE/__pycache__ (1 MB), two ~1 KB scratch scripts in C:/Users/Admin/deepbank. MM deleting C:/Users/Admin/deepbank/re_bt_mm (my rerun basetemp).
* run_re.cmd launched 18:45:32Z (WMI pid 2284); free commit 6.9 GiB at launch, so it waits for 10.2 GiB. Watcher on out/run_re.cmd.rc. BS4_s1 head-fit job also still waits (14.5 GiB bar). Both are blocked by low free commit (dev-box restart is PI question c).

## 2026-12-19T13:30:44Z MM: PI go on the supervision mask (option 1); H-ST-BSM-1 pre-registered; mechanism build started
* PI 2026-12-19: "Yes, build and run" (option 1 of next_recov/PI_CARD_CODE_AFTER.md). Go record next_recov/bsm/records/PI_GO_BSM.json.
* next_recov/l2/PREREG_L2_BSM.md frozen 13:28:05Z, sha256 8d24c57c06650a5724f262bca35fca5575d417220282527b91c17d1d8187417f (.sha256 beside it). Flag --along-sup-code {any, own} in a new tree tree_bsm; arms BSM_s0/s1 = BS_sK argv + --along-sup-code own; primary BSM - T9r excess with a fresh clause; secondaries BSM - BS aged part and g_head.
* A Sonnet agent builds the mechanism from next_recov/bsm/BRIEF_BSM_BUILD.md (tree_bsm, patch, test_v8f_along_sup_code.py, mutants, SCOUT_BSM.md, gated test driver). Then: launch kit kit14 from kit13 (checker kind BSM, G-DVB entry, probe in the smoke, run-record check), full G-SUITE on tree_bsm against tree_bs, read port from bs4r.
* Memory at 13:24Z: free commit 2.75 GiB of 53.9; nonpaged pool 13.8 GiB, NtFC 12.9 GiB (pooltags.py). Process private 29.8 GiB over 629 processes, none above 1.1 GiB. Training needs about 15 GiB free: blocked until a dev-box restart (PI's call) or the pool falls. RE driver (cmd pid 2284) and the BS4_s1 head-fit supervisor still wait on their memory bars.

## 2026-12-19T13:40:26Z MM: BSM mechanism built and reviewed (tests wait on memory); read port and kit14 agents running
* Mechanism (Sonnet agent, next_recov/bsm/BRIEF_BSM_BUILD.md): tree_bsm = tree_bs + trainer (pure insertions, 0 existing lines changed; sha256 53c953b9... -> bc3376ac...) + tests/test_v8f_along_sup_code.py (0e92a13f..., 12 tests); model file unchanged (976803ae...). Banked copies next_recov/bsm/banked/ (+ trainer_bs_to_bsm.diff). SCOUT_BSM.md, TREE_BSM_DIFF.json, run_bsm_mutants.py (15 mutants).
* MM review of the diff: AlongSupCode wraps run_t (own code = _code_pred of its output) and run_o (positional arg 5 = code, matches v8f_mini.py:994 run_o(b, adapt, last_o, ck_o, ck_ok, code)); run_t / run_o are each called once in _forward (v8f_mini.py:1075/1077 if/else, 1098); the loop has one model.loss call (trainer:4264); checkpoints save state dicts (blob, trainer:4168), so the instance wrappers do not enter them; the probe runs on a deep copy in the selfcheck, before the wrappers attach; built_levers carries along_sup_code at own only (so test_v8f_along_sup.py's exact lever dict at any holds).
* Not run: no test or mutant yet (free commit 2.7 GiB). run_bsm_tests.cmd launched detached 14:38Z (wmi pid 61820): waits for >= 8 GiB on 3 polls, then the 3 test files and the mutants; rc next_recov/bsm/run_bsm_tests.rc. MM watcher on that file.
* Running (Sonnet): next_recov/bsmr (read port of bs4r, BRIEF_BSMR_BUILD.md) and kit14 (launch kit from kit13, kit14/BRIEF_KIT14.md). Neither launches anything.

## 2026-12-19T13:58:30Z MM: BSM read (bsmr) built, reviewed, one C2 defect fixed; tests chained after the mechanism tests
* Sonnet agent (next_recov/bsmr/BRIEF_BSMR_BUILD.md): port of bs4r by counted replacements (build/mk_bsmr.py + edits); bsm_read.py (names M-* with the fresh clause, MASK-*, HEAD-* from codecarry OWN g via bsm_codecarry.py), bsm_roll.py, bsm_engine.py, headfit.py (own / teacher-forced rows apart), run_bsm_read.py/.cmd (not launched), test_bsm_read.py (109 tests), run_bsm_read_mutants.py, HANDOFF_READ_BSM.md. No pytest ran (memory). Agent incident: two empty-stdin python processes of its own, stopped by its own PIDs.
* MM review: name_of / mask_name / head_g_name match PREREG_L2_BSM's tables (BLOCKED checked first). DEFECT found and fixed: C2's code-probe check demanded a verdict key (pass / passed / ok) that the trainer's along_sup_code_probe record does not carry (it returns p_gt, n_labelled, n_own_rows, n_label_rows, max_abs_term_diff, tol; a failed probe exits the selfcheck with ZZDVB-REFUSEDZZ before selfcheck.json is written), so every real record would have read BLOCKED. Rewritten to the real schema (build/edit_mm_probe_schema.py + _part3.py, backups *.before_mm_probe_schema): all six keys required, p_gt 0.5, rows of each kind >= 1, tol <= 1e-6, max_abs_term_diff <= tol, a verdict key if present must be True. New test pins CODE_PROBE_REQUIRED to the trainer's return dict read from source; 4 new mutants M126-M129 (129 in all, every anchor applies once). build/check_probe_schema_mm.py: 22 checks true on the real record shape.
* after_bsm_tests.cmd launched detached 13:58Z (wmi pid 79140): waits for next_recov/bsm/run_bsm_tests.rc, then runs run_bsmr_tests.cmd (its own 8 GiB gate; tests, port check, mutants); state after_bsm_tests.state, rc run_bsmr_tests.rc.

## 2026-12-19T14:07:04Z MM: kit14 (BSM launch kit) built and reviewed; one sequence now runs tests -> kit checks -> prelaunch (-> chain) -> read tests
* Sonnet agent (kit14/BRIEF_KIT14.md): kit14 generated from kit13 by kit14/build/rebuild.sh (mk_kit14.py counted renames, hand files, patch_checker_bsm.py, edit_kit14_a..d.py). Checker dscale10k_check_bsm.py: BS block byte-identical, new BSM block (C-BSM-PINS with --along-sup-code own, G-DVB of three flags from levers.along_sup, refusal of a flag without a G-DVB entry, tree_bsm pins, along_sup_code_probe rows >= 1, C3 with along_sup_tf on >= 50 of 60 lines). Chain run_bsm_chain.py: training only at >= 15 GiB free on 3 polls, rc C:/Users/Admin/deepbank/bsm_chain.rc. Ran (agent): bsm_argv selftest 120 PASS, bsm_tree OK manifest bf35fe0f (records/TREE_OK_BSM.json), chain dry + its mutants, 53 light gate tests called directly; mutants (142 anchors apply once), pytest, G-EVAL/G-CKPT/G-SUITE, dry mints and records gate PENDING in run_kit14_checks.py.
* MM checks: build/check_argv_mm.py: the rendered BSM_s0 / BSM_s1 argv equal BS_sK's argv of record with only --out changed and --along-sup-code own appended (72 tokens each). Checker C2 recomputes n_own_rows / n_label_rows / n_labelled from the trainer's record (dscale10k_check_bsm.py:2335). Marker next_recov/bsm/PREREG_BSM_LANDED.txt written (prereg in git at 64d6eb59).
* Stopped my own waiter after_bsm_tests (cmd pid 79140 tree) and launched next_recov/bsm/mm_sequence.cmd 14:06Z (wmi pid 45940): bsm tests rc 0 -> kit14 checks RC 0 -> run_prelaunch_bsm.cmd (launches the chain only if all holds) -> bsmr tests. State mm_sequence.state, rc mm_sequence.rc. The read driver (next_recov/bsmr/run_bsm_read.cmd) is NOT launched: the MM launches it after mm_sequence.rc reads 0.

## 2026-12-20T00:44:48Z MM: BSM mechanism tests GREEN; kit14 checks started
- next_recov/bsm/run_bsm_tests.rc = 0 at 00:42Z (local 01:42): test_v8f_along_sup_code 12 passed, test_v8f_along_sup 11, test_v8f_along_head 13; run_bsm_mutants: CONTROL GREEN, M1-M15 all RED, trainer sha restored bc3376ac (MUTANTS_RESULT_BSM.txt).
- Free commit rose to about 9.3 GiB (from about 3). mm_sequence step 2 (kit14/run_kit14_checks.cmd) started 00:42:32Z; it waits for 8 GiB on 3 polls; its g_suite_run step has its own 14 GiB start gate and kill guard.
- RE driver (cmd 2284) at rec_aged_train_s0 attempt 5, waiting in wait_free(10.2); attempts 0-4 were stopped by its 6 GiB guard. Both jobs are mine and gated; no kill guard on the kit14 pytest steps (each is light).
- Watchers alive: buqnngqp2 (mm_sequence.rc), bcn35w3kf (RE), bk0snknro (BS4_s1 head fit).
- Disks: C: 122 GB, F: 75 GB, E: 3.0 GB free (E: below 5 GB; none of my temp data is on E:).
- Next: on mm_sequence.rc 0, launch bsmr/run_bsm_read.cmd via launch_wmi.py; on 1-4 diagnose the step.

## 2026-12-20T03:52:39Z MM: RE stopped on memory at C1; relaunched. kit14 suite step waits at its 14 GiB gate
- RE driver ended 03:48:46Z "RC 1 STOP_C1_IDENTITY_RUN": all four rec identity runs and both fits ok (fit_s0 lam 1e4 b 0.5778 oof skill 0.0676; fit_s1 lam 1e6 b 0.4548 oof skill 0.0286; C3 disjoint, sign_ok, shared_fold True), then c1_identity_full was stopped six times by its own 6 GiB guard (tries=6). A memory stop, not a C1 result.
- Moved aside: out/run_re.cmd.rc -> run_re.cmd.rc.stop_c1_try1, out/re.rc -> re.rc.stop_c1_try1. The relaunch truncates run_re.out (cmd uses >), so the first run's last 30 lines are kept in out/run_re.out.stop_c1_try1.tail; earlier lines of that log are gone (the att*.log files are empty).
- Relaunched run_re.cmd 03:52Z (WMI pid 33632); done steps skip; watcher bndjhho3e.
- kit14 checks: green through g_assemble (01:02Z); g_suite_run started 01:02Z and has run 0 of 773 files: bsm_suite.py needs free commit >= 14.0 GiB twice 60 s apart before each file, and free has peaked at 12.8 GiB. Training needs 15 GiB on 3 polls (B-s's first attempt died on host memory with less). Both wait for more free memory (the PI's restart question is open). Mutant X25 anchors on "NEED_GIB = 14.0"; the gate is left as built.

## 2026-12-20T08:45Z MM: RE read UNRESOLVED; fit replicate FIT-MOVES; seed-0 replicate rollouts running
- RE relaunch ended 07:17Z "RC 0 READS_DONE name=UNRESOLVED" (RESULT_RE.json): controls P0, C1-C5 pass; D_E +0.395 m [-0.095, +0.925]; fresh RE - BS +0.418 [+0.160, +0.689] (not non-inferior); RE - T9r aged part -0.703 [-1.503, +0.134].
- Committed next step (fit-seed replicate): PREREG_RE_FITSEED.md frozen 07:20:00Z (sha cc7c3373...); fitseed_re.py -> RESULT_RE_FITSEED.json FIT-MOVES (seed 0: rng 1 picks 10^5 vs RE's 10^4; seed 1 at 10^6 for rng 0-4; rng 0 reproduces RE's readout to 7.7e-15).
- make_fs1.py wrote out/fs1/readout_s0.npz (lambda 10^5, mu/sd/b equal to RE's, w max diff 0.039) + fit_s0.json (fold_rng 1).
- run_fs1.cmd launched ~08:25Z (WMI pid 18996): seed-0 aged + fresh rollouts (out/fs1/t1, replay out/fs1/replay), fs1_engine.py (own engine dirs, never writes RE_BESIDE_FAMILIES.json), fs1_read.py -> out/fs1/RESULT_RE_FS1.json. Watcher b7tqba326 on out/fs1/run_fs1.cmd.rc.
- Register H-ST-RH-4 READ landed in hold_deepbank_cj (built from tip d02d7739). The in-progress out/fs1/run_fs1.out and out/fs1/t1/*/ files were removed from my hold copy before landing (my own hold copies; sources untouched); they land with the replicate read.
- MM slips: two bash calls started a stdin python by mistake (once typed directly, once through backticks in an unquoted heredoc); both hung, both stopped with TaskStop; no process left, nothing written.
- Next on fs1 end: read RESULT_RE_FS1.json, register the replicate read under H-ST-RH-4, land. kit14 g_suite_run still waits for 14 GiB (0/773 files).
- 2026-12-20T07:33:34Z MM: the two stamps in the entry above are local time (UTC+1): it was written at 07:33Z, and run_fs1.cmd launched at 07:25Z (run_fs1.out: fs1_roll_s0_aged attempt 0 at 07:25:18Z, free 12.2 GiB).

## 2026-12-20T07:46:50Z MM: RE fit replicate read UNRESOLVED; RE branch's committed steps done; BSM read tests launched
- run_fs1 ended 07:45Z: both seed-0 rollouts ok (141/141 each), fs1_engine ok, fs1_read BLOCKED on C2 = KeyError('RGE') (my fs1_read.py did not set the seed-0 dump root before C2). Fixed (use_seed0_replicate() before c2_first_call, register_kind() after); the blocked record kept as out/fs1/RESULT_RE_FS1.blocked_c2_keyerror.json; re-read 07:46Z: all controls pass.
- RESULT_RE_FS1.json UNRESOLVED: D_E' +0.275 m [-0.213, +0.789] (seeds +0.058 / +0.492); fresh RE' - BS +0.252 [-0.003, +0.518] (not non-inferior); RE' - T9r aged part -0.823 [-1.582, -0.050]. RE' - RE: aged -0.120 [-0.362, +0.115], fresh -0.166 [-0.270, -0.059].
- Reading: neither every-call fit beats RW; RE's committed UNRESOLVED step (fit replicate) is done; RW stays the floor, the mask arm stays first. Register H-ST-RH-4 updated (hold_deepbank_ck).
- Launched next_recov/bsmr/run_bsmr_tests.cmd (WMI pid 60152; 8 GiB gate, 3 polls) ahead of training, so the read's 109 tests + 129 mutants are known before the arms finish. Watcher b0grmhiw0 on bsmr/run_bsmr_tests.rc. mm_sequence step 4 runs the same driver again after the prelaunch.
- Still waiting: kit14 g_suite_run (14 GiB per file, 0/773), training (15 GiB). The PI's restart answer is open.

## 2026-12-20T07:55:27Z MM: BSM read-test driver crashed on its own log; launcher fixed and relaunched
- First run of bsmr/run_bsmr_tests.cmd (07:46Z) passed its memory gate and died at 07:50Z before any test: PermissionError on bsmr/tests.out, because run_bsmr_tests.cmd redirected the driver's stdout into tests.out (>>) while step() opens tests.out for append itself. A driver defect, not a test result: no test or mutant ran.
- Fix: run_bsmr_tests.cmd now redirects stdout to bsmr/tests_stdout.log; tests.out stays the step log. The failed run's files kept as run_bsmr_tests.rc.permerr_try1, tests.out.permerr_try1, tests.state.permerr_try1.
- Relaunched 07:55Z (WMI pid 50148); watcher bmmvpggr9. mm_sequence step 4 calls the same (fixed) launcher.

## 2026-12-20T08:02:22Z MM: BSM read tests: first test recursed (test-file defect); fixed; whole-file diagnosis run
- run_bsmr_tests relaunch 07:55Z: check_mutants_apply OK, pytest_whole_file FAILED at the first test (RecursionError): test_bsm_read.py's helper NAME() called itself (a rename slip; its docstring says it wraps R.name_of). Fixed to return R.name_of(d, ok, **kw). No other self-call in the file; nothing pins its sha256.
- The file had never run (built at ~3 GiB free). Diagnosis: the whole file without -x, basetemp C:/Users/Admin/deepbank/bsmr_bt/mmdiag, log C:/Users/Admin/deepbank/bsmr_mmdiag.log (task b4z9e6zyn). Then fix every failure and relaunch run_bsmr_tests.cmd (set aside run_bsmr_tests.rc / tests.out / tests.state first).
- 2026-12-20T08:04:12Z MM: whole-file diagnosis of test_bsm_read.py: 111 passed, 1 failed (test_headfit_beside_reports_the_split_and_reads_bs_files_in_place: the test passed a backslash tmp path as fallback and asserted a forward-slash suffix; real runs use the forward-slash BS4_DIR). Fixed in the test (fallback=fb.as_posix()); bsm_read.py untouched, so the 129 mutant anchors are unchanged. Quick -k check 2 passed.
- Set aside: bsmr/{run_bsmr_tests.rc,tests.out,tests.state,tests_stdout.log}.recursion_try2. Deleted my diagnosis basetemps C:/Users/Admin/deepbank/bsmr_bt/mmdiag (9,205,204 B) and .../mmdiag2 (1,588 B), logged in DELETIONS.log.
- Relaunched run_bsmr_tests.cmd (WMI pid 55348), watcher bqk2qf0ck: gate, check_mutants_apply, whole file with -x, mutants.

### 2026-12-20T09:43Z MM: bsmr read tests, third try (mutant control path fix)
- run_bsmr_tests ended RC 1 at 09:32Z: whole file with -x passed, but in the mutant harness the UNMUTATED copy failed test_mm13_resumed_replay_keeps_whole_batches_of_the_same_run_only, so 36 of the 129 "RED" mutants were red only on that test (not a valid catch). Cause: test_bsm_read.py looked up offset_replay_resume.py and dvkey/run_dvkey.py via os.path.dirname(HERE), which inside a copy at bsmr/tmp/mut/_lm_X is bsmr/tmp/mut. A no -x run in a mutant-style copy then showed one more copy-only failure: test_driver_floors... asserted RUN.CC_OUT.endswith("/bsmr/codecarry_out"), and in a copy CC_OUT is HERE + "/codecarry_out".
- Fixed in the test only (3 lines; backup test_bsm_read.py.before_nrpath): the two lookups use NR (BSM_NR, which the harness sets to next_recov; in place NR = dirname(HERE)), and the CC_OUT check is RUN.CC_OUT == RUN.HERE + "/codecarry_out" and the source line 'CC_OUT = HERE + "/codecarry_out"'. Mutant-style copy: the 7 affected tests pass; same tests in place pass; breaking CC_OUT in a copy makes the fixed test go red. No mutant anchors on these lines (grep 0). bsm_read.py and run_bsm_read.py untouched.
- Set aside: bsmr/{MUTANTS_RESULT_BSM.txt,run_bsmr_tests.rc,tests.out,tests.state,tests_stdout.log}.nrpath_try3 and MUTANTS_RESULT_BSM_partial.txt.control_try3 (the control-only rerun that found the second failure).
- Deleted (logged in DELETIONS.log): bsmr/tmp/mut (1,179,380 B), C:/Users/Admin/deepbank/bsmr_bt/{mut_probe 9,207,472 B, mut_probe2 277,739 B, real_probe 277,739 B, mut__lm_green}.
- Relaunched run_bsmr_tests.cmd 09:42Z (WMI pid 29584), watcher bdq9jzz2u. Free commit 6.5 GiB at launch (the v8proof fork's pytest holds about 2 GB), so it waits at its own 8 GiB gate first.
- PI card next_recov/PI_CARD_CODE_AFTER.md: appended the H-ST-RH-4 section (RE and its fit-seed replicate, both UNRESOLVED; RW stays the floor; option 1 stays first). Backup PI_CARD_CODE_AFTER.md.before_re_note.
- Next: on bdq9jzz2u RC 0, land hold_deepbank_cl (roots next_recov/bsmr + the PI card + this handoff; skip in-progress files), verify ls-remote == local. On RC 1, read MUTANTS_RESULT_BSM.txt (line 1 is the control).

### 2026-12-20T12:29Z MM: hold_deepbank_cl landed
- run_bsmr_tests DONE_ALL_GREEN 12:25Z (control 112 passed, 129 of 129 mutants red). Landed hold_deepbank_cl as a5470104 (29 files), ls-remote == local.
- Deleted (logged): bsmr/test_bsm_read.py.before_nrpath, next_recov/PI_CARD_CODE_AFTER.md.before_re_note.
- The mask arm (mm_sequence step 2, kit14 g_suite_run) still waits at its 14 GiB gate; free commit 12.1 GiB at 2026-12-20T12:29Z. Watcher buqnngqp2 stays on mm_sequence.rc.

### 2026-12-23T23:01Z MM: deep review of the v8F flagship written (PI request of 2026-12-23)
- Review: Research/2026-12-23-v8f-deep-review/ (REVIEW.md, index.html, build_page.py, build.sh); private page v8F flagship review. Register rows D-V8F-DEEP-REVIEW-1 and H-V8F-WMSCORE-1 (proposed).
- Five JEPA primaries banked in the Library (807 entries; 802 existing entries unchanged).
- State after the dev-box restart of 2026-12-21: no deepbank job runs. The BSM mask arm (kit14) is parked under the PI's power pause and the dev-box ruling of 2026-12-22; it needs a new go and would run on Thor.
- Next: the PI's answer on the timing trial for H-V8F-WMSCORE-1. Without a go: write its card only (zero GPU).

### 2026-12-24T00:11Z MM: HAct built, tested, timed; card sealed (PI request of 2026-12-24)
- Research/2026-12-24-hact/: SPEC_HACT.md, PREREG_HACT.md (sealed), V8F_KEEP.md, trial/. Code stack/tanitad/models/hact.py + stack/tests/test_hact.py (24 tests, run on Thor CPU).
- Thor folder /home/nvidia/hact (test tree, trial script): no job left running. The other approved training chain on Thor was not touched.
- Not written yet: data scripts (features, fans, scores, lead tracks), trainer, launch gate entry.
- Next: the PI's go for the first test (about 8.5 h on Thor). With it: write the data scripts and trainer, pass the launch gate, run arms A, B, X by the card.

### 2026-12-24T09:56Z MM: HAct first test under way on Thor (PI go of 2026-12-24: "Yes, build and run")
- Covers arms A (seeds 0, 1), B (seeds 0, 1), X (seed 0) of the sealed card, then the held-out read. Not covered: arm C before a pass, the full data run, navtest.
- Code: stack/scripts/hact_{fan,data,train,gate,read}.py, tests stack/tests/test_hact.py and test_hact_train.py. Values the card leaves open: Research/2026-12-24-hact/IMPL_CHOICES_HACT.md.
- Thor folder /home/nvidia/hact: build.sh (plans, true scores, image features; log work/build.out), pack_all.sh, run.sh (gate, training, inference, read; log run.out), watch.sh (creates YIELD when the approved veto-RL seed-1 chain needs the machine; every job then stops at its next save).
- Read before training: K2 equal to the banked dump on both inference seeds; K3 room 8.29 points.
- After the read: delete the features (3.4 GB), tree_* and dry* folders on Thor and log it.

### 2026-12-24T10:24Z MM: Thor clean-up part A done; HAct build running
- PI request of 2026-12-24: free Thor space, list everything unused. Part A removed 38.2 GB of exact copies (GitHub). Record: Project Steering/Ops/thor_cleanup_2026-12-24/THOR_CLEANUP.md. Log on Thor: nt/DELETIONS_MM_2026-12-08.log.
- Part B (46.3 GB, no copy) is prepared as thor_clean_B.sh and needs the PI's go.
- HAct: code commit fe18671e, suite check PASS (own 49 tests; 31 repo-wide files, no new failure). chain.sh on Thor packs, gates, trains and reads once the build ends.

### 2026-12-24T10:44Z MM: Thor clean-up part B done (PI go "Delete 46 GB")
- 44 items, 46.3 GB, no copy elsewhere: start-test weights and October feature caches. Thor has 100 GB free.
- HAct: training plans done 10:39Z; R2 plans, image features, packing, gate and training follow in chain.sh.

### 2026-12-24T16:56Z MM: HAct first test read: HACT-FAIL
- A minus planner +0.83 [+0.10, +1.75] on R1 (needed +1.0), A minus B +0.16 [-0.13, +0.48] on R2 (needed +0.5); no safety term worse. RESULTS_HACT.md.
- Diagnosis: sees too little (frozen encoder at 4 x 10 cells), not memorising, not mixing. Next: H-HACT-VIEW-1 (finer view, arm B, 2 seeds, 2 to 4.5 h on Thor), needs the PI go and a card.
- Thor /home/nvidia/hact: runs/*/final.pt, work/pack_*.npz, work/infer, read/ kept. Features, trees and optimiser states are deleted after landing.

### 2026-12-24T16:58Z MM: draft card for the finer view, Thor cleaned
- DRAFT_CARD_HACT_VIEW.md (H-HACT-VIEW-1): not sealed, needs the PI go; then code (grid option in hact_data.py and hact_train.py, gate entry), seal, gate, train V s0/s1.
- Deleted on Thor: work/feats.npy 3.5 GB (rebuild 35 min). Watcher stopped. Left: tree_base 457 MB, tree_dev, stack (small, re-creatable).

### 2026-12-24T17:56Z MM: H-HACT-VIEW-1 card sealed, code landed
- PI go "Yes, run it" (17:38Z). Thor: feats_view.sh (features at 8 x 20 in work/v8x20), then run_view.sh: gate, V0, V1, inference, read -> read/READ_VIEW.json. Logs: feats_view.out, suite_view.out, run_view.out.

### 2026-12-24T22:14Z MM: finer view read: VIEW-FAIL; the gain sits in full detail along the path
- V minus B +0.13 [-0.13, +0.40] on R2 (needed +0.5); V minus planner +0.69 [-0.05, +1.65] on R1 (needed +1.0). RESULTS_HACT_VIEW.md.
- Diagnosis (CPU heads, R2): encoder patches 26 x 64 read along each plan's path add +0.66 [+0.27, +1.09] to V; a better head on V's state adds nothing; planning gives 0.2 to 0.6 % of the shared gradient.
- Next: H-HACT-PATH-1 (DRAFT_CARD_HACT_PATH.md, about 4.5 h on Thor), needs the PI go. With it: the path reading per level and a lever for the term weights in hact.py / hact_train.py / hact_gate.py (projection: diag6_fit.py; rigs RIGS_A1.json, MANIFEST_A1.jsonl; R1 rigs still to find), one-pass feature builder (4 x 10 at 1,024 numbers, 26 x 64 at 96), tests with planted faults, seal, gate, train P and PL, read.
- Thor /home/nvidia/hact: runs/, work/infer, work/patch26 (2.7 GB, 8,583 scenes at 26 x 64 x 96, for building arm P) kept. Deleted: work/v8x20 (14 GB, rebuild 35 min). Watcher stopped.

### 2026-12-24T22:46Z MM: H-HACT-PATH-1 card sealed, code landed
- PI go "Yes, build and run" (22:17Z). Thor /home/nvidia/hact: feats_path.sh (4 x 10 cells and all patches at 96 numbers in work/p26x64, 17 GB), suite.sh, then run_path.sh: gate, P0, P1, PL0, PL1, inference, read -> read/READ_PATH.json. Logs: feats_path.out, suite_path.out, run_path.out. Resumable; watch.sh gives the machine back.
- After the read: indep_path.py, four families, land, delete work/p26x64 (17 GB) and work/patch26 (2.7 GB), stop watch.sh.

### 2026-12-25T01:20Z MM: H-HACT-PATH-1 read: PATH-PASS
- P minus planner R1 +2.70 [+1.80, +3.74]; P minus B R2 +2.74 [+2.09, +3.54]; PL minus P R2 +0.43 [+0.19, +0.66]. All controls pass, second program agrees. Arm carried on: PL. `RESULTS_HACT_PATH.md`.
- Limit: R1 is all Las Vegas, median 0.4 m to a training scene. Next: navtest read (draft card, about 2 h, PI go needed), then arm A on top of PL (PI go needed).
- Thor /home/nvidia/hact: work/p26x64 (17 GB) kept until the PI decides on arm A, which trains on it; re-creatable in 36 min. Weights in runs/. Watcher stopped.

### 2026-12-25T06:51Z MM: H-HACT-NAVTEST-1 card sealed, navtest build started on Thor
- PI go 2026-12-25 "Yes, run navtest" (about 2 h, no training). Card `PREREG_HACT_NAVTEST.md`, sha256 951102bf. navtest shares no scene, log or recording with any HAct set or the planner's pool.
- Thor /home/nvidia/hact/work_nt: plans and true scores of the planner for both inference seeds, then features, HAct's picks, read (`hact_read.py navtest`), official scorer on PL's picks. GO file GO_HACT_NAVTEST_20261225.txt.
- Not covered by this go: arm A (imagination), encoder training, more data.

### 2026-12-25T07:41Z MM: navtest reader landed, rehearsed on R1
- `hact_data.py` (feats/pack --site, near, dating), `hact_read.py` (seam, navtest), `stack/tests/test_hact_navtest.py`; Thor scripts env_nt.sh, nt_fans.sh, nt_read.sh, rehearse_nt.sh, nt_rigs.py, label_py_nt.sh, indep_navtest.py.
- Rehearsal: R1 laid out as if it were navtest repeats READ_PATH.json (PL minus planner +2.6366 [1.8689, 3.654]). The planner's plans on navtest equal the banked run bit for bit (first 900 scenes, all scores equal).
- navtest's metric cache was written on Windows; label_py_nt.sh reads its file-name record as a pure path. No score changes.

### 2026-12-25T08:36Z MM: navtest packing reads Windows file names
- First start of `nt_read.sh` stopped at the packing (08:34Z): navtest's metric cache carries its own file name as a WindowsPath. `hact_data.read_windows_records`, tested. The packed planner picks score 85.1862, as the devkit's. Features were done and are kept; HAct had not chosen any plan.

### 2026-12-25T09:41Z MM: H-HACT-NAVTEST-1 read: NAVTEST-PASS
- PL minus planner **+4.63 [+3.87, +5.48]**, devkit 89.74 against 85.12; all six controls, second program and the scrambled-future test pass. PL is adopted as plan scorer. `RESULTS_HACT_NAVTEST.md`.
- Weak point: turn command followed less often (minus 2.9 to 3.3 points), driving direction compliance -0.94. Needs a term in what HAct learns (PI decision).
- Next, needs the PI's go: `DRAFT_CARD_HACT_IMAGINE.md` (arm A on top of PL, about 4.5 h). Then all navtrain scenes with the arm that is ahead.
- Thor /home/nvidia/hact: work_nt keeps packs, picks, devkit rows; its features are deleted (re-creatable in 20 min). work/p26x64 (17 GB) kept for arm A.
### 2026-12-25T1203Z MM: H-HACT2-1 sealed
- PI go "Analyze all weaknisses, improve them then retrain ... 95 + score". Diagnosis `DIAGNOSIS_HACT_WEAKNESS.md`, card `PREREG_HACT2.md`, code `stack/tanitad/models/hact2.py`, `stack/scripts/hact2_{data,train,gate,read}.py`, tests `test_hact2.py`, `test_hact2_gate.py`.
- Thor /home/nvidia/hact: `stage2.sh TAP` makes image cells and packs of the first comparison, `ship_commit.sh` + `suite_h2.sh` + `run_h2.sh Wa0 Ca0` run it, `read_s1.sh` reads it on D. Then `fans_x.sh` for the other 57,814 training scenes (remove the stand-in work2/x.done first), their cells (work2/px, `--basis p1/basis.npz`), pack x, and `run_h2.sh Wf0 Wf1` or `Cf0 Cf1`.
- navtest is read only if the card's bar 3 passes.

### 2026-12-25T14:54Z MM: H-HACT2-2 sealed, X data started
- Wa0 read on D: level with PL as trained, +1.16 when its own predictions are put together by a fixed rule. New levers `--say free|factors`, `--w-sel`; profiles P, Q (planning loss) and M, N (without). Card `PREREG_HACT2B.md`.
- Thor /home/nvidia/hact: `chain_h2.sh` (first card, Wa0 done, Ca0 training) reads itself with `read_s1.sh`. `fans_x2.sh 3` makes plans and true scores of the 57,814 further scenes beside it (yield file YIELD_X, log fans_x2.out, resumable). Then `run_h2.sh Qa0 Na0`, and `run_h2.sh Pa0` or `Ma0`.
- After the plans: `hact2_data.py feats --out work2/px --basis work2/p1/basis.npz --tap 14`, `pack2.sh x`, full runs.
- Reading scripts take the hazard order from `hact2.HAZ` = DAC, NC, TTC, DDC (not the order of `terms`).

### 2026-12-25T15:47Z MM: H-HACT2-1 stage 1 read, neither bar met
- `RESULTS_HACT2_STAGE1.md`. Thor: `chain_h2b.sh` runs Qa0, Na0, the card's choice, then Pa0 or Ma0, reads into work2/READ_S2_TEACH.txt and work2/READ_S2.txt (markers ZZHACT2B_TEACHING, ZZHACT2B_READ).
- The GPU token is only given on a card without any python job, mine too: pause the data job (YIELD_X), start the chain, resume `fans_x2.sh 5` after the launch check. Never copy over a running bash script; use a new name and `mv`.

### 2026-12-25T19:53:31Z MM: H-HACT2-2 teaching read, card H-HACT2-3
- Thor: Ma0 trains (`chain_h2c.out`, marker ZZHACT2B_READ). The full training set is packed: `work2/pack2_x.npz` (57,814 scenes, 684 logs), cells `work2/px`. `chain_full.sh ARM...` makes the full runs and their read.
- Next, before the full run: `Ga0` or `Ha0` of `PREREG_HACT2C.md` (`run_h2.sh`), then its bars; the full run takes the options over if both hold.

### 2026-12-25T21:26Z MM: H-HACT2-2 read, Ga0 trains
- `RESULTS_HACT2B.md`: Ma0 92.86 on D, +1.06 over PL (bar met); imagined minus control +0.34 (bar not met).
- Thor: `chain_h2d.sh` trains Ga0 (gate PASS 21:23Z), reads `work2/READ_S3.txt` (marker ZZHACT2D_READ), then `chain_full.sh` makes one full run and reads `work2/READ_FULL_d.txt`, `READ_FULL_r1s0.txt` (ZZHACT2F_READ).
- Open after that: full seed 1; Ma1 and Na1 for imagination; navtest only if bar 3 of the first card holds.

### 2026-12-25T21:47Z MM: navtest read of HAct 2 rehearsed, card H-HACT2-4
- `thor/nt2_*`: cells, answer-free input files, picks, official scorer, read; rehearsed on R1 (`read/H2_REHEARSAL_NAVTEST.txt`): identical picks to the usual path. `nt2_read.sh` refuses unless bar 3 holds (`nt2_bar3.py`).
- Thor: `chain_h2e.sh` waits for the first full run, trains full seed 1, decides the final arm (`PREREG_HACT2D.md`), reads navtest only if bar 3 holds, then trains Ma1 and Na1 (`work2/READ_S4.txt`).
- Not run: the rescoring of navtest's stored plans (`relabel.py`), blocked by auto mode; not needed, direction comes from the official rows.

### 2026-12-25T23:26Z MM: distance fix read, careful rule sealed
- Ga0 missed its bar (`RESULTS_HACT2C.md`); `chain_h2d.sh` started the full run Mf0 (gate PASS 23:22Z); `chain_h2e.sh` follows with Mf1, the choice of the final arm, navtest only if bar 3 holds, then Ma1 and Na1.
- `nt2_bar3.py` now decides J or S (`PREREG_HACT2D.md`), then careful or built-in (`PREREG_HACT2E.md`), then bar 3; `nt2_read.sh` scores all six forms, `nt2_table.py` shows the other rule beside. 31 checks (`t_nt2.py`) and a rehearsal on R1 pass (`read/H2_REHEARSAL_CAREFUL.txt`).
- Stored scores of `--say factors` heads are 4.5 times the rule (SAY_SCALE); `nt2_careful.py` refuses other heads.

### 2026-12-25T23:45Z MM: a plan is the drive the car makes of it
- Half of the too-close picks had no conflict on the plan as drawn: NAVSIM scores its own car's drive. `tanitad/models/vehicle.py` copies that car exactly (with its quirk: the jerk matrix of `batch_lqr_utils.py` penalises acceleration, not its change). New option `--path driven`, arms D, K (control), E.
- Order now (`thor/chain_h2f.sh`, log `chain_h2f.out`): Mf0 paused by YIELD, Da0, Ea0, choice (`decide.py s5`), full seeds 0 and 1, `nt2_bar3.py`, navtest only if bar 3 holds. Ma1 and Na1 are not in the chain any more.
- If M is chosen, `COMMIT` goes back to d6e325d1 and Mf0 resumes from `runs2/Mf0/ckpt.pt`.

### 2026-12-26T03:03Z MM: training against learning scenes by heart
- Da0 (real drive) gave nothing: -0.04 [-0.30, +0.24] over Ma0. The cause of the lost points is new drives: 3.1 points left on training scenes, 6.3 on D (`thor/gapgen.py`, `read/H2_BY_HEART.txt`).
- New options `--mirror --turn --shift --drop` (training only) and `hact2_read.py infer --views` (several layouts, one set of weights); arms R (all), U (its control), S (without dropout), V (dropout only). Checked on real scenes with planted faults (`read/H2_LAYOUT_CHECK.txt`).
- Order now: Ea0 ends and is read as sealed; `thor/switch_h2g.sh` holds back the full run at `ZZHACT2G_READ` and starts `thor/chain_h2g.sh` (log `chain_h2g.out`): Ra0, choice (`decide.py s6`), full seeds 0 and 1, `nt2_bar3.py`, navtest only if bar 3 holds. If Ra0 misses, `COMMIT` goes back to d6e325d1 and Mf0 resumes.

### 2026-12-26T04:11Z MM: the real drive read, no gain
- Da0 and Ea0 read (`RESULTS_HACT2F.md`): -0.04 and -0.12 over Ma0, neither adopted. Mf0 was started again for one step by the old chain and saved itself at step 2,878; it goes on only if Ra0 misses.
- Ra0 runs since 04:10Z under `thor/chain_h2g.sh` (log `chain_h2g.out`).

### 2026-12-26T06:16Z MM: training against learning by heart read, no gain
- Ra0 read (`RESULTS_HACT2G.md`): -0.15 over Ma0, not adopted. The chain chose recipe M with one layout; Mf0 goes on from step 2,878 since 06:02Z (0.72 s a step, done about 09:50Z), then Mf1, then bar 3 and navtest only if it holds. Log `chain_h2g.out`.
- No-training reads of what still costs points are in section 4: more scenes and several heads are the levers left; neighbour averaging and refitting the beliefs are ruled out. The navtest reader was run again on R1 with its new option empty: same bytes as before.

### 2026-12-26T06:45Z MM: two older pictures, card and code
- The picture of 0.5 s ago is worth 1.42 points on D, so La0 (`PREREG_HACT2H.md`) also reads those of 1.0 and 1.5 s ago (NAVSIM's own input, stored for 57 % of the training scenes, for all of R1 and navtest). New option `--older` (0 or 2) in `hact2.py`, trainer, reader and gate; `hact2_data.py older` names the pictures and the car's recorded places in a pack; `feats --back 4` for R1 and navtest. Older arms are the same bit for bit.
- `thor/switch_h2h.sh COMMIT` stops Mf0 (it saves itself) and starts `thor/chain_h2h.sh` (log `chain_h2h.out`): La0, its read, recipe L or M, full seeds 0 and 1, bar 3, navtest only if it holds.

### 2026-12-26T10:24Z MM: two older pictures read (no gain); the picture encoder learns next
- La0 gave -0.14 [-0.70, +0.37] where both older pictures exist (`RESULTS_HACT2H.md`); Mf0 went on from step 7,584 (`chain_h2h.sh`, lines in `switch_h2h.out`).
- New card `PREREG_HACT2I.md`: Tf0 and Bf0 start from `runs2/young_Mf0_7779.pt` (Mf0 after 3 passes). Trainer options `--eye-rank --eye-blocks --eye-lr --start --start-file --weights`; `hact2_data.py feats --eyes RUN/final.pt` makes the numbers per patch of a taught encoder, and `hact2_read.py` refuses those of any other encoder.
- `thor/switch_h2i.sh COMMIT` waits for Mf0 to finish and be read, holds Mf1 back and starts `thor/chain_h2i.sh` (lines in `switch_h2i.out`, prefix ZZHACT2J_): Tf0, Bf0, `eyes_read.py`, form, bar 3, navtest only if it holds.
- Deleted on Thor, all re-creatable from `thor/`: `work2/pack2_*_o.npz`, `work2/p_r1b` (`older_data.sh`), `pack2_dnop.npz`, `pack2_dnold.npz`, `infer/VIEWS_Ma0_d.npz`, `infer/La0_dnold.npz`, `infer/Ma0_dnop.npz`, `work2/trial` and a rehearsal stand-in: about 6.7 GB.

### 2026-12-26T12:40Z MM: first full run of HAct 2 read, 93.73 on D; the encoder run trains
- Mf0 (82,977 scenes) is done, `runs2/Mf0/final.pt` sha256 b61d8b2437c57e6b...: `RESULTS_HACT2_FULL0.md`, reads made by `thor/freads.sh` and `thor/limits.py` from stored picks.
- Tf0 got its launch pass at 12:36Z and trains; lines in `switch_h2i.out`. Mf1 is held back on purpose (the ZZHACT2I_FAIL line in `switch_h2h.out` is that).

### 2026-12-26T14:29Z MM: simulated scenes (SimScale) on their way to HAct 2
- PI go for the data: the PI's Google Drive as the store, Thor chunk by chunk. `SIMSCALE_DATA.md` has the rules and checks.
- Thor runs `sim/sim_chain.sh 0 95` (log `/home/nvidia/hact/sim/chain0.out`, prefix ZZSIM_; resumable; `YIELD_SIM` in `/home/nvidia/hact` keeps it off the GPU). Packed scenes land in `sim/keep`. It fetches from Hugging Face until Thor can read the Drive (rclone remote `sim`).
- Open with the PI: one run of `SimScale_to_Drive.ipynb` (Drive folder `TanitAD_SimScale`) and a read permission for Thor.
- Next: merge the archives' packs into one training set, a loader for its pictures, the card of the training arm after H-HACT2-9 is read.
- Deleted on Thor (own, re-creatable): `sim/meta/pdm0.tar.gz` 3.2 GB, `sim/t24/front.tar` 1.4 GB, `tree_dev6` 0.46 GB, `smoke2_imagined` 0.17 GB.
- 14:35Z: deleted Thor `/home/nvidia/hact/work/p26x64` (17 GB, patch features of the first scorer, rebuilt by `feats_path.sh` in 36 min) so that tonight's picture features of Tf0 (13 GB) and the simulated scenes fit.

### 2026-12-26T15:15Z MM: simulated scenes can be trained on; first look at Mf0 there
- Code: `hact2_data.py join` (archives -> one pack + list of pictures), picture source `file`, cell folders with pictures only; gate checks follow. Own tests 75 pass (`tree_dev8` on Thor). COMMIT on Thor stays 1b5ed2857ee7 until `chain_h2i.sh` has ended.
- Join on Thor: see `sim/sim_zero.sh` and `sim/sim_try.py` for the call; before a gate run `sim/sim_rescore.sh PACK WORK ROOT` and `HACT_METRIC_CACHE=ROOT`.
- Next: card of the arm with simulated scenes (after H-HACT2-9), gate profile with its scene count, suite, launch.
- 15:20Z: the planner step of sim_chain.sh doubles the step time of a training beside it (7.7-9.3 s instead of 4.5 s, 5-6 min per archive): Tf0 ends about 50 min later (~20:15Z). Kept on purpose: the simulated scenes are the longer path. SIMSCALE_DATA.md changed on E:, goes with the next hold.

### 2026-12-26T15:32Z MM: card and chain for the arm with simulated scenes (H-HACT2-10)
- Card `PREREG_HACT2J.md`. Gate profiles h2-Zf*/h2-Af* (T/B recipes, third pack). Launcher `thor/run_h2.sh`, chain `thor/chain_sim.sh` (waits for chain_h2i.sh to end; then rehearsal of the new gate, Tf1 as the seed owed, join when ZZSIM_CHAIN_DONE, Zf0 or Af0, `thor/sim_read.py`, bar 3, navtest). On Thor: `COMMIT.sim` = new code, `COMMIT.enc` = 1b5ed2857ee7, log `chain_sim.out`, prefix ZZSIMRUN_.
- Found: the test that compares launcher and gate was skipped on Thor (the launcher is not in that tree) and could not have passed since the launcher reads the trainer's source; repaired, passes for all 76 arms. The gate itself compares the options at every launch, so no run was affected.
- The chain deletes numbers per patch of the learning encoders after their last use (made again by run_h2.sh), logged in `sim/DELETIONS.log`; disk is the tight resource (36 GB free, 17 GB for the scenes to come).
- 15:38Z: `chain_sim.sh` started detached on Thor and waits for `chain_h2i.sh`; suite of d5d0cf08489a runs (`suite_sim.out`). `sim/t_late.sh` tests when the planner step may use the GPU beside a training (8 of 8 pass). chain_sim.sh, sim_fan.sh changed after the landing: next hold.

### 2026-12-26T15:49Z MM: suite of the simulated-scenes code, second try
- d5d0cf08489a: suite FAIL (`test_text_encoding_is_explicit`, one `open(..., "w")` in `tests/test_hact2.py`); repaired. After shipping, `COMMIT.sim` names the new commit; `chain_sim.sh` reads it when it needs it.
- 16:01Z: suite of 7a661d4d908b PASS (5 own, 31 repo-wide test files; `gate/G-SUITE_7a661d4d908b.json` on Thor), `COMMIT.sim` names it. Deleted on Thor: `tree_d5d0cf08489a` (in git), `sim/try/rr`. 5 of 66 archives done, Tf0 at step 2,500.
- 2026-12-26T19:57:55Z Tf0 (picture encoder learns) finished: step 5,186 of 5,186, final.pt sha256 ebe4042007d02d20, 7.3 h, 5.07 s per step beside the scene preparation. Its pictures and scores on D are being made, then the twin Bf0 (about 7 h). Simulated scenes: 18 of 66 archives ready, 20 minutes each beside a training, so the end is about 09-10Z on 12-27, not 06-07Z. Own leftovers deleted on Thor (1.3 GB, sim/DELETIONS.log). Next: ZZHACT2J_ARM Tf0, then Bf0, then READ_EYES.
- 2026-12-26T20:30:24Z EARLY READ of Tf0 (MEASURED, open-loop PDMS, D 8,424 scenes / 75 logs, log bootstrap; one training seed; work2/READ_EYES_early.txt on Thor, Mf0 put in for the twin): Tf0 94.17, Mf0 93.73, PL 91.79, planner 87.74. Tf0-Mf0 +0.44 [+0.15,+0.75], NC +0.21 and TTC +0.97 separated better, DAC +0.18 not separated, EP -0.23 not separated, command -0.48 [-0.87,-0.14] separated WORSE. R1 95.78, +0.48 [-0.05,+0.99]. Bar 2 of card 9 met on these numbers; bar 3: J-Tf0 -0.05, so Tf0 alone. Bar 1 (against the twin Bf0) is NOT read: the line 'claim NOT MET' in that file compares with Mf0 and is not bar 1. By heart: tr4k 95.42 against D 94.17. Points missing on D: progress only 3.31, too close only 0.89, collision 0.83, off the road 0.81. More reads: treads.sh -> work2/s10r (treads.out). Bf0 in its gate since 20:28Z, end about 04Z.
- 2026-12-26T20:30:39Z Time of Bf0 put right: it uses the stored numbers of the published encoder (about 0.9 s per step), so gate + 5,186 steps + picks end about 22:30Z on 12-26, not 04Z on 12-27 as in the two lines above.
- 2026-12-26T20:36:29Z All reads of Tf0 made (work2/s10r on Thor; copies F:/TanitAD-scratch/hact/w8/s10r). Draft with open places for the twin: F:/TanitAD-scratch/hact/w8/RESULTS_HACT2I.draft.md. Worse rows of Tf0 against Mf0: turn command on D -0.48, heading error on R1 +0.64 degrees. Distance to the road user ahead better in 23 of 28 rows. Scene chain put in a new version (sim/sim_chain.sh, tested with stand-ins by sim/t_chain2.sh): fetching runs ahead on its own, at most 5 archives, not under 26 GB free; before, the line stood still while the planner step waited. The line gives 4 to 8 MB/s, 21 minutes per archive of 9.4 GB, and is the bottleneck: 47 archives = about 16 h, end about 13Z on 12-27. More connections do not help (8: 3.7, 24: 6.5, 32: 5.3 MB/s with a reset). The Drive way carries 3.5 GB per archive instead of 9.4 and would save about 5 h; it needs the PI (rclone yes, the notebook run, the sign-in). After the read with recipe T, work2/px (18 GB, made again in 3 h) is needed by nothing: room.
- 2026-12-26T21:46:41Z rclone 1.76.1 (linux arm64, zip sha256 3eef4b7ed3f71f9d, same in the list on rclone.org and on the GitHub release) installed on Thor as sim/rclone after the PI's yes. sim/t_drive.sh PASS (six ways the fetch can go: no settings, settings without sign-in, on the Drive, not there, damaged copy, small file there before the big one). The sign-in link through the tunnel leads to Google with the read-only scope. New notebook SimScale_to_Drive_v2.ipynb on the PI's Drive (id 1z949XixRgLU74R_9ds2CjXXKz75XI5Iz): part 0 from 065 down to 024, then part 1, so that it meets Thor coming up; t_nb.py PASS; the first notebook, never run, is in the Drive's trash. Open with the PI: sign-in (rclone config create) and Run all in Colab. Without them the chain goes on from Hugging Face as before.

### 2026-12-26T22:14:51Z MM: the learning encoder read, the arm with the first simulated scenes
- H-HACT2-9 read: claim NOT MET (Tf0 minus Bf0 +0.03), recipe MET (+0.44 over Mf0, Bf0 the same). Final form Tf0 alone; `chain_h2i.sh` reads navtest once (log `switch_h2i.out`).
- New: `y3.sh` (Mf0 after 3 passes: D 93.91, so passes 4 to 8 learn by heart). `RESULTS_HACT2I.md` holds everything but navtest.
- New arm Xf0 (`PREREG_HACT2K.md`): `chain_dose.sh` on Thor, log `chain_dose.out`, prefix ZZDOSE_. It joins the archives 000 to 019 now, waits for `chain_h2i.sh`, then about 2.5 h of GPU. `chain_sim.sh` (new version) waits for it, then the gate rehearsal, then Tf1 or Bf1 while scenes are missing, then Zf0.
- Google Drive: rclone is on Thor, sign-in and notebook are open with the PI.
- Deleted on Thor: `runs2/y3` (two links).
- 2026-12-26T22:45:57Z The PI is away with a laptop that cannot reach Thor. New way for the Drive copies without any sign-in on Thor: the dev box has the same Google Drive mounted; drive_relay.sh (running there as a background task of the MM session, copy F:/TanitAD-scratch/hact/w9/drive_relay_run.sh) hands each archive in TanitAD_SimScale/front to Thor when the chain asks (sim/drive_in.sh, checksum before the chain sees it). sim_chain.sh v3 runs since 22:45Z: any order, Drive copies first, else Hugging Face; test sim/t_chain3.sh PASS (it found two faults first: a failed archive blocked the queue at low disk, and each file went twice). NOT yet seen with a real archive: speed and what the Drive client's cache does to C: (starts only with 6 GB free there, stops under 3 GB). rclone on Thor stays unused. The notebook still has to be started by the PI.
- 2026-12-26T22:57:43Z PI: "why do you need colab? use the thor". Colab, the notebook (in the Drive's trash) and the hand-over from the dev box (stopped) are dropped; the scripts stay as record. Thor downloads from Hugging Face directly. MEASURED: cable 2.5 Gbit/s, Hugging Face 7.8 MB/s with 24 connections (2.7 with one, Wi-Fi 0.6), so the home line is the limit: 20 to 21 minutes per archive, 42 to fetch, end about 13:30Z on 12-27. The chain stood still for want of disk (rule 26 GB); it now fetches from 14 GB free (10 if none waits). Running again since 22:57Z.

### 2026-12-27T00:28:25Z MM: navtest read, HAct 2 at 92.12
- `RESULTS_HACT2_NAVTEST.md`: Tf0 92.12, minus PL +2.37 [+1.84, +2.92], bar 4 PASS; 2.88 points to 95. Adopted in place of PL (MODEL_REGISTRY section 32). Second read of navtest by a HAct scorer.
- Safety terms are level with the published reference (99.1, 98.2, 96.4); the gap to it is progress (87.5 against 91.4). Next: diagnosis of progress on D, own card, arms of about 1.3 h on stored picture numbers while the scenes are being made.
- `chain_dose.sh` goes on by itself (pictures, Xf0, read), then `chain_sim.sh`.
- Second copy of the weights: dev box `F:/TanitAD-scratch/hact/models/hact2_Tf0_final.pt` (sha256 ebe40420...).

### 2026-12-27T00:45:54Z MM: why progress is short
- `DIAGNOSIS_HACT2_PROGRESS.md`: beliefs calibrated, not sharp; truth about safety +3.23 on D, progress by itself +0.71. The 96.00 in two results files is explained and entered in the RETRACTION_LOG.
- Draft card `DRAFT_CARD_HACT2L.md` (teachers Of0, Of1, student If0). Code in `F:/TanitAD-scratch/hact/stack` (hact2.py, hact2_train.py, hact2_gate.py, hact2_read.py, two test files), originals in `F:/TanitAD-scratch/hact/w10/bk`, its `run_h2.sh` in `F:/TanitAD-scratch/hact/w10/hold_code`. NOT landed, NOT tested: auto mode refused the upload of the changed gate with its tests to Thor; the PI is asked. Do not land that stack folder before.
- On Thor: `tree_dev10` (copy of tree_c57dce031e61, 458 MB, own) waits for that answer; delete it if the answer is no.
- 2026-12-27T00:50:21Z Landed ee15f56c (diagnosis of progress, draft card L, two entries in the RETRACTION_LOG). Auto mode refused twice: the upload of the changed launch gate with its tests to Thor (the PI is asked), and a builder edit of mine that would have replaced the check "hold exists" by a delete (dropped; new hold name dw used instead; hold_deepbank_dv stays as an unused folder). Deleted on Thor, own: work_ntr/p2 numbers (1.3 GB), 16 pick files of closed small arms (640 MB).
- 2026-12-27T01:04:09Z Xf0 (H-HACT2-11) did NOT train: G-CLOCK stopped on a KeyError. Cause: the gate knows simulated scenes only as plain pictures (state "only_pictures"), Xf0 reads them as stored numbers per patch. All other checks PASS; the data are right (17,818 of 17,818 scenes carry their own mark). My rehearsal covered the profile of Zf0 only. Repair written, not run: F:/TanitAD-scratch/hact/w10/fix_gate (gate + test, on the landed version, without the teacher's options). It changes the launch gate, so its upload and tests wait for the PI, asked together with the teacher's. work2/pec deleted (11 GB, 18 min to make again). chain_sim.sh went on by itself: rehearsal of Zf0's gate, then Tf1.
- 2026-12-27T01:37:20Z Rehearsal of Zf0's gate (104,303 scenes): all six checks as expected (G-LIVE only for the count), then a stop while writing the pass file: data_print wants cells.npy, a pictures-only set has none. Zf0 can NOT start on c57dce03. Added to the repair in w10/fix_gate (binds frames.json and every .pics.bin/.npz instead), with a test; not run. Zf0 needs it when the scenes are ready (about 14 to 15 German time). Tf1 trains meanwhile.

## 2026-12-27T07:02:35Z launch gate repaired for simulated scenes (hold dx)
- PI, 2026-12-27: "Yes, test and use" (upload of the repaired gate and of the teacher arm's code to a test folder on Thor, their tests, and use of the repaired gate for Xf0 and Zf0 if they pass; the teacher arm is tested only).
- Repair: `hact2_gate.py` `with_simulated` and `data_print`, two new tests. Tests in `tree_devfix` on Thor's CPU, plus `sim/realcheck.py` on the real packs.
- `thor/chain_sim.sh` second version: Tf1 can be laid aside and goes on from its saved step; it steps back when all scenes are ready and is finished after the long run. Order on Thor: suite of this commit, Tf1 aside, `chain_dose.sh` again (pictures 18 min, Xf0), `chain_sim.sh` (rehearsal, Tf1 until the scenes are ready, Zf0, read, navtest if earned, rest of Tf1).
- 2026-12-27T07:08:10Z Landed 0288f41c (gate repair, chain_sim.sh second version). Repair tests on Thor (tree_devfix): 80 passed, 1 skipped as before; the two new tests fail on the old gate, as they must; real packs: no reason on three packs, 65 files bound. Suite of the commit runs; `switch_fix.sh` (log switch_fix.out, ZZFIX_) then lays Tf1 aside and starts chain_dose.sh + chain_sim.sh. Teacher arm (tree_dev10, files in F:/TanitAD-scratch/hact/w10/teach): all tests pass (64 + 25, 1 skipped) after two small repairs (a test's missing field; the refusal of a teacher as car now comes before the GPU is touched). NOT landed, NOT trained: the PI's yes covers its tests only.
- 2026-12-27T07:17:25Z Suite of 0288f41c PASS (07:15:52Z). Tf1 laid aside at step ~3,000 (runs2/Tf1/ckpt.pt), chain_dose.sh and chain_sim.sh started 07:16Z (old logs: chain_dose.1.out, chain_sim.1.out). Next: pictures 18 min, Xf0 gate and training, read; then rehearsal, Tf1 until the scenes are ready, Zf0.
- 2026-12-27T07:49:29Z Xf0: gate PASS 07:47:11Z on 0288f41c (all seven checks), training started.

## 2026-12-27T09:42:30Z first simulated scenes read (hold dy)
- Xf0 (H-HACT2-11): claim NOT MET, D +0.04 [-0.10, +0.19]; held-back simulated scenes +6.66. `RESULTS_HACT2K.md`, rows H-HACT2-11 READ and D-HACT2-SIM-5. Checks without a GPU: `thor/sim_{likeness,heart,moving,brake,raw,rec,gapfeat}.py`, `thor/s12reads.sh`.
- The rehearsal of Zf0's launch gate stopped at 09:33:02Z before the gate itself (ZZGATEREH_FAIL caches): its scoring caches folder still held the 40 scenes of the first rehearsal. Only the rehearsal uses that folder; Zf0's own caches go to `work2/rescore_s` and `work2/mc_s`, which do not exist yet. So the repaired gate has passed for Xf0 and its two repaired parts ran on Zf0's kind of data (sim/realcheck.out), but Zf0's gate has NOT run as a whole. A failure there stops the chain (ZZSIMRUN_FAIL) and costs no training.
- Deleted on Thor: sim/gate_reh/{rw,mc,ps,live_*,s.npz} (1.6 GB, own, logged).
- Running: Tf1 (from step 3,024) until all 66 archives are ready, then join, caches, Zf0.
- Open question to the PI: teacher arm (H-HACT2-12), and whether it goes before the long run.
- 2026-12-27T09:45:03Z Landed 1f97e244 (H-HACT2-11 READ, D-HACT2-SIM-5, hold dy; next letter dz). Prepared on the dev box only, nothing uploaded: F:/TanitAD-scratch/hact/w11/teach/{chain_teach.sh,teach_read.py,run_h2.teach.sh,halves.py} for H-HACT2-12 (bars tested on made-up numbers, chain checked for syntax only). On a yes: seal PREREG_HACT2L.md from the draft, whole-file run of both HAct 2 test files on Thor, land code + scripts, ship to its own tree (COMMIT.teach), suite, lay the running arm aside with YIELD as switch_fix.sh does, start chain_teach.sh as chain_dose.sh, then chain_sim.sh, which waits for it. The PI is asked whether it goes before the long run. Waiter: brcm992rb (Zf0's gate verdict, Tf1 aside, failures).

## 2026-12-27T10:07:10Z teacher arm sealed and landed (hold dz)
- PI, 2026-12-27, on adding the teacher arm's code and its two launch-check options to the repo and training it on Thor before the long run: "Yes, teacher first". Card `PREREG_HACT2L.md`.
- Code: `hact2.py`, `hact2_train.py` (`--truth`, `--soft`, `--soft-file`), `hact2_gate.py` (their G-DVB and G-LIVE entries, profiles h2-Of0, h2-Of1, h2-If0), `hact2_read.py` (`infer --knows`, `soft`), both test files. Both whole test files pass on Thor's CPU (`tree_dev10`, byte for byte this code).
- Thor scripts: `thor/chain_teach.sh` (runs under the name chain_dose.sh; lines ZZTEACH_, ZZTEACHREAD), `thor/teach_read.py`, `thor/halves.py`, `thor/switch_teach.sh` (lines ZZFIX_), `thor/chain_sim.sh` third version (no rehearsal of the gate when all scenes are there), `thor/run_h2.sh` with arms O and I. The commit is in COMMIT.teach; COMMIT.sim (0288f41c, for Zf0) is untouched.
- Order on Thor: suite of this commit, Tf1 aside, teachers, bar 1, beliefs, student, bars 2 and 3 (about 4 h), then chain_sim.sh: Zf0, read, navtest once if earned, rest of Tf1.
- 2026-12-27T10:12:03Z Landed 3c253b04 (hold dz, next letter ea), shipped as tree_3c253b04425a (COMMIT.teach). Tests on Thor 64 + 25 passed, 1 skipped. Reader tried on stand-ins with known answers (Mf0 as student: -0.41 against Bf0; Bf0 as teachers: 0.00). suite_teach.sh and switch_teach.sh run (logs suite_teach.out, switch_teach.out); then chain_dose.out holds the teacher chain (ZZTEACH_, ZZTEACHREAD), chain_sim.out the long run.

## 2026-12-27T10:29:14Z launch check repaired for the teacher arm (hold ea)
- All 66 archives are ready since 10:26:25Z. Of0 refused at 10:26:07Z (row D-HACT2-GATE-2). The file YIELD on Thor holds the long run back (set 10:27:06Z by the MM); chain_teach.sh takes it away once it has the machine. chain_sim.sh goes on with its rehearsal, join and caches and then waits for the machine for up to 4 h.
- `thor/start_teach.sh` (log start_teach.out, ZZSTART_) starts the teacher chain when the suite and the lever check on the real packs (sim/dvb.out, ZZDVB) have passed.
- 2026-12-27T10:31:29Z Landed 96356c46 (hold ea, next letter eb), shipped as tree_96356c468156 (COMMIT.teach). Running on Thor: suite_teach.sh, dvb_loop.sh (lever check on the real packs, waits for the machine), start_teach.sh; the long run's rehearsal has the machine since 10:26Z. YIELD set (long run held). Note: with all 66 archives in it the rehearsal may pass every check; its last line then reads NOT OK with an empty list, which means passed.
- 2026-12-27T11:15:56Z Of0: gate PASS 11:14:11Z on 96356c468156, training started. Dry run of the student's gate on the CPU: sim/dvb/dry_if0.out; hold eb is built only after it (F:/TanitAD-scratch/mm_land_db/mk_hold_deepbank_eb.py).

## 2026-12-27T13:21:53Z launch check repaired for the student (hold eb)
- Long run Zf0: its rehearsal passed all checks on all scenes (sim/gate_reh/gate.log, 11:01:32Z; the line "NOT OK {}" only means that not even the count was refused). Join, held-back pack and scoring caches are ready (work2/pack2_s.npz 56,907 scenes, pack2_held.npz 914, mc_s). chain_sim.sh runs again and waits for the teacher chain.
- Teachers: started 11:06:21Z by hand after their lever check had passed on the real packs (start_teach.sh had asked for the student's as well), commit 96356c468156. The student If0 takes the commit that is in COMMIT.teach when its turn comes; chain_teach.sh reads code for beliefs and reads from the commit it started with.
- Teachers read 12:39:57Z: bar 1 NOT MET, +0.07 [-0.19, +0.29] on D; no student, lever closed (`RESULTS_HACT2L.md`, row H-HACT2-12 READ). My dry run of the student's checks stopped (own process), not needed.
- Long run Zf0: launch check PASS 13:15:33Z on 0288f41cbf23, 8,742 steps at 4.6 s, done about 00:30Z on 12-28; then chain_sim.sh reads it by itself.
- Next, without the GPU: how finely the encoder's stored numbers hold the road's edge (`DRAFT_CARD_HACT2M.md`, section 4). Labels from the scoring caches ($MC, 0.09 s each).
- Own data on the Thor to clear after that: sim/phys (features, poses, 4,011 scenes in two parts), sim/dry_if0.
- 2026-12-27T13:37:32Z Landed 09b0235e (hold eb; the lander's own last line is missing because my time limit cut its wrapper, 36 of 36 files compared with the remote commit). Road edge read from the encoder's stored numbers by a small net (6,000 training scenes, D 2,000): median error 0.20 m at 6-9 m, 0.25 at 12-16, 0.35 at 20-25, 0.60 at 30-40; another scene's picture 2.5-2.8 m (sim/phys/fit_*.log). Next: rmap.sh (fine road map from the pictures laid under every plan, beside Bf0's and Tf0's own belief, D). EXPECTATION written before the read: +0.1 to +0.4 PDMS on D; control with another scene's road near 0; true road on the grid +0.5 to +0.8.

## 2026-12-27T14:07:45Z road lever closed, data question queued (hold ec)
- Road: edge read finely from the stored numbers, picks +0.01 [-0.10, +0.12]; card M closed before sealing.
- `chain_thin.sh` (log chain_thin.out, prefix ZZTHIN) waits for the long run: after ZZSIMRUN_TRAINED it sets YIELD so that the rest of Tf1 waits, after chain_sim.sh has ended it checks and trains Sa0 (sim/thin_gate, runs2/Sa0), reads (work2/READ_THIN.txt, line ZZTHINREAD) and lets Tf1 go on.
- Further recorded moments: 146,309 outside Las Vegas; archives openscene-v1.1/openscene_sensor_trainval_camera_0 .. 199.tgz, 1,242 GB. Not fetched; needs the PI's OK.
- 2026-12-27T14:17:49Z PI, on the question whether the OpenScene training pictures may be downloaded from Hugging Face onto the Thor if the night's test (H-HACT2-14) reaches its pass mark: "Yes". Covers only MOMENTS COUNT; "between" needs a new question.

## 2026-12-27T14:29:54Z download of further moments armed (hold ed)
- PI, 2026-12-27: yes to the OpenScene pictures onto the Thor if the night's test reaches its mark (GO_OPENSCENE_20261227.txt). "Between" is not covered.
- Thor /home/nvidia/hact/open: `open_chain.sh` (chain.out, ZZOPEN) waits for ZZTHINREAD and starts only on MOMENTS COUNT; `open_trial.sh` (trial.out, ZZOPEN_TRIAL) runs the planner step on 58 stored scenes as soon as the lock is free; without its OK the chain stops at its first planner step.
- 200 archives, 1,242 GB streamed, about 32 h; 348,501 pictures (about 73 GB) pass the disk, about 18 GB stay in open/keep. The disk has 26 GB: before the end about 15 GB must be made free (candidates: sim/keep if the simulated scenes bring nothing, thin packs, px after its last use).
- Still to do for training on them: `join` cuts everything after 4 s (right for simulated scenes, wrong for these), so it needs an option for recorded scenes; a gate profile with the new scene count; a card.
- 2026-12-27T14:30:47Z deleted own temp: F:/TanitAD-scratch/hact/w13/standin.tgz (185 MB)

## 2026-12-27T15:19Z outputs per level, horizons, evidence film (hold ee)
- PI, 2026-12-27: evidence film with overlays, bird's-eye view and the levels' outputs; then: maps look implausible, check the horizons, describe the output interfaces. Answer: `HACT2_OUTPUT_INTERFACES.md` and RETR-2026-12-27-HACT2-HORIZON.
- Film: Thor /home/nvidia/hact/video (render.sh 48 6, about 4 minutes on the processor), copies on the dev box C:/Users/Admin/evidence_video/. Never into git.
- `DRAFT_CARD_HACT2P.md` (strategic 6 to 30 s, named manoeuvres, pick tied to the tactical goal) needs the PI's yes: new outputs and losses.
- Unchanged and running on Thor: chain_sim.sh (Zf0), chain_thin.sh (Sa0 next), open/open_trial.sh, open/open_chain.sh.

## 2026-12-27T1707Z: HAct 2, joint arm Jf0: code, labels, card, poster (hold ef)

* PI go 2026-12-27 15:27Z: strategic level of 6 to 30 s, both data sets, any set of cameras, a poster. Card H-HACT2-15 = `PREREG_HACT2P.md`, sealed.
* Code: `hact2.py` (sets of cameras, words of the levels, price of the tactical goal), `hact2_train.py`, `hact2_gate.py` (profile `h2-Jf0`, new levers measured, our own set checked), `hact2_read.py` (`look`, `own`), `hact2_levels.py` (labels for navtrain scenes from the logs and the map), `hact2_own.py` (scenes of our augmented set), the rule file they use (`build_v10_labels.py`).
* On the Thor: labels `/home/nvidia/hact/work2/lev/`, our scenes `/home/nvidia/hact/work2/own/{train,eval139}/`. 38 training clips left out because 11 held-out clips show the same speed curve as a training clip.
* Queue: `chain_joint.sh` starts Jf0 after Sa0 is read, before the rest of Tf1. Then `joint_read.py` and `fam_joint.sh`.
* Known limit: the planner that offers the plans reads one fixed 120 degree picture. Next lever for cameras: plans from a source without a picture.
* Launch check rehearsed on the Thor's processor with every 25th scene, small batches and a light stand-in for the encoder: build check (all settings measured as declared), live, label, reader and restart checks pass; planted faults caught. It found two faults that would have stopped the night: sums over cameras in 16-bit numbers, and the price measurement with cameras.
* Picture-free plans (`thor/fixed_plans.py`, 240 scenes of D, official scores): best of 149 fixed plans for the speed 94.7, of 596 95.2, best of the planner's 149 99.1. The planner cannot simply be replaced by driven paths; varied pace is tested next.
* Poster: `poster/HAct2_poster.pdf`.
* Deleted (own, can be made again): Thor `/home/nvidia/hact/p/` test folders tmp_old_a..d, tmp_new_a..e, tmp_gate_a, tmp_own_a, tmp_q_g, tmp_q_gate, tmp_q_levels, tmp_lab, dry, dryclock, drydvb, drynew (2.3 GB); Thor `/home/nvidia/hact/video/` working parts (0.7 GB), dev box `w14/video/*.png`. Left on the dev box: `F:/TanitAD-scratch/hact/w15/poster/prof` (browser profile of the poster render).

## 2026-12-27T1721Z: HAct 2, joint arm Jf0: test record repaired (hold eg)

* The test record of 4ac9fd89 failed on two test files, so the starter did not queue Jf0: three text files were opened without a named encoding, and `test_hact2_levels.py` was skipped as a whole on the training python (no scipy, no shapely). Now 9 of its 22 tests run there with a stand-in for scipy's curve, held against the real one (1e-12) on the label python, where all 22 pass. All other files of ours were green.
* `thor/start_joint.sh` queues `chain_joint.sh` only after a passed record and a dry call without refusals.
* Picture-free plans with varied pace (`thor/fixed_plans2.py`, the same 240 scenes): best of 149 96.1, best of 596 97.0, the planner's 149 99.1. What is lost is progress (0.91 and 0.93 against 0.98). Next: plans from HAct 2's own goals (`thor/goal_plans.py`), running on the processor.

## 2026-12-27T1844Z: Jf0 queued; plans without a planner; my wrong time grid (hold eh)

* The test record of 8d02b48e passed; `chain_joint.sh` runs on the Thor since 17:33Z and waits for the data question's arm Sa0 (chain_joint.out, prefix ZZJOINT).
* The numbers on picture-free plans in the two sections above (94.7, 95.2, 96.1, 97.0, "progress is lost") do not hold: RETR-2026-12-27-PLANGRID-2. Corrected: `read/H2_PLANS_FREE.txt`.
* Card H-HACT2-16 (`PREREG_HACT2Q.md`): HAct 2 without the planner. Runs on the Thor's processor since 18:41Z (`p/freerun.sh`, freerun.out: ZZFREEREAD), about 2 hours.
* Official scores and HAct 2's scores judge every plan on its own (`thor/plan_alone.py`: differences 0.0 and 3e-8), so sets of plans can be joined afterwards.
* Deleted on the Thor (own, can be made again, 1.3 GB): /home/nvidia/hact/p/ drylive, drynew_cams_w_far, drynew_declared_refuse, drynew_w_man_p_goal_own, dryckpt, dryfp32new_declared, drybf16new_declared, fake, Cf0, tmp_q_test_hact2_own.

## 2026-12-27T2134Z: HAct 2 does not need the planner (hold ei); the arm with own latent spaces is being built

* H-HACT2-16 READ: 7,943 scenes, planner not needed +0.07 [-0.42, +0.59], not better without it; more progress, less care, worse above 10 m/s (`RESULTS_HACT2Q.md`). Follow-up on R1 (four families, a price on HAct 2's own doubt) runs on the Thor's processor (`p/free_r1.sh`, freer1.out: ZZFREER1READ).
* The poster's row on H-JEPA said "close"; "partly" is right (`poster/HAct2_poster_v2.pdf`).
* Card H-HACT2-18 (`PREREG_HACT2S.md`): a price on HAct 2's own doubt, chosen on R1, read once on D; both run on the Thor's processor (`p/free_r1.sh`, `p/free_d.sh`, freed.out: ZZFREEDREAD).
* PI go, 2026-12-27: "Yes, build and run", every level in a latent space of its own, one run on the Thor after Jf0. Code and card come with hold ej; how its setting is chosen was written down before the comparison was read (`read/H2_OWN_SETTING_RULE.md`).

## 2026-12-27T2157Z: every level predicts in a latent space of its own (hold ej)

* PI go, 2026-12-27: "Yes, build and run", to the version in which each level gets its own latent space, one training run on the Thor. Card H-HACT2-17 (`PREREG_HACT2R.md`), option `w_spread`, profiles h2-Fj0 (recipe of Jf0) and h2-Ft0 (recipe of Tf0). Off, the model is bit for bit the one before (five kinds of model, `thor/own_ident.py`).
* `chain_own.sh` on the Thor (prefix ZZOWN, chain_own.out) waits for Jf0's read, picks the recipe by the card's rule, then gate, training with a stop line (`own_guard.py`), reads (`space_read.py`, `own_read.py`), then the second seed Tf1 goes on.

## 2026-12-27T2351Z: a price on HAct 2's own doubt brings the care back (hold ek)

* Deleted on the Thor, own test data, results banked in `read/H2_OWN_CHECK.txt`, 22:05Z: `/home/nvidia/hact/q/{mut, small.pt, dry*, reads_J, reads_T, fake, tmp_*}`, 5.8 GB in all. Kept: `q/tree`, the output files.
* 22:18Z: `chain_own.sh` started detached on the Thor, commit 06556e16, suite record PASS (own 9, repo-wide 31), no refusal for Fj0 or Ft0. The build check was repeated on the processor with `w_spread` 0.002: as declared for both recipes. Its two folders (`q/dry[JT]new_declared`) deleted afterwards.
* 23:46Z: H-HACT2-18 read on D: CARE IS BACK: YES, BETTER: NO (`RESULTS_HACT2S.md`). First try of the R1 read stopped because a numpy string went to the scorer's older Python; `free_r1.py`, `free_d.py` pass `str(...)` now, the stored scores and the marks are the same.
* Owed: one navtest read of the planner-free form with Tf0. Its numbers per patch (`work_nt/p2_Tf0/cells.npy`) were deleted after the last read; `chain_sim.sh` makes them again if Zf0 earns its own read, else about 20 minutes of the graphics card are needed (PI).
* Running, processor only: `p/pick_r1.py` (ways to pick from the stored scores on R1: larger price, mean over near plans, distance from own goals). Its choice is read on D under a card of its own.

## 2026-12-28T0006Z: tying the pick to its own goals costs score (hold el)

* H-HACT2-19 read on D: both marks missed (`RESULTS_HACT2T.md`). My first count of the distance from the human held the plan at 4 s against the human at 3 s; found before the choice, `thor/pick_far.py` has the right times.
* H-HACT2-20 sealed 00:02Z. `p/free_nt.sh Tf0` waits detached on the Thor (processor only) until `work_nt/p2_Tf0/cells.npy` is complete; `chain_sim.sh` makes it if Zf0 earns its own navtest read. If Zf0 does not, about 20 minutes of the graphics card are needed and that is a question to the PI. Rehearsed: seams equal to the earlier read, reader gives 92.118 and 85.115 again, adopted picks of 48 scenes 100 %.
* `free_nt.sh` clears `work_nt/p2_Tf0` and `work_nt/p2` cells after use (logged in `sim/DELETIONS.log`), because the next training needs the room.
* Zf0 trained to step 8,742 at 23:55Z; `chain_sim.sh` reads it now.
* Deleted on the Thor, own rehearsal files: `p/ntr1_Bf0_0.npz`, `p/ntknown.out` (1 MB).

## 2026-12-28T0016Z: it judges its own plans as well as the planner's (hold em)

* Diagnosis `thor/own_know.py`, raw `read/H2_OWN_KNOW.{txt,json}`: training on own plans has little to repair, no go is asked for.
* Room on the Thor: 12.6 GB free while Zf0's numbers per patch are made; after `chain_sim.sh` clears them about 23.7 GB, but its navtest step waits for 26. My own test copies (`p/tree`, `q/tree`, `tree_dev10`, `q/tmp_b_*`, `q/t_out`, `work2/pheldx_c/cells.npy`, `video/imgs.npy`, about 4 GB) would make the room; the automatic check blocked their deletion, so it is a question to the PI. Nothing was deleted, and my stuck waiting loop (process 700246) was left as it is.
* `p/free_nt.sh` (queued before) removes the four files `work_nt/p2{,_Tf0}/{cells.npy,state.json}` by full name after use and logs it.

## 2026-12-28T0040Z: all simulated scenes bring nothing on recorded ones (hold en)

* H-HACT2-10 read: claim NOT MET (`RESULTS_HACT2J.md`), Tf0 stays. No navtest read by `chain_sim.sh`, so `work_nt/p2_Tf0` is not made and `p/free_nt.sh Tf0` (H-HACT2-20) waits: it needs about 20 minutes of the graphics card and 8 GB, a question to the PI.
* 00:34Z: `chain_sim.sh` (process 3319823, mine, all its own work done, no lock held) waited for 12 GB to go on with the second seed Tf1; stopped by its number so that the next arm could start. Tf1 goes on at the end of the chains.
* 00:35Z: the launch check REFUSED Sa0: Ma0's command line is older than 17 options. `thor/chain_thin.sh` now names them with the values the sealed profile h2-Ma0 declares; dry call: no refusals, and the only changes against Ma0 are the scenes, their numbers and the folder. The joint chain had already begun its launch check (3 minutes); stopped it and the own chain, kept their outputs as `chain_*_first.out`, started all again in the planned order 00:37Z: Sa0, Jf0, own spaces; the conditional download is armed again. **Lesson: a queued chain's dry call has to show the refusals, not only the command line; `chain_joint.sh` and `chain_own.sh` do.**
* The planner step for the download passed its trial: 58 of 58 stored moments made again bit for bit (`open/trial.out`).
* Running, processor only: `p/levels_off.py` (what each level is worth in Zf0), about 2 hours; needs `work2/p1_Zf0/cells.npy`.
* Free on the Thor: 7.6 GB. When the levels are read, `work2/p1_Zf0` (13 GB) and `work2/p_r1_Zf0` (1.3 GB) can go; deletions wait for the PI, because the automatic check blocked one.

## 2026-12-28T0234Z: more moments of known recordings teach (hold eo)

* H-HACT2-14 read (`RESULTS_HACT2N.md`): MOMENTS COUNT, +0.55 [+0.20, +0.91] on D, mark +0.4. `thin_read.py` had stopped after D because `y3_r1s0.npz` was never made; made on the processor by `p/y3_r1.py` (control: 128 of 128 picks as on the graphics card), reader run again unchanged, its last line added to `chain_thin.out` with a note.
* `open/open_chain.sh` started 02:30Z on the PI's conditional go. It logs ZZOPEN_WAIT until 14 GB are free on the Thor (7.3 GB now), then goes on by itself.
* Room on the Thor: nothing uses `work2/p1_Zf0` (13 GB), `work2/p_r1_Zf0`, `work2/pheld_*` any more; the PI was asked on 2026-12-28 whether they and the old test data may go, no answer yet.
* `p/levels_off.py` stopped (mine): the table was already made on the graphics card (`work2/infer/Zf0_d_off*.npz`), now `read/H2_LEVELS_ZF0.txt`. Look into `work2/infer` before starting such a read.
* Running: launch check of Jf0 (`chain_joint.sh`), then its training, then `chain_own.sh`. The second seed Tf1 waits.
* Next training to propose: `DRAFT_CARD_HACT2V.md` (H-HACT2-21).

## 2026-12-28T0713Z: the download runs, planner step and training take turns (hold ep)

* PI, 2026-12-28 ~07:00Z: "Yes, delete it" (the 19 GB of own data on the Thor). Deleted by literal path, each in `sim/DELETIONS.log`: `work2/p1_Zf0` 12,684 MB, `work2/p_r1_Zf0` 1,274, `work2/pheld_{Zf0,Tf0,c}` 558 each, `work2/pheldx_c/{cells.npy,state.json}` 1,068, `video/imgs.npy` 815, `p/tree` 461, `q/tree` 458, `tree_dev10` 458, `q/t_out` 1, 15 folders `q/tmp_b_test_*` 707. Free 7.2 GB before, 26.3 GB after. Checked before: no process or waiting script used them, `runs2/{Zf0,Tf0}/final.pt` are there, every file version of the three trees is in git.
* The yes did not cover the 20 minutes of graphics card for the planner-free navtest reading (H-HACT2-20); not started.
* The other `tree_*` share their files (hard links): deleting them frees 2 to 3 MB each, not 458.
* Download: `open_chain.sh` replaced by `open/open_chain2.sh` (same condition, same steps). Fetching 13 MB/s, 6 minutes per archive, 200 archives; planner step 0.34 s per moment, about 6 hours of the graphics card in all. It asks with the file `WANT_OPEN`.
* `chain_own.sh` (only waiting) replaced by `chain_own2.sh`: same steps; its training pauses for a planner batch (own yield file, at least 30 minutes between pauses) and goes on at the same step. Jf0's chain is untouched and does not pause.
* Rehearsal `own_turn_rehearsal.sh` on the Thor: paused at step 16, went on, finished at 40; planner and training never at once; an archive that cannot be fetched, one without chosen moments and one that fails in preparing are skipped by name. Its first run stopped on a name `env.sh` already sets (SAMPLE); own settings are now `OC_*`.
* Disk to come: the kept moments need about 18 GB (0.29 MB each, as the simulated scenes); fetching stops below 13 GB free. More room is needed at about half way; candidate: `sim/keep` (16.6 GB, simulated scenes, H-HACT2-9 and -10 read: no gain). PI question.
* Swap at 07:12Z: the old script's lock waiter (`flock … thor_gpu.lock true`, started by `open_fan.sh`) outlived it and kept `open/chain.lock`; identified by command and folder, stopped by id. The new script does not hand that lock to the planner step or the keeping.
* Jf0: step 2,200 of 5,186 at 07:12Z, 6.52 s per step, end about 12:35Z.

## 2026-12-28T0736Z: the simulated scenes are deleted, the planner-free navtest reading is queued (hold eq)

* PI, 2026-12-28 ~07:30Z: "Yes" (the 16 GB of simulated scenes on the Thor). `sim/keep/pdm0_*.{pics.bin,pics.npz,pack.npz}`, 198 files, 16,239 MB, deleted at 07:32Z and logged in `sim/DELETIONS.log`; the lists `*.json` (9 MB) stay. No process, waiting script or command line named them. `work2/pack2_s.npz` and `pack2_e.npz` have no pictures behind them now. Free 41 GB, enough for the whole download.
* PI, 2026-12-28 ~07:40Z: "Yes" to "May I use the Thor's graphics card for about 20 minutes after Jf0 to run this navtest reading". File `GO_FREENT_20261228.txt`. Queued: `p/free_nt_gpu.sh` (log `p/free_nt_gpu.out`), under the machine's lock right after Jf0's own reads, with the code of `tree_1b5ed2857ee7` as on 2026-12-26 (then 809 s); needs 13 GB free. `p/free_nt.sh Tf0` (waiting since 00:06Z) then scores on the processor and reads the card H-HACT2-20 (log `p/nt_free_Tf0.out`, reading `p/nt_Tf0_read.out`). Rehearsed: waits while Jf0 trains, does not start on a busy card, ends after one run, names a failure.

## 2026-12-28T0946Z: card on copying the own motion is sealed (hold er)

* PI, 2026-12-28 ~09:35Z: "Can we extend the camera setup for HAct 2 to at least 4 cameras, can we also proove and assure that our system is not mimicing the ego data and just predicting ego motion data as trajectory".
* `PREREG_HACT2W.md` (H-HACT2-22, sha256 6df18ebf...), sealed 09:42Z, before any of its numbers was read. Runs on the Thor's processor since 09:43Z: `p/ego_run.sh` (log `p/ego_run.out`, parts `p/ego/`), scorer parts restarted by `p/ego_score.sh` (the first call handed the worker numpy text, which its Python cannot read). Then `ego_copy.py read`.
* Cameras, MEASURED on D (`thor/cam_need.py`, `thor/cam_size.py`): the picture HAct 2 gets is cut from three cameras (front, front left, front right) to 120 degrees; the three see 174. Road users outside the 120 degrees cost the picks 0.30 points [0.13, 0.50], inside 1.43 [0.93, 2.03].

## 2026-12-28T1004Z: first reads on copying the own motion; six cameras drafted (hold es)

* `RESULTS_HACT2W.md`: marks 1, 2 and 4 of H-HACT2-22 pass. Marks 3 and 5 are read again: `p/ego_run2.sh` (log `p/ego_run2.out`), Bf0 about 10:25Z (`p/ego/run_Bf0/read.out`), Tf0 in the early afternoon (`p/ego/run_Tf0/read.out`). The first run is in `p/ego/run_v1/`.
* `PREREG_HACT2Y.md` (H-HACT2-24) sealed 09:54Z, sha256 1784cee7...: an agent builds and starts it on the processor in `p/y/`.
* `DRAFT_CARD_HACT2X.md` (H-HACT2-23): six cameras. `open/around.json` lists the pictures needed (1,135 recordings, 191,341 per camera, all scenes found); `open/open_cut2.py` keeps them in the download's own pass (test 6 of 6). NOT in use: the running chain still calls `open_cut.py`. With the PI's yes: `open/open_cut.py` is replaced by a two-line file that calls open_cut2 with `--around`, by `mv`, between two archives; the archives before that are fetched again.

## 2026-12-28T1032Z: exchange of pictures read with Bf0; simulated scenes running (hold et)

* `RESULTS_HACT2W.md`, `read/EGO_BF0.txt`: marks 1, 2, 4 pass, 3 and 5 fail as written. Tf0 follows (`p/ego_run2.out`, line `ZZEGO2_END`; its encoder is at 200 of 1,104 pictures per part at 10:31Z, 6.6 s each, so about 13:00Z).
* H-HACT2-24: `thor/y_*.py`, `y_run.sh`, running since 10:24Z (`p/y/y_run.out`, ends with `ZZY_DONE` or `ZZEGOY_FAIL`; about 15:30Z or later, the processor is shared). Reviewed: definitions equal the packs' on 3,958 navtest scenes, camera per scene from the bank's table, own encoder checked by `same_eyes`, 20 of 20 navtest picks repeat, scorer control 0.0. The rehearsal on 30 scenes is not a result. Stored official means on the 5,462 scenes: holding the motion 32.51, planner alone 38.84 and 38.82.
* The PI was asked on 2026-12-28 ~10:10Z for a go for the six-camera version; no answer yet. The download still keeps the front cameras only.

## 2026-12-28T1207Z: reads 3 and 5 finished with the adopted model, exchange (hold eu)

* `RESULTS_HACT2W.md`, `read/EGO_TF0.txt`, `read/EGO_LEAN.txt`: card H-HACT2-22 is read in full. Marks 1, 2, 4 pass; 3 and 5 fail as written, with both models. Without acceleration and yaw rate the picks lose 1.77 points, 57 % of it where the driver brakes, mostly in the distance to others.
* Next lever: hide the own motion in a share of the training scenes (acceleration and yaw rate always, speed in half). New trainer option and a training: the PI was asked on 2026-12-28 together with the six cameras; no answer yet.
* Running: Jf0 (step 4,800 of 5,186 at 12:05Z), simulated scenes H-HACT2-24 (encoder at 1,320 of 1,821 pictures per part), the download (24 of 200 archives cut, waiting for the graphics card after Jf0).

## 2026-12-28T1345Z: joint arm read (hold ev)

* `RESULTS_HACT2P.md`: `ZZJOINTREAD A:FAIL B:pass C:pass D:pass E:FAIL F:pass`. Tf0 stays, no navtest read with Jf0. The families and the losses are in `read/H2_FAMILIES_R1_JF0.txt`, `read/H2_LIMITS_JF0.txt`.
* The reading stopped once for want of `work2/p_r1/frames.json`; made by `thor/mk_frames_r1.py`. Keep that file: every arm that reads its own pictures needs it on R1.
* `chain_own3.sh` runs now (log `chain_own.out`, first try in `chain_own.try1.out`): arm Ft0 on Tf0's recipe, because mark A failed. It gives way to the download's planner step (`WANT_OPEN`, 27 archives, about 4,000 moments).
* Running on the processor: navtest without the planner (`p/nt_free_Tf0.out`, about 15:00Z plus the official scoring), simulated scenes (`p/y/y_run.out`). `work_nt/p2_Tf0` (7.4 GB) can go when the first of them is read.
* The six-camera draft now leaves the augmented set out and hides the own motion with a learned "not given" value. The PI was asked; no answer yet.

## 2026-12-28T1405Z: six cameras: go and sealed card (hold ew)

* PI go (chat, 2026-12-28 ~14:00Z, `GO_SIXCAM_20261228.txt` on the Thor): one training of a six-camera HAct 2, without our own data set, own motion hidden in part of the training, about 27 GB of extra pictures. Card `PREREG_HACT2X.md`, sealed 14:03Z.
* `open/open_cut.py` is now `thor/open_cut_w.py` (calls `open_cut2.py`, pictures into `open/around/`); the first version stands beside it as `open_cut1.py`. `open/around_back.sh` (log `around_back.out`, ends `ZZBACK_DONE`) fetches cam_000 to cam_029 again for the side pictures only.
* Build in `/home/nvidia/hact/x/tree` after `F:/TanitAD-scratch/hact/w20/BUILD_X.md`, two parts: side pictures (`hact2_around.py`), model and trainer (`back`, `hide`, `around`). The training needs all 200 archives, so not before about 2026-12-30.

## 2026-12-28T1415Z: labels behind the car (hold ex)

* The packs' boxes end at x = -12 m. The build adds the rest (-45 to -12 m) in the list of side pictures (`hact2_around.py list`, fields `rear_*`); `box` of the packs stays bit for bit.
* Part A of the build (side pictures, calibration) stands: geometry within 0.34 px, F0 within 0.02 degrees of today's picture, boxes sit on road users in 12 scenes (`x/sheet_around.jpg` on the Thor). Part B (model, trainer, launch check) is being written.
* Disk: 12 GB free at 14:15Z, the main download waits for 13. `work_nt/p2_Tf0` (7.4 GB) goes when the navtest reading without the planner is through.

## 2026-12-28T1452Z: simulated scenes read (hold ey)

* `RESULTS_HACT2Y.md`: DRIVES BY WHAT IT SEES: YES. The PI's question of 2026-12-28 has both halves answered: no copy (+24.7 on recordings, +21.2 off them), leans on the driver's braking by 1.8 points (card H-HACT2-22, marks 3 and 5 fail).
* Ft0 (own spaces, H-HACT2-17) trains since 14:43Z (`runs2/Ft0`, about 5.6 s per step at step 50), pauses after 30 minutes for the download's planner step.
* Navtest without the planner: 60 % scored at 14:50Z.

## 2026-12-28T1554Z: six-camera code (hold ez)

* `stack/`: hact2.py, hact2_train.py, hact2_read.py, hact2_gate.py changed, hact2_around.py new; tests hact2x and hact2_around new. The old profile `h2-Vf0` (values left out, full size, never run) gave its name to this arm.
* `thor/run_h2.sh` writes the options of every profile, the new ones too. The arm itself is run by `chain_six.sh` (being written), after Ft0 and after both downloads are done.
* Next on the Thor: `COMMIT.six`, `tree_<commit>`, its test record, then a rehearsal of the launch check on scenes whose side pictures are in, once the graphics card is free.

## 2026-12-28T1609Z: navtest without the planner (hold fa)

* `RESULTS_HACT2U.md`: P (no planner) 93.10, B (all plans) 93.32, adopted form 92.12. Both marks pass; a second program agrees. PI decision open: drive alone (P) or keep the planner's plans beside (B).
* The encoder's numbers of the navtest pictures (`work_nt/p2_Tf0/cells.npy`, 7.4 GB) are not needed any more and go; 20 minutes of the graphics card make them again.
* `ship_six.sh`, `suite_six.sh`: tree `2d4d2bebf72d` is on the Thor (hash checked), its test record runs.

## 2026-12-28T1623Z: test files name their encoding (hold fb)

* The test record of 2d4d2beb was red in one repository-wide test (`test_text_encoding_is_explicit`): three lines of the new test files opened text without naming the encoding. All of HAct 2's own tests were green in it. Fixed; no line of the model, the trainer, the reader or the launch check changed.
* `COMMIT.six` moves to this commit; its test record runs again.

## 2026-12-28T1655Z: six cameras: judge, run script, download gap (hold fc)

* **Gap:** `open_chain2.sh` stops fetching when the 417 recordings of the new moments are found; the six-camera arm needs the side pictures of 1,135 recordings. `open/around_rest.sh` (runs, waits) fetches every archive that has no `around/NAME.json` afterwards and ends with `ZZREST_DONE`.
* **Run:** `six/chain_six.sh` runs detached (log `chain_six.out`): waits for `chain_own3.sh` and `ZZREST_DONE`, then lists, launch check, training of Vf0, reads, judge, families. Commit `8feae46f70b4`, test record PASS.
* **Rehearsal:** `six/six_gate_reh.sh` waits for `ZZOWN_SPACES`, then runs the whole launch check on some thousand real scenes (log `six/reh.out`, records in `gate/reh_six` only). It must fail for the count of scenes alone; it gives seconds per step.
* **Reading of the card's words:** `PREREG_HACT2X_READING.md`, written before any number.

## 2026-12-28T1658Z: own plans: cost and draft card (hold fd)

* `DRAFT_CARD_HACT2O.md`: train HAct 2 on its own plans, the next lever to 95 beside more recorded moments. Labels 10.5 h on the processor (measured), training about 8 h. First step before sealing: goal error on training scenes against D. Needs the PI's go.
* My test folder `/home/nvidia/hact/x/c2` on the Thor goes after this landing; the running files are in `/home/nvidia/hact/six/`.

## 2026-12-28T1727Z: own plans: sealed card and code (hold fe)

* `PREREG_HACT2O.md` sealed (sha256 beside it). Differs from the draft: own plans stand beside the planner's 48 instead of replacing half; 149 of 298 are kept and labelled; the goals are pushed out to the error of unseen scenes; the earlier diagnosis against the idea is quoted.
* Code: `stack/scripts/hact2_free.py` (plans, score, join, look), `hact2_train.py --k-free --free-plans`, gate profile `h2-Tp0`, `stack/tests/test_hact2_free.py`.
* On the Thor in `/home/nvidia/hact/free/`: `free_make.sh` (running; plans on the graphics card, then labels, some hours; ends ZZFREEMAKE_DONE), `chain_tp.sh` (waits for the plans, the test record and the end of `chain_own3.sh`; then launch check, training, looks, `free_judge.py`; ends ZZTP_DONE), log `/home/nvidia/hact/chain_tp.out`.
* Rehearsal of the judge on stored numbers: `thor/free_reh.sh`; block tests of the run script 23 of 23.

## 2026-12-29T0008Z: separate spaces read, own plans labelled (hold ff)

* Ft0 (H-HACT2-17) trained and read: `RESULTS_HACT2R.md`. A HOLDS, B and C pass, D fails, not adopted. Tf0 stays the model to go on from.
* Own plans of all 82,977 training scenes labelled 2026-12-28 22:01Z; the gate's check of the finished files passes on the processor and catches the three planted faults (`thor/full_check.{sh,py}`, `thor/label_gap.py`). The rehearsal `tp_gate_reh.sh` was stopped by hand (nothing left to learn from it, it would only have delayed the real check).
* On the Thor: `chain_own3.sh` trains the rest of the second seed Tf1 (started 00:04Z, about 2.4 h), then ends; `free/chain_tp.sh` then takes launch check and training of Tp0 (log `chain_tp.out`).
* Download: `open/around_back.sh` done; `open/around_tail.sh` reads side and rear pictures from the end of the list, waits while less than 17 GB are free. Space comes when `work2/px` and `work2/p1` (30 GB) can go: after Tp0's training and reads.

## 2026-12-29T0757Z: second seed read, own-plans training runs (hold fg)

* Tf1, the second seed of Tf0's recipe: `read/H2_SECOND_SEED_TF1.txt`. -0.06 [-0.22, +0.11] on D. Read the gain of any new arm against this spread.
* Tp0 (H-HACT2-25): launch check PASS at commit 8f1e751356fe, 04:36Z; training since 04:37Z, 4.73 s per step, 5,186 steps, two pauses for the download so far. Then looks and judge by itself (`chain_tp.out`, `work2/free/judge/READ_FREE.txt`).
* Six cameras (H-HACT2-23): rehearsal `read/H2_SIX_GATE_REHEARSAL.json`, 9.01 s per step, 13.0 h, no blocker. The real start waits for all side pictures.
* DISK ON THE THOR, corrected plan: `work2/px/cells.npy` and `work2/p1/cells.npy` (31 GB) must STAY until the six-camera training and its reads are done; `chain_six.sh` hands both to the trainer. The rest of the download needs about 28 GB (side pictures 14, front pictures of the new moments 14); 19 GB were free at 07:56Z after 5.9 GB of finished own files went (`sim/DELETIONS.log`), and the readers stop at 13 to 17 GB. If no more room comes: side pictures first (they are all the approved six-camera run needs), new moments later.
* Road-map labels `/home/nvidia/data/sam3_gt_v3` (20 GB): every one of the 4,506 files equals its checksum in the private backup, and the backup's 21 parts are complete (both checked 2026-12-29). The approved second veto-RL run reads this folder. Removing it from the Thor is the PI's decision.

## 2026-12-29T1329Z: own-plans training read, all marks pass (hold fh)

* H-HACT2-25, arm Tp0 (`RESULTS_HACT2O.md`): driving alone +0.27 [+0.09, +0.49] on D, with all plans +0.23 [+0.07, +0.42] (the latter no larger than the distance between two seeds of the twin). Weights `runs2/Tp0/final.pt` on the Thor, sha256 7a90ead5ee7ea445, not banked yet.
* Next for this arm, both need a fresh yes of the PI: a navtest reading (about 20 minutes of the graphics card), a second training seed (7 hours).
* The judge's last part stopped because `SC` was not exported; `thor/chain_tp.sh` repaired, only the reading ran again.
* DISK ON THE THOR: 13 GB free, both downloads stand still. The six-camera run needs about 14 GB of side pictures and 10 GB of free room. Asked: 365 GB of September pictures (`data/physicalai-b1-w120-416x1024cyl`, 4,371 recordings, rebuildable from the private Hugging Face copy, 3 of 3 rebuilt bit for bit). Nothing deleted before the PI's yes. Lists: `F:/TanitAD-scratch/mm_1229/summer/DELETE_416_TRAIN.tsv`, `KEEP_416.tsv`.

## 2026-12-29T1337Z: three trainings together read, closed (hold fi)

* H-HACT2-26 (`RESULTS_HACT2AA.md`): -0.27 [-0.39, -0.15] against Tp0 alone. No mean of weights, no student of the three.
* Navtest reading of Tp0, prepared, needs the PI's go: `free/mk_nt.sh` on the Thor makes `p/free_nt2.py` (price 1.6, code of commit 8f1e751356fe) from `p/free_nt.py`. It needs the encoder's numbers of Tp0 for the navtest pictures (about 14 minutes of the graphics card, 7.3 GB). Still to write before it: its card, the copy of `free_nt_gpu.sh` and `free_nt.sh` for Tp0, a control (Tp0 has no stored navtest picks; compare its R1 judgements with `work2/free/look/Tp0_r1s0.npz`).
* Every open lever waits for disk room on the Thor (12 GB free): the rest of the download, the six cameras, the navtest reading.

## 2026-12-29T1500Z: room on the Thor from own data, navtest reading of Tp0 ready (hold fj)

* The PC's F: has room again (about 150 GB). `thor/take_home.sh` (dev box, `F:/TanitAD-scratch/mm_1229/home/`, 60 rounds, every 15 minutes) parks the finished pieces of the new moments (`open/keep/NAME.pics.bin` and `NAME.pack.npz`, 16.4 GB so far, own data) in `F:/TanitAD-scratch/hact_open_keep`: copy, sha256 against the Thor, then the two large files go on the Thor (sim/DELETIONS.log). Markers and small files stay, the download looks only at them. To build the pack of H-HACT2-21 they must come back (about 28 GB for all 200 archives): after the six cameras are read and the px and p1 numbers are gone.
* With that the download goes on without the September pictures being touched. Side pictures: 57 archives missing at 14:50Z (cam_126 to cam_182), 8.5 GB.
* `open/around_rest.sh` (first version `around_rest.v1.sh`) reports as soon as every archive has its side pictures; before, it waited for the front pictures of all 200 as well, about 4 hours more. `open/open_cut.py` (in the package `thor/open_cut_w.py`) reads an archive whose side pictures are whole for the front pictures alone, so `around/` is not written again under the six-camera run.
* H-HACT2-27 sealed (`PREREG_HACT2AB.md`): on the Thor `p/tp_nt_gpu.sh` (graphics card, needs `GO_TPNT_20261229.txt` with the PI's words) and `p/tp_nt.sh` (processor, waits for it). Start both detached; logs with the prefixes ZZTPNTGPU and ZZTPNT. Rehearsed: the reader on the stored rows (93.10, 93.32, zero difference to itself), the scoring on 48 scenes of R1. Not rehearsed: the graphics-card script as a whole; its command is the one of 2026-12-28 with another run and code.

## 2026-12-29T1543Z: the join of the new moments keeps the future after 4 s (hold fk)

* The pieces are moved: 116 archives, none bad, 27.5 GB free on the Thor at 15:25Z, both readers run (55 archives of side pictures missing, 308 GB to read, about 7 hours at 12.4 MB/s; all 200 archives about 9 hours, ESTIMATED).
* `stack/scripts/hact2_data.py join --real`: for `cam_...` archives (H-HACT2-21). Without it the join would have dropped the recorded 4 to 8 s of 63,135 moments. Tests: `test_hact2.py` (new: recorded moments keep what was recorded after 4 s), run whole on the Thor's processor (66 passed), with `test_hact2_gate.py` and `test_hact2_free.py` (three failed for want of the folder `taniteval` in the test copy; with it each passes on its own). Known now: after another test of the same process has used compute threads, `test_the_parts_come_back_in_the_packs_order` hangs, because it forks workers (seen with OMP_NUM_THREADS unset; not from this change). The full suite was not run; a training from this commit needs it anyway (`suite_tp.sh`).
* For the pack: bring the pieces back (`F:/TanitAD-scratch/hact_open_keep`), then `join --real --parts <folder with NAME.done>`; the join itself reads only `NAME.pack.npz` and `NAME.pics.npz`, the training reads `NAME.pics.bin`.

## 2026-12-29T1756Z: one arm with every part, sealed and built (hold fl)

* **PI, 2026-12-29 ~17:38Z: "Yes, join them all"** (`GO_JOINED_20261229.txt` on the Thor): separate latent spaces and learning from its own plans go into the six-camera training. Card H-HACT2-28 (`PREREG_HACT2AC.md`), arm Uf0, twin Tp0. `chain_six.sh` (Vf0) was stopped while it waited; it had started nothing.
* `thor/chain_every.sh` (on the Thor `every/`) waits for ZZREST_DONE, then gate `h2-Uf0`, training with the stop line (`own_guard.py`) and pauses for the planner step, reads, `every_read.py`. Markers ZZEVERY_*. Needs COMMIT.every, tree, WANT, G-SUITE of the landed commit.
* `run_h2.sh` did not know Tp0 (its check against the gate is skipped on the Thor, where the script is not in the tree): repaired, all arms agree.
* Known: in one process with other tests `test_the_parts_come_back_in_the_packs_order` hangs also with OMP_NUM_THREADS set; run it alone.
* Beside the marks, after the training: `every_lens.py half|turned|untold` (coarser pictures, a turned camera).
* Sent to the PI: `poster/HAct2_architecture_v3.pdf` and the film of Tp0 driving alone (`thor/film3_*`, no MP4 in git: `F:/TanitAD-scratch/mm_1229/v3/`).

## 2026-12-29T1919Z: HAct 2 alone reads 93.47 on navtest (hold fm)

* H-HACT2-27 read (`RESULTS_HACT2AB.md`, raw in `read/H2_NAVTEST_OWN*`): Tp0 alone 93.47, +0.37 [+0.12, +0.62] over Tf0 alone; with all plans 93.39, +0.07 [-0.10, +0.21]. The planner's plans add nothing measurable to Tp0 (-0.08 [-0.33, +0.19]). Question to the PI: HAct 2 drives alone, yes or no.
* `poster/HAct2_architecture_v3_1.pdf`: the architecture document with these numbers.
* Joined run Uf0: commit 1f86564b295d is frozen on the Thor (`COMMIT.every`); the full tests (`every/suite.out`) and the rehearsal of the launch check on 4,075 + 4,138 real scenes (`every/every_gate_reh.sh`, `every/gate_reh.out`) were started 18:58Z. When G-SUITE is PASS: `DRY=1 bash every/chain_every.sh`, then start it for good.
* A trap of the gate on tiny made-up data: with `hide` 0 only the scenes vary between the small batches the loss weights are read from; nine scenes give 7 of 11 weights, so `w_far` and `w_man` come out wrongly. On real data they read right (Jf0, Vf0).

## 2026-12-29T2010Z: the rehearsal of the joined run's launch check (hold fn)

* `read/H2_GATE_REHEARSAL_UF0.txt`: on 8,213 real scenes with their side pictures every check that can pass on a part of the data passes; 8.48 s per step, so 12.2 h for 5,186 steps (limit for the full recipe: 14 s). The whole check took 65 minutes, so the training starts about an hour after the last picture.
* One refusal was the check's own: `k_free` asked for 43 different plans among 48, and the lists hold exact copies. Read again on the real run's scenes: no refusal. Repaired in `hact2_gate.py` (`free_seen`) with a test; the joined run goes on from its frozen tree 1f86564b295d.
* `every/chain_every.sh` runs since 19:21Z (waits for ZZREST_DONE). G-SUITE of 1f86564b295d: PASS.
* The navtest question is with the PI: HAct 2 drives alone, yes or no.

## 2026-12-30T0420Z: the new moments are a training pack (hold fo)

* Download ended 03:49Z: 178 archives with chosen moments, 22 without, 0 missing. All pieces lie on `F:/TanitAD-scratch/hact_open_keep` with checksums; the label packs are back on the Thor (`open/keep`), the pictures (21 GB) come back in parts (`thor/back_pics.sh`).
* `open/new_prep.sh` ran: `work2/pack2_o.npz`, `work2/po`, `work2/lev/lev_o.npz`, `work2/around_o.npz` (front pictures only). Scoring records for the launch check: `open/new/mc_check`, union folder `work2/mc_all` (HACT_METRIC_CACHE for the launch check of Np0 or Nu0).
* Card sealed: `PREREG_HACT2V.md`. After the PI's go: write `GO_NEWMOMENTS.txt`, start `open/new_plans.sh gpu` and `cpu` (own plans in 8 parts), then launch check and training.
* The joined run Uf0 trains (step 1,650 of 5,186 at 04:10Z).

## 2026-12-30T0502Z: the test record covers every file (hold fp)

* G-SUITE of 52b6e48f: PASS (11 files, 31 repo-wide). It left out `test_hact2_free`, `test_hact2_every`, `test_vehicle`; run by hand on that commit: 19 + 1, 8, 4 passed. From this commit on they are in the record.
* The joined run Uf0 trains (step 2,000 of 5,186 at 05:02Z, 8.45 s per step, no level collapsing).

## 2026-12-30T0621Z: the go for the new moments (hold fq)

* PI: "Yes, train it" (`GO_NEWMOMENTS.txt` on the Thor). Running: `open/new_plans.sh gpu` and `cpu` (own plans, 8 parts; Uf0 pauses for each graphics part), `more/chain_more.sh` (waits, then recipe, launch check, training, readings; `chain_more.out`), on the dev box `feed_pics.sh` (two parts of pictures at a time) and `all_pics.sh` (after ZZEVERY_TRAINED: px numbers go, all pictures come back, PICS_ALL.ok).
* If the dev box restarts: start `feed_pics.sh` again only for the parts still missing, and `all_pics.sh`; the Thor scripts are resumable and unaffected.
* Commit for the launch check: `COMMIT.nm` = cd05c178e667, its test record PASS (14 files).

## 2026-12-30T1652Z: Uf0's first mark, the new moments' own plans (hold fr)

* Uf0 alone, six cameras: 94.70 against 94.84 (Tp0), -0.14 [-0.55, +0.25], road worse: mark 1 FAILS, `more/chain_more.sh` will take Np0. Files `work2/free/judge_Uf0six`, `judge_Uf0one` (made ahead by `every/early_judge.sh`; the chain finds them). Marks 2 to 6 wait for the camera sets: `Uf0_d_sets` reads 21.7 GB of pictures and takes about 3.3 h (`thor/howfar.py`).
* New moments: `work2/free/free_2.npz` (63,135 scenes, sha a64ea0ce, second copy `F:/TanitAD-scratch/hact_park`), equal to its eight parts (`thor/chk_free2.py`). All 178 picture archives are back on the Thor (`PICS_ALL.ok`).
* Deleted (own, joined or re-creatable, logged in `sim/DELETIONS.log`): `work2/px/cells.npy` (18.5 GB), the parts `open/new/g0..g7` (3.6 GB). Moved: `pack2_s.npz`, `pack2_e.npz` to the dev box (F: and C: `hact_park`, sha checked).
* Lesson: the preparation stood still for three hours because the watcher looked for failures only. `thor/watch_all.sh` now also reports standstill, and sees a long reading move by what its picture readers have read.

## 2026-12-30T1847Z: the joined run read in full (hold fs)

* `RESULTS_HACT2AC.md`: marks 2, 3, 5 pass, 1, 4, 6 fail. ZZEVERY_DONE 18:42:10Z, files `work2/READ_{EVERY,SIX,SPACE}_Uf0.*`, copies `read/H2_EVERY_UF0*.txt`.
* `more/chain_more.sh` took Np0 at 18:42:14Z; launch check `h2-Np0` runs, then about 12 h of training, then its readings by itself (`work2/READ_MORE_Np0.*`).
* Next for the joined model: `DRAFT_CARD_HACT2AD.md` (arm Wf0, starts from Uf0's weights; with the new moments if Np0 is adopted). Needs the PI's go; the launch profile `h2-Wf0` and its test can be built before.
* Owed: `thor/every_lens.py half|turned|untold` for Uf0 on the graphics card, when no training has it.

## 2026-12-30T1958Z: the joined run may go on (hold ft)

* Np0: launch check PASS 19:23:58Z, training since then (146,112 scenes, 9,132 steps, 4.7 s per step), end about 07:15Z on 12-31, then its readings by itself.
* Launch check for H-HACT2-29 built and tested: profiles `h2-Ug0`, `h2-Ug1` (each `-known`), start f83981f0d2b2ac8d = Uf0's final weights. Card still a draft (`DRAFT_CARD_HACT2AD.md`), the PI was asked 2026-12-30 evening.
* Repaired: `test_runner_and_gate_name_the_same_options` was red in the full tree since the arms Np and Nu came in (cd05c178); the Thor's tree lacks the run script and skipped it. Tests that need the run script must run in a tree that has it (`/home/nvidia/hact/ug/new`).

## 2026-12-30T2036Z: the joined run may go on, second landing (hold fu)

* The suite on the Thor refused cdd71207828f: `from_the_beginning` read a start file that was not given (test_hact2x red), and `test_hact2_every.py` with the two new tests passed its limit of 1,500 s. Both repaired; the new tests are now `stack/tests/test_hact2_goes_on.py` (6.5 min on 4 threads), named in the suite's list.
* Shown red without the repair of the seed reading (mutant: None in place of 1). No run uses cdd71207828f. `COMMIT.ug` on the Thor names the commit for Ug1; its launch needs the PI's go, a sealed card and its chain.

## 2026-12-31T08:16Z: the training on the new moments read, the further joined run ready (hold fv), started

* **Np0 read (H-HACT2-21): alone 95.13 against Tp0's 94.84 on D, +0.29 [-0.10, +0.69]: CLAIM FAIL, ADOPT FAIL by the interval.** Progress +0.80 separated better, no term worse; outside Las Vegas +0.59 [-0.17, +1.36]. `RESULTS_HACT2V.md`, counted again by `thor/np_where.py`. Tp0 stays; no navtest reading. Whether the new moments themselves were learned: `thor/new_fit.{sh,py}`, processor only.
* **Ug1 (H-HACT2-29) runs on the PI's go of 2026-12-31 "Yes, train it further" (one training, about 12 h, with its readings on D and R1):** chain started 08:11Z, launch check about 80 min, then 5,186 steps; card sealed (`PREREG_HACT2AD.md`, sha256 ec5314be...), data by the rule written before: the known 82,977 scenes, 5,186 steps, about 12 h. On the Thor: `more/chain_ug.sh` (output `chain_ug.out`, events ZZGOON_*), `more/goes_on_read.py` (rehearsed), `COMMIT.ug`, its test record PASS.
* To take it up again after a stop: `cd /home/nvidia/hact && setsid nohup bash more/chain_ug.sh >> chain_ug.out 2>&1 < /dev/null &` (finished steps are kept). Results: `work2/READ_GOES_ON_Ug1.{json,txt}`. Watcher on the dev box: `F:/TanitAD-scratch/mm_1229/ug/watch_ug.sh`.
* Not covered by any go: a second seed of Np0, Tp0 or Ug1, any navtest reading.

## 2026-12-31T09:49Z: Ug1 refused by its launch check, the new moments' check read (hold fw)

* **Ug1 (H-HACT2-29) is not training.** Its launch check refused it: G-CLOCK, the start encoder does not give the stored numbers. Cause measured (`RESULTS_HACT2V.md` section 8): the check expects the published encoder, Uf0's has learned; without what it learned the likeness is 0.9989 to 0.9994. Data and start are right.
* **The repair is written and NOT used:** `F:/TanitAD-scratch/mm_1229/ug/gate/{hact2_gate.py,test_hact2_goes_on.py}` against 6a282e34 (`stack/scripts`, `stack/tests`). It needs the PI's yes (as on 2026-12-27). After it: land, `ship_nm.sh`, the suite, `COMMIT.ug`, start `more/chain_ug.sh` again (go file is there). About 40 min for the tests, 95 min for the launch check, 12 h training.
* **Mark 4 of H-HACT2-21 read:** the new moments were learned (+5.50 [+4.20, +6.86] on 1,000 of them), little carries over (+0.29 on D).

## 2026-12-31T10:40Z: the launch check repaired on the PI's yes (hold fx)

* **PI 2026-12-31 "Yes, test and use":** the repaired launch check may be tested on the Thor and, if it passes, used to start Ug1 once. In this commit: `stack/scripts/hact2_gate.py` (`learned_eyes`, `as_published`, `check_pictures`), one new test in `stack/tests/test_hact2_goes_on.py`.
* Next: `F:/TanitAD-scratch/mm_1229/ug/ship_ug.sh <commit>`, `ug/suite_ug.sh` on the Thor, `COMMIT.ug`, then `more/chain_ug.sh` again (go file is there). Events ZZGOON_* in `chain_ug.out`.
