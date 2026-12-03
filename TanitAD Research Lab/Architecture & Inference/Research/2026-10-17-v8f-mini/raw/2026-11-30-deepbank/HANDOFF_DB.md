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
