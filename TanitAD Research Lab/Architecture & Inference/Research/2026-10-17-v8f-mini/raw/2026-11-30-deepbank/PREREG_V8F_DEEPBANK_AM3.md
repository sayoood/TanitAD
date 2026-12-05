# PREREG_V8F_DEEPBANK, Amendment 3 (execution only): a shard that exits out of memory is re-queued like a shed

**Written 2026-12-01 19:16Z (UTC). The driver patch was applied at 19:12:08Z (file time). This comes after the freeze (21:45:18Z, sha256 0441c68d), AM1 (66e55dc0) and AM2 (landed edbf0283), and before bank s0 finished.** No arm, lever, input, control, read or name changes. The only change is how the driver treats a shard that crashes because the shared box ran out of memory.

**What happened (MEASURED).** Sources: `C:/Users/Admin/deepbank/db_chain.out`, and the shard log banked as `run_logs/bank_s0_gen_2_oom_run2.log`.
* Bank s0's shards 0 and 1 finished with rc 0:
  * shard 0: 738,717 records;
  * shard 1: 738,798 records;
  * K-B0: 0 mismatches in each;
  * K-B1: 0 mismatching chunks of 39 in each;
  * both resumed under AM2.
* Shard 2 restarted after a shed. It crashed with rc 1 inside AM2's `resume_load`. The cause was `numpy._core._exceptions._ArrayMemoryError: Unable to allocate 8.00 MiB`, raised while K-B5 was being re-fed from 27 banked segments.
* An 8 MiB request that fails means the box was at its commit limit at that moment, which is not a defect in the code path. The same path had just resumed shard 0 from 73 segments and shard 1 from 47 segments without error.
* The driver counted any non-zero exit as a failure, so bank_s0 would have failed once shard 3 finished.

**Change.** `kit2/db_bank_gen.py` (sha256 08f2ddf4..., was 140f1e61...) gains `oom_exit(log_tail)` and `--oom-retries` (default 6).
* `oom_exit` returns True when the last non-empty line of a shard's log contains `MemoryError` or `Unable to allocate`.
* When a shard exits non-zero and `oom_exit` is True, the driver re-queues it the same way AM1 re-queues a shed shard:
  * the shard goes back to the front of the queue;
  * no new start is allowed for `--shed-cooldown-s`;
  * a log line names the retry count.
* After 6 such exits for one shard, the next one counts as a failure, as before. Every other non-zero exit counts as a failure, as before.
* The generator (`tree_db/stack/scripts/v8f_dagger_bank.py`, sha256 242f91be...) is unchanged.

**Why the rows do not move.** A re-queued shard restarts from its AM2 resume segments. The AM2 control showed that a shard resumed at a chunk boundary is bit-identical to a straight run on every bank field. It also showed that the comparison catches a resume defect: the mutant that drops a segment differs on every field. Shard count, thread count, batch, chunking and the generator are unchanged.

**Control (`kit2/test_oom_exit.py`, result `kit2/OOM_EXIT_TEST_RESULT.txt`): PASS.**
* `oom_exit` is True on the real shard-2 log.
* It is False on four controls:
  * a finished shard's log tail;
  * a `ValueError` traceback;
  * an earlier `MemoryError` line followed by a different final error;
  * an empty log.
* Mutation check: a copy of the driver with `oom_exit` returning False makes the test FAIL on the real log (rc 1).

**Execution.**
* At 19:12Z the MM stopped run 2 of the chain: `cmd` tree 3696, with no `db_chain.rc` written. At that point:
  * shard 2 had banked chunk 2700;
  * shard 3 had banked chunk 3700 (118,400 windows, so nothing was lost).
* The chain was relaunched with the patched driver; the marker line is in `db_chain.out`.
* Shards 0 and 1 were skipped as done, and shard 2 resumed at chunk 2700 from 27 segments.
