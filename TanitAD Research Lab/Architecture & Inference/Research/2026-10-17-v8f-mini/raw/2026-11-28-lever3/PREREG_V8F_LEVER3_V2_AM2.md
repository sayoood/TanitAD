# PREREG_V8F_LEVER3_V2 Amendment 2: the cache root moves from C: to E:

**Frozen 2026-11-28 ~17:15Z, before any bank, mint, training or read of this experiment.** Card of record: `PREREG_V8F_LEVER3_V2.md` (707c5225...), with Amendment 1 (64df96e4...).

## Why
The card fixed the build root at `C:/Users/Admin/lever3/cache_union`. C: fell to 33.6 GB free with 9,482 of 14,512 clips written, because the cache is about 59 GiB and the C: pagefile grew from about 33 to 45 GB under all sessions' memory pressure. Two sessions (LEADACC, the coordinator) reported the drop. At the end of the build C: would sit near 12 GiB free. With no room to grow the pagefile, the dev box's commit limit is capped and every session's memory suffers.

## The change (a location; no byte changes)
* **New cache root:** `E:/TanitAD-scratch/lever3/cache_union` (exFAT, 1 MB clusters, about 73 GB allocated for the union).
  * The trainer reads one root, so the whole cache moves.
  * No directory junction is used: a recursive delete of the C: folder could follow one into E:.
* **The clips already written** move with `build/l3_move_cache.py`. Each copy's md5 must equal its repack row (b1 rows) or its source before the source is deleted (`build/move_record.json`).
* **The 10k job resumes** per shard, writing to E: with a 15 GiB floor on E:. The unfinished shard s021 is redone.
* **Every tool names the new root:** `kit/l3_argv.py`, `kit/l3_chain.py`, `kit/bank_gen.py`, `kit/b3_check.py`, `build/l3_manifest.py` (`build/repoint_cache.py`, asserted). Kit tests: 18 passed; argv selftest PASS after the change.
* **Controls unchanged:** `l3_manifest.py` re-reads every clip's md5 against its repack row at the new root, so control b1's evidence covers the move. Everything else in the card and Amendment 1 is unchanged.
