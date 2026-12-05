# BUILD_DEEPBANK — a tick-3 own-state bank (ticks 1, 2, 3 = 2, 4, 6 s)

Tree read: `C:/Users/Admin/lever3/tree_cdb` (read-only). Nothing outside `kit/` written. Evidence classes: MEASURED = our artifact path given; ESTIMATED = arithmetic on a measured number.

## 1. Reach map (tree_cdb, line numbers of the UNPATCHED files)

Key mechanics first. `v8f_t1_eval.rollout` loops `n in range(H // m)` = 0,1,2 (`v8f_t1_eval.py:407`); the hook runs at n BEFORE the commit of tick n's plan. So ticks 1 and 2 are hook-visible. **Tick 3 is the state AFTER the tick-2 commit; the hook is never called for it.** The generator cannot get it by only widening `TICKS`: it needs (i) a real model forward at tick 2 (today the planner returns zeros for the 3rd call) and (ii) a capture after the loop.

| file:line | what it does | third tick |
|---|---|---|
| `stack/tanitad/data/v8f_dagger.py:43` `TICKS = (1, 2)` | the constant | not read by the trainer. Only reads: line 63 `constants()`, and the generator |
| `v8f_dagger.py:63`, `:98` | `constants()` puts `TICKS` into `constants_sha256`; trainer refuses a bank whose header sha differs (`v8f_mini_train.py:667`) | **would BREAK a bank made by editing the constant** (sha moves; the lever-3 banks and every arm tree would mismatch). Kept unchanged: the kit leaves `G.TICKS` alone, so a 3-tick bank passes this check (see blockers) |
| `v8f_dagger.py:14` docstring, `:205` `RECORD_FIELDS` (`tick` int8) | schema | works (int8 holds 3) |
| `v8f_dagger.py:225+` `DaggerBank` (`candidates`, `pick`, `coverage`) | keyed by `(ci, r')` on `reason == OK`; no tick key anywhere | works. **Mix effect:** a window at row t now draws uniformly among ticks 1/2/3 own states matched to r' == t; the tick mix per t changes (ESTIMATED: tick 3 contributes a third of the candidate pool where all three are eligible) |
| `scripts/v8f_dagger_bank.py:117-130` `TwoTickPlanner` | runs the model for the first `n_forward` calls (default 2), zeros afterwards | works only with `n_forward = max(ticks)`; default 2 would hand tick 2's committed plan zeros, so tick 3 would be a straight-line state: **silently wrong, no error** |
| `v8f_dagger_bank.py:148` `if n in G.TICKS` | which hook calls snapshot | **silently dropped** for tick 3 (hook never sees n = 3) |
| `v8f_dagger_bank.py:153` `if n == max(G.TICKS): raise _Done` | stops the rollout before committing the last tick | would BREAK: with tick 3 it never fires, the rollout ends, and `rollout_chunk:187-188` raises "ended without reaching the last bank tick" |
| `v8f_dagger_bank.py:244` `check_readable_rows` | `j_min = window_start + 10 * min(TICKS)` | works (min tick stays 1) |
| `v8f_dagger_bank.py:336` `by_tick` per shard, `:405` merge `by_tick` | counts of cut reasons per tick | tick 3 silently absent from the per-tick table unless the tuple is threaded; patched |
| `v8f_dagger_bank.py:299-308` plan `est_records = 2 * ...` | dry-run estimate | silently wrong (2x); patched |
| `v8f_dagger_bank.py:360` merge `strip(h)` / `canon` | all shards' headers must agree | works: `ticks` goes into the header, shards must agree |
| trainer `v8f_mini_train.py:618-640, 667-690` (`dagger_*` G-DVB) | declared vs built levers; checks schema, `rollout`, constants sha, cfg, K-B2/K-B3, coverage | **no tick check at all**; works with a 3-tick bank, but cannot tell a 2-tick from a 3-tick bank (unverified-by-the-arm; see recommendation) |
| trainer/data: `tanitad/data/v8f_dagger.py` swap, `v8f_recover.py:141+` `from_dagger_bank` | grep for `["tick"]` / `TICKS` finds NONE. Rows are NOT filtered or weighted by tick. `per_tick` in v8f_recover is the history-frame profile, unrelated | works (needs `j >= F` already enforced via `dropped_per_tick_row_unreal`) |
| `scripts/v8f_dagger_queue_tool.py`, `scripts/rollhist_pair_check.py` | no `tick` / `TICKS` token | works |
| `launch_gate.py` | no dagger-bank reference by grep | works |
| BANK_CHECK.json / L3_BANK_CHECK.json producers | NOT in tree_cdb and not in `E:/Projects/TanitAD` by grep (`e_complete_train_cover`, `L3_BANK_CHECK`) | **UNVERIFIED**. The check output compares `generator` = {acc_gain, kappa_max, path_exec, readout}; the kit leaves that dict untouched and puts `ticks` in a separate header key |
| `stack/tests/test_v8f_dagger.py:365-380` | asserts ticks == {1,2}, `n == 2 * n_win` for the default bank | unchanged by the default path (default is byte-identical) |

**Does the trainer need logged frames after j = t0 + 30? Does a TRAIN window lose its tick-3 row to the clip end?**
- Generator side: no row is lost. A TRAIN window has `gt_ok[t0]` (`WindowState.__init__`, `v8f_t1_eval.py:160`), i.e. t0 + 30 <= T - 1, so the tick-3 own state j = t0 + 30 exists; the bank stores a row per window per tick, cut or not (test: `2 * n_win` today, `3 * n_win` patched, `test_deepbank.py::test_b`).
- Eligibility side: `END_EDGE_ROWS = 31` (`v8f_dagger.py:40`) cuts a row whose matched r' > T - 31. MEASURED on lever-3 bank s0 shard 0 (`C:/Users/Admin/lever3/bank/s0/shard_000of004.npz`, `kit/reach_proxy.py`): 246,239 windows, 3,628 clips, contiguous t0 (67.87 windows/clip). Proxy (j > T - 31): tick 1 = 14.73 % vs measured end_edge 15.03 %; tick 2 = 29.47 % vs measured 24.33 %. Tick 3 proxy = **44.20 % (108,840 of 246,239 windows)**; scaled by the tick-1/2 measured/proxy ratios (1.02, 0.83) the ESTIMATED end_edge cut at tick 3 is **~36-44 %**, plus off_lat/off_head (tick 2: 8.8 % of s0 total, rising with tick) so **~40-48 % of tick-3 rows would be eligible** (ESTIMATED). Those windows keep a stored but never-drawn row. Early windows (t near the clip start) have no tick-3 candidate either (r' >= t0 + ~25).

## 2. The change (kit copy only)

`kit/tree_patch/stack/scripts/v8f_dagger_bank.py` (only file changed; `kit/deepbank.diff` is the 104-line diff vs `kit/orig/`; `kit/apply_patch.py` is the exact-string edit script, every replacement asserted unique).
- `--ticks` (default `"1,2"`), `parse_ticks` refuses 0, >3, empty, non-int.
- `Capture(ticks=)`: records `n in self.ticks`; raises `_Done` only if `max(ticks) < 3`.
- `rollout_chunk(ticks=)`: `TwoTickPlanner(n_forward=max(ticks))`; for a max tick of 3 the rollout runs to its end (the tick-2 plan is committed) and the hook is called by hand once for n = 3.
- `run_windows`, `check_readable_rows`, plan estimate, per-shard and merged `reasons_by_tick` follow `ticks`.
- Header, shard plan, shard provenance and `PROVENANCE.json` carry `"ticks": [1,2,3]` ONLY when non-default. `G.TICKS`, `constants()`, `constants_sha256`, the trainer, the `generator` record: unchanged.

## 3. Tests (`kit/test_deepbank.py`, 6 tests, 65 s, `kit/green_run.txt`: 6 passed)
Stand-in: SYNTHETIC world (`make_synthetic_world`, 4 train clips, T = 90, 228 windows, tiny model, hmax 10), NOT the real union cache (free commit was 1.7-1.8 GiB; real runs need the trainer's `build_data` plus a model).
- (a) default and `--ticks 1,2` give shard npz bytes and bank.json bytes identical to the unpatched generator; no `ticks` key in a default bank. PASS.
- (b) 3-tick bank: tick 1/2 rows equal the default rows on all 12 record fields exactly (order included); 228 tick-3 rows, j = t0 + 30; and the tick-3 own pose rows equal the executed path of an independent plain `T1.rollout` of the generator's first chunk (atol 1e-9). K-B0/K-B1/K-B4/K-B5 ran inside the 3-tick generation (rc 0). PASS.
- (c) mutation (tick 3 snapshot 10 rows early): in-suite `pytest.raises` PASS; red run of (b) itself with `DEEPBANK_MUTATE=1`: `kit/red_run_mutated_offset.txt`, "AssertionError: tick-3 rows are at j = t0 + 30", 1 failed.
- (d) trace `kit/REACH_TRACE.txt` (patched-file lines): argparse 475 -> `parse_ticks` 297 -> `run_windows(..., ticks=ticks)` 341 -> `rollout_chunk` kw 212 -> `Capture(ticks=)` 184 / `TwoTickPlanner(n_forward=max(ticks))` 186 -> stored rows 150 / post-loop capture 193 -> header record 327/348/363. Mutation: deleting the 341 hop makes the flag parse and be recorded but yields NO tick-3 rows (the silent failure); the 3-tick check goes RED (test passes). `--ticks 0,1 / 1,4 / "" / a` refused.

## 4. Cost per seed (ESTIMATED from MEASURED lever-3 numbers)
- Wall today: rollout 9,338-9,564 s per shard, 4 shards in parallel at 4 threads, CPU (MEASURED: `bank/s0/shard_00Kof004.provenance.json` `seconds.rollout`, 246k windows each). Per window: ticks 0 and 1 forwards; tick 2 builds an item but no forward. Tick 3 adds 1 forward + 1 commit + 1 snapshot/match; rollout is ~1.33x (if a tick costs a third of the mean) to 1.5x (if a tick costs half): **~12.4-14.3 ks = 3.4-4.0 h per shard**, 4 shards in parallel (about 55-64 thread-h vs 41 today). Forward share not measured here: bound only.
- Disk: 1,082 B per record (MEASURED: 533.1 MB per shard / 492,5k records; 4 shards 2.13 GB for 1,970,096 records). 3 ticks = 2,955,144 records, **~3.20 GB per seed (+1.07 GB)**, uncompressed npz.
