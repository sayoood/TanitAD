# PREREG_V8F_DEEPBANK: does an own-history bank that reaches 6 s cut the age cost?

**Status: FROZEN 2026-11-30, after the real-clip pilot and before any full bank, mint, training or read of this experiment.** PI go 2026-11-30 ("Deeper bank first", answer to "Which next lever-3 arm gets the dev box: the deeper bank or a third seed?"). Spend: none. Compute: dev-box CPU for the banks and reads, dev-box GPU (RTX 4060, under the shared lock) for the selfchecks, k-reach and two training runs. The draft this card freezes is `PREREG_V8F_DEEPBANK_DRAFT.md` (landed 2c5f98e2); sections 3, 4 and 7 now carry the pilot's measurements and the built controls.

## 1. Why
* **Lever 3 (MEASURED, `raw/2026-11-28-lever3/RESULT_LEVER3.md`).** Aged D9K − D3K tactical track error is −0.769 m [−1.707, +0.087], NOT-SEPARATED (`LEVER3-NO-GAIN`). The age cost after 6 s of own driving is +13.32 m for D3K and +12.69 m for D9K. More steps of the same bank do not reach it.
* **The bank never shows the age being read (MEASURED from source).** `stack/tanitad/data/v8f_dagger.py:43` has `TICKS = (1, 2)`: own states at 2.0 s and 4.0 s into an m = 10 rollout. The aged read scores the model after a 30-step pre-roll, at 6.0 s.
  * Coverage of lever 3's bank s0 (`C:/Users/Admin/lever3/bank/s0/PROVENANCE.json`): tick 1 ok 833,191 of 985,048 windows (84.6 %); tick 2 ok 656,884 (66.7 %).
* **Ceiling (INHERITED: ROLLHIST card section 9, coordinator rows 129-131, two line-model seeds under K, not RH).** At 6 s the tactical track error splits into a pose part (7.29 m, from the carried pose) and a state part (7.33 m, from the own state). Own-history training reaches the state part only.
* Section 6 of lever 3 committed this lever as the next step: *"a deeper own-history bank (states rolled up to 6 s), which needs a generator change and its own card"*.
* **Stated guess before data:** tick 3 lowers aged tactical track error by 1 to 3 m. Fresh is unchanged within its floor.

## 2. Arms (seeds 0 and 1)
| arm | stage B | role |
|---|---|---|
| `D3K_sK` | lever 3's arm, unchanged. Trained, rolled out and read on 2026-11-30, with its dumps banked (`BANK_DUMPS_HF_20261130.json`) | the control, not re-run |
| `T6_sK` | D3K's argv, except `--dagger-bank C:/Users/Admin/deepbank/bank/sK` and its `--dagger-bank-sha256`. The bank comes from the same generator inputs (UE_sK.A, join, tracks, eval grid, readout causal_g1x, kappa 0.2, 4 shards, 4 threads, batch 32) with `--ticks 1,2,3` (own states at 2, 4 and 6 s). The same p 0.1, 3,000 steps, warmup 100, union, gate and readout | the lever |

* The lever as a whole is "the bank reaches 6 s at the same share".
  * At the same p, the tick-3 states join each window's candidate pool, so tick-1 and tick-2 rows are drawn less often. That is part of the lever, not a confound to remove.
  * A matched-share arm (only tick 3 added, tick 1 and 2 rates kept) would need a sampler change. It is not part of this card.
* The matcher and its PREREG constants (`v8f_dagger.py:36-50`, constants sha256 8f94b3b5…) do not move. Tick-3 states outside the lateral or heading cut are not banked; that cut removes the states that drifted farthest, which is the pose part the ceiling names.

## 3. Build facts
**Build (agent 2026-11-30, `deepbank/kit/BUILD_DEEPBANK.md`, synthetic world).**
1. Widening `TICKS` alone would not work (MEASURED from source and test): the rollout's hook runs at n = 0, 1, 2 before each commit, so the state after the tick-2 commit (j = t0 + 30) never reaches it; the planner wrapper returns zeros at the tick-2 call; the `max(TICKS)` stop never fires.
2. The patch (`deepbank/kit/deepbank.diff`, generator only, `stack/scripts/v8f_dagger_bank.py` sha256 ed65cdb3…): `--ticks` defaults to `1,2`, byte-identical to today's generator; with 1, 2, 3 the planner forwards at tick 2 and the state after the last commit is taken once after the loop; a non-default depth is a separate `ticks` header key. `G.TICKS`, the constants sha, the trainer and the `generator` record are unchanged.
3. Tests (`deepbank/kit/test_deepbank.py`, 6 passed; a shifted tick-3 offset goes RED).

**Generator tree (MEASURED 2026-11-30).** `C:/Users/Admin/deepbank/tree_db` = a copy of lever 3's `tree_cdb` with the patch applied; `diff -rq` against `tree_cdb` lists the one patched file only. Its inputs re-hash equal to lever 3's bank s0 provenance (join 4d3d5169…, tracks 938bc572…, UE_s0.A 2fd4b747…). Driver `deepbank/kit2/db_bank_gen.py` = lever 3's `bank_gen.py` with that tree and a required `--ticks` (derived by `mk_db_bank_gen.py`, asserted edits).

**Pilot on real clips (MEASURED 2026-11-30 20:53Z to 21:44Z, `C:/Users/Admin/deepbank/pilot/`, seed 0, the first 20 TRAIN clips, 4 shards, ticks 1,2,3).**
* 4,071 records = 3 × 1,357 windows; `bank.json` `common.ticks` [1, 2, 3], `common.generator` unchanged, constants sha256 8f94b3b5… (= lever 3's).
* Stock `BANK_CHECK` (readout causal_g1x): checks b (executed acceleration, worst 4.3e-14), c (coverage, K-B4, K-B5, K-B1) and d (generator record) PASS; check e fails only because a pilot is partial by design (the driver accepts exactly that). `l3_bank_check.py` PASS (allow-partial). Both tolerate the `ticks` header key.
* Coverage 0.807 (lever 3's 20-clip smoke on the same clips: 0.775).
* Reasons by tick (ok / off_lat / off_head / end_edge of 1,357): tick 1 1,149 / 2 / 7 / 199; tick 2 944 / 73 / 7 / 333; **tick 3 696 / 284 / 19 / 358, ok share 0.513** (the build's estimate was 0.40 to 0.48).
* `db_repro.py --pilot` against lever 3's bank s0 (`pilot/PILOT_REPRO.json`): every tick-3 row sits at j = t0 + 30; in the 10 chunks per shard whose batch composition equals lever 3's (640 rows per shard, 2,560 in all) every tick-1 and tick-2 row is **bitwise equal** to lever 3's on all 12 record fields; the 14 to 16 rows per shard that differ are all in the last chunk, whose composition differs from lever 3's (a batched forward is not invariant to the batch's composition, the generator's K-B1 note). So the full bank, built with lever 3's shards, threads and batch, is required to be bitwise equal (section 4).

## 4. Controls (each fails its gate when it fails)
* **k-bank-repro** (`deepbank/kit2/db_repro.py`, full mode): for each seed, the T6 bank's tick-1 and tick-2 keys (ci, t0, tick) equal lever 3's bank's key set, and every such row is bitwise equal on all 12 record fields. Every tick-3 row sits at j = t0 + 30.
* **k-reach** (`deepbank/kit3/db_kreach.py`, the trainer's own `--selfcheck-only` run in-process on the T6 launch argv, cuda, under the GPU lock, with a recorder around `DaggerSwap.apply` that reads the picked records' `tick`; 8 synthetic tests, two mutants RED):
  * `count`: unchanged bank; the selfcheck passes and the number of tick-3 rows drawn into swapped batches is > 0.
  * `only3`: the loaded bank's non-tick-3 records are marked cut in that process only; the selfcheck passes (its dagger_probe asserts that the swapped rows move loss and gradient, so the gradient from tick-3-only rows is non-zero) and every drawn row is tick 3.
  * `drop3` (control and red arm): tick-3 records marked cut; the drawn tick-3 count reads exactly 0 and the same verdict function reads FAIL.
* **Launch gate**: a PASS token from `deepbank/kit2/dscale10k_check_db.py` (lever 3's checker + kind T6 by asserted edits, `patch_db.py`; 10 tests, mutants RED), bound to the commit, the argv sha256 and the data-manifest sha256s including the T6 bank's. For T6 it adds: C-BANK refuses a bank whose `common.ticks` is not [1, 2, 3]; the bank path is `.../deepbank/bank/sK`; the pair check against D3K_sK allows differences in `--out`, `--dagger-bank` and `--dagger-bank-sha256` only.
* **Read controls** (`deepbank/read/`, thin wrappers over lever 3's read package; 86 tests passed, 3 engine tests memory-skipped at build):
  * identity: with lever 3's D9K dumps in the T6 slot, the ported read reproduces lever 3's D9K − D3K results (`RESULT_AGED.json`, `RESULT_FRESH_DECIDE.json`, `RESULT_AGED_DECIDE.json`, `NAMES.json`) field by field, exactly;
  * the swap-pair mutant of that run goes RED;
  * the whole test file passes with no skip;
  * every read control of lever 3 (AM1 to AM5), unchanged.
  All three run before any T6 rollout is read.

## 5. Reads (lever 3's read package through `deepbank/read/`; dev-box CPU)
* **Primary:** aged `T6 − D3K`, tactical track error (TACTICAL:ade_tac_m), the 1,271-window grid after a 30-step pre-roll, with the four families (STRATEGIC in full), U, C and F.
* **Fresh:** `T6 − D3K` on eval-141, with the four families, U, C and F.
* Tier T1-kin/hb0.2, readout K. Estimator: paired episode-cluster bootstrap, two levels (seeds, then episodes, B 2000), pooled over seeds 0 and 1. The planner is deterministic, so inference variance is not sampled.
* Floor F: the spread of D3K over seeds, per cell, as lever 3 measured it (TACTICAL:ade_tac_m 0.701 m aged, 0.180 m fresh).
* D3K is not re-rolled: its banked dumps are read in place. T6 gets 4 rollouts (2 seeds × 2 ages), aged first.
* Beside, names nothing: each arm's age cost; aged `T6 − D9K`.

## 6. Names (committed)
| name | condition | next |
|---|---|---|
| `DEEPBANK-HELPS` | aged tactical BETTER (interval below 0, both seeds below 0, \|D\| > F); no family WORSE at either age; U not HIGHER | the candidate's bank becomes ticks 1, 2, 3; to the PI with the cost of re-reading the candidate |
| `DEEPBANK-NO-GAIN` | aged tactical not separated | own history at 6 s does not reach the state part at p 0.1; the next lever is the recovery label for off-route states (`H-ST-RECOVERYLABEL-1`), which targets the pose part |
| `DEEPBANK-COST` | aged better, but a family WORSE or U HIGHER | to the PI with the trade-off |
| `DEEPBANK-HARMS` | aged tactical WORSE | 6-s states hurt at this share; localise with the beside cells before any further bank |
| `DEEPBANK-BLOCKED` | coverage under 0.5, k-bank-repro or k-reach fails, a gate check fails, or a read control fails | report the control and its difference |

## 7. Cost (ESTIMATED except where MEASURED)
* Banks: 2 seeds, 4 shards each at lever 3's 4 threads, at most 2 shards at once, each start gated on free commit (5.0 GiB per shard + 1.5). Lever 3's shard rollout took 9,338 to 9,564 s (MEASURED); tick 3 adds a forward per window, so about 3.4 to 4.0 h per shard and about 7 to 8 h per seed of wall time.
* Training: 2 × about 0.45 GPU-h on the RTX 4060 (lever 3's D3K: 1,419 s and 1,747 s, MEASURED), under the shared lock; plus a GPU selfcheck and three k-reach runs per seed (minutes each).
* Reads: 4 rollouts (about 0.6 h of CPU), the identity control and the read (about 0.5 h), each gated at 12 GiB of free commit.
* Disk: about 3.2 GB of bank per seed on C: (1,082 B per record, MEASURED in lever 3, × 2.96 M records). Lever 3's banks (2.0 GB each on C:) are deleted after k-bank-repro passes: their tick-1/2 rows are then inside the T6 banks bitwise, and they are re-creatable from the generator.
* Total: about 1 to 1.5 days of dev-box wall time and about 1 GPU-h. No pod, no spend.
