# PREREG_V8F_DEEPBANK (DRAFT, not frozen): does an own-history bank that reaches 6 s cut the age cost?

**Status:** DRAFT, 2026-11-30, written after lever 3 read `LEVER3-NO-GAIN` and before any bank, mint, training or read of this experiment. It is frozen only after the build facts in section 3 are MEASURED and the PI gives a go. Spend: none. Compute: dev-box CPU for the banks and reads, dev-box GPU (RTX 4060, under the shared lock) for two training runs.

## 1. Why
* **Lever 3 (MEASURED, `raw/2026-11-28-lever3/RESULT_LEVER3.md`).** Aged D9K − D3K tactical track error is −0.769 m [−1.707, +0.087], NOT-SEPARATED. The age cost after 6 s of own driving is +13.32 m for D3K and +12.69 m for D9K. More steps of the same bank do not reach it.
* **The bank never shows the age being read (MEASURED from source).** `stack/tanitad/data/v8f_dagger.py:43` has `TICKS = (1, 2)`: own states at 2.0 s and 4.0 s into an m = 10 rollout. The aged read scores the model after a 30-step pre-roll, at 6.0 s.
  * Coverage of today's bank (`C:/Users/Admin/lever3/bank/s0/PROVENANCE.json`): tick 1 ok 833,191 of 985,048 windows (84.6 %); tick 2 ok 656,884 (66.7 %; off_lat 75,137, off_head 11,737, end_edge 241,290).
* **Ceiling (INHERITED: ROLLHIST card section 9, coordinator rows 129-131, two line-model seeds under K, not RH).** At 6 s the tactical track error splits into a pose part (7.29 m, from the carried pose) and a state part (7.33 m, from the own state). Own-history training reaches the state part only.
* Section 6 of lever 3 committed this lever as the next step: *"a deeper own-history bank (states rolled up to 6 s), which needs a generator change and its own card"*.
* **Stated guess before data:** tick 3 lowers aged tactical track error by 1 to 3 m. Fresh is unchanged within its floor.

## 2. Arms (seeds 0 and 1)
| arm | stage B | role |
|---|---|---|
| `D3K_sK` | lever 3's arm, unchanged. Trained, rolled out and read on 2026-11-30, with its dumps banked (`BANK_DUMPS_HF_20261130.json`) | the control, not re-run |
| `T6_sK` | D3K's argv, except the bank. The bank comes from the same generator on the same UE_sK.A with `--ticks 1,2,3` (own states at 2, 4 and 6 s). The same p 0.1, 3,000 steps, union, gate and readout | the lever |

* The lever as a whole is "the bank reaches 6 s at the same share".
  * At the same p, a third of the own rows move to 6 s, so tick-1 and tick-2 rows are drawn less often. That is part of the lever, not a confound to remove.
  * A matched-share arm (only tick 3 added, tick 1 and 2 rates kept) would need a sampler change. It is not part of this card.
* The matcher and its PREREG constants (`v8f_dagger.py:36-50`) do not move. Tick-3 states that fall outside the lateral or heading cut are not banked. That cut removes exactly the states that have drifted farthest, which is the pose part the ceiling names.

## 3. Build facts (build agent 2026-11-30, `deepbank/kit/BUILD_DEEPBANK.md`; CPU only, synthetic world)
1. **Widening `TICKS` alone would not work (MEASURED from source and test).** The rollout has H = 30 steps, 3 ticks of m = 10. Its hook runs at n = 0, 1, 2, each before that tick's commit, so the state after the tick-2 commit (j = t0 + 30, tick 3) never reaches the hook. The generator's planner wrapper also returns zeros at the tick-2 call, and the `max(TICKS)` stop (`v8f_dagger_bank.py:153`) would never fire. Tick 3 would be silently dropped or silently wrong.
2. **The patch** (`kit/tree_patch/stack/scripts/v8f_dagger_bank.py`, diff `kit/deepbank.diff`, 104 lines) changes the generator only:
   * `--ticks` defaults to `1,2`. At the default, `G.TICKS`, the constants sha, the trainer and the `generator` record are unchanged.
   * With 1, 2, 3, the planner forwards at tick 2 and the state after the last commit is taken once after the loop.
   * A non-default depth is written as a separate `ticks` header key.
3. **Tests** (`kit/test_deepbank.py`, 6 passed, `green_run.txt`; synthetic world, not real clips):
   * the default output is byte-identical to the unpatched generator;
   * ticks 1 and 2 are unchanged with 1, 2, 3, and tick 3 sits at t0 + 30 and equals an independent rollout;
   * a shifted tick-3 offset goes RED (`red_run_mutated_offset.txt`);
   * the reach trace from `--ticks` to the stored rows (`REACH_TRACE.txt`).
4. **Reach on the trainer side:** the trainer and the data class do not filter or weight rows by tick, so no trainer or gate change is needed. A 2-tick and a 3-tick bank are told apart only by the bank's header and its sha256 in the token. That is why k-reach (section 4) reads the header and counts drawn tick-3 rows.
5. **Tick-3 eligibility (MEASURED on shard 0 by `kit/reach_proxy.py`):** 44.2 % of windows have j > T − 31, so their tick-3 row lacks 6 s of logged future and is cut by `end_edge`. ESTIMATED 40 to 48 % of tick-3 rows are eligible, before the lateral and heading cuts. Window coverage (any tick eligible) does not fall, and the BLOCKED bar stays the ROLLHIST one: full-bank coverage under 0.5.
6. **Cost per seed (ESTIMATED from lever 3's PROVENANCE):** 3.4 to 4.0 h per shard, with 4 shards in parallel (today 2.6 h); disk about 3.2 GB (1,082 B per record, MEASURED, × about 2.96 M records).
7. **Not yet verified:**
   * a run on real clips and the real model: one pilot shard, before the freeze;
   * whether the stock `BANK_CHECK` tolerates the new `ticks` header key, on the pilot shard;
   * whether `l3_bank_check.py` tolerates it. It compares `common.generator` exactly, and that record is unchanged.

## 4. Controls (each fails its gate when it fails)
* **k-bank-repro:** on the full bank of each seed, the tick-1 and tick-2 rows equal lever 3's bank for the same seed. Equal means the same windows, and the pose rows bitwise or, if the CPU rollout is not bit-reproducible across processes, within a tolerance set from a same-generator repeat before this control runs.
* **k-reach (the "built, tested, unreachable" class):** in the trainer's G-LIVE `dagger_probe` on T6's real bank, the number of tick-3 rows drawn into swapped batches is greater than 0, and the gradient from a tick-3-only batch is non-zero. Control: with tick-3 rows removed from the bank, that count reads exactly 0. Mutant: a sampler that filters to `TICKS = (1, 2)` turns the check RED.
* The launch gate as in lever 3 (PASS token bound to the commit, the argv sha256 and the data-manifest sha256s, including the new bank's).
* Every read control of lever 3, unchanged (`read/read_seq.py`, amendments AM1 to AM5).

## 5. Reads (lever 3's read package, unchanged; dev-box CPU)
* **Primary:** aged `T6 − D3K`, tactical track error, the 1,271-window grid after a 30-step pre-roll, with the four families (STRATEGIC in full), U, C and F.
* **Fresh:** `T6 − D3K` on eval-141, with the four families, U, C and F.
* Estimator: paired episode-cluster bootstrap, two levels, pooled over seeds 0 and 1.
* Floor: the spread of D3K over seeds, as lever 3 measured it (TACTICAL:ade_tac_m 0.701 m aged, 0.180 m fresh).
* Beside, names nothing: each arm's age cost; `T6 − D9K` aged.

## 6. Names (to be committed at the freeze)
| name | condition | next |
|---|---|---|
| `DEEPBANK-HELPS` | aged tactical BETTER (interval below 0, both seeds below 0, \|D\| > F); no family WORSE at either age; U not HIGHER | the candidate's bank becomes ticks 1, 2, 3; to the PI with the cost of re-reading the candidate |
| `DEEPBANK-NO-GAIN` | aged tactical not separated | own history at 6 s does not reach the state part at p 0.1; the next lever is the recovery label for off-route states (`H-ST-RECOVERYLABEL-1`), which targets the pose part |
| `DEEPBANK-COST` | aged better, but a family WORSE or U HIGHER | to the PI with the trade-off |
| `DEEPBANK-HARMS` | aged tactical WORSE | 6-s states hurt at this share; localise with the beside cells before any further bank |
| `DEEPBANK-BLOCKED` | coverage under 0.5, k-bank-repro or k-reach fails, or a gate check fails | report the control and its difference |

## 7. Cost (ESTIMATED; PI go needed)
* Banks: 2 seeds × about 4 h of wall time each (4 shards in parallel at 3.4 to 4.0 h, ESTIMATED), free commit permitting; one pilot shard first (about 1 h on a slice).
* Training: 2 × about 0.45 GPU-h on the RTX 4060 (lever 3's D3K: 1,419 s and 1,747 s, MEASURED), under the shared lock.
* Reads: 4 rollouts (about 0.6 h of CPU) and the read (about 0.2 h).
* Disk: about 3 GB of bank per seed (ESTIMATED, 1.5 × lever 3's ~2 GB). Lever 3's banks (4.0 GB on C:) are deleted after k-bank-repro passes; they are derived data, re-creatable from the generator.
* Total: about 1 day of dev-box wall time and about 1 GPU-h. No pod, no spend.
