# PREREG_ENSSCORE AMENDMENT 1: ENS1's seam runs in log-disjoint shards, and a seam succeeds by its row count, never by its exit code (MM, 2026-11-29)

**Status:** a dated execution amendment to the FROZEN card `PREREG_ENSSCORE.md` (sha256 `7423cf9d...`). It is frozen by sha256 in `AMENDMENT_1.sha256`.
- **Made before any ENS PDMS exists.** No ENS seam row was ever written and nothing was scored as ENS. The only ENS numbers seen are descriptive selection counts on 444 tokens (`ens_ens1.summary.json`: switch 74 of 444). They are discarded, not reused.
- **It changes EXECUTION only.** No arm, bar, control bar, comparator, estimator, outcome or next arm changes.

## Why (MEASURED, 2026-11-29)
1. **ENS1's seam crashed.** `work/ens_ens1/ens_ens1.seam.log`: `[5/136] rows 434 misses 0 5609 s`, then a `MemoryError` inside nuPlan's sqlite query (`get_sampled_ego_states_from_db`).
   - The dev box's commit charge fell from 12,470 MB free (16:49Z) to 1,714 MB free (17:26Z) while the seam ran, and to 528 MB after it died (`mm/ens_memtrace.tsv`).
   - Other sessions' jobs share the box: a v8f bank generator, a v8proof grid build, two studio servers, and Chrome at about 16 GB.
2. **The chain read the crash as success.** `ens_chain.sh` accepted seam rc 0 or 1, because rc 1 is also the seam's ordinary frame-control exit. It then checked only that the ensemble dump existed, and that dump had 444 rows. `ENS1.seam.DONE` was written on a crash.
3. **The scorer then built a C1-only seam under ENS1's name.** With no seam file present, `stage2_sft.py` ran its own seam from `--ckpt C1` alone: 12,146 rows in 27,375 s, with no member. Scoring it would have reported C1's own PDMS as ENS1's.
   - The MM stopped the chain on 2026-11-29 at about 08:25Z, before any score finished. The files are set aside as `*.C1ONLY_scorer_rebuilt_20261129` and `refe_stage2_ens_ens1.C1ONLY_20261129`.

## What changes
1. **Sharding.** ENS1's 12,146 tokens are split by log into log-disjoint shards (about 17 logs each). Each shard runs `ens_run_seam.py` unchanged, with `--tokens <shard json>`, in its own process, behind the card's own memory gate.
   - A failed shard is retried after the memory gate reopens, at most 3 times. A shard never reuses a partial output.
2. **Merge.** The shards' seam, proposal dump and ensemble dump are concatenated in exactly the token order of the unsharded run, with every array, dtype and key kept.
   - Every control of the card (`ens_ctrl.py`, unchanged) then runs on the MERGED files exactly as written, with `--expect-n 12146`.
   - CTRL-DET-RUN's comparison of the full run with the smoke on its 50 tokens also reads the merged files.
3. **Merge-identity control, CTRL-SHARD (new, binding before the full run).** The 50 smoke tokens run as 2 shards and are merged. The merge must equal the banked unsharded smoke run (`work/smoke/run1`) **bit for bit**, on every array of the seam, the proposal dump and the ensemble dump (`k_ship`, `k_ens`, `k_id`, `k_red`, `k_a_only`, `k_b_only`, `k_b_own`, the logits and `a_ens`).
   - FAIL stops the chain. **Deliberate-regression arm:** the same merge with two shards swapped must FAIL.
4. **Success is the artifact, not the exit code.** A seam, a shard or the merge succeeds only when:
   - its seam file exists with rows equal to the tokens asked;
   - `misses` is 0;
   - the ensemble dump's `n` equals the same count.
   An exit code of 0 or 1 alone is never success.
5. **The score refuses a missing seam.** Before `stage2_sft.py` runs, the chain asserts that the merged ENS1 seam exists with 12,146 rows. The scorer must never build a seam itself under an ENS name. ENS1r gets the same treatment.

## What does not change
- The two checkpoints and their sha256 values, the tokens, the yaw table, the rule, the bars, the read and the outcomes.
- The tier is still T1, NAVSIM v1.1 PDMS, LQR-tracked, scored by the pinned harness.
