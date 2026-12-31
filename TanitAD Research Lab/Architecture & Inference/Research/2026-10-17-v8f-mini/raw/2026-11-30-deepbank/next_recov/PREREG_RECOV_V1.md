# CARD: recov_v1, a recovery label on own states (H-ST-RECOVERYLABEL-1 as V1; MM, 2026-12-03)

Status: FROZEN for design on 2026-12-03 ~02:05Z, before any recov_v1 training or read. Training waits for a PI go (about
2 x 0.45 GPU-h on the dev box). The cache sha256s and the launch token are filled in at launch, as execution-only
amendments.

## Build (MEASURED, Sonnet build agent; MM reviewed the diff in source)

* The tree is `tree_recov`: tree_db (97fe0a56) with the 20 `stack/` files of 4097a89e, plus 5 edited files. The kit is
  `recov_kit/tree_files/`, with sha256:
  * `v8f_recovery.py` af0add3f...
  * `v8f_dagger.py` 8d5d3217...
  * `v8f_mini_train.py` bc0847b6...
  * `test_v8f_kinlab.py` be1ac23f...
  * `test_v8f_recov_v1.py` 4cd61398...
* `check_tree_equal.py` finds 3,426 files, each blob-equal to tree_db or to 4097a89e, except those 5.
* Tests, run as whole files, all pass:
  * the 6 route commits: recovery 22, labeller 21, wiring 4, dagger_train 95 (2 skipped: raw reference missing),
    kincache 24, kinlab 35, kinput 13, kintb 34, rolladd 25;
  * `test_v8f_recov_v1.py`: 16. A zero offset gives the human label bit for bit. A planted offset gives a label that
    leaves the origin and ends on the human path. Reachability: 24 of 24 rows change, with an exactly-zero control under
    `human`. Deleting the install line turns the check RED, and so does deleting the re-index line.
* MM review in source. `recov_label_bank` calls the verbatim `recovery_label` from the own world pose at NOW
  (`pose[-1, :3]`, speed `p10f[-1, 0]`) onto the logged grid at r'. `label_own` is in the own frame. `swap_rows`
  (unchanged) re-anchors the own NOW pose onto the logged NOW pose, so the sample frame is the own frame, and the label
  installs as `gt` unchanged.
* **D1, decided by the MM:** the label goes on every own state the labeller can label: ok, off_lat and off_head
  (`RECOV_REASONS = (0, 1, 2)`). Restricting it to off-route records would leave ok records teaching the model to ignore
  the offset, which contradicts the lever. The lever therefore changes two things at once: the label on ok records, and
  the eligible pool, which widens with labelled off-route records. Both are this one lever. The pair against T6 reads
  their sum.
* Kept fraction on T6 bank s0 shard 0 (seeded sample): tick 1 84.6 % -> 84.7 %, tick 2 66.8 % -> 69.5 %,
  tick 3 46.7 % -> 51.6 %. Labelling costs 5.3 ms per record (an upper bound), so the arm uses `--dagger-label-cache`.
* **D2, an accepted risk:** whether the model can sense the offset through its frames. `H-ST-OFFSETOBS-1` shows that
  oracle odometry over the window suffices; training is the test.

## Why

* DEEPBANK named `DEEPBANK-NO-GAIN` (`read/NAMES.json`). Aged T6 - D3K tactical moved D -0.031 m [-0.187, +0.135], and
  the age cost was unchanged at +13.30 m for T6 against +13.32 m for D3K. A deeper own-history bank does not move it.
* `H-ST-OFFSETOBS-1` named OFFSET-RECOVERABLE (`next_recov/RESULT_OFFSET_PROBE.json`). With oracle odometry over T6's
  16-frame window, the carried offset at t0 is recoverable at out-of-fold R² 0.77 (heading), 0.48 (lateral) and
  0.89 (along). Beside: a perfect relative planner started from the carried pose already incurs a 30-knot ADE of 8.25 m
  [7.30, 9.30].
* Today's training never asks for recovery. The swap re-anchors the own NOW pose onto the logged NOW pose, and the label
  is the human future from there (`v8f_dagger.py` at 4097a89e, `swap_rows`). So the model is taught to ignore the
  mismatch between its own odometry and the logged frames. At eval, that mismatch is exactly the information the offset
  leaves behind.

## Arm

* `T7_sK` = `T6_sK`'s argv of record, plus `--dagger-label recovery_v1 --dagger-label-cache <cache_sK>`, on `tree_recov`.
  `tree_recov` is the T6 tree (97fe0a56) plus the label route 97fe0a56..4097a89e plus the `recovery_v1` kind.
* The same banks (`C:/Users/Admin/deepbank/bank/sK`, ticks 1,2,3), 3,000 steps, seeds 0 and 1.
* The only lever moved against T6 is the label on own-state rows.
* A record with no feasible recovery label keeps the human label. The kept fraction per tick is reported.
* Launch only with a launch-gate PASS token, after G-DVB has an entry for the flag.
* Build check before any GPU use: the goldens of the 6 route commits pass on `tree_recov`. Under
  `--dagger-label human`, `tree_recov` must match T6's selfcheck. The recovery_v1 reachability tests (non-zero gradient,
  an exact-zero control under human, and a mutation that goes RED) must pass.

## Read (mechanics of the DEEPBANK card unchanged)

* Primary: aged T7 - T6, `TACTICAL:ade_tac_m`, on grid_p30 (1,271 windows, 30-step pre-roll).
  * Paired episode-cluster bootstrap, two levels, B 2000, seeds 0 and 1 pooled.
  * Tier T1-kin/hb0.2, readout K.
  * Floor F = the spread of the B arm (T6) over seeds.
* Every eval reports the four families on the aged grid and on the fresh grid (eval-141, 2,399 windows), STRATEGIC in
  full, plus U, C and F.
* Beside, which names nothing:
  * T7 - D3K;
  * the carried offset at t0 of T7 against T6 (`preroll_offsets`, model kind: dpos, dpsi), paired by window. A model
    that recovers should carry less offset into scoring;
  * the pose-only ADE of T7, from a CPU replay as in `H-ST-OFFSETOBS-1`.

## Names

| name | condition | next |
|---|---|---|
| **RECOV-HELPS** | primary BETTER (interval below 0, both seeds below 0, abs D > F); no family WORSE on either grid; U not higher | the recovery label becomes the training default for own states; to the PI |
| **RECOV-NO-GAIN** | primary NOT-SEPARATED | the offset is learnable in principle (oracle) but not learned: next, probe T7's own representation for the offset (zero training) to tell perception from the label |
| **RECOV-COST** | primary BETTER, but a family WORSE or U higher | to the PI with the trade-off |
| **RECOV-HARMS** | primary WORSE | localise with the beside cells; the label is not adopted |
| **BLOCKED** | a control fails | report the failing control |

## Not covered by the go this card asks for

A third seed, a different step count, a different bank, a second label version, and any change of tier.

## Compute

* Two training runs, about 0.45 GPU-h each (as T6), on the dev box under the GPU lock.
* Four CPU rollouts, about 9 min each.
* The read, about 10 min, on CPU.
* The recovery_v1 label caches for banks s0 and s1, on CPU (runtime measured by the build).
