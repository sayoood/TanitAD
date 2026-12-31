# PREREG_SPEEDDB amendment 1: where control C5 reads its per-tick counts (MM, 2026-12-06 ~07:10Z UTC)

Written after the PI's go (2026-12-06, "Yes run L1.") and before any T8 step ran: no smoke, mint, training, rollout or statistic of
T8 exists. Nothing else in `PREREG_SPEEDDB.md` changes: arms, data, instrument, primary, names, route read, C1 to C4, beside and scope
stay as written.

## Why
C5 as written reads "speed_v1 labels replaced > 0 rows at each of ticks 1, 2 and 3" from the training run's own records. The trainer's
`summary.json` records only the total (`dagger_label_replaced`), not the tick (MEASURED from source, `kit8/KIT8_LAUNCH.md`, item 6), so
the per-tick part cannot be read from the training run as written.

## C5 from now on (each part must pass)
* Per tick: the trainer's own `--selfcheck-only` run on EACH arm's exact argv (real bank, real data, tree_recov, the same build the
  training uses), with the recorder `kit8/t8_c5.py` around `DaggerSwap.apply`. It counts, per tick, the picked bank records that carry a
  speed_v1 label: the selfcheck's own applies, plus 200 further applies at p 1.0 on the last swapped batch. Ticks 1, 2 and 3 must each
  read > 0. The record `selfcheck/c5_t8.json` is bound to the selfcheck by sha256, and the mint refuses without it.
* Total: the training run's `summary.json` reads `dagger_label_replaced` > 0 (`kit8/t8_arm_run.py`, no ARM_DONE otherwise).
* Unchanged: the launch gate's G-LIVE PASS, and the build check's zero control (human label: exactly 0 replacements, exactly 0.0
  gradient difference; `kit8/BUILDCHECK_T8.md`, re-run by the MM, 5 passed).
