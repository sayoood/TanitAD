# MM review of the L7-NS-2 prep kit (2026-12-04)

* **28 tests pass** on the dev box (`pytest -q tests`, MEASURED 2026-12-04).
* **The t0 x4 rows are exact for A1's feed (MEASURED from source and from a real row).** The bridge fills each raw 10 Hz slot via
  `slot_sources` (`taniteval/taniteval/bench/navsim/bridge.py:208-222`); an `ST` construction returns `[len(times_s) - 1] * n_raw`,
  i.e. every slot is the t0 frame. The kit's real R8_LEGAL smoke row (`smoke_data/qdump_cpu/rows_R8_LEGAL.jsonl`) records
  `slot_sources [3, 3, 3, 3, 3, 3, 3, 3, 3, 3]`. The E-NS-HEAD / L7-NS-1 sample fans came through the same arm, so bank rows
  0-2 are never read and the train-bank fans see the same input construction as the sample fans. An `NT` arm would read rows
  0-2 and must not use this bank (`index.json` says `history: t0_x4_ST_only`).
* `mean_px` is the t0 mean, used only for the BLIND grey; R8_LEGAL is not blind.
* **Open, carried to the run chain:** the 4060 q-dump rate is UNMEASURED (GPU held by another session's trainer; the chain
  waits on the shared lock with a long timeout, it never pre-empts); the metric cache needs >= 3 GB available RAM for ~4.3 h;
  5,000 tokens need `--chunk-tokens`; the bank goes on C: (E: is too full).
