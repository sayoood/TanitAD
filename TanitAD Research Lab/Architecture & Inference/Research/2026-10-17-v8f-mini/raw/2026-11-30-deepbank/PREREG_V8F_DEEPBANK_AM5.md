# PREREG_V8F_DEEPBANK, Amendment 5 (execution only): the identity control compares the run inventory against lever 3's plus the D9K beside arm

**Written 2026-12-02 ~20:05Z (UTC), before any T6 rollout or read; bank chain relaunched 20:06:01Z.** T6_s0 is training; no T6 number exists. No arm, lever, read, estimator, floor or name changes. Every numeric field of the identity control stays exact. The only change is how the comparator treats the run inventory, which differs by construction, and a free-text note.

**What happened (MEASURED).** Sources: `run_logs/IDENTITY_COMPARE_run1_pre_am5.json` and `run_logs/db_chain_run_to_identity_fail.out`.
* The identity control ran from 19:49:25Z: lever 3's D9K dumps were put in the T6 slot and passed through the ported read. Its compare step failed (rc 1).
* Not one number differed. All 4,706 equal fields in RESULT_AGED include every D, interval, verdict and control value.
* What did differ:
  * `aged_strategic/runs` and `fresh_strategic/runs`: 4 entries against 3.
  * `n_dumps` of the headway h6 same-windows control: 8 against 6 (aged) and 16 against 12 (age cost).
  * `n_files` of the strategic s9 control: 8 against 6 (two places).
  * `note`, in each of the three files: the port names this card's primary, lever 3's named its own.
* Cause: the identity read stages four arms (T6 := D9K's dumps, D3K, RH, and D9K itself as this card's beside arm T6 − D9K), where lever 3 staged three. The comparator already skipped the beside subtrees, but not the inventory those four arms produce.

**Change.** `read/db_identity_compare.py`:
* A field under a `runs`, `n_dumps` or `n_files` key passes in either of two cases:
  * it is exact, as before; or
  * it is lever 3's inventory plus exactly the D9K beside arm. For a `runs` list, that means lever 3's list renamed (D9K → T6) followed by lever 3's D9K entries, in that order. For a count, it means lever 3's × 4 / 3.
* The second case never applies under a per-run key (a path segment ending in `_s<seed>`). A per-run count belongs to one run, so it stays exact.
* A `runs` value that is a dict (the per-run control records) is compared exactly, as before.
* `note` is skipped and listed. Every accepted inventory field is listed in the output under `inventory`.

**Controls.**
* On the existing identity outputs, compare returns ALL_EXACT:
  * aged: 4,703 of 4,703 fields;
  * fresh: 223 of 223;
  * aged-decide: 232 of 232;
  * exactly the six inventory paths above are accepted (`run_logs/IDENTITY_COMPARE_am5_on_run1_outputs.json`).
* A copy of the identity RESULT_AGED with one number changed by 1e-9 (the h2 planted-regression D) returns rc 1 (`run_logs/IDENTITY_COMPARE_am5_mutant_1e-9.json`).
* New test `test_identity_compare_am5_inventory_rule`:
  * lever 3's own inventory passes exactly, and lever 3's plus the D9K arm passes as inventory;
  * each of these is still a difference: an extra run, a count off by one, the D9K entry in the wrong place, a changed number, a changed per-run row count, and a per-run count of 188 (= 141 × 4 / 3).
* The earlier `test_identity_compare_flags_a_changed_number` still passes.
* Pre-AM5 files kept as `run_logs/db_identity_compare_pre_am5.py` and `run_logs/test_db_read_pre_am5.py`.

**Execution.** The bank chain is relaunched. Its identity step re-runs from scratch:
1. the identity control (aged, frozen, decide, names, compare);
2. the swap-pair mutant, which must go RED;
3. the whole read test file, with no skip.
The read waits for all three, as before.
