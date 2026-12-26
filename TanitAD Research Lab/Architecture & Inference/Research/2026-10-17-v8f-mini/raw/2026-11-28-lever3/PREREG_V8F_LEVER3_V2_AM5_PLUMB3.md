# PREREG_V8F_LEVER3_V2 Amendment 5, note 3: two read-package faults that plumbing found, and plumbing that covers the whole chain

**Written 2026-11-30 at about 14:50Z, after read attempt 3 stopped at its plumbing step and before any rollout or read of D3K or D9K.** The arms, the pairs, the estimator, the floors and the section-6 names do not change. One control changes how it is judged on one group, stated below.

## What attempt 3 measured (`read/READ_SEQ_attempt3.json`, `read/read_seq_plumb_attempt3.log`, `read/plumb_result_attempt3.json`)
* The tests ran at 15.33 GiB free commit: **79 passed, 0 skipped**.
* Plumbing (RH standing in for every arm, 320 s): the fresh STRATEGIC pair read 0 (`fresh_strategic_PASS` true), but `ALL_CONTROLS_PASS` was false and the aged pairs were not written. The frozen readers exited 2 with `no pair with data`.

## Fault 1: the frozen readers' pair names (`read/l3_read.py`, `frozen_cmds`)
The readers look for `<t1-root>/<arm>_s<k>`. The stage folders are `I10<run>_s<k>`, and `rh_read.pk`, which `decide` uses, keys pairs as `I10<A>_minus_I10<B>`. `frozen_cmds` passed the spread arm as `I10<run>` but the pairs as `<run>`. The fork's own dry run passes `I10{a}:I10{b}` (`rollhist/read/rh_dryrun.py:75`). The pairs now carry `I10`.

## Fault 2: control n1 on a group of pre-rolled runs (`read/l3_aged.py`, `read_group`)
`read_longroll10k_n4.controls_n4` judges `n1_no_preroll_runs_start_at_the_origin` over the fresh runs the read has loaded, and writes PASS as `bool(ok1 and all(ok1))`: with no fresh run, n1 is false. This card reads the AGED pairs in a group of pre-rolled runs only, so n1 failed there with nothing to check; this is MEASURED by elimination from the code, and `plumb_full.json` will show it directly on the next run. The change:
* In a group whose runs are all pre-rolled, and only when n1 checked no run, n1 is recorded as **not applicable** (`PASS` None, with the reason). It is never recorded as a pass.
* A group holding a fresh run, an n1 run that fails, or a failing n2, n3 or grid control still fails the group.
* The age-cost group holds the fresh run of every arm, so n1 is judged on every fresh run there, and `ALL_CONTROLS_PASS` requires that group's controls.

## Plumbing now runs the whole chain (`read/plumb_rh.py`)
* It writes the whole aged read to `plumb_full.json`, so a failed control can be read rather than inferred.
* After the frozen readers, it runs the driver's `decide` step (the real `l3_read.py`, both ages) and `l3_names.py` on its own output. With RH standing in, every cell of the fresh `D9K - D3K` pair must read `D` = 0 and `NOT-SEPARATED`, and the name must be `LEVER3-NO-GAIN`. `PASS` requires the aged checks, the frozen readers' exit 0, the decide check and the names check.
* Its outputs go through one folder variable, so the test can point them away from the real read folder.

## Controls (MEASURED 2026-11-30, dev box)
* `test_frozen_cmds_name_arms_as_the_stage_folders_and_rh_read_keys`: every arm is a stage folder less `_s<k>`, and the reader keys equal `rh_read.pk`. Mutant without `I10`: **1 failed**.
* `test_read_group_n1_not_applicable_only_for_a_group_of_prerolled_runs`: not applicable only in the stated case; the five failing cases fail. Mutant without the rule: **1 failed**.
* `test_plumb_runs_decide_and_names_on_the_frozen_output`: planted all-zero reader output gives PASS and `LEVER3-NO-GAIN`; one moved fresh cell, or the readers exiting 2, gives FAIL. Mutant with the decide check dropped: **1 failed**.
* Whole file at 8.3 GiB free: **79 passed, 3 skipped** (the engine tests behind their 12 GB guard; the driver runs them again at 14 GiB and requires them to pass).

## Read driver
Relaunched 2026-11-30T14:49Z, unchanged. Attempt 3's records are kept as `read/READ_SEQ_attempt3.*`, `read/read_seq_*_attempt3.log`, `read/plumb_result_attempt3.json` and `read/RESULT_HEADWAY_plumb_attempt3.json`.

## Files (sha256)
| file | before | now |
|---|---|---|
| read/l3_aged.py | a1b21b42d3c50810c7f52c6cde4e2185284b00a43a300271089d630653fece47 | 32e6f7b2caa0c730ed08a21182a7dcf2c25c9a6f14aff495c2f0ad1fb3d50a91 |
| read/l3_read.py | 9dd75b0eadce20be25b56cbe428d15c037e421839a5237fa0837fae799933b23 | be98f5405604381b0cf2c12d75d6be9166529c0e3299e99115f9efdc4b01d361 |
| read/plumb_rh.py | 8a74d83cf1b34373222edc0920fcef6cea37b85f3541e8d25d77d2a62e63329a | 562c9dd1fc73c4c5af5bb8df91b74685866ad3a9be937ccea13fc177466252c5 |
| read/test_l3_read.py | 12a34ede101b2dca8436849066b505cfaf913bfbe033a7c91dfaa917483cd846 | 37a9b54b7582106e8f8571b50804879eabbc0aa6427ddd416df27b477b5c52f2 |
