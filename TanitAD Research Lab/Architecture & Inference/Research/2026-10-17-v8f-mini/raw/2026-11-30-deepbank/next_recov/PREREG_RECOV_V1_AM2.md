# AMENDMENT 2 to PREREG_RECOV_V1.md (MM, 2026-12-04 ~05:50Z)

Written before any T7 training step. No T7 metric exists. The amendment touches only the instrument for the card's build check
("Under `--dagger-label human`, `tree_recov` must match T6's selfcheck"). The read, the bars and the names are unchanged.

## What happened
* The chain ran T6_s0's argv on `tree_recov` (GPU smoke, `--selfcheck-only`) and compared the record with T6_s0's selfcheck of record
  (`kit7/t7_buildcheck.py compare 0`). Result: FAIL, 7 of 345 fields. All 154 float fields were **bit-equal**, and 0 were only close.
* The kit's comparator (written for the kit, not fixed by the card) refused every field absent on one side, and every argv_sha difference.

## The 7 fields, each explained from source
1. `argv_sha` (`v8f_mini_train.py` `argv_sha`: sha256 of `" ".join(argv)`, 16 hex). The selfcheck driver (`lever3/kit/rh_selfcheck.py`)
   writes its output folder into the argv (`--out`). Recomputed from `runs/T6_s0/argv.json` with only `--out` changed:
   `.../runs/T6_s0/selfcheck` gives 62d9744ba1a9b522 (the reference's value), `.../runs/T7_s0/buildcheck` gives 3be261c564333124 (the
   new value). Both reproduce exactly.
2. Six lever records that the route commits 97fe0a56..4097a89e added to the trainer's selfcheck. T6's tree (`tree_db`) has none of the flags
   (`grep dagger_kin_tb` over its `stack/`: 0 files; over `tree_recov`'s: 6). Each sits at the value its flag's help documents as the old
   behaviour bit for bit:
   | field | value | source (tree_recov `stack/scripts/v8f_mini_train.py`) |
   |---|---|---|
   | `dagger_label` | `human` | "human (default) = today's swap bit for bit" |
   | `dagger_label_cache` | None | "Default \"\" = none = the labeller runs at every load, bit for bit as before" |
   | `dagger_label_cache_sha256` | None | same flag |
   | `dagger_kin_tb` | 1.0 | "Default 1.0 = the kin_v1 of commit 1a8b11a1 bit for bit"; valid only with kin_v1 |
   | `dagger_mode` | `swap` | "swap (default) = ... cf27dbb7 bit for bit" |
   | `dagger_base` | `own` | "own (default) = ... fde8b716 bit for bit" |

## The change (instrument only)
* `argv_sha` is admitted only when BOTH recorded values equal their recomputed values (the arm's argv.json, only `--out` differing).
  Any other argv_sha difference is refused.
* The six fields above are admitted only when absent from the reference and present in the new record at exactly the value in the
  table (type-strict: `1` for `dagger_kin_tb` is refused). A non-default value, any other added field, and any removed field are refused.
* Every other rule is unchanged: integers, strings, lists and bools must be equal; floats must be bit-equal or within rel 1e-6.

## Verification (MEASURED, `kit7/t7_buildcheck.py`)
* Self-test, 18 cases, PASS. The 13 new cases cover each listed field at a non-default value (refused), the integer `kin_tb` (refused),
  an unlisted added field (refused), a removed field (refused), and argv_sha unexplained, without expectation, or with a wrong
  reference (each refused). The admitted forms pass.
* Mutations, each RED: type-strictness removed, the reference-side argv_sha check removed, the field whitelist removed.
* Real compare, seed 0: PASS, 0 bad, 7 admitted, 154 floats bit-equal, 0 only close (`kit7/BUILDCHECK_s0.json`).
