# Refusal deletion (code/mutate_refusals.py), 2026-12-13

149 sites in the 11 runner / lib / prep / launcher / queue files. Each site is neutralised once (replaced by `:`) in the fake kit copy and ONLY the matching tests (`-k`, with a runner filter) run with `-x`: RED = pinned.
Single deletions: **130 RED, 19 not RED**. Paired deletions (`--groups`, both checks of a doubly-reached refusal removed together): 3 of 3 RED (`refusal_mutation_groups_2026-12-13.json`).
Per-site records: `refusal_mutation_2026-12-13.json` (last result per site), `.jsonl` (every run), logs `mutation_run*_2026-12-13.log` (first passes before tests were added, kept).

## The 19 that stayed green, and why
| site | marker | reason |
|---|---|---|
| nt:28, prep3:71 | missing_ckpt | the SAME line reached by two callers: nt:28 and tp_md5 (prep3:71) both refuse a missing checkpoint with the same marker before anything is created. Deleting both: RED (group 1). |
| lib:46-49, lib:63, nt:37 (RED via group), prep3:48 RED | arm_batt | `tp_batt` and `s3_d8e_check` test the same predicates with the same marker; deleting the nt:37 / lib:63 call plus lib:46-49 together: RED (groups 2, 3). lib:46 (override missing) is live-only (DRY assumes it). |
| nt:52, eq:32 | missing_input | the same input list is also checked inside the byte-copied `pc_roll_nt` (thor_common.sh, blob-pinned, not editable); duplicate by design. |
| prep3:41 | arm_tree | `mv` of the finished tree onto its final name failing: needs a filesystem fault or a race. |
| prep3:50, 59, 61 | arm_batt | live installer's post-copy checks (override missing in the just-installed tree, json/sha/file-count mismatch after `cp -r`): reachable only if the copy itself corrupts. |
| prep3:77 | md5_pair | the branch is skipped for every `r10s3*` job (`${THOR_JOB#r10s3}` test); dead code kept from the first kit's copy. |
| navtest_read:28, :43 | no_knockout_kit, x3_record | the knockout branch is unreachable: `knock_arg` refuses everything except `none` (the S3 read never knocks out). |
| navtest_read:29 | G1 | the check runs a real python on G1_CHECK.json; the fake root's python is a stub. Not testable off Thor without a real interpreter. |
| navtest_read:30 | python_busy | live-GPU-host guard on `ps -u nvidia`; the fake root cannot stage a process list for it (a BASH_ENV function attempt exited 127). |
| roll_sample:12 | no_thor_job | shadowed: `thor_env.sh` refuses a missing THOR_TSEED (bad_train_seed, exit 9) before this line is reached. |
The per-runner second `tq_trainer_check` (after the prep) is pinned statically (the call count in the fake copy), not dynamically: a trainer appearing mid-run cannot be staged on the fake root.
One site (queue:51, the timeout exit) makes the test hang when deleted; I killed that test's orphan bash (my own PID only) and the run resumed.
