# REPORT_REHEARSAL -- close_s3_pins.py, both outcomes (2026-12-13, tip 66b2744a2ec345f20e03d1f6e700c9e9285d3a11)

Method: tip exported (`git archive`, autocrlf=false: stack, taniteval, Project Steering, 5 FlyWheels/EvalFlyWheel/incoming folders). Rehearsal trees = hardlink copies; the tool edits by os.replace so the tip tree stays pristine. Fake md5s `1*32` / `2*32`, rehearsal card = the current draft with its first line changed to SEALED + sha256 sidecar (the unedited draft is REFUSED[UNSEALED], tested). Dose 18.0. 143 test files (`TESTFILES_143.txt`: every file grepping launch_gate / build_r10s3_argv / r10s3_prelaunch / r10_s3 / r10s3 / s3_premises), one process per file.

## 1. Red in a filled state, green on the tip
| file | none | r10bev | class | cause |
|---|---|---|---|---|
| stack/tests/test_r10_s3_gate.py | 4 failed | 43 failed | (a) | tests read the REGISTERED profile as "admitted undecided, no S2 block, all pins open"; filled, the registered profile requires r10bev's block / md5 values and has no open items. Two asserts (`R10S3_ADMITTED_S2 is None`, `_R10S3_FIXED_DOSE == {None,None}`) pin the open literal |
| stack/tests/test_build_r10s3_argv.py | green | 6 failed | (a) | doses 17.2 etc. hit the builder's (correct) refusal of a dose differing from the written pin 18.0; `LG._R10S3_FIXED_DOSE[lever] is None` pinned open |
| stack/tests/test_r10s3_prelaunch.py | 29 failed + 35 errors | same | (a) | `gate_text()` replaced the open text `NAME: T = None` and asserted exactly one occurrence; filled, zero. One test uses the raw tip gate as "all open" |
| FlyWheels/.../2026-12-11-s3fam/tests/test_s3_premises.py | 3 failed | 3 failed | (a) | `CONST_TABLE_MD5 is None`; the "unnamed arm" call defaulted `const_md5` to the (now filled) pin; `open_item == "R10S3-HIER-CONST"` |

No real defect in the gate, argv builder or prelaunch kit: the builder refusing a dose != the pin, the kit refusing an open `_R10S3_COST_CAP`, the gate requiring r10bev's block are all correct behaviour. Every other red is control-red (same count on the tip): test_r10_read, test_s3_faminput, test_s3_read, test_s3_tgpseam (arm-read), test_ra1_hjepa (4), test_secret_scan (collect error), test_v8f_lora (14), taniteval test_build_watch_refcv7 (1) -- missing folders in my partial export, not pin effects.

Edits (delivered, mirrored paths): state-aware asserts; an autouse fixture in test_r10_s3_gate.py rebuilding the two registered profiles in the open state (`_r10s3_profile(arm, None, decided=False)`) except the two tests that read the registered state; an autouse fixture in test_build_r10s3_argv.py with unwritten dose pins; `gate_text()` finds each pin line exactly once and sets its value; test_s3_premises compares `CONST_TABLE_MD5 == _R10S3_HIER_CONST_MD5`. NEW test `test_the_committed_manifests_pass_the_REGISTERED_profile_once_the_pins_are_closed` (skipped when open): the committed manifests equal the builder's bytes and the REGISTERED profiles accept them -- the reachability check for the filled state. No assertion was removed or loosened; each moved from "is None" to "equals what the pin says".

## 2. Counts (edited tests; passed / skipped, all green)
| file | open | none | r10bev |
|---|---|---|---|
| test_r10_s3_gate | 98 / 1 | 98 / 1 | 98 / 1 |
| test_build_r10s3_argv | 32 / 1 | 33 / 0 | 33 / 0 |
| test_r10s3_prelaunch | 90 | 90 | 90 |
| test_s3_premises | 34 / 1 | 34 / 1 | 34 / 1 |
| test_close_s3_pins (new, 17) | 17 | not run (same _reopen path as open) | 17 |
All other 138 files: identical result to the tip in both filled states (full table `res_summary.tsv`).

## 3. Dry runs (kit `--dry-run bind|gate`, both arms, tree `launch_tree_r10s3_<tag>`)
* Closed WITHOUT a cost cap: bind OK (all 4); gate REFUSED, `OPEN S3 value(s): _R10S3_COST_CAP` -- closer: the PI (the tool takes `--cost-cap` later, idempotent: only that pin changes).
* r10bev: bind REFUSES until the env carries `R10S3_FILL_R10_BEV_LABELS` + `_MD5` (= `launch_gate.R10B_LABELS_MD5` 25dad256...). Added to the runbook.
* With a rehearsal cost cap 10.5: bind and gate print ZZNTBIND-DRYOKZZ / ZZNTGATE-DRYOKZZ for both arms, both states (STILL-OPEN profile items: none).
* Not exercised by a dry run (Thor only, the kit prints "skipping Thor-only preflights"): the real stores' md5 vs the pins (`PF-SKIP`), A1 ckpt, held-out sha, DONE markers, G-SUITE / pinned evidence, `--pi-cost-approval`, tokens. Closers: MM (WP10 stores, suite), PI (cost cap + approval file).

## Addendum 2026-12-14 (MM 4a3d05): the filled state at R10-BEV's real weight

Scratch copy of tip ba672be5's parent tree with the pins closed at `r10bev` / dose 19 (the MEASURED time mean); card seal, the two store md5s and the cost cap are STAND-INS. `CHECK silent`, nothing left open in `r10s3-h` / `r10s3-f`.
Tests in that state, one file per process: `test_r10s3_prelaunch.py` 96, `test_build_r10s3_argv.py` 33, `test_r10_s3_gate.py` 98 + 1 skipped, `test_zerograd_allow_from_gate.py` 8, `test_s3_premises.py` 34 + 1 skipped, all pass.
The two skips need an outside reference and were answered by hand: the repo's bridge files equal the pinned ones (1 pass), and the closed pins change 2 of the 24 gate profiles, `r10s3-h` and `r10s3-f`, no other.
`19` and `19.0` are both accepted; use 19.0. Not covered: the real stores, the real gate and fire on Thor.
