# HANDOFF: R10-WPS launch kit (bind | gate | fire), arm `nt-r10wps-s0`, profile `r10wps`

Base: `5b15672d3d1184d49fb5135eedc2f0bc499b38a3` (FETCH_HEAD of `agent/arch-inf-20260803`, 2026-12-06). Nothing committed, pushed, or run on Thor / pod / box 2. Staged only.

## Files (target repo-relative paths; sources under `C:/Users/Admin/r10wps_kit/stage/`)
| artifact | target |
|---|---|
| kit (derived from r10bev_prelaunch.sh by named edits W0-W12) | `stack/scripts/r10wps_prelaunch.sh` |
| tests (37) | `stack/tests/test_r10wps_prelaunch.py` |
| runbook | `stack/ops/r10_cal/RUNBOOK_R10WPS_LAUNCH.md` |
| generator (package only; optional to land under `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-06-r10wps-launch-kit/gen/`) | `C:/Users/Admin/r10wps_kit/gen/mk_r10wps_prelaunch.py` (input: `bev_kit_src.sh` = the tip's r10bev kit, sha256 58e44c19...) |
| mutation drivers + logs | `C:/Users/Admin/r10wps_kit/{run_mutations.py,run_mutations_m5.py,run_tests.sh,logs/}` |
All new files, LF endings. No tip file was edited (launch_gate.py untouched). Each exists in this package only (not yet in the repo).

## Test counts (dev box, CUDA hidden; BEV prelaunch + test_r10_wps*.py + all 29 test_launch_gate*.py)
* BEFORE: 1077 passed, 4 skipped (`logs/before.log`)
* AFTER (same set + new file): 1114 passed, 4 skipped, 0 failed (`logs/after.log`); +37 = the new file.

## RED arms (kit mutated, WHOLE new test file run, kit restored; sha256 879b6391...0209 verified identical after each)
| mutation | result | tests that went RED |
|---|---|---|
| M1 remove PENDING-weight guard | RED (3 failed) | test_RED_refuses_a_pending_weight_in_every_mode |
| M2 remove weight == `_R10W_DOSE_CAL` guard | RED (13 failed) | ..._weight_that_differs_from_the_pin, ..._pin_moves_but_the_argv_does_not |
| M3 remove labels-md5 compare | RED (1 failed) | test_a_wrong_labels_md5_fails_the_preflight_and_the_right_one_passes (it also has a same-check control that reads PF-OK on the right md5) |
| M4 remove `--code`==BEV-tree guard | RED (6 failed) | test_RED_refuses_the_r10bev_tree_as_code |
| M5b remove arm guard | RED (4 failed) | test_RED_refuses_another_arm |
(M5 first attempt broke the script's own refusal for every arm; discarded as invalid, M5b redone; `logs/mutations.log`, `logs/mutations_m5.log`.) Input-side RED arms also in the file: pin open (None), pin moved, stray `@@FILL`, bad argv code path, missing config file in tree, tampered argv copy ("never rewritten").

## Design decisions (deviations from the brief flagged)
1. Dose check replaces the BEV fill step in EVERY mode; argv copied byte-identically to `$OUTROOT/r10wps_filled/<c12>/nt-r10wps-s0.argv.json` (as BEV). The git argv is CRLF; the copy keeps it.
2. **Conflict found, resolved by choice:** the committed argv's `--nt-heldout` is a REQUIRED VALUE of the gate with the literal path `/home/nvidia/r8ns/nt/launch_tree/...` (`launch_gate.py:1075`), and `--join-defect-masks` carries the same prefix. A WPS tree elsewhere therefore cannot satisfy BEV's "argv path under --code" preflight. I replaced it: each path must be under `nt/launch_tree/stack/` and (Thor only) its sha256 must equal the same file in `--code`. Consequence (UNVERIFIED on Thor): the BEV tree's two config files must still exist when WPS gates/fires; runbook sec. 0.2 says not to move `launch_tree` aside. The argv was NOT rewritten (a rewrite would also fail the gate's required value).
3. Labels md5 preflight runs in real mode, and in dry mode only if the store exists (else `PF-SKIP`, never OK) so a wrong md5 is testable on the dev box.
4. Warm-restart line (MEASURED, `stack/scripts/refc_v3_train.py:11476`): ``[r10-wps] warm restart: %d new `%s*` tensors admitted, optimiser re-keyed by position`` with `NEW_PREFIX = "_perception.r10_wps."` (`refcv10_wps_resume.py:18`). Expected count 20 = 5 tensors/head (`refcv10_wps.py:89-91`) x 4 decoder layers (`refc_v3_sized_config("small")` decoder.layers == 4, MEASURED; `refc.py:2727` gives every layer a sampler). Unit test with a 2-layer smoke model reads 10. Real-launch count UNVERIFIED.
5. Bind: no reuse path. Records bind the launch-argv sha and WPS's argv is new, so the BEV `bind_box_only.sh`/`map_reuse_check.py` route (it hard-codes the old map record's sha) does not apply; the full map+box bind (~2 h GPU) is planned. UNVERIFIED that `closure_run.py --binding` accepts the WPS flags.

## Open questions
* The argv's free-text `note` still says `--w-r10-wps is PENDING-CALIBRATION` (stale prose; only a note, tokens are clean; the test reads argv tokens, not the note). MM may refresh it on land.
* `--pi-cost-approval` file for the r10wps profile: UNVERIFIED which file it takes.
* Whether a zero-grad ALLOW inherited from A1 (R4) suffices for the WPS heads: not examined.

## Deletions (own temp data, literal paths, all created by this task)
`C:/Users/Admin/r10wps_kit/tree` (169 MB), `bt_before` (76 MB), `bt_after` (691 MB), `bt_mut` (616 MB), `bt_new` (616 MB). Nothing outside the package; scratchpad untouched.
