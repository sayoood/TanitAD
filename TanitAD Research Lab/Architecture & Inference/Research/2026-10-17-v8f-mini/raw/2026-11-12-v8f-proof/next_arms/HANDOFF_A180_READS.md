# HANDOFF ADD180 (ACTCONS-L1 + U2) reads, build agent, 2026-12-08. Card PREREG_V8F_PROOF_ADD180.md unedited. No git; no pinned or a157/a179 file edited; new files only.

## State
* Precondition: next_arms/pull_a180b.log ends PULL_BANK_DONE / rc 0 (pull_a180.log ends rc 1: two pull processes raced; coordinator re-verified all 16 local files per run against the pod sha256). Checkpoint shas L1F 815cf986..., U2 97ecbd56... (anticopy/b2fam/A180_SHA.json, written by mk_a180_sha.py --write, equals both RUN_RECORDs). run_a180_reads.sh gates on pull_a180b.log.
* Launched once: `bash next_arms/run_a180_reads.sh`; pids in next_arms/a180_reads.pids (reads cmd 38980, fam cmd 59760). Driver log C:/Users/Admin/v8proof_reads_a180/driver.log (first lines seen: ceiling of reused C0R0_s0 at L1 done rc 0, L2 running, r3 extract running); marker A180_READS_DONE.txt, STOP.txt on failure. Families: drive_a180.sh (box 2, waits BOX2_BUSY.txt absent 15 min), log anticopy/b2fam/drive_a180.out (ZZA180-DONE / ZZA180-STOP); first line seen "OK 2 A180_SHA.json written".
* Resume after STOP: relaunch the driver with `cmd /c F:\TanitAD-scratch\v8proof\next_arms\run_reads_a180.cmd` via WMI CreateFlags 0x08000200 (resumable, done markers); the launch script itself refuses a second run (pid file).

## Next steps
1. `bash next_arms/watch_a180_reads.sh` in the background (one EVENT: A180READS_STOP / _DEAD / _ALLDONE).
2. On ALLDONE: `bash next_arms/run_assemble_a180.sh` (step 0 copies+verifies ADD157's AC_C0R0_s0 and AC_C0R0b_s0 dumps; step 1 families; step 2 headway beside; step 3 assembler). Output C:/Users/Admin/v8proof_reads_a180/RESULT_A180.json + VERDICT_A180.md. KEEP C:/Users/Admin/v8proof_reads_a157 and _a179.

## Instrument decisions (coordinator to check)
1. No re-read of C0R0_s0: its ADD157 RESULT_IMAG_s9019 already holds A4 L1 k10 (-0.486) and L2 k5 (-0.966), all A3 cells at levels 1-3. Only its ceilings are recomputed, at both levels (L1 k10 and L2 k5), by actcons180/read/reader_ceiling_a180.py (used in place, not copied; output READER_CEILING_L<level>.json).
2. Ceiling control = recomputed c* equals the build artifact actcons180/read/ceiling/A157_C0R0_s0/READER_CEILING_L1.json (L1) and RESULT_A179.json reader_ceilings (L2) to 1e-9 AND rounds to the card values 0.152 / 0.169; per-arm: a failing L1 ceiling control invalidates only L1F, L2 only U2.
3. Floors: RESULT_A157.json floor keys A4_L1_ (0.4222) and A4_L2_ (0.2569), each cross-checked against the A157 imag files and the card constants at 3 decimals. U2 bar 5 values from RESULT_A179.json bar5, cross-checked against the NEG3 s9030 and C0R0_s0 s9019 imag files; a bar 5 failure gives INVALID (as ADD179). L1F bar 5 is OPEN and never enters the check list.
4. -WRONG-SIGN is attached only to FAIL-RESPONSE (placed after -NOREG for L1F); under an earlier failing name a negative slope is only reported beside. The card text could also be read as applying it to every FAIL name.
5. Bar 2 = ADD155 WORSE-THAN-COPY label on the single base over all lead_gap and speed A3 cells at levels 1 and 2, plus skill clause (X interval entirely below C0R0_s0's) at L1 k10 and L2 k5 for both arms.
6. Controls are per arm (a control of one arm does not invalidate the other); r3 is shared. Build controls add: trainer identity file actcons180/checks/identity180.json (max abs diff 0.0 in all shapes) and the PROBES_ADD180 source shas. U2 w norm is checked against the build record U2PROBE180_s0.json (the u-probe itself cannot be rebuilt from the file alone). Trainer controls follow card section 6 literally (L1F reach keys, built record level 1 / l1_k 10 / probe_level 1 / reads; U2 no levers.act_cons_level key).
7. Families: one base, pairs L1F-C0R0, U2-C0R0, beside FLOOR C0R0b-C0R0; read_acfam_a180.py still runs its q3 and strategic engines twice (lever group, floor group), same engines as a179, unedited pins. Headway step may fail with one spread seed (beside, non-fatal).
8. Own-probe readings beside (own_probe_read180.py, written by the driver at the end to OUT/beside/OWN_PROBE_READ_A180.json): L1F with PROBE180_L1RAW, U2 with raw g_b (actcons_rh/probe/PROBE_RH_s0.pt) and with PROBE180_U2; C0R0_s0 controls. A failure there is logged, never a STOP.

## Tests
`next_arms/test_assemble_a180.py`: 29 passed (~15 s), run whole, `-p no:cacheprovider`, basetemp C:/Users/Admin/pytest_a180_bt. Real-file checks passed: build controls on the real probes, run controls on the pulled runs (both PASS), ceiling reproduction 0.152 / 0.169, floors, NEG3 source, queue dry-run (2 runs), .cmd bytes, bash -n, banned words.

## Deletions
None. Own temp left (delete was refused by the permission system): C:/Users/Admin/pytest_a180_bt, C:/Users/Admin/pytest_a180.out, C:/Users/Admin/a180_dry_root (empty dry-run folder), C:/Users/Admin/a180_peek.py, a180_patch1..5.py, a180_cmd.py (all small). Coordinator scratchpad untouched.

## Not done
Assembler and family reader not run on real new data (inputs do not exist yet); drive_a180.sh not run end to end (running now); NEG1_s0 and the direction-target form not part of this build.
