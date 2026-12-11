# HANDOFF ADD181 (ACTCONS-U2-DOSE) reads stack, build agent, 2026-12-08. Card PREREG_V8F_PROOF_ADD181.md unedited. No git; no existing file edited; new a181 files only.

## State
* Built and unit-tested on 0 GPU; NOT run on real new data (the two checkpoints are not pulled yet). Pod, box 2 and the GPU untouched.
* Tests: `test_assemble_a181.py` 30 passed; ADD180's `test_assemble_a180.py` 29 passed, unchanged (run whole, `-p no:cacheprovider`).
* Both arms level 2 only (cell L2 k5), pseudo seeds 9036 (U2M77_s0) and 9037 (U2D3_s0). Reused banked reads: C0R0_s0 / C0R0b_s0 (a157), NEG3_s0 (a179), U2_s0 (a180 imag + ceiling + own-probe extraction).

## Launch (after pull_a181.sh: every run folder C:/Users/Admin/v8proof_runs/A181_<RUN> holds PULLED.txt and BANKED.txt)
1. `bash F:/TanitAD-scratch/v8proof/next_arms/run_a181_reads.sh` (one call, no `&`). It refuses without PULLED/BANKED of both runs (exit 2), refuses a second launch (a181_reads.pids, exit 6), starts two WMI-detached jobs:
   * dev box: `run_reads_a181.cmd` -> `anticopy/read2/ac_reads_driver_a181.py` (cfg check, extract, plain imag, r1, ceiling `reader_ceiling_a180.py --level 2` per arm, r3, reused C0R0_s0 ceiling at L2, own-probe beside). Log C:/Users/Admin/v8proof_reads_a181/driver.log, marker A181_READS_DONE.txt, STOP.txt on failure. Resumable by relaunching `cmd /c F:\TanitAD-scratch\v8proof\next_arms\run_reads_a181.cmd` (WMI, CreateFlags 0x08000200).
   * box 2: `anticopy/b2fam/run_drive_a181.cmd` -> `drive_a181.sh` (mk_a181_sha.py writes A181_SHA.json from the pulled checkpoints, ships ckpts + `box2_a181_queue.py` + `a181_q.cmd`, queue dry on box 2 must list 2 runs and 0 missing, runs `chain_rhacc.sh a181_q`, pulls and sha-verifies the two dumps, deletes the box-2 copies). Log anticopy/b2fam/drive_a181.out (ZZA181-DONE / ZZA181-STOP). Waits BOX2_BUSY.txt absent 15 min.
2. `bash F:/TanitAD-scratch/v8proof/next_arms/watch_a181_reads.sh` in the background: one EVENT line (A181READS_STOP / _DEAD / _ALLDONE).
3. On ALLDONE: `bash F:/TanitAD-scratch/v8proof/next_arms/run_assemble_a181.sh` (step 0 copies and verifies ADD157's AC_C0R0_s0 / AC_C0R0b_s0 dumps; step 1 `read_acfam_a181.py` (pairs U2M77-C0R0, U2D3-C0R0, floor pair beside); step 2 headway beside; step 3 `assemble_a181.py`). Output C:/Users/Admin/v8proof_reads_a181/RESULT_A181.json and VERDICT_A181.md. Keep the a157, a179, a180 read folders.

## Expected run time (ADD180 measured: dev-box reads 09:02 to 10:01Z = 60 min for 2 runs; box 2 about 25 min once free; assemble a few min). ADD181 has two level-2 arms: about 60 min dev box, 25 to 40 min box 2 in parallel.

## What the coordinator must check
1. pull_a181.sh finished (PULLED + BANKED per run) before step 1; the a180 reads folder still holds anticopy/A180_U2_s0 (ext + imag), ceiling/A180_U2_s0 and beside/OWN_PROBE_READ_A180.json (the dose curve and own-probe reuse them).
2. VERDICT_A181.md: both names, the "Committed consequences that fire" list, the dose curve table (W 0, 5.55723e-05, 1.28372e-04, 1.66717e-04), the control `W_ratio_2.31` (built W of the two selfchecks, relative 1e-4; swapped argv gives INVALID for both arms, and then no dose moves), own u-probe per arm.
3. Consequence logic is in `consequences()`: INVALID exclusive; one PASS / both PASS; bracket plus interpolation (the pair adjacent in W whose s crosses c*, c* = mean of that pair's c*; prints the interpolated W; if no pair crosses it says so); in-band fails bar 2 -> vector target; both FAIL-RESPONSE below 0.5 with own u-probe interval containing 1 -> vector target (else printed NOT-CONFIRMED, not fired); FAIL-COST -> not promoted. A combination the card does not cover prints NONE-COMMITTED and invents nothing.

## Instrument decisions (coordinator to check)
1. -WRONG-SIGN and -OVER are attached to every non-INVALID FAIL name (card sentence is general). ADD180 attached -WRONG-SIGN to FAIL-RESPONSE only. The flags are also always printed beside.
2. "Own u-probe on target" = the clip-bootstrap interval of the arm's `|U2` reading contains 1.0 (ADD180's U2_s0 read 1.038 [0.912, 1.156]).
3. Bar 2 and the ceiling, floor, bar 5 sources are exactly ADD180's (bar 2 skill clause at L1 k10 and L2 k5 for both arms); the ceiling control is L2 only (0.169 against ADD179's banked value, 1e-9).
4. The reused U2_s0 dose point is cross-checked against ADD180's RESULT_A180.json bar 1 slope (beside check, does not gate names).
5. No literal 9034/9035 in any a181 file (ADD180's own test scans for them); the a181 seeds appear only in a181-named files.
6. The build controls add: probe sha 03c9abe3 and file sha equal PROBES_ADD181.json, W of each arm equals card section 2 and factor x parent (0.77, 1/3), PROBES_ADD180.json sha equals its recorded source sha.

## Files (all new)
anticopy/b2/read/wua_a181.py; anticopy/read2/{ac_reads_driver_a181,assemble_a181,read_acfam_a181,a181_cfg_export}.py; anticopy/b2fam/{box2_a181_queue.py,mk_a181_sha.py,drive_a181.sh,run_drive_a181.cmd,a181_q.cmd}; next_arms/{run_a181_reads.sh,run_reads_a181.cmd,watch_a181_reads.sh,run_assemble_a181.sh,test_assemble_a181.py,HANDOFF_A181_READS.md}.

## Not done
Assembler, family reader and drive script not run on real new data. `drive_a181.sh` and the queue were only parsed (bash -n) and the queue dry-run was tested with a synthetic sha table. The box-2 queue file is prepared only; nothing was run on box 2.

## Deletions
Own temp folder F:/TanitAD-scratch/v8proof/next_arms/a181_build_tmp/ (patch scripts and pytest basetemp) deleted by literal path at the end of the build.
