# HANDOFF ADD179 (ACTCONS-CAL) reads, build agent, 2026-12-08. Card PREREG_V8F_PROOF_ADD179.md unedited. No git; no pinned or a157 file edited; new files only.

## State
* Precondition held (pull_a179.log ends PULL_BANK_DONE). Launched once: `bash next_arms/run_a179_reads.sh`; pids in next_arms/a179_reads.pids (reads cmd 30024, driver python 39008, fam 32840). Driver log C:/Users/Admin/v8proof_reads_a179/driver.log; marker A179_READS_DONE.txt, STOP.txt on failure. Families: drive_a179.sh (box 2, waits BOX2_BUSY.txt absent 15 min), log anticopy/b2fam/drive_a179.out (ZZA179-DONE / ZZA179-STOP).
* Resume after STOP: same command is refused (pid file); relaunch the driver with `cmd /c F:\TanitAD-scratch\v8proof\next_arms\run_reads_a179.cmd` via WMI CreateFlags 0x08000200 (resumable, done markers).
* Probe folder is `F:/TanitAD-scratch/v8proof/actcons179/probe/` (the task text said actcons_rh/actcons179; that path does not exist).

## Next steps
1. `bash next_arms/watch_a179_reads.sh` in the background (one EVENT: A179READS_STOP / _DEAD / _ALLDONE).
2. On ALLDONE: `bash next_arms/run_assemble_a179.sh` (step 0 copies+verifies ADD157's AC_C0R0_s0/s1/C0R0b_s0 dumps into the a179 pull folder; step 1 families; step 2 headway beside; step 3 assembler). Output C:/Users/Admin/v8proof_reads_a179/RESULT_A179.json + VERDICT_A179.md. KEEP C:/Users/Admin/v8proof_reads_a157 until then.

## Instrument decisions (coordinator to check)
1. r3 = RH_s0 re-read with label r3 (pseudo seed 9008, same seed and read as ADD157's r3), compared with ADD155 RESULT_IMAG_s0 at rel 1e-9. r1 (copy-last) and r2 (c9 zero offset) run on each of the 5 new arms.
2. Ceiling c*_X = lead_gap reader_ceiling_slope of reader_ceiling_a179.py on the arm's own extraction (npz kept; only tokgrid deleted). Verified: it reproduces RH_s0 0.1674 [0.0967, 0.2560] (card row 260); on ADD157's reused C0R0_s0 = 0.1687, C0R0_s1 = 0.1664, both inside [0.097,0.256] / [0.096,0.261] (read from C:/Users/Admin/v8proof_reads_a157/anticopy/A157_C0R0_s<b>/ext, which still exist).
3. Bar 2 first clause uses ADD155's A3 label over the three bases (WORSE-THAN-COPY = all three intervals below 0); per-base worse cells reported beside. Second clause per base: X's A3 L2|k5 lead_gap interval entirely below C0R0's (per-cell intervals only; as ADD157).
4. Bar 1 and the name need all three bases and ceilings; a partial read gives PENDING, never a name. A later failing check is shown only as "first failing so far" while an earlier check is pending (ADD157's assembler wrote the later name; this one does not).
5. Floor 0.25688 and C0R0_s0 slope (-0.9658) from ADD157: C:/Users/Admin/v8proof_reads_a157/RESULT_A157.json key floor.A4_L2_slope_abs_C0R0b_minus_C0R0_s0, cross-checked against anticopy/A157_C0R0b_s0/imag/RESULT_IMAG_s9027.json and A157_C0R0_s0/.../RESULT_IMAG_s9019.json (control: mismatch gives INVALID).
6. Expected W per arm from next_arms/a179code/PROBES_ADD179.json (cross-checked with CALIB179.json c_r: W = 0.0001 c_r; NEG3 0.0003); expected probe shas from CALIB179.json files.
7. Families: the family reader (read_acfam_a179.py) was exercised on the reused ADD157 dumps (base-0 FLOOR pair, q3 + strategic engines ran, ALL_PASS true; 2 floor cells separated worse: LATERAL cross_mae_m, heading_mae_deg) but the 3-base pooled pair C1P-C0R0 is untested on real dumps. Reused dumps are COPIED (not linked) into the a179 pull folder by run_assemble_a179.sh and verified with the box-2 hash lists ADD157 verified.
8. Calibrated-probe own eval reading and NEG3 own-probe reading: NOT COMPUTED (listed in RESULT_A179.json as beside items).

## Tests
`next_arms/test_assemble_a179.py`: 27 passed (23.8 s), run whole, `-p no:cacheprovider`, basetemp on C:. Covers known names, each of bars 1-5 and sub-conditions, -2OF3 suffix, name order, pending rule, build controls (7 regressions + real probe files), trainer controls (18 regressions), r1/r2/r3, ceiling control, floor cross-check, end-to-end on planted dirs, queue dry-run (5 runs), sha table, .cmd bytes, bash -n, banned words, real ceiling reproduction.

## Deletions (own temp, literal paths)
C:/Users/Admin/pytest_a179_bt (1,782 KB), C:/Users/Admin/pytest_a179.out (1 KB). In the session scratchpad (coordinator's, NOT deleted): ceil_rh0, ceil_c0r0_s0, ceil_c0r0_s1, famtest (72 MB copies of three ADD157 dumps + engine output), peek*.py, genfam179.py, mkcmd179.py, seedgrep.py.

## Not done
Calibrated probe own eval reading; NEG3 own-probe reading; interaction not applicable; assembler not run on real data (inputs do not exist yet); drive_a179.sh / queue not run end to end (running now).
