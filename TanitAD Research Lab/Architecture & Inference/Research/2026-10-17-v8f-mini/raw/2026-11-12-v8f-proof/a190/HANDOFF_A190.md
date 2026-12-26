# HANDOFF A190 (card ADD190, frozen PREREG_V8F_PROOF_ADD190.md)
Built, tested, shipped (sha256 verified on box 2), NOT launched for real. Folder F:/TanitAD-scratch/v8proof/a190 (code/, out/).
Tests: 23 passed (code/test_a190.py). Rehearsal on box 2 (4 real clips, GPU re-encode + E0 route + 4 state extractions + read, INT numbers redacted to finite flags) ended `ZZ A190 END OK`.

## Files (code/)
reader_a190.py (list, time check, states, controls, names, read; box 2 copy) | box2/a190_reencode.py (E0 route control on 5 clips, then E1_s0 re-encode of P, GPU budget file, stop line 3,600 s) |
box2/b2_a190_job.py (preflight -> GPU -> CPU, markers, D: >= 1.5 GiB, box-2 busy file, final line `ZZ A190 END OK|FAIL`) | box2/a190_{run,rehearse,power}.cmd (map F: to rd188/F) |
ship_a190.sh/.py | drive_a190.sh | pull_a190.sh | test_a190.py. On box 2: D:/tanitad/a190/{code,exports/CTLr_s*}, D:/tanitad/jobs/a190_*.cmd. The rd188 kit is only read.
## Launch (dev box, coordinator)
1. `bash code/ship_a190.sh` (already done; rerun is a no-op) -> `ZZ SHIP A190 OK 10 files`.
2. `bash code/drive_a190.sh` : takes C:/Users/Admin/box2_ship/BOX2_BUSY.txt (noclobber, waits), 3 calm GPU reads, preflight, launch via launch.ps1, polls 120 s to D:\tanitad\a190\run\A190.DONE or STOP.txt, releases its own lock.
3. `bash code/pull_a190.sh` : sha-checked pull of RESULT_A190.json, POWER_CTLR_A190.json, E0_ROUTE, TIME_CHECK, P_LIST.txt, token manifest to C:/Users/Admin/v8proof_a190/run; then deletes box-2 tokens_E1_s0 (re-creatable), logged.
Read: `RESULT_A190.json` -> NAME, controls, lower_bounds_30_60m, bases.*.contrast_int_minus_ctlr, beside: closing speed, raw tokens E1-E0, pooled with eval-141.
Expected run time ESTIMATED from the rehearsal: GPU about 10 min (18,467 frames at about 37/s), CPU about 15 min; total under 1 h; GPU stop line 1 h. D: tokens about 0.76 GB, free now about 3.0 GiB.
## Measured at build (no INT state involved)
P = 183 clips, sha256 53c06bf1808fffbf9d90ac6279056f77e8282fad15fb24361b22bea9281e8bcf (out/P_LIST.txt), 3,695 read rows, 18,467 frames. Time-index check exact (max abs 0.0, ROWS2 ego vs cache_union v, a, yaw rate).
Control 1 (banked N2 4x10 on P rows): E1_s0 - E0 R2 delta +0.285 CI [0.213, 0.358] seed 0; +0.287 [0.214, 0.360] seed 1: PASS.
Planted power control on CTLr L2 (R2 0.15): planted - unplanted dR2 +0.089 [0.033, 0.143] s0, +0.099 [0.054, 0.140] s1: PASS both bases. At R2 0.05: +0.023 [0.005, 0.042] s0, +0.020 [-0.0001, 0.039] s1 (detection limit). Permuted dR2 of CTLr all <= 0.02. Details out/POWER_CTLR_A190.json.
E0 route control on the 4 rehearsal clips: relative L2 0.0 exactly (the real run uses 5 clips of P).
## GAPS
1. 0 to 60 m beside: no label source for P (LAB2_MID holds only the 30 to 60 m bin); recorded as not computed. Closing speed beside is derived from the logged gap (-(g[t+1]-g[t-1])/0.4 s, needs three consecutive labelled rows), not WUA's lead_closing.
2. Planted control: direction u fixed (seed 11), projection replaced by the natural scale with s = sqrt(r)*z(gap) + sqrt(1-r)*e, e exactly orthogonal noise; this is my reading of "noise set so the direction alone reads R2 0.15 in closed form" (unit-tested to equal r to 1e-9).
3. Rehearsal on 4 clips gives NaN cells (empty folds, too few rows); shapes and code path only, not a power statement.
4. Control 4 break: the job feeds the E0 token folder to the INT refusal check at read time and records the reason; the unit test also covers a forged manifest. Refusal also needs INT tokens to be >= 0.05 relative L2 from E0 (ADD176: 0.39; rehearsal 0.377).
5. Pooled-with-eval-141 beside uses ADD189 states in D:/tanitad/rd188/out/a189 (present) and skips with a reason if absent.
Deleted (literal paths, own data): see out/DELETIONS_A190_BUILD.log.
