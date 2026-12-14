# HANDOFF A191 (card ADD191 WMHEAD, frozen PREREG_V8F_PROOF_ADD191.md)
Built, tested, shipped (sha256 verified on box 2), rehearsed end to end on box 2, NOT launched for real. Folder F:/TanitAD-scratch/v8proof/a191 (code/, out/).
Tests: 30 passed (code/test_a191.py, numpy only, 4.8 min; out of tmp/pytest2.out). Box-2 self-test (real model): no-future test PASS (3 windows, all 11 feature arrays equal bit for bit when everything after t0 of the clip is replaced; targets move; negative control with the logged speed-limit bucket moves the trunk, so the test can fail), logged-trajectory-in -> logged-act-out exact (max abs 0.0 for acceleration and yaw rate).

## Files (code/)
reader_a191.py (numpy only: targets, PCA, ridge, bootstrap, permutations, rule, names, controls, planted blocks; `--control1 --detect --read`) | dump_a191.py (box 2, CPU: feature npz per checkpoint, `--selftest`) | feat_a191.py (shared numpy helpers) | box2/b2_a191_job.py + a191_{run,rehearse,detect}.cmd (below normal priority, 2 lanes x 4 threads, no GPU, no lock, markers, final line `ZZ A191 END OK|FAIL`) | ship_a191.{sh,py} | drive_a191.sh | pull_a191.sh | mk_banked_a191.py + BANKED_PLANS_A191.npz (banked tick-0 plans, sha 016739ab...) | test_a191.py.
On box 2: D:/tanitad/a191/{code,run,detect}, D:/tanitad/jobs/a191_*.cmd. Inputs only read: rhacc10k/{tree,pins,inputs}, cache, a188 and a185b2 run folders. Shipped sha256 table: out/SHA_SHIPPED_A191.json.

## Launch (dev box, coordinator)
1. `bash code/ship_a191.sh` (done; rerun is a no-op) -> `ZZ SHIP A191 OK 8 files`.
2. `bash code/drive_a191.sh` (default root run, job a191_run.cmd): preflight, launch, polls 120 s for A191.DONE / STOP.txt.
3. `bash code/pull_a191.sh` -> C:/Users/Admin/v8proof_a191/run: RESULT_A191.json (NAME, controls, present_E / present_I, bases.*.E / I with value, interval, permutation p95), CONTROL1_A191.json, SELFTEST_A191.json, DETECT_A191.json. Features stay on box 2 (about 100 MB).
Expected time ESTIMATED: self-test 1 min, dumps 4 x 2.5 min (rehearsal: 187 windows in 12 s per arm), planted blocks 3 min, E / I reads 20 to 40 min; total under 1 h (card: 2 h). D: free 4.25 GiB, job needs under 0.3 GiB, stops under 1.5.

## Results at build
Control 1 (rehearsal, 187 windows of 11 clips, CPU here vs GPU banked): max |plan - banked| 2.3e-5 / 3.8e-5 / 3.6e-5 / 6.1e-5 m for RH_s0 / RH_s1 / C0R1Bb_s0 / C0R0Bb_s0, tolerance 1e-3: PASS. Banked source: tick 0 of the T1-kin family dumps (RH: H_R0A_s0/s1, tau equals ol exactly; beside: AC_C0R1Bb_s0, AC_C0R0Bb_s0). No pure T0 dump of RH exists; the tick-0 state is the logged one.
Detection limit (REAL run, full 2,399 windows, F0 only, B 2,000, 40 permutations, out C:/Users/Admin/v8proof_a191/detect/DETECT_A191.json): **DETECTION_LIMIT_WMHEAD = 0.05** (0.02 found on RH_s0 LAT only, not on RH_s1; 0.05 found on LON both bases; 0.10 both families both bases). Oracle block R2 0.30 (control 3): found on LON and LAT, both bases.
Rehearsal of the whole chain (`ZZ A191 END OK`, root deleted afterwards): controls 2 and 3 read false on 11 clips, expected at that size; the card's E / I numbers and flags are hidden in the rehearsal output.

## GAPS
1. Time base: speed at knot k = |p_k - p_(k-2)| / 0.4 s for plan and logged path alike; lateral offset = ego-frame y at the knot. Plan features use the same functions at 1..6 s.
2. The tick is tick 0 of the banked T1-kin settings (held ages 0 / 0, causal speed bucket, dead-reckoned nav = logged at t0), not the T0 evaluator's cycled ages and logged bucket (that bucket is built from the future). Control 1 gates the two bases only; beside rows are reported.
3. Plan as action sequence: the executor of the T1-kin tool writes the plan as a pose track (Hermite knots, so it smooths): acceleration = forward speed difference (the cache's own spelling, MEASURED equal to 1e-7), yaw rate = measured at frame j; transition t0 uses the logged yaw rate. Logged future fed as a plan gives rms 0.07 to 0.16 m/s2 and 0.001 to 0.004 rad/s of difference (info only). L3: the last action held after 6 s.
4. The imagined rollout feeds the WM a placeholder for future frames (only the tick state and the actions are read by `HJEPAStack.encode`), so no frame after the tick exists in it.
5. Permutation: clips of one speed band (terciles of mean speed) cycled in a random order, window k takes the donor's window k mod n; PCA of the real block kept. "Found" for the detection limit = present on LON or LAT per base; for the oracle = both families, both bases (stricter). The real job repeats the planted read inside `--read`.
6. The first rehearsal output showed the 4 E / I `present` flags of 11 clips (no values) before the redaction was fixed; F0 R2 of the full data is in DETECT_A191.json (not a contrast).
7. No pytest on the model (dev box has no memory for it); the model-level no-future and act tests run in the job (`SELFTEST_A191.json`, control 4 reads it).
Deleted (literal paths): out/DELETIONS_A191_BUILD.log.
