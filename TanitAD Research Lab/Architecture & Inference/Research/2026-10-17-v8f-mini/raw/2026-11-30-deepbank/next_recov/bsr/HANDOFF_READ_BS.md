# HANDOFF: B-s read port (next_recov/bsr), 2026-12-10

State: built, tested, mutated. The read driver is NOT started (the MM launches it).

Launch (one command):
`C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I F:/TanitAD-scratch/rollhist/deepbank/kit10/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsr/run_bs_read.cmd`
(output append-only `run_bs_read.out`, rc `run_bs_read.rc`, records `BS_SEQ.json`, `BS.done`, results `RESULT_BS.json`, `BESIDE_FAMILIES.json`.)

Sequence: P0 (prereg AND AM1, each vs its own .sha256 and frozen value) -> argv diff -> C1 (manifest subprocess + D_T9r 4-dp reproduction; `C1_BS.json`)
-> WAIT for runs/BS_s{0,1}/ARM_DONE + ckpt + `C:/Users/Admin/deepbank/bs_chain.rc` = `RC 0` (poll 60 s, cap 72 h) -> 4 BS rollouts -> 2 replays -> 2 dvhat -> engine -> read -> blind (only after S-LOWERS).
T9r is reused in place (bhd/out/t1, bhd/replay); the driver has no T9r roll/replay step. F: floor 2 GiB (STOP_F_DISK_LOW).

Results (MEASURED here): pytest 62 passed; port check BHD vs T9r reproduces RESULT_BHD D_HD with max abs diff 0.0 (`PORT_CHECK_BHD.json`);
real C1 (`C1_BS.json`): manifest EQUAL, per-seed diff 0.0, pooled diff 0.0; mutants see `MUTANTS_RESULT_BS.txt`.
UNVERIFIED: the real asup_bs.json / BS train_log do not exist yet; C2/C3 along_sup rules were tested on synthetic records built from kit12 source (bs_asup.py, dscale10k_check_bs.py, bs_arm_run.py)
and on BHD's real files (must FAIL: tests pass).
Tree_bs manifest: this code never names it; AM1 (b9ea2046...) is pinned in P0 and the P0 test.
Own temp: C:/Users/Admin/deepbank/bsr_bt (delete after final run), logged in DELETIONS.log.
