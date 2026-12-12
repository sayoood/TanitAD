# HANDOFF: B-s at W 4.0 read (next_recov/bs4r), 2026-12-13

State: built, tested, mutated, port-checked. The read driver is NOT started (the Master Mind launches it once the two BS4 arms finish).
Prereg: `next_recov/l2/PREREG_L2_BS4.md` (sha256 56b77cac...), implemented as written; nothing in it was changed.

Launch (one command):
`C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I F:/TanitAD-scratch/rollhist/deepbank/kit10/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r/run_bs4_read.cmd`
Output append-only `run_bs4_read.out`, rc `run_bs4_read.rc`, records `BS4_SEQ.json`, `BS4.done`, results `RESULT_BS4.json`, `BESIDE_FAMILIES.json`, `HEADFIT_<arm>.json`.

Sequence: P0 (three files: PREREG_L2_BS4, PREREG_L2_BS, PREREG_L2_BS_AM1, each vs its own .sha256 and frozen value) -> argv diff -> C1 (T9r manifest + D_T9r 4-dp reproduction, `C1_BS4.json`) ->
WAIT (poll 60 s, cap 72 h) for `runs/BS4_s{0,1}/ARM_DONE`, both `train/ckpt_last.pt` and `C:/Users/Admin/deepbank/bs4_chain.rc` = `RC 0` -> argv diff -> 4 BS4 rollouts -> 2 replays ->
2 dvhat -> headfit on BS_s0, BS_s1 (skipped, files exist) and BS4_s0, BS4_s1 -> B-s block check (`BS_BLOCK_CHECK.json`) -> engine (BS4 - T9r always; BS4 - BS only on EQUAL) -> read -> blind (only after S-LOWERS).
T9r, T6, BHD, L2B are read in place. The B-s files (`next_recov/bsr`) are read in place and never written. A relaunch skips every finished step.

New in this read (all beside, none decides the name): BS4 - BS along excess and cross-track; BS4 - BS four families aged and fresh (floor = T9r spread, as for BS4 - T9r); the fresh guard on the BS pair; the head fit on training rows.
Gate: a beside read of the B-s files runs only when `mm_bs/bs_block_manifest.py check` printed EQUAL (recorded in `BS_BLOCK_CHECK.json`; it printed EQUAL on 2026-12-13, see PORT_CHECK / reads); a failure is recorded and never blocks the name.
Trap fix: the driver classifies a failed rollout from the bytes its own attempt appended to the log (`log_size` before, `log_since` after), never from the whole appended file.

Head fit (`headfit.py ARM`): ~8 to 10 min per arm on CPU (the trainer labels 1.9 M bank records first), ~7 GB commit. Takes the trainer's own `--selfcheck-only` state in process, stops at the along_head_probe call, then
`dag.apply(batch, 2,000,000 + i, p=1.0)` with `T.along_sup_labels`, the checkpoint loaded strictly, eval mode, no grad, >= 1,000 swapped rows. BS and BS4 of one seed use the same step seeds: compare with
`python -I headfit.py --compare` (writes HEADFIT_PAIRS.json, rc 0 only when rows_sha256 and n are equal). Caveat: all rows come from the ONE 64-window probe batch (45 to 52 base windows have a bank record).

Aged-window head fit: NOT COMPUTED. dvhat_replay.py stores 36 batched calls (30 values each, pre-roll and rollout ticks mixed) without a window key; `_along_shift(h)` receives h only. Keying needs a change to the sha-pinned shared offset_replay.py path.

Results (MEASURED here): pytest 80 passed; PORT_CHECK_BS.json: the new code on the B-s files reproduces RESULT_BS.json D_S -0.363429476373526, CI, per-seed values and r exactly (max abs diff 0.0); mutants see `MUTANTS_RESULT_BS4.txt`.
Head fit on the B-s checkpoints (W 1.0, training rows): see `HEADFIT_BS_s0.json`, `HEADFIT_BS_s1.json`.
UNVERIFIED: the real BS4 argv.json, asup_bs.json and train logs do not exist yet; C2/C3 at W 4.0 were tested on synthetic records and on the B-s / B-hd real files (must fail: tests pass).
Own temp: `C:/Users/Admin/deepbank/bs4r_bt` (pytest basetemps, headfit scratch); delete by literal path after the final run, log in DELETIONS.log.
Build scripts (counted port and hand edits): `build/`.

## Mutants (state at hand-off)
First pass (runner without failing-test names): M01..M59 all RED, the longest 114 s (no memory-wait failure; a wait fails only after 1200 s), file `MUTANTS_RESULT_BS4_firstpass_M01_M59.txt`.
That pass stalled on M60 because other jobs held the commit memory (free 1.7 to 3.7 GB, gate 6.5 GB); the runner was stopped by me (my own PIDs) and patched: `-rf`, failing test names recorded, a memory-wait failure counts as MEMFAIL (not RED).
Second pass of all 92 mutants (66 inherited + 26 new for BS4) is RUNNING DETACHED (`run_mutants.cmd`, output `mutants_run.out`, rc `mutants_run.rc`, result `MUTANTS_RESULT_BS4.txt`); its green run waits for free commit >= 6.5 GB.
M60..M92 (incl. all 26 new ones) have NOT yet been run: UNVERIFIED until that file ends with `ALL RED ... 92 of 92`. Rerun a subset: `python -I run_bs4_read_mutants.py M70_arm_weight_is_the_old_one ...` (BS4_NR=next_recov).
