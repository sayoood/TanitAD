# KIT8_LAUNCH: the T8 (speed_v1 on the deep bank) launch kit (CPU build, 2026-12-06)

Serves `next_recov/PREREG_SPEEDDB.md` (arms `T8_s0`, `T8_s1` = `T6_sK`'s argv + `--dagger-label speed_v1`, nothing else) and `BUILDCHECK_T8.md`. Folder: `F:/TanitAD-scratch/rollhist/deepbank/kit8/`. Nothing here trained, minted a real token, took the GPU lock, launched, committed or pushed. kit7, tree_recov, E:/Projects/TanitAD, launch_gate.py, `stack/tanitad/models/__init__.py`, v8f_t1_eval.py were not edited.

## What starts it (one command, after the go)
1. PI gives the GPU go (`PI_CARD_LONGITUDINAL.md`). The **MM alone** writes `kit8/records/PI_GO_T8.json` (no kit file writes it; a test pins that):
   `{"record":"PI_GO_T8","arms":["T8_s0","T8_s1"],"steps":3000,"granted_by":"PI","granted_utc":"YYYY-MM-DDTHH:MM:SSZ","written_by":"MM","scope":"<one line>"}` (exactly these keys; arms in this order; steps 3000).
2. `python F:/TanitAD-scratch/rollhist/deepbank/kit8/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/kit8/run_t8_chain.cmd`
   Log `C:/Users/Admin/deepbank/t8_chain.out`, status `t8_chain.rc`, step logs `deepbank/t8_logs/`, done markers `deepbank/done_t8/`, arm markers `C:/Users/Admin/lever3/runs/T8_sK/ARM_DONE`.
   Without a valid go record the chain prints `ZZ T8 CHAIN REFUSED ZZ`, returns 3, creates no folder and runs nothing. A relaunch skips finished steps; a stop prints `ZZ T8 CHAIN FAIL ZZ <step>`.

## What each file does
| file | job |
|---|---|
| `patch_t8.py` -> `dscale10k_check_t8.py` | derives the T8 checker from kit7's T7 checker by 13 asserted exact replacements (kit7 untouched). Kind `T8`: argv pins (`--dagger-label` exactly `[speed_v1]`, `--dagger-p` exactly `[0.1]`, NO `--dagger-label-cache` / `--dagger-mode` / `--dagger-base` / `--dagger-kin-tb`), the pair (T6 of the same seed, flag sets differ in `--dagger-label` and `--out` only), the bank (the T6 pair's path and sha256, bank.json hashes to it, ticks [1,2,3]), tree_recov with T7_TREE_PINS (same three code files), selfcheck (levers and record carry speed_v1, no cache, `n_eligible_after == n_eligible`, labels emitted, dagger_probe pass and `rl_label_rows_changed > 0`), and the C5 record. New required check `C-T8-PINS`. |
| `t8_c5.py` | C5 per tick. The trainer's own `--selfcheck-only` runs in process with a recorder around `DaggerSwap.apply` (kit3/db_kreach.py pattern): per tick, how many picked bank records carry a speed_v1 label (those are the rows `swap_rows` installs as `gt`/`s_h`). Bucket 1 = the selfcheck's own applies; bucket 2 = 200 further applies at p 1.0 on the last swapped batch (same code path, other step seeds). Writes `selfcheck/c5_t8.json` beside `selfcheck.json`, bound to it by sha256. |
| `t8_gpu_smoke.py` | kit7's smoke (peak memory, wall, lock released in a finally) with `t8_c5.py` as the driver. Status PASS needs the trainer's rc 0 AND `pass` true in the C5 record (else `C5_FAIL`). |
| `t8_argv.py` | renders and verifies the two argvs (from the BUILDCHECK step), 14 refused mutants per arm. `argv_T8_sK.json` are trial renders. |
| `t8_chk.py` | prep / mint / run for T8 (tree_recov, T8 checker, `COMMIT = TREE_RECOV@4097a89e+speed_v1_T8`; the pair is `runs/T6_sK/argv.json`). `run` refuses without a token that binds this argv, tree, trainer, data, checker, template and pair. |
| `t8_evidence.py` | evidence file: hyg / reach / clock inherited from the UE stage-A evidence; G-EVAL / G-CKPT / G-SUITE reused from kit7/records (decision below). |
| `t8_tree.py` | tree_recov == its source blob by blob, and its manifest sha equals the one the reused records name; writes `records/TREE_OK_T8.json`. |
| `t8_arm_run.py` | trains one arm only through a minted token, under the shared lock (`fastlock_run.py`); after rc 0 checks the run record (done, steps 3000, `dagger_label_replaced > 0`, `dagger_n > 0`, eligibility unchanged, label speed_v1, no cache block): a miss = rc 4, no ARM_DONE. |
| `run_t8_chain.py` / `.cmd` | the chain (steps in order: tree_identity, argv_render, argv_verify, test_t8_gate, t7_gate_on_t8_checker, t8_mutants, smoke_T8_s0/s1 (GPU + C5), dry_T8_s0/s1, mint_T8_s0/s1, train_T8_s0/s1, cleanup). The go record is read at start and again before the first GPU step and before each training. |
| `test_t8_gate.py`, `run_t8_mutants.py`, `test_t8_chain_dry.py`, `dry_mint_plumbing_t8.py` | tests (below). |
| `launch_wmi.py` | copy of kit7's detached launcher. |

## Decision: G-SUITE (and G-EVAL, G-CKPT) are reused, not re-run
Reason (MEASURED 2026-12-06): `kit7/records/{geval,gckpt,gsuite}_t7.json` each read pass and name tree manifest `27cfa68dd40b551a...`; the manifest of `C:/Users/Admin/deepbank/tree_recov` computed now by the checker's own `tree_manifest_sha` is the same value, and `t7_tree.check_recov` (blob by blob against the source) is part of the chain's first step. These three checks test the TREE (loader build, checkpoint round trip, the suite on both trees), not an argv, and T8 runs on the identical tree. `t8_evidence.py` refuses a record whose manifest differs from the disk tree, so any later edit of tree_recov forces a fresh run (kit7's t7_records.py / t7_suite.py) before a T8 token can exist. The records are read in place and never copied.

## What was tested, and how (all CPU, synthetic or read-only, CUDA_VISIBLE_DEVICES=-1)
| test | what | result (MEASURED, CPU, 2026-12-06) |
|---|---|---|
| `test_t8_gate.py` (whole file, 22 tests) | argv selftest and rendered files; checker registers T8 and requires `C-T8-PINS`; **T6 / T7 equivalence**: D3K, D9K, T6, T7 arms read the same required checks, argv problems (green and 6 mutants per arm) and pair problems under the T8 checker as under kit7's T7 checker; C-ARGV green + 12 mutants (T6 argv under the T8 name, label human / kin_v1 / recov_v1, cache flag, mode flag, dose 0.05 and 0.3, steps, other bank, out = T6's, second flag); pair green + 7 mutants; pins green + mutants (argv, bank, tree_db, tree under another name, bank under another path with arm and pair agreeing, 14 selfcheck edits incl. eligibility widened / narrowed, cache set, probe fail, label never reaches batch, 0 labels); C5 mutants (absent, 0 replaced at each of ticks 1, 2, 3, no tick-3 entry, wrong selfcheck sha / arm / label / schema, inconsistent sums, 0 probe steps, a record whose own `pass` is true but counts read 0); the REAL `t8_c5.main` end to end with a fake trainer driving the REAL `DaggerSwap.apply` on a tiny bank (labels on ticks 1, 2, 3 -> pass; labels on ticks 1, 2 only -> tick-3 replaced rows exactly 0, draws > 0, refused by the checker; human bank -> 0 replaced); token binding; run-record check; evidence reuse (green on the real records, refused for an absent or foreign-tree record); go-record validation (10 mutants); chain plan; patcher reproduces the checker byte for byte | 22 passed in 41 s |
| `run_t8_mutants.py` | 14 mutants of the T8 checker, one pin deleted each; the whole file against each | control green (22 passed); **14 of 14 RED** (`MUTANTS_RESULT_T8.txt`). A first run read M11 (bank pin) GREEN because the bank-hash clause also refused the test input; the isolating test was added and all 14 read RED |
| `kit7/test_t7_gate.py` against the T8 checker (`T7_CHECKER_PATH`) | T7 behaviour of the derived checker, as kit7 tested it | 16 passed in 85 s (`T7GATE_ON_T8_CHECKER.txt`) |
| `dry_mint_plumbing_t8.py green` | the checker's real `mint` path on the rendered T8 argv, the real reused G-EVAL / G-CKPT / G-SUITE evidence, a synthetic speed_v1 selfcheck and C5 record | 22 required checks, only C-MD5 and C-MERGE fail (no merge record, by design), `C-T8-PINS` true: PASS (`DRY_PLUMBING_T8_GREEN.txt`) |
| `dry_mint_plumbing_t8.py mutants` | T6 argv under the T8 name; tree_db as root; cache flag; eligibility widened; C5 with 0 rows at tick 3; no C5 record; C5 bound to another selfcheck | each mint refused (rc 1) naming C-ARGV and / or C-T8-PINS: PASS (`DRY_PLUMBING_T8_MUTANTS.txt`) |
| `test_t8_chain_dry.py` | the chain with every step a recorder: refuses without the go record (in process, and the real chain as a subprocess: rc 3, no folder created), runs `plan()` in order, no cache step, GPU steps only smoke and train and only through `fastlock_run.py`, stops at the first failure, re-reads the go record before the GPU steps, `dry_ok` and smoke / C5 acceptance on synthetic records | PASS; 6 chain mutants (go check removed, go not re-read, cache step added, dry_ok freshness removed, smoke not reading C5, GPU step without the lock wrapper) **6 of 6 RED**, control green (`CHAIN_DRY_RESULT_T8.txt`) |
| `t8_tree.py` | tree_recov vs its source, manifest vs the reused records | OK: 3,426 files equal, manifest `27cfa68d...` equals the three records' (`records/TREE_OK_T8.json`) |

Not run here (needs the go): the real C5 on the arm's real argv (GPU, shared lock), the real mint, training. The tests use the real argv, bank manifest, tree and records; the selfcheck, the C5 record and the trainer inside the recorder test are synthetic.


## What remains for the go (blockers and what unblocks each)
1. PI GPU go and the MM's go record (above). Unblocks everything below.
2. Real C5 and the real GPU smoke (batch 64, tree_recov, shared lock): only after the go; the chain does it and refuses the mint if any tick reads 0 replaced rows.
3. Real mint needs `merged/merge_record.json` and a memory gate of 10 GiB commit (as T7). Dry mint runs first and must pass everything except C-MERGE / C-MD5.
4. The token is minted by the chain (never by hand) and is bound to the exact argv; a changed argv needs a new mint.
5. Training: 2 x about 17 to 24 min (ESTIMATED from T6/T7), outputs about 84 MB per arm (MEASURED for T6/T7), C: had 4.7 GB free at the check.
6. Per-tick counts come from the pre-launch recorder on the arm's exact argv; the trainer's `summary.json` carries only the totals (`dagger_label_replaced`), so the post-train record check can only enforce the total > 0.

## Read side after training (listed, NOT built; a fresh agent from a handoff, CPU)
Pattern of `next_recov/statepart3/run_statepart3.py` (memory-gated by `read7/r7_gate.py`):
* 4 CPU rollouts: fresh `RR50E1` and aged `RR50E1P30` for T8_s0 and T8_s1 (`s3_roll.py ARM AGE`; reader TK16, qmap q50, grid_p30, readout causal_g, replan 10, deadreckon nav, T6's executor of record), ~8 to 13 min each (ESTIMATED).
* 2 CPU replays of the aged runs (`next_recov/offset_replay.py` -> `replay/REC_T8_sK.npz`), ~15 min each (ESTIMATED); controls C3 (Pearson >= 0.99, median |d| <= 0.01 m).
* Own-pose cells by `statepart2.py`, floor and reach by `statepart4.py` (unchanged).
* The read per PREREG_SPEEDDB: `D_T8` (paired by seed and window, episode-cluster bootstrap B 2000, rng seed 0), names SPEEDDB-LOWERS / NO-EFFECT / RAISES / UNRESOLVED / BLOCKED, the route read (v_own, v_cam, v_scene regression), C1 (reproduces H-ST-STATEPART-2's T6 S_along), C2 (both T8 checkpoints load strict into the reader build), C3, C4 (<= 2 % windows excluded), the four families beside (`s3_engine.py` form).
* Needs a read script that takes T8 as the arm kind (statepart3's reader names RH/RL/RK/RA): a small port, not written here.

## Own temp
Pytest basetemps and trial scratch were under `C:/Users/Admin/t8kit_tmp`; deleted at the end, each path and size is in `deepbank/DELETIONS.log`. The chain deletes its own `deepbank/t8_test_bt*`, `t8_mut_tmp` at the end (literal paths, logged).
