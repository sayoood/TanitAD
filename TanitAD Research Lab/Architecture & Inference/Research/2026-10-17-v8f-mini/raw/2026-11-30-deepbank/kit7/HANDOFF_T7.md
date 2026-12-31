# HANDOFF_T7 (recov_v1 / T7 chain), written 2026-12-03 ~20:50Z by the T7 launch agent

## State
* PI go 2026-12-03 ~19:40Z covers: caches s0/s1, gate pins, G-SUITE on tree_recov, mint, T7_s0 + T7_s1 (3,000 steps, dev box). Not a third seed / other steps / bank / label version / tier.
* Built + tested (kit7/): `t7_argv.py` (T7_sK = T6_sK argv + `--dagger-label recov_v1 --dagger-label-cache C:/Users/Admin/deepbank/recov_cache/sK_recov_v1.npz`, `--out` runs/T7_sK/train; selftest 26 checks PASS; rendered to `C:/Users/Admin/lever3/runs/T7_sK/argv.json`, verify PASS),
  `patch_t7.py` -> `dscale10k_check_t7.py` (14 replacements on kit2's T6 checker: kind T7, pair T7<->T6, check C-T7-PINS, cache = bound data file), `t7_chk.py`, `t7_evidence.py`, `t7_arm_run.py` (+ post-train run-record check, FAIL = rc 4, no ARM_DONE),
  `t7_gpu_smoke.py`, `t7_buildcheck.py`, `t7_cache.py`, `t7_records.py` (G-EVAL, G-CKPT), `t7_suite.py` (G-SUITE), `t7_tree.py`, `run_t7_chain.py/.cmd`, `run_t7_mutants.py`, `dry_mint_plumbing.py`.
* Tests: `test_t7_gate.py` 15 passed (whole file). Dry plumbing of the real mint path on synthetic evidence: green = only C-MD5/C-MERGE fail; 4 mutants refused (`DRY_PLUMBING_*.txt`). Checker mutants (8) + `test_db_gate_copy.py` run INSIDE the chain (steps `test_db_gate_copy`, `t7_mutants`).
* Records done: G-EVAL (`records/eval.json` PASS, 3 regression arms RED), G-CKPT ckptproc (PASS). Pending in chain: resume smoke (CPU), G-SUITE (both trees file by file, base = tree_base97 = tree_db copy = 97fe0a56 + DEEPBANK ticks patch of `v8f_dagger_bank.py`).
* Trees (C:/Users/Admin/deepbank/): `tree_recov` (blob-equal to F: tree_recov, check `kit7/TREE_OK.json`), `tree_base97` (own temp; delete after G-SUITE compare, log it).
* Caches: `t7_cache.py sK` write then re-read (fresh process), record `kit7/CACHE_sK.json`, done file `done_t7/cache_sK.done`. s0 launched 20:43Z (its first two attempts died on a host MemoryError in build_data: the shared box sits at its commit limit). s1 started 20:46Z (delayed launcher, memory-gated). Labeller upper bound ~3.4 h per seed.

## Running (PIDs at 20:50Z)
* chain: cmd 2796 -> python 80692 (`run_t7_chain.py`), log `C:/Users/Admin/deepbank/t7_chain.out`, status `t7_chain.rc`, step logs `C:/Users/Admin/deepbank/t7_logs/`, done files `done_t7/`. It first waits until both cache children are 10 min old, then runs records + suite beside the caches; then waits for both cache.done; argv verify; GPU smokes (T7 selfcheck + build check on T6 argv), field compare; dry mint; mint; train T7_s0 then T7_s1 (lock via kit3/fastlock_run.py, poll 0.05 s). ARM_DONE at C:/Users/Admin/lever3/runs/T7_sK/ARM_DONE.
* caches: cmd 79688 (s0), cmd 76016 (s1); logs `C:/Users/Admin/deepbank/t7_cache_sK.out`, `t7_cache_work/sK.log`.

## Next step / re-launch
* Watch `t7_chain.out`. A chain stop prints `ZZ T7 CHAIN FAIL ZZ <step>`: fix, then relaunch `python kit7/launch_wmi.py kit7/run_t7_chain.cmd` (finished steps are skipped). A cache job relaunch: `python kit3/launch_wmi.py kit7/run_t7_cache_sK.cmd` (s1's cmd has a 20-min ping delay; edit it out if needed).
* Do NOT edit launch_gate.py, trees, kits of other agents, the lock. Never write a token or record by hand.
* Deletions to do after the chain: `C:/Users/Admin/deepbank/tree_base97`, `t7_suite`, `t7_suite_tmp`, `t7_cache_work` (small), after G-SUITE record is banked (log each in `deepbank/DELETIONS.log`). The caches and `kit7/records/` stay (bank them with the kit).
* Evidence classes: hyg/reach/clock INHERITED from UE stage-A evidence (model/loss/clock code blob-identical in tree_recov); G-EVAL, G-CKPT, G-SUITE, G-DAGGER (selfcheck of the T7 argv) FRESH on tree_recov.
* Known limits: the resume smoke runs without a bank (a bank needs all clips); the build check compares floats at rel 1e-6 and reports non-bit-equal ones.
* The label caches are the long pole (CPU); training only after: caches -> G-SUITE -> smokes -> dry mint -> mint. Read (separate agent) waits on ARM_DONE.
