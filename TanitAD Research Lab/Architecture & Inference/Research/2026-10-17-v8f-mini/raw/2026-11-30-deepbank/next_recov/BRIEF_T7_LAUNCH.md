# Brief: build, dry-check and launch the T7 (recov_v1) training chain on the dev box

You are a TanitAD build agent for the Master Mind (MM). First read `Project Steering/AGENT_OPERATING_STANDARD.md` from the mirror tip:
`git -C C:/Users/Admin/tanitad-push show $(git -C C:/Users/Admin/tanitad-push ls-remote origin agent/arch-inf-20260803 | cut -f1):"Project Steering/AGENT_OPERATING_STANDARD.md"`.

## Authority
PI go, first-hand, 2026-12-03 ~19:40Z: "Go". It covers the recov_v1 label caches s0/s1 (CPU), the gate pins, G-SUITE on tree_recov, the mint, and training T7_s0 + T7_s1 for 3,000 steps on the dev box. It does NOT cover a third seed, another step count, bank or label version, or a tier change.

## Rules
* Stage nothing, commit nothing, push nothing; the MM lands.
* Never edit: `launch_gate.py`, `stack/tanitad/models/__init__.py`, anything under `E:/Projects/TanitAD/stack`, the sha-pinned `v8f_t1_eval.py`, and any file in `deepbank/kit`, `kit2`, `kit3`, `read`, `next_recov/*.md`, `../lever3/`, `../recov/tree_recov/`. Copy and port into `deepbank/kit7/` instead.
* GPU only inside the chain, only through the shared lock `C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock` (lever 3's `l3_gpulock.py` via `kit3/fastlock_run.py`, poll 0.05 s). Never force, delete or edit the lock. Never touch another session's process or file.
* The box is shared and its commit limit is tight (4.3 GB free at 19:50Z). Every heavy step, including your own test runs, waits for free commit (two readings 60 s apart) and retries on a host MemoryError, as `kit3/run_t6_train_chain.py` does.
* No secrets; never write IPs, ports or pod ids. Never name a file `*token.json` (use `*gatetok.json`).
* Delete only your own temp, by literal absolute path, and log each deletion (path, size) in `deepbank/DELETIONS.log`. Never delete anything in the session scratchpad `C:/Users/Admin/AppData/Local/Temp/claude/`.
* Memory notes worth reading first (`C:/Users/Admin/.claude/projects/E--Projects-TanitAD/memory/`): devbox-commit-limit-oom, dump-memgate-stalls-on-commit, pin-edit-moves-profile-fingerprints, token-json-filename-secret-scan, token-mint-tests-need-shipped-tree, new-test-whole-file-not-k, git-repo-tests-fail-on-f-drive, windows-empty-cuda-visible-devices, devbox-python3-is-store-stub, wmi-launch-needs-no-window-flag, devbox-drive-letter-and-detached-jobs, pod-launch-dry-mint, refe-test-temp-leak, pinned-run-c-temp-enospc, bash-tool-heredoc-not-literal, gitbash-crlf-traps, python-subprocess-bash-is-wsl, devbox-gpu-shared-lock, elapsed-s-resets-per-launch.

## Read first
* The card `deepbank/next_recov/PREREG_RECOV_V1.md` and `PREREG_RECOV_V1_AM1.md` (they bind).
* `deepbank/recov_kit/BUILD_NOTE.md` and `DRAFT_GDVB_recov_v1.md` (the gate pins to implement).
* `deepbank/HANDOFF_DB.md`, the 2026-12-02 sections: how T6 was rendered, smoke-tested, minted and trained, and every failure on the way (lock gaps, a deleted merge input, masked OOMs).
* `kit2/` (db_argv.py, db_chk.py, db_arm_run.py, dscale10k_check_db.py, test_db_gate.py) and `kit3/` (run_t6_prelaunch.py, run_t6_train_chain.py, fastlock_run.py, launch_wmi.py). T7 is a port of this, with T6 as its pair.
* The tree: `F:/TanitAD-scratch/rollhist/recov/tree_recov/` (tree_db + the 20 files of 4097a89e + the 5 edited files in `recov_kit/tree_files/`).

## The arm (MM design; flag it if the source contradicts it)
* `T7_sK` = T6_sK's argv of record (`C:/Users/Admin/lever3/runs/T6_sK/argv.json`) plus `--dagger-label recov_v1 --dagger-label-cache C:/Users/Admin/deepbank/recov_cache/sK_recov_v1.npz`, with `--out` under `runs/T7_sK`. Run on tree_recov. Same banks (`C:/Users/Admin/deepbank/bank/sK`), dose `--dagger-p 0.1`, steps 3,000, seed, init.
* The only allowed differences from T6's argv: `--out`, `--dagger-label`, `--dagger-label-cache`.

## Priority order (bank each part as soon as it is done)
1. **Label caches (start these first; they are the long pole).** `kit7/t7_cache.py sK` writes the cache through tree_recov's trainer load path (`load_dagger_bank`: labeller + `write_label_cache`) with T7_sK's argv, on CPU (CUDA hidden with `-1`), never in the GPU lock. Record the sha256, n_eligible before and after, labels per tick, kept fraction per tick and refusal reasons in `kit7/CACHE_sK.json`. Then load a second time and require the "read ... the labeller did not run" path with the same sha256. The build note measured 5.3 ms/record as an upper bound, about 3,088 s for shard 0. Measure the memory need on a small run first. Launch both seeds detached (in parallel if free commit allows, else in sequence) as soon as `t7_cache.py` is tested.
2. **Checker kind T7**: `kit7/dscale10k_check_t7.py`, a copy of kit2's checker with kind T7. It carries the DRAFT_GDVB pins: label = recov_v1 present and exact; dose 0.1; the T6 bank and its manifest sha; the cache file's sha256 = `levers.dagger.dagger_label_cache_sha256`; only the three allowed argv differences against T6_sK; the trainer and tree = tree_recov's. Pair T7_sK to T6_sK. Plus `t7_argv.py`, `t7_chk.py` and `t7_arm_run.py`, ported from db_argv, db_chk and db_arm_run.
   * After training, `t7_arm_run.py` checks the run record: `dagger_label_replaced > 0`, and eligibility widened (`n_eligible_after > n_eligible`). A miss is a FAIL, never a pass.
3. **Pod-side records for tree_recov.** T6's G-SUITE, G-EVAL and G-CKPT came from the pod's records of 97fe0a56, valid because tree_db was blob-identical (see `lever3/kit/l3_chk.py` line 5 and `lever3/kit/inputs/records`). tree_recov is a new tree, so do not reuse them. Find the command that produced each, and produce each again on tree_recov on the dev box: G-SUITE = the same suite, clean tree, 0 regressions against 97fe0a56's record (basetemp on C:, memory-gated). If one cannot be produced honestly, stop at that item and name the blocker. Never write a record by hand.
4. **Tests**: `kit7/test_t7_gate.py`, run as a whole file. Each mutant must be refused:
   * T6's argv under the T7 name (label defaults to human);
   * a cache whose sha differs;
   * a second changed flag;
   * a dose other than 0.1;
   * tree_db's trainer under the T7 name;
   * a missing cache.
   After the pin edit, also re-run `kit2/test_db_gate.py` on its own copy (the pin edit can move profile fingerprints).
5. **Chain** `kit7/run_t7_chain.py` + `.cmd` + a launcher (pattern: kit3). It waits for both CACHE_sK done. Then G-SUITE / G-EVAL / G-CKPT (if not already done). Then the prelaunch:
   * a GPU selfcheck smoke per T7 arm (`--selfcheck-only`, via fastlock);
   * the card's build check: tree_recov under T6's argv (label human) matches T6's selfcheck (`C:/Users/Admin/lever3/runs/T6_sK/selfcheck` or the T6 smoke record) field by field.
   Then a DRY mint, then mint T7_s0 and T7_s1 (memgate 10 GiB, OOM retry with the traceback-chain detector). Then train T7_s0, then T7_s1 (memgate 8 GiB, fastlock 0.05 s). Then the post-train record checks. Done files go in `C:/Users/Admin/deepbank/done_t7/`, logs in `C:/Users/Admin/deepbank/t7_chain.out`, status in `t7_chain.rc`. `ARM_DONE` goes at `C:/Users/Admin/lever3/runs/T7_sK/ARM_DONE` (a separate read agent's driver waits on it).
6. **Launch** the chain detached (WMI, CREATE_NO_WINDOW). Confirm it is alive (process plus first log lines), then write `kit7/HANDOFF_T7.md` (2k tokens at most: state, paths, PIDs, exact next step, and how to re-launch) and END. Do not wait for the caches or the training.

## Hand-back
At most 300 words:
* what was built and tested (pass counts, which mutants went RED);
* what was launched (PIDs, status files);
* each blocker by name;
* a deliverable manifest: every file and where it lives.
