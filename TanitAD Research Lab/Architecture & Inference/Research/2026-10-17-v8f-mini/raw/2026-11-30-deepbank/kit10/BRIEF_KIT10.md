# BRIEF: kit10, the L2B launch kit (MM, 2026-12-08)

## Operating rules (binding)

1. STAGE, NEVER PUSH. `git add` every deliverable into the working tree when you finish.
   Do NOT `git commit`, do NOT `git push`, do NOT switch branches. Never leave work that
   took real effort living ONLY on a pod or ONLY in a worktree — copy it into the repo and
   stage it. If you believe something should not be staged, say why in your report.

2. END WITH A DELIVERABLE MANIFEST — a table of every artifact you produced and WHERE it
   lives: `repo:<path>` / `<pod>:<path>` / `worktree:<name>`. Mark anything that exists in
   only ONE place. This table is not optional.

3. ESCALATE INTEGRATION. If your work needs merging, wiring in, or a decision, say so in
   your report's headline. Do NOT write "please merge this" into a README — that has been
   missed for 10 days before.

4. QUOTE ONLY PRIMARY SOURCES. Model facts come from `Project Steering/MODEL_REGISTRY.md`
   or raw eval JSON — never from a summary, changelog, or weekly report. If a doc conflicts
   with the registry, the registry wins; report the conflict.

5. FAIL LOUD, REPORT HONESTLY. If something is uncertain, mark it UNVERIFIED rather than
   guessing. A flagged gap is far better than a confident wrong answer. If you could not do
   part of the task, say so plainly — do not quietly narrow the scope.

6. TOKEN BUDGET. Never wait on a long job while alive: a job > ~4 min is launched detached, you write
   a <= 2k-token HANDOFF and end. Stay small: grep/head/tail, never read a whole large file. Poll with
   scripts, not turns. Hand-back <= 300 words + file paths.

**Rule 1 for THIS package:** the deep-bank kits live on F: only, exactly as kit7/kit8/kit9 do; the MM banks them with its own
lander. So: do NOT `git add` (the E: tree lags the tip and must not be staged into), do not commit, do not push. Every file you
write goes under `F:/TanitAD-scratch/rollhist/deepbank/kit10/` (records under `kit10/records/`), or the C: run/scratch paths named
below. Your manifest lists them.

## Goal
Build the launch kit for arms `L2B_s0`, `L2B_s1` of `next_recov/l2/PREREG_L2_B.md` (FROZEN, sha256 6244b05c...; read it first, it
binds). Port of `kit9/` (the T9 kit, run end to end 2026-12-06; read `kit9/KIT9_LAUNCH.md` first). kit9 is the template; every
change from it is driven by the prereg. Nothing trains, mints a real token, takes the GPU lock or writes the go record.

## What already exists (MM, do not edit)
* `F:/TanitAD-scratch/rollhist/deepbank/tree_l2b` = `C:/Users/Admin/deepbank/tree_recov` + `kit10/patch_l2b.py` (3 files differ:
  `stack/tanitad/models/v8f_mini.py`, `stack/scripts/v8f_mini_train.py`, new `stack/tests/test_v8f_along_head.py`).
  `python -I kit10/patch_l2b.py --check C:/Users/Admin/deepbank/tree_recov F:/TanitAD-scratch/rollhist/deepbank/tree_l2b` PASS.
  The new flag is `--along-head {off,on}`; the trainer's selfcheck writes `levers.along_head == "on"`, `levers.along_zero_init`, and
  `along_head_probe` (keys: pass, zero_init, identity_max_abs, bias_x_err, bias_x_at_6s, bias_y_max_abs, bias_p10_max_abs,
  loss_grad_last_layer, control_y_head_grad, x_head_grad, control_prior_grad); summary.json carries `along_head: "on"`.
* `kit10/test_v8f_along_head.py` (13 passed, CPU).

## Deliverables, in priority order (a killed agent still yields value)
1. **G-SUITE first, because it is long.** Port `kit7/t7_suite.py` to `kit10/l2b_suite.py`: new = tree_l2b, base = a fresh copy of
   tree_recov AT `F:/TanitAD-scratch/rollhist/deepbank/tree_recov_f` (copy it, verify blob-for-blob equal to
   `C:/Users/Admin/deepbank/tree_recov`, record it), so both trees sit on F: and a drive difference cannot read as a regression.
   OUT `F:/TanitAD-scratch/rollhist/deepbank/l2b_suite` (junit + rc). basetemp AND TMP/TEMP for every file on F:
   (`F:/TanitAD-scratch/rollhist/deepbank/l2b_suite_tmp/<tree>/<file>`, deleted after each file, logged) for BOTH trees, never on C:.
   MEASURED today: C: has ~2.3 GB free, and six v8f test files wrote 2.2 GB of basetemp and filled C: to 35 MB, which turned 51
   tests into `ios_base::badbit` write errors. Keeping both trees and both temps on F: makes the two sides comparable (a git-fixture
   test that fails on F: fails on both). Check F: free >= 15 GB before each file and wait otherwise. Launch it DETACHED with `kit9/launch_wmi.py` (copy it to
   kit10) and a `.cmd` that redirects `< NUL`, then go on. Record `kit10/records/gsuite_l2b.json` comes ONLY from `compare` (never by
   hand); 0 regressions required, the deliberate-regression arm must read RED. Note t7's G-SUITE record shows 450 tests fail on both
   trees on this OS; that is the base behaviour, not a regression.
2. **Tree identity:** `kit10/l2b_tree.py` -> `records/TREE_OK_L2B.json`: patch_l2b.py --check PASS; tree_l2b equals tree_recov blob
   by blob except exactly the 3 files; the tree manifest sha256 (same function kit9's t9_tree.py uses).
3. **G-EVAL and G-CKPT on tree_l2b** (the tree changed, so kit7's records do not carry over): port kit7's records script (find what
   produced `kit7/records/geval_t7.json` and `gckpt_t7.json`; grep `t7_records.py`) to tree_l2b with the L2B argv (along head on).
   Records `records/geval_l2b.json`, `records/gckpt_l2b.json`, each naming tree_l2b's manifest. CPU only.
4. **Argv:** `kit10/l2b_argv.py`: renders `C:/Users/Admin/lever3/runs/L2B_sK/argv.json` from `runs/T6_sK/argv.json` with EXACTLY two
   changes: `--out` -> `C:/Users/Admin/lever3/runs/L2B_sK/train`, and `--along-head on` appended at the end. Verify refuses any other
   diff (selftest with mutants: T6 argv under the L2B name, head off, head value other than on, dropped/extra/duplicated flags, out =
   T6's, dagger p changed, a --dagger-label added, bank or seed changed). `render --out-dir` trial render that leaves runs/ alone.
5. **Checker:** `kit10/patch_checker_l2b.py` derives `kit10/dscale10k_check_l2b.py` from `kit9/dscale10k_check_t9.py` (read only) by
   asserted exact replacements. Kind `L2B`: the pair is T6_sK's argv of record; pins: tree_l2b and its code-file shas (the 3 files),
   T6's bank (path and sha256), ticks [1,2,3], `--dagger-p 0.1`, NO `--dagger-label`, `--along-head on`; required check `C-L2B-PINS`;
   the selfcheck must read declared_vs_built PASS, levers.along_head == "on", along_zero_init true, and along_head_probe pass with
   identity_max_abs == 0.0, bias_x_err <= 1e-4, loss_grad_last_layer > 0, control_y_head_grad == 0.0, control_prior_grad == 0.0
   (recomputed from the numbers, never from the record's own pass); no C5 record. T6/T7/T8/T9 behaviour unchanged: run kit7's,
   kit8's and kit9's gate tests against the new checker (env T7_CHECKER_PATH / T8_CHECKER_PATH / T9_CHECKER_PATH, see how kit9 did it).
6. **Arm runner:** `kit10/l2b_arm_run.py` from `kit9/t9_arm_run.py`: refuses without the token; trains; then the run-record check
   (summary along_head "on" and done; PREREG C3: the checkpoint's `along_head.2.weight` is non-zero AND every `along_head.*`
   parameter has optimiser state in the checkpoint; the share rule of T9 is removed). ARM_DONE only if it passes.
7. **Chain:** `kit10/run_l2b_chain.py` + `.cmd` from kit9's: go record `kit10/records/PI_GO_L2B.json` (keys as kit9's, arms
   ["L2B_s0","L2B_s1"], steps 3000), written by the MM ONLY (a test pins that no kit file writes it); steps: tree identity, argv
   render/verify, the kit tests, mutants, wait for / verify the G-SUITE, G-EVAL, G-CKPT records (refuse if any is missing or names
   another manifest), smoke_L2B_sK (GPU through `kit3/fastlock_run.py`, the trainer's `--selfcheck-only` on the L2B argv with the
   tree_l2b PYTHONPATH; PASS needs rc 0 and the along_head_probe numbers above = PREREG C2), dry mint, real mint, train, cleanup.
   Memory gates and retries as kit9's. Logs `C:/Users/Admin/deepbank/l2b_chain.out`, rc `l2b_chain.rc`, markers `done_l2b/`.
   Without a valid go record: `ZZ L2B CHAIN REFUSED ZZ`, rc 3, creates nothing.
8. **Tests and mutants:** `test_l2b_gate.py` (whole file), `run_l2b_mutants.py` (each mutant RED: e.g. the C-L2B-PINS requirement
   removed, along_head pin removed, probe identity bar loosened, control bars loosened, C3 check removed from the arm runner, pair
   dispatch removed, head off accepted), `test_l2b_chain_dry.py`, `dry_mint_plumbing_l2b.py` green + mutants. Results files as kit9's.
9. `kit10/KIT10_LAUNCH.md` (as KIT9_LAUNCH.md: what starts it, the chain table, files, tests with MEASURED results, what remains)
   and `kit10/MANIFEST_L2BKIT.txt`.

## Do not
* Edit tree_recov, tree_l2b, kit7/8/9, next_recov/dose, `E:/Projects/TanitAD` (any file), `launch_gate.py`,
  `stack/tanitad/models/__init__.py`, or the sha-pinned `v8f_t1_eval.py`. If tree_l2b needs a change, STOP and report it (the MM
  owns the patch; the prereg names its file shas).
* Take or force the GPU lock `C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock`, run anything on the GPU, write `PI_GO_L2B.json`,
  mint a real token, or train.
* Touch other sessions' processes or files (l2-train, l7ns2, Ruled, v8proof, F:/l2_run, dagland, REFe, F:/ntgate, ss_label, x2pod,
  seq, a1x). Never kill a process you did not start; kill your own by verified PID only.
* Delete anything you did not create. Delete your own temp by literal absolute path and log each (path, size) in
  `F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log`. Never delete in the session scratchpad.
* Name files `*token.json` (use `*gatetok.json`), or aux/con/prn/nul.

## Machine notes (MEASURED facts and traps on this box)
* Python: `C:/Users/Admin/venvs/tanitad/Scripts/python.exe`; run scripts with `-I`; never feed Python through a stdin heredoc (write
  a file). `CUDA_VISIBLE_DEVICES=-1` for every CPU run (an EMPTY value shows the GPU on this box).
* Memory: before every pytest run check free commit >= 6 GiB (two readings 60 s apart; `r7_gate`-style; see kit9's gate helper);
  the box has ~7 GiB free commit now and one trainer at a time only.
* Detached jobs: `launch_wmi.py` (WMI, `< NUL`, CREATE_NO_WINDOW); verify the PID started. TaskStop leaves bash alive.
* Windows PYTHONPATH separator is `;`. Git-bash `sed -i` strips CRLF. pytest basetemp on C: (git fixtures fail on F:).
* Junctions: Python 3.12+ `shutil.rmtree` refuses a junction; do not create junctions.

## Hand-back (<= 300 words)
Which deliverables are done with MEASURED results (test counts, mutants RED/total), the G-SUITE job's state (PID, log, expected
end) or its record, what remains for the go, and the manifest path. If G-SUITE is still running when you finish the rest, write
`kit10/HANDOFF_KIT10.md` (state, paths, the exact command to run `compare` and what to check) and end.
