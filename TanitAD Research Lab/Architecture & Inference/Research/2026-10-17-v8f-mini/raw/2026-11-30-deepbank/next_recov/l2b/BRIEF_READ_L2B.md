# BRIEF: the L2B read port (MM, 2026-12-08)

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

**Rule 1 for THIS package:** the deep-bank reads live on F: only, as `next_recov/dose/` does; the MM banks them with its own lander.
So: do NOT `git add` (the E: tree lags the tip), do not commit, do not push. Everything you write goes under
`F:/TanitAD-scratch/rollhist/deepbank/next_recov/l2b/` (plus the read tree named in item 1). Your manifest lists it.

## Goal
Build the CPU read of `next_recov/l2/PREREG_L2_B.md` (FROZEN, sha256 6244b05c...) as amended by `PREREG_L2_B_AM1.md` (sha256
0563778e...). Read both first; they bind. Port of `next_recov/dose/` (the T9 read, run end to end 2026-12-07; read
`next_recov/dose/READ_DOSE.md` first) with L2B in the T9 slot. The arms do not exist yet (`C:/Users/Admin/lever3/runs/L2B_s*` will be
made by the launch kit). Nothing here trains, takes the GPU lock, commits or pushes.

## What differs from the dose read (from the prereg; build exactly this)
1. **Read tree.** T6's banked rollouts ran `F:/TanitAD-scratch/rollhist/lever3/read/inputs/build/v8f_t1_eval_reader_rule_rzgfhq.py
   --tree F:/TanitAD-scratch/rollhist/read/tree` (see `deepbank/read/out/t1/I10T6_RR50E1P30_s0/argv.txt`). An L2B checkpoint needs the
   model class with the along head. Establish from source which `v8f_mini.py` the wrapper imports and whether the read tree's copy
   equals `C:/Users/Admin/deepbank/tree_recov/stack/tanitad/models/v8f_mini.py` byte for byte. If it does: build
   `F:/TanitAD-scratch/rollhist/deepbank/read_tree_l2b` = a copy of the read tree with ONLY that file replaced by
   `F:/TanitAD-scratch/rollhist/deepbank/tree_l2b/stack/tanitad/models/v8f_mini.py`, verified blob for blob otherwise equal, recorded.
   If it does not, or the wrapper imports other changed files: STOP and report (the MM decides).
2. **Arms and control:** L2B_s0 / L2B_s1 (`lever3/runs/L2B_sK/train/ckpt_last.pt`) against T6's banked dumps
   (`deepbank/read/out/t1`) and replay records (`next_recov/replay/REC_T6_s*.npz`). No C5, no trainfit, no label.
3. **Rollout argv rule:** each L2B rollout's argv equals T6's banked argv of the same seed and form except the ckpt, the tag, the
   out/log/dump paths, and `--tree` (-> read_tree_l2b). Refuse anything else (`ARGV_DIFF.json`).
4. **Blind rollouts (AM1):** aged P30 only, for BOTH L2B and T6, both seeds: camera-frozen = the primary argv with `--scene logged`
   -> `--scene frozen`; band-off = `--limit causal` -> `--limit off`. Exactly that one flag value differs from the arm's own primary
   argv. 8 rollouts. If the wrapper does not pass a mode through, that read is BLOCKED and reported so (prereg), never replaced.
   T6's 4 blind rollouts need no L2B checkpoint: the driver runs them first (after C1), then waits for the arms.
5. **Read (`l2b_read.py`):** `D_B` (aged P30, readout K, own-pose cells, paired by (seed, window), seeds pooled, episode-cluster
   bootstrap over 141 episodes, B 2000, rng 0, 95 % percentile, F 0.248 m) and the names B-LOWERS / B-NO-EFFECT / B-RAISES /
   UNRESOLVED / BLOCKED exactly as the prereg's table; `D_B^cam`, `D_B^off` the same statistic on the blind rollouts, and
   `S_X = 1 - D_B^X / D_B` with its interval from the same resamples (paired by resample index); the wording rule of AM1; controls:
   C1 read_tree_l2b with T6_s0's checkpoint (head off) reproduces T6_s0's banked aged-P30 dump bit for bit on 64 windows (the tool's
   `--max-windows 64` selection; compare the per-window arrays of those window keys), C2 each arm's smoke selfcheck
   (`lever3/runs/L2B_sK/gpu_smoke/.../selfcheck.json` or wherever the kit writes it; find it from kit10 when it exists, else make the
   path a parameter) has along_head_probe numbers that pass (identity_max_abs == 0.0, bias_x_err <= 1e-4, loss_grad_last_layer > 0,
   control_y_head_grad == 0.0, control_prior_grad == 0.0; recomputed, never the record's own pass), C3 the checkpoint's
   `along_head.2.weight` non-zero and every `along_head.*` parameter with optimiser state, C4 window keys equal T6's. A failed control
   = BLOCKED (rc 2). Beside: four families L2B - T6 aged and fresh, STRATEGIC in full, route read, beta on dv*t_k, the fresh guard
   (every separated-worse fresh cell with value and interval). Stated guess in the result: D_B -0.5 to -2.5 m, S_band above S_cam
   (HYPOTHESIS). Committed meaning table copied into the result. Writes `RESULT_L2B.json`.
6. **Driver** `run_l2b_read.py` + `.cmd` (the MM launches it): C1 -> T6's 4 blind rollouts -> wait (poll 60 s by script, cap 72 h)
   for both `lever3/runs/L2B_sK/ARM_DONE` + ckpt -> argv diff -> 4 L2B primary rollouts (aged first) -> 4 L2B blind rollouts -> 2
   replays -> engine -> read. One heavy job at a time, memory gate as the dose driver's (`r7_gate` run_mem / wait_free; START 11 GiB,
   kill guard 1.0 GiB; it is a driver setting). Records `L2B_SEQ.json`, `L2B.done`, `run_l2b_read.rc`. A relaunch skips finished
   steps.
7. **Tests:** `test_l2b_read.py` (whole file): every name reachable with boundaries, D sign mutant, S_X on planted data, the argv rule
   (green + mutants, including a blind argv with two flags changed), C1-C4 green and failing cases, the fresh guard, the driver refuses
   to roll L2B without both ARM_DONE. `run_l2b_mutants.py` (each RED). On real data now: C4 and C1's comparator against T6's banked
   dump (C1 itself is a rollout: run it now ONLY if free commit >= 10 GiB on two readings 60 s apart; otherwise leave it to the driver
   and say so). `READ_L2B.md` (as READ_DOSE.md) and `MANIFEST_L2BREAD.txt`.

## Do not
* Edit `next_recov/dose`, `next_recov/l2/*` (the prereg files), tree_recov, tree_l2b, kit7-10, `E:/Projects/TanitAD` (any file), the
  sha-pinned `v8f_t1_eval.py`, or the reader-rule wrapper. Copy, never edit in place.
* Run anything on the GPU or take the lock `C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock`.
* Touch other sessions' processes or files (l2-train, l7ns2, Ruled, v8proof, F:/l2_run, dagland, REFe, F:/ntgate, ss_label, x2pod,
  seq, a1x). Kill only your own processes by verified PID.
* Delete anything you did not create; delete your own temp by literal absolute path and log (path, size) in
  `F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log`. Never delete in the session scratchpad.

## Machine notes (MEASURED facts and traps on this box)
* Python `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I`; no stdin heredocs (write a file). `CUDA_VISIBLE_DEVICES=-1` for CPU
  (an EMPTY value shows the GPU). Windows PYTHONPATH separator `;`. pytest basetemp AND TMP/TEMP on F:
  (`F:/TanitAD-scratch/rollhist/deepbank/next_recov/l2b/pt_tmp`, deleted at the end, logged), never on C:: C: has ~2.3 GB free and
  six v8f test files filled it to 35 MB today.
* Memory: ~7 GiB free commit; another agent (the kit) runs a long CPU test suite. Check free commit >= 6 GiB before each pytest.
* Detached jobs via `kit9/launch_wmi.py` with `< NUL`; verify the PID. Python 3.12+ `shutil.rmtree` refuses junctions: create none.
* Banned words in .md files you write: void, superseded, retracted, formerly, correction, withdrawn, "no longer", "closed loop",
  "was wrong".

## Hand-back (<= 300 words)
Done items with MEASURED results (test counts, mutants RED/total, C1/C4 on real data or why not), the read-tree finding (equal or
not, what was built), anything BLOCKED (with the reason), and the manifest path. If you must stop early, write
`next_recov/l2b/HANDOFF_READ_L2B.md` and end.
