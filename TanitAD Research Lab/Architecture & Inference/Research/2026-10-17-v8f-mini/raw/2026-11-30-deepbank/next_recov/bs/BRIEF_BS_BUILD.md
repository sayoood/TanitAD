# BRIEF: B-s build in a scratch tree (MM, 2026-12-10)

## Operating rules (binding)
1. STAGE NOTHING, PUSH NOTHING. Do not `git add`, commit, push or switch branches anywhere. Every file you write goes under
   `F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs/` or the new tree `F:/TanitAD-scratch/rollhist/deepbank/tree_bs/`;
   own scratch under `F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs/tmp/`. The MM banks it.
2. END WITH A DELIVERABLE MANIFEST (every artifact and where it lives; mark single-copy items).
3. QUOTE ONLY PRIMARY SOURCES (source code with file:line, raw JSON). Mark anything unchecked UNVERIFIED.
4. FAIL LOUD. Do not narrow scope silently. If the label cannot be made equal to the read's dv, say exactly why.
5. TOKEN BUDGET. Use grep/head/sed -n; never read a large file whole. Hand-back <= 300 words + file paths.
6. Delete only your own temp, by literal absolute path, each logged (path, size) in
   `F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log`.
7. CPU ONLY and LOW MEMORY. A read job of another stream is running on this machine and stalls below 11 GiB free commit.
   No GPU (set `CUDA_VISIBLE_DEVICES=-1`), never touch `C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock`, no real-data
   training run, no bank load. Synthetic batches only. Before any pytest run check free commit
   (`Get-CimInstance Win32_OperatingSystem` FreeVirtualMemory) and wait if it is below 14 GiB.

## Goal
B-s = the along head of B-hd/L2B gets its OWN supervised loss toward the recovery speed, so it learns even where the plan loss
does not train it (L2B read r = median abs(dv_hat) / median abs(dv) = 0.0143 / 0.0101: the head stayed silent). Build it in a
copy of the L2B tree, with tests and a reachability trace, so the MM can write a PI card and a prereg. Nothing trains.

Read first (do not edit): `next_recov/l2/PREREG_L2_BHD.md` (the along head, the secondary r, the meaning table);
`next_recov/PI_CARD_L2B_AFTER.md` row 3 (B-s: "the head gets its own loss toward the recovery speed (logged minus own speed, a
label from the logged future)"); `tree_l2b/stack/tanitad/models/v8f_mini.py` (along_head), `tree_l2b/stack/scripts/v8f_mini_train.py`
(--along-head, dagger swap, label speed_v1), `tree_l2b/stack/tests/test_v8f_along_head.py`; the read's dv:
`next_recov/offset_replay.py` and `next_recov/bhd/diag/dvhat_replay.py`.
(All paths under `F:/TanitAD-scratch/rollhist/deepbank/`.)

## What to build
1. `tree_bs/stack` = a copy of `tree_l2b/stack` (159 MB; do not copy taniteval, point PYTHONPATH at `tree_l2b/taniteval` read-only
   if an import needs it). Record the sha256 of every file you change, before and after, in `bs/TREE_BS_DIFF.json`.
2. THE LABEL. Find the exact definition of `dv` the read uses (offset_replay.py: which speeds, which knots, which frame). Define the
   training target `dv_tgt` on a training window so it is the SAME quantity (logged future along speed minus the window's own speed,
   if that is what dv is), computed from what the trainer already holds for that window (for a dagger-swapped window: the bank's
   own state and the speed_v1 label; for a logged window: the logged future). Labels may use the logged future and ego (PI ruling);
   the head's INPUT must stay O's read h only. Show, with file:line, that dv_tgt never enters any model input.
3. THE PATCH in `tree_bs/stack/scripts/v8f_mini_train.py` (model file only if unavoidable): flag `--w-along-sup` (float,
   default 0.0) and `--along-sup-windows {swap,all}` (default `swap`); loss term `w * smooth_l1(dv_hat, dv_tgt)` masked where the
   label is absent; its own key in train_log.jsonl; refuse `--w-along-sup > 0` without `--along-head on`; record both flags in
   summary.json levers.
4. TESTS `tree_bs/stack/tests/test_v8f_along_sup.py`:
   (a) w 0.0 gives the L2B total loss bit-for-bit on a synthetic batch;
   (b) w > 0: every `along_head.*` parameter gets a non-zero gradient from the new term alone; a control parameter it cannot reach
       reads exactly 0.0;
   (c) dv_tgt equals a hand-computed value on a synthetic window (both window kinds);
   (d) the refusal (w > 0 without the head) raises;
   (e) `test_v8f_along_head.py` still passes on tree_bs (13).
   Plus `bs/run_bs_mutants.py`: at least 4 mutants (delete the loss line; zero the mask; swap the sign of dv_tgt; drop the flag
   from summary levers), each must turn the suite RED; the unmutated control must be GREEN. Record `bs/MUTANTS_RESULT_BS.txt`.
5. `bs/SCOUT_BS.md`: the dv definition with source lines; the label with source lines; the hop trace argparse -> namespace ->
   loss term -> backward (file:line each hop); the MEASURED test table; the term's magnitude at w = 1 on a synthetic batch next to
   the loss keys of `C:/Users/Admin/lever3/runs/BHD_s0/train/train_log.jsonl` (read with tail, last 50 lines), so the MM can set w;
   the open design choices (w value, swap-only vs all windows) with your recommendation; what the launch kit must add (a G-DVB
   entry in the kit checker for both flags; the GPU smoke probe extended with the new term).

## Do not edit (read only)
`tree_l2b`, `tree_recov_f`, `read_tree_l2b`, kit2 ... kit11, `next_recov/bhd/` (a read is running there), `E:/Projects/TanitAD`,
`launch_gate.py`, every folder under `C:/Users/Admin/lever3/runs/`. Never touch other sessions' processes or folders (l2-train,
l7ns2, Ruled, v8proof, F:/l2_run, dagland, REFe, F:/ntgate, ss_label, x2pod, seq, a1x, r10_bindpf) or any running python process.

## Environment traps
* Python: `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I <file>`. NEVER `python -` or a stdin heredoc. Write a file, run it.
* Windows PYTHONPATH separator is `;`. `subprocess.run(text=True)` needs `encoding="utf-8", errors="replace"`.
* pytest `--basetemp` under `F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs/tmp/`, `-p no:cacheprovider`; delete after, logged.
* No file named aux / con / prn / nul.

## Hand-back
`bs/SCOUT_BS.md`, `bs/TREE_BS_DIFF.json`, `bs/MUTANTS_RESULT_BS.txt`, and a <= 300-word reply with the manifest.
