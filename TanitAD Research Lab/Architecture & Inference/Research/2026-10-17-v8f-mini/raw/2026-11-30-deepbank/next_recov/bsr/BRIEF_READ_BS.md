# BRIEF: the B-s read port (MM, 2026-12-10)

## Operating rules (binding)
1. Do NOT `git add`, commit, push or switch branches. Every file you write goes under
   `F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsr/` (own scratch under `next_recov/bsr/tmp/`). The MM lands it.
2. END WITH A DELIVERABLE MANIFEST (every artifact and where it lives; mark single-copy items).
3. ESCALATE INTEGRATION in your hand-back headline.
4. QUOTE ONLY PRIMARY SOURCES (raw JSON, source, the frozen prereg). Mark anything unchecked UNVERIFIED.
5. FAIL LOUD. Do not narrow scope silently.
6. TOKEN BUDGET. A job > ~4 min runs detached (`C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I
   F:/TanitAD-scratch/rollhist/deepbank/kit10/launch_wmi.py <path-to-.cmd>`); then write a <= 2k-token
   `next_recov/bsr/HANDOFF_READ_BS.md` and END. grep/head/tail only; never read a large file whole. Hand-back <= 300 words + paths.
7. Delete only your own temp, by literal absolute path, each logged (path, size) in
   `F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log`.
8. Do NOT start the read driver. Build, test, mutate; the MM launches it.
9. NEVER modify anything under `next_recov/bhd/` (the control files are read in place; their sha256 is frozen) or any other folder.

## Goal
Port the B-hd read (`next_recov/bhd/`: `BRIEF_READ_BHD.md`, `run_bhd_read.py/.cmd`, `bhd_read.py`, `bhd_roll.py`, `bhd_engine.py`,
`test_bhd_read.py`, `run_bhd_mutants.py`, `diag/dvhat_replay.py`) to `next_recov/l2/PREREG_L2_BS.md` (FROZEN, sha256
`da9f8c0d5c5e46ad48cca512edff9fbe3849c0947b6d3c7f4153baf43a73652b`; read it first, it binds). Copy and change the bhd files, never edit
them. Names `bs_read.py`, `bs_roll.py`, `bs_engine.py`, `run_bs_read.py/.cmd`, `test_bs_read.py`, `run_bs_read_mutants.py`.

## The changes the prereg forces
1. **Control T9r is REUSED, not re-rolled.** T9r's dumps `next_recov/bhd/out/t1/I10T9r_*` and `next_recov/bhd/replay/REC_T9r_s{0,1}.npz`
   are read in place. No T9r rollout or replay step exists in this driver.
2. **C1 = control identity:** `next_recov/bs/t9r_manifest.py check` (run it as a subprocess; rc 0 = EQUAL) AND D_T9r against T6's
   banked dumps, computed by the port's own code path (as bhd_read's `c1_t9r`), equals `next_recov/bhd/C1_T9R.json`'s per-seed D and
   D_T9r to 4 decimals. Either failing => BLOCKED.
3. **BS arms:** aged P30 + fresh rollouts of `C:/Users/Admin/lever3/runs/BS_sK/train/ckpt_last.pt` through
   `F:/TanitAD-scratch/rollhist/deepbank/read_tree_l2b` with T9r's argv (`next_recov/bhd/out/t1/I10T9r_*/argv.txt`) except checkpoint,
   tag (`I10BS_...`) and output paths (C5, `ARGV_DIFF.json`); replays (`next_recov/offset_replay.py`) -> `next_recov/bsr/replay/REC_BS_sK.npz`;
   dumps under `next_recov/bsr/out/t1/`. C4 window keys equal T9r's and T6's.
4. **C3 extended:** as bhd (along_head.2.weight non-zero, optimiser state on every along_head.*, strict load into read_tree_l2b) PLUS
   `runs/BS_sK/train/train_log.jsonl`: `along_sup` finite in every line with `along_sup_n` > 0; `summary.json` `levers.along_sup` equals
   W 1.0 and K swap. Check the real key names in the trainer `F:/TanitAD-scratch/rollhist/deepbank/tree_bs/stack/scripts/v8f_mini_train.py`
   (grep `along_sup`), and test C3 on BHD's run folder (no along_sup keys => C3 must FAIL there: a built-in negative control).
5. **C2:** each BS arm's selfcheck (`runs/BS_sK/` smoke record; find where kit12 writes it: `F:/TanitAD-scratch/rollhist/deepbank/kit12/bs_sc.py`,
   `bs_asup.py`, `bs_gpu_smoke.py`) carries `along_head_probe` pass and the `along_sup` probe pass, recomputed as bhd does.
6. **Primary** D_S = BS - T9r, the bhd read's along excess and estimator unchanged; names S-LOWERS / S-NO-EFFECT / S-RAISES /
   UNRESOLVED / BLOCKED with the prereg's bars (1.0 m, F 0.248 m).
7. **Secondary:** `dvhat_replay.py` (copy unchanged from `next_recov/l2b/diag/`, sha256 d4e3b819...) on each BS arm's aged argv with
   `--max-windows 20`; r_K = median |dv_hat| / median |dv| of `REC_BS_sK.npz`; head names as bhd (0.25 / 0.05).
8. **Blind reads only after S-LOWERS** (both arms BS and T9r, `--scene frozen`, `--limit off`); otherwise "not run (primary is not S-LOWERS)".
9. **Beside (never blocks the name):** four families BS - T9r aged and fresh, STRATEGIC in full (port bhd_engine.py); the fresh guard;
   beta for BS, T9r, BHD, L2B; BS - T6 and BS - BHD along excess (BHD read in place from `next_recov/bhd/`); T9r seed spread; mean
   dv_hat sign vs -mean dv; the trunk cost: BS vs BHD (`C:/Users/Admin/lever3/runs/BHD_sK/train/train_log.jsonl`) mean of `ade`, `lon`,
   `total` over the last 50 log lines per seed, and `along_sup` at the last step.
10. **P0:** the prereg's sha256 equals `PREREG_L2_BS.sha256` and the frozen value above.
11. Outputs: `RESULT_BS.json` (name, head name, controls, primary, secondary, every beside, evidence class MEASURED, tier T1-kin/hb0.2,
    estimator), `BESIDE_FAMILIES.json`, `BS_SEQ.json`, `BS.done`. Meaning table = the prereg's.

## Driver `run_bs_read.py` (+ `.cmd`)
* P0 and C1 may run at once. Every BS step waits (polled by the script every 60 s, cap 72 h) for
  `C:/Users/Admin/lever3/runs/BS_s0/ARM_DONE`, `BS_s1/ARM_DONE` and `C:/Users/Admin/deepbank/bs_chain.rc` reading `RC 0`.
* Memory gate and skip-done-steps exactly as `run_bhd_read.py`; append-only `run_bs_read.out`; rc file `run_bs_read.rc`.
* Every module the driver or read imports from its own folder must be importable under `python -I` (the script's folder is NOT on
  sys.path under -I: add it explicitly, as `bhd_read.py:27` does; pytest hides this). Test the entry scripts under `-I`.
* F: is tight (~6 GB free; the BS dumps are ~130 MB): check >= 2 GB before each rollout and stop with a named marker.

## Tests (CPU, `CUDA_VISIBLE_DEVICES=-1`)
* `test_bs_read.py`: names at the bar edges, head names at the r edges, C1 pass and fail (manifest differs; D off by 1e-3), C3 on
  BHD's run folder FAILS, conditional blinds, P0.
* **Port check on real banked data:** the ported read applied to BHD vs T9r (`next_recov/bhd/out/t1`, `next_recov/bhd/replay`) reproduces
  `next_recov/bhd/RESULT_BHD.json` D_HD (+0.0146...), its CI and per-seed D exactly (to 1e-9).
* Mutants (`run_bs_read_mutants.py`, each must go RED, control green): excess sign flipped, control side swapped to T6 and to BHD, C1
  manifest check bypassed, C1 tolerance loosened, the C3 along_sup check removed, a blind read run under a non-LOWERS name, a head
  threshold moved, P0 sha changed.

## Environment traps (this machine)
* Python: `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I <file>`. NEVER `python -` or a stdin heredoc. Write a script, run it.
* PYTHONPATH separator `;`. `subprocess.run(text=True)` needs `encoding="utf-8", errors="replace"`. No files named aux / con / prn / nul.
* pytest `--basetemp` under `C:/Users/Admin/deepbank/bsr_bt/` (F: is nearly full); delete it after, logged.
* The dev box is shared: a G-SUITE run (kit12) and other sessions' tests are running. Run tests with at most 2 workers.
* Never touch other sessions' processes or folders (l2-train, l7ns2, Ruled, v8proof, F:/l2_run, dagland, REFe, F:/ntgate, ss_label,
  x2pod, seq, a1x, r10_bindpf), the GPU lock, any run folder, `kit12/`, or `next_recov/bhd/`.

## Hand-back
`next_recov/bsr/HANDOFF_READ_BS.md` (state, test and mutant results, the one launch command) and a <= 300-word reply with the manifest.
