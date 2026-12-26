# BRIEF: the B-hd read port (MM, 2026-12-10)

## Operating rules (binding)
1. Do NOT `git add`, commit, push or switch branches. Every file you write goes under
   `F:/TanitAD-scratch/rollhist/deepbank/next_recov/bhd/` (own scratch under `next_recov/bhd/tmp/`). The MM lands it.
2. END WITH A DELIVERABLE MANIFEST (every artifact and where it lives; mark single-copy items).
3. ESCALATE INTEGRATION in your hand-back headline.
4. QUOTE ONLY PRIMARY SOURCES (raw JSON, source, the frozen prereg). Mark anything unchecked UNVERIFIED.
5. FAIL LOUD. Do not narrow scope silently.
6. TOKEN BUDGET. A job > ~4 min runs detached (`F:/TanitAD-scratch/rollhist/deepbank/kit10/launch_wmi.py <cmd>`); then write a
   <= 2k-token `next_recov/bhd/HANDOFF_READ_BHD.md` and END. grep/head/tail only; never read a large file whole. Hand-back <= 300
   words + paths.
7. Delete only your own temp, by literal absolute path, each logged (path, size) in
   `F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log`.
8. Do NOT start the read driver. Build, test, mutate; the MM launches it.

## Goal
Port the L2B read (`next_recov/l2b/`: `BRIEF_READ_L2B.md`, `run_l2b_read.py`, `l2b_read.py`, `l2b_roll.py`, `l2b_engine.py`,
`test_l2b_read.py`, `run_l2b_mutants.py`, `diag/dvhat_replay.py`, `diag/gap_stats.py`) to
`next_recov/l2/PREREG_L2_BHD.md` (FROZEN, sha256 `7705a553...`; read it first, it binds). Read the L2B files with grep/head; copy
and change them, never edit them.

## The changes the prereg forces
1. **Control T9r, re-rolled.** T9's dumps and `REC_T9_s*.npz` were deleted on 2026-12-08. Roll `T9_sK`
   (`C:/Users/Admin/lever3/runs/T9_sK/train/ckpt_last.pt`) through `F:/TanitAD-scratch/rollhist/deepbank/read_tree_l2b` with the dose
   read's T9 rollout argv (`next_recov/dose/dose_roll.py` and `run_dose.py`; aged `RR50E1P30`, fresh `RR50E1`), only tree, tag
   (`I10T9r_...`) and output paths changed; then the two CPU replays of the aged runs (`next_recov/offset_replay.py`) ->
   `next_recov/bhd/replay/REC_T9r_sK.npz`. Record the argv diff vs the dose read's T9 argv (`ARGV_DIFF.json`).
2. **C1 reproduction:** D_T9r against T6's banked dumps (`deepbank/read/out/t1`, `next_recov/replay/REC_T6_s*.npz`), computed by
   the same code path as the dose read's D_T9, per seed within |diff| <= 0.05 m of `next_recov/dose/RESULT_DOSE.json`
   `D_T9.per_seed_D`. Report D_T9r, CI and both differences.
3. **BHD arms:** aged + fresh rollouts of `C:/Users/Admin/lever3/runs/BHD_sK/train/ckpt_last.pt` with T9r's argv except checkpoint,
   tag and paths (C5); replays -> `REC_BHD_sK.npz`; C3 strict load into read_tree_l2b; C4 window keys equal T9r's and T6's.
4. **Primary** D_HD = BHD - T9r, the L2B read's along excess and estimator unchanged; names HD-LOWERS / HD-NO-EFFECT / HD-RAISES /
   UNRESOLVED / BLOCKED with the prereg's bars (1.0 m, F 0.248 m).
5. **Secondary:** `dvhat_replay.py` (copied unchanged) on each BHD arm's aged argv with `--max-windows 20`; r_K = median |dv_hat| /
   median |dv| of `REC_BHD_sK.npz`; head names HEAD-SPEAKS / HEAD-SILENT / HEAD-PARTIAL. The replay output folders are own temp
   (deleted after, logged); the DVHAT JSONs are kept.
6. **Blind reads run only after HD-LOWERS** (both arms, `--scene frozen` and `--limit off`, as the L2B read); otherwise the result
   says "not run (primary is not HD-LOWERS)".
7. **Beside:** four families BHD - T9r aged and fresh, STRATEGIC in full (port `l2b_engine.py`); fresh guard; beta for BHD, T9r and
   L2B; BHD - T6 along excess; T9r seed spread; mean-dv_hat sign vs -mean dv per seed. A beside failure is recorded and never
   blocks the name.
8. **P0:** the prereg's sha256 must equal `PREREG_L2_BHD.sha256`; a mismatch is BLOCKED.
9. Outputs: `RESULT_BHD.json` (name, head name, controls, primary, secondary, every beside, evidence class MEASURED, tier
   T1-kin/hb0.2, estimator), `BESIDE_FAMILIES.json`, `BHD_SEQ.json`, `BHD.done`.

## Driver `run_bhd_read.py` (+ `.cmd`)
* Steps that need no BHD data (P0, T9r rollouts, T9r replays, C1) may run at once. Every BHD step waits (polled by the script,
  every 60 s, cap 72 h) for `C:/Users/Admin/lever3/runs/BHD_s0/ARM_DONE`, `BHD_s1/ARM_DONE` and
  `C:/Users/Admin/deepbank/bhd_chain.rc` reading `RC 0`.
* Memory gate and skip-done-steps exactly as `run_l2b_read.py` (free commit >= 11 GiB, two readings 60 s apart); append-only
  `run_bhd_read.out`; rc file `run_bhd_read.rc`; a relaunch skips finished steps and never overwrites the step history.
* Dumps under `next_recov/bhd/out/t1/`. F: has ~25 GB free; check before each rollout (>= 3 GB) and stop with a named marker.

## Tests (CPU, `CUDA_VISIBLE_DEVICES=-1`)
* `test_bhd_read.py`: names at the bar edges, head names at r = 0.05 / 0.25 edges, C1 pass and fail, conditional blinds, P0.
* **Port check on real banked data:** the ported read applied to the banked L2B vs T6 inputs (`next_recov/l2b/out/t1`,
  `next_recov/l2b/replay/REC_L2B_s*.npz`) reproduces `next_recov/l2b/RESULT_L2B.json` D_B (-0.03503...) and its CI and per-seed D
  exactly (to 1e-9). This is the strongest test that the port computes what the L2B read computed.
* Mutants (each must go RED, control green): the excess sign flipped, the control side swapped to T6, C1 bar loosened, a blind read
  run under a non-LOWERS name, the head-name threshold moved, P0 sha changed.

## Environment traps (from this machine's memory)
* Python: `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I <file>`. NEVER `python -` or a stdin heredoc. Write a script, run it.
* PYTHONPATH separator `;`. `subprocess.run(text=True)` needs `encoding="utf-8", errors="replace"`. No files named aux / con / prn / nul.
* pytest `--basetemp` under `next_recov/bhd/tmp/` (F:). C: is shared (~16 GB); E: is full.
* Never touch other sessions' processes or folders (l2-train, l7ns2, Ruled, v8proof, F:/l2_run, dagland, REFe, F:/ntgate, ss_label,
  x2pod, seq, a1x, r10_bindpf), the GPU lock, or any run folder.

## Hand-back
`next_recov/bhd/HANDOFF_READ_BHD.md` (state, test and mutant results, the one launch command) and a <= 300-word reply with the manifest.
