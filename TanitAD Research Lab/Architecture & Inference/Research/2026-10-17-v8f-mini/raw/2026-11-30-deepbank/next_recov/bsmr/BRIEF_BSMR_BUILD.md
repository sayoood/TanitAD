# BRIEF: the BSM read (port of the BS4 read), CPU only (MM, 2026-12-19)

## Operating rules (binding)
1. STAGE NOTHING, PUSH NOTHING. No `git add`, commit, push or branch switch. Write only under
   `F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/` (own scratch `bsmr/tmp/`; pytest basetemps under
   `C:/Users/Admin/deepbank/bsmr_bt/`). The MM banks and lands.
2. END WITH A DELIVERABLE MANIFEST. 3. QUOTE ONLY PRIMARY SOURCES (file:line, raw JSON); mark unchecked items UNVERIFIED.
4. FAIL LOUD; never narrow scope silently. 5. TOKEN BUDGET: grep / head / sed -n; never read a large file whole; hand-back <= 300 words + paths.
6. Delete only your own temp by literal absolute path, logged (path, size) in `F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log`.
7. CPU ONLY, LOW MEMORY: `CUDA_VISIBLE_DEVICES=-1`; never touch `C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock`; no rollout, replay or
   head fit on real data (the BSM checkpoints do not exist yet). Free commit is about 3 GiB now. ⛔ Run pytest ONLY when free commit
   (`powershell -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB"`, GiB) is >= 8.0 when you start;
   otherwise write the gated driver of step 5 and say so.
8. Never type `python -` (stdin). Scripts with quotes or backslashes go through a file. Python:
   `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -X utf8 <file>`. Create a basetemp's parent folder before pytest.
9. No foreground sleep loops; nothing waits longer than 4 minutes. A mechanism agent is building `next_recov/bsm/` and `tree_bsm/`
   at the same time: do not read or write there.

## Goal
Build the read of `next_recov/l2/PREREG_L2_BSM.md` (sha256 8d24c57c...; read the whole file, it is short) as a port of the BS4 read in
`next_recov/bs4r/` (`HANDOFF_READ_BS4.md` explains it; `build/mk_bs4r.py` is how bs4r was ported from bsr by counted replacements).
Port the same way (a `bsmr/build/mk_bsmr.py` with counted replacements, then hand edits recorded as scripts in `bsmr/build/`).
All paths below are under `F:/TanitAD-scratch/rollhist/deepbank/`.

## What changes against bs4r (everything else is bs4r's, word for word)
1. Arms `BSM_s0`, `BSM_s1`; runs `C:/Users/Admin/lever3/runs/BSM_sK/` (`ARM_DONE`, `train/ckpt_last.pt`, `argv.json`); chain rc
   `C:/Users/Admin/deepbank/bsm_chain.rc` must read `RC 0`. Rollout tags `I10BSM_RR50E1P30_sK` (aged) and `I10BSM_RR50E1_sK` (fresh), output
   `next_recov/bsmr/out/t1/`. W is 1.0 (B-s's), windows swap, code own.
2. P0 checks three files: PREREG_L2_BSM, PREREG_L2_BS, PREREG_L2_BS_AM1 (each against its `.sha256` and frozen value).
3. PRIMARY: `D_M = BSM - T9r` along excess, as bs4r computes D_S4, PLUS the fresh clause: `D_MF` = BSM - T9r on the fresh part `fa`.
   Split with `bsr/bs_read.py`'s `delta(bx, by, "fa")` (line ~152; the parts `ra` / `fa` come from line ~126; call `register_kind()` for a
   new rollout kind first, see `next_recov/ridgehead/rh_parts.py`). Names M-CLEARS / M-TRADES / M-NO-EFFECT / M-RAISES / UNRESOLVED / BLOCKED
   exactly as the prereg's table, evaluated in that order.
4. SECONDARY 1: `D_MA` = BSM - BS on `ra`, `D_MAF` = BSM - BS on `fa`; names MASK-HELPS / MASK-TRADES / MASK-NONE / MASK-HURTS / UNRESOLVED.
   BS's files are read in place (`next_recov/bsr/out/t1/I10BS_*`), only after `mm_bs/bs_block_manifest.py check` prints EQUAL.
5. SECONDARY 2: `g_head` per seed = the OWN condition's `g` of `next_recov/codecarry/codecarry.py` + `codecarry_read.py` run on the BSM
   aged argv (BS_s0 reads 0.0363 there: `codecarry/RESULT_CODECARRY_BS.json` arms.BS_s0.conditions.OWN.g). Reuse those two files read-only (a
   thin wrapper in bsmr is fine); names HEAD-READS (>= 0.10 both seeds) / HEAD-FLAT (< 0.06 both) / HEAD-PARTIAL. Pearson and skill beside.
6. CONTROLS: C1 as bs4r (T9r manifest) plus BS's block EQUAL; C2 also requires the selfcheck key `along_sup_code` probe pass (the probe's
   name in the selfcheck will be `along_sup_code_probe`; read the key tolerantly and FAIL if absent); C3 as bs4r plus `along_sup_tf` > 0 in at
   least 50 of the 60 log lines and `levers.along_sup` == {w_along_sup 1.0, along_sup_windows "swap", along_sup_code "own"}; C4, C5 as bs4r.
7. BESIDE (names nothing): bs4r's beside reads with BSM in place of BS4; four families BSM - T9r and BSM - BS, aged and fresh, STRATEGIC in
   full with the reason per family where a cell is not computed; the fresh guard on both pairs; BSM - BS4 on the excess (BS4 files in
   `next_recov/bs4r/out/t1/`, read in place); RW - BSM on the aged part (RW files `next_recov/ridgehead_w/out/t1/`, kind RGW); headfit
   (`bs4r/headfit.py` logic) with own-code rows and teacher-forced rows reported apart; `along_sup_n` and `along_sup_tf` per arm.
8. The committed meaning row for the read names is written into `RESULT_BSM.json` from the prereg's table, verbatim.

## What to deliver
1. `bsmr/` code: `bsm_read.py`, `bsm_roll.py`, `bsm_engine.py`, `run_bsm_read.py` + `.cmd` (a driver that waits, poll 60 s, cap 72 h, for both
   `ARM_DONE` + checkpoints + `bsm_chain.rc` RC 0, and starts each CPU step only when free commit >= its measured peak + 6 GiB; every finished
   step is skipped on relaunch). Do not launch it.
2. `bsmr/test_bsm_read.py`: bs4r's tests ported, plus tests for each new name table (every row reachable on synthetic numbers, order of
   evaluation), the fresh clauses, the C2/C3 additions (a record without `along_sup_tf` or with the wrong lever FAILS), and P0.
3. `bsmr/run_bsm_read_mutants.py` + at least 12 new mutants on the new logic; every mutant must be RED, the control GREEN.
4. `bsmr/PORT_CHECK_BS4.json`: the ported code on the BS4 files reproduces `bs4r/RESULT_BS4.json`'s D_S4, CI and per-seed values exactly
   (max abs diff 0.0) when pointed at BS4 in place of BSM (only if memory allows; else in the gated driver).
5. If memory kept you from running tests: `bsmr/run_bsmr_tests.py` + `.cmd` (wait until free commit >= 8.0 GiB on 3 polls 120 s apart, cap
   12 h; then tests, port check, mutants, stopping at the first failure; `bsmr/tests.out`, `tests.state`, `run_bsmr_tests.rc`). Do not launch it.
6. `bsmr/HANDOFF_READ_BSM.md` (<= 60 lines): the launch line, the step sequence, what is UNVERIFIED.

## Do not edit (read only)
`bs4r/`, `bsr/`, `codecarry/`, `ridgehead*/`, `bsm/`, every `kit*`, every tree, `E:/Projects/TanitAD`, `launch_gate.py`, every folder under
`C:/Users/Admin/lever3/runs/`. Never touch other sessions' processes or folders (l2-train, l7ns2, Ruled, v8proof, F:/l2_run, dagland, REFe,
C:/Users/Admin/l2bce, F:/ntgate, ss_label, x2pod, seq, a1x, r10_bindpf, TanitAstraResearch, EvalFlyWheel) or any python process you did not start.
