# BRIEF: kit14, the launch kit of BSM (PREREG_L2_BSM), CPU build (MM, 2026-12-19)

## Operating rules (binding)
1. STAGE NOTHING, PUSH NOTHING. No `git add`, commit, push or branch switch. Write only under
   `F:/TanitAD-scratch/rollhist/deepbank/kit14/` (own scratch `kit14/tmp/`; pytest basetemps and suite temp under
   `C:/Users/Admin/deepbank/bsm_*` folders you create). The MM banks and lands.
2. END WITH A DELIVERABLE MANIFEST. 3. QUOTE ONLY PRIMARY SOURCES (file:line, raw JSON); mark unchecked items UNVERIFIED.
4. FAIL LOUD; never narrow scope silently. 5. TOKEN BUDGET: grep / head / sed -n; never read a large file whole (`dscale10k_check_bs.py`
   is 2,751 lines, the trainer ~4,600); hand-back <= 300 words + paths.
6. Delete only your own temp by literal absolute path, logged (path, size) in `F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log`.
7. CPU ONLY, NO LAUNCH. `CUDA_VISIBLE_DEVICES=-1`; never touch `C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock`; never run a smoke,
   a mint or a training step; never write a PASS token or a go record; never create `C:/Users/Admin/lever3/runs/BSM_*` (the chain's
   `argv_render` step does that later). Free commit is about 3 GiB now. ⛔ Run pytest or any model build ONLY when free commit
   (`powershell -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB"`, GiB) is >= 8.0 when you start;
   otherwise write it into the gated driver of "Deliver" item 4.
8. Never type `python -` (stdin). Scripts with quotes or backslashes go through a file. Python:
   `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -X utf8 <file>`. Create a basetemp's parent folder before pytest.
9. No foreground sleep loops; nothing waits longer than 4 minutes. Another agent is building `next_recov/bsmr/` at the same time; a test
   driver of the MM runs in `next_recov/bsm/`: do not write in either.

## Goal
kit14 = kit13 (the BS4 kit; `kit13/KIT13.md`, and `kit12/KIT12_LAUNCH.md` describes every step) re-targeted to the BSM arms of
`next_recov/l2/PREREG_L2_BSM.md` (sha256 8d24c57c...; read Arms, Mechanism, Controls). Generate it the way kit13 was generated from
kit12: a generator `kit14/build/mk_kit14.py` with COUNTED, asserted replacements (see `mm_bs/mk_kit13.py` and `mm_bs/edit_kit13*.py`),
then hand edits each recorded as a script in `kit14/build/`. All paths under `F:/TanitAD-scratch/rollhist/deepbank/` unless absolute.

## The mechanism it launches (built, reviewed by the MM; read `next_recov/bsm/SCOUT_BSM.md` and `next_recov/bsm/TREE_BSM_DIFF.json`)
* Tree `tree_bsm` = tree_bs + the patched trainer `stack/scripts/v8f_mini_train.py` (sha256 bc3376ac...) + the new test
  `stack/tests/test_v8f_along_sup_code.py` (0e92a13f...). Model file unchanged (976803ae...). Pure insertions in the trainer.
* New flag `--along-sup-code {any, own}`; `levers.along_sup` = {w_along_sup, along_sup_windows, along_sup_code} at `own`; selfcheck key
  `along_sup_code_probe` (present only at `own`; a failure exits with `ZZDVB-REFUSEDZZ along-sup-code`); log key `along_sup_tf` per log line.

## What changes against kit13 (everything else is kit13's)
1. Arms `BSM_s0`, `BSM_s1` (not BS4_*); argv = `C:/Users/Admin/lever3/runs/BS_sK/argv.json`'s argv with exactly two changes: `--out` ->
   `C:/Users/Admin/lever3/runs/BSM_sK/train` and `--along-sup-code own` appended; W 1.0, windows swap. The argv verifier must refuse any other
   difference (token by token) and must refuse a BSM argv without `--along-sup-code own`.
2. Tree check: tree_bsm == tree_bs blob by blob except the two files above; manifest recorded in `kit14/records/TREE_OK_BSM.json`.
3. Checker: a BSM block (derive it from the BS block the way kit12 derived BS from BHD, `kit12/patch_checker_bs.py`): `C-BSM-PINS` =
   `C-BS-PINS` + `--along-sup-code` exactly [own], NAMED in the argv; G-DVB reads `along_sup_code` back from the BUILT run's
   `levers.along_sup`; tree `tree_bsm`. The BS / BS4 / BHD / L2B / T9 kinds stay byte-identical in their blocks (tests compare them).
   ⛔ A new flag without a G-DVB entry must be refused by the checker itself: add a test that a BSM argv with the flag but the G-DVB entry
   removed FAILS.
4. Smoke PASS additionally requires the selfcheck key `along_sup_code_probe` with `n_own_rows` >= 1 and `n_label_rows` >= 1.
5. Run record (`bs_arm_run.py` port): kit13's C3 checks plus `along_sup_tf` > 0 in at least 50 of the 60 log lines and
   `levers.along_sup` == {"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own"}.
6. G-SUITE: the full suite on tree_bsm (out `F:/TanitAD-scratch/rollhist/deepbank/bsm_suite/new`, temp on C:) compared with tree_bs's OWN
   result `F:/TanitAD-scratch/rollhist/deepbank/bs_suite/new` (read in place; its `test_v8f_t2bank.py` result is the post-AM1 one). 0
   regressions; the new test file's tests all pass. Port `kit13/bs_suite.py` (keep its F:/C: free-space floors and memory gate).
7. G-EVAL / G-CKPT (`bs_records.py` port) on tree_bsm with the BSM argv. Records gate: prereg `next_recov/l2/PREREG_L2_BSM.md` sha256 ==
   its `.sha256`; go record `next_recov/bsm/records/PI_GO_BSM.json` (read it; W 1.0, windows swap, code own, arms) == the rendered argv of
   both arms; gsuite/geval/gckpt records name the tree_bsm manifest.
8. Chain `run_bsm_chain.py` + `.cmd`: log `C:/Users/Admin/deepbank/bsm_chain.out`, rc `C:/Users/Admin/deepbank/bsm_chain.rc` (exactly
   `RC 0` on success; the read waits on it), markers `C:/Users/Admin/deepbank/done_bsm/`, step logs `C:/Users/Admin/deepbank/bsm_logs/`,
   arm markers `runs/BSM_sK/ARM_DONE`. Keep kit13's three chain fixes (own-attempt log bytes, host-memory retry, dead-folder move-aside)
   and its cleanup guard, re-targeted to `bsm_*` temp names (kit13 stopped once because its guard still read `/bs_`). A training step
   starts only with free commit >= 15 GiB on 3 polls (the B-s first attempt died on host memory with less).
9. Mutants: kit13's set re-targeted, plus at least one mutant per change above (1-8), each RED, control GREEN.
10. Refusal tests: a BS / BS4 argv under a BSM name is refused; the chain run bare under `-I` without a go record refuses and runs no step
   (kit12's `test_run_bs_chain_under_dash_I_refuses_without_a_go_and_runs_no_step` pattern; ⛔ never let a test run the real chain).

## Deliver
1. `kit14/` code and tests, `kit14/build/` generator + edit scripts, `kit14/KIT14.md` (what changed, how it was generated, the launch line).
2. What you could run under the memory rule, with counts; everything else marked PENDING.
3. `kit14/LAUNCH_ORDER.md`: the exact order the MM runs things in (gated driver, then prelaunch, then chain), and what each must read green.
4. A gated driver `kit14/run_kit14_checks.py` + `.cmd` that waits until free commit >= 8.0 GiB on 3 polls 120 s apart (cap 24 h), then runs
   every CPU check that does not need the GPU (tree check, argv selftest, kit tests, mutants, dry chain, G-EVAL, G-CKPT, G-SUITE run +
   compare, records gate in dry form), stopping at the first failure, writing `kit14/checks.out`, `checks.state`, `run_kit14_checks.rc`.
   Do not launch it.

## Do not edit (read only)
`kit12`, `kit13`, every other `kit*`, `mm_bs/`, `tree_bs`, `tree_bsm`, `tree_l2b`, `read_tree_l2b`, every `next_recov/*` folder,
`bs_suite/`, `l2b_suite/`, `E:/Projects/TanitAD`, `launch_gate.py`, every folder under `C:/Users/Admin/lever3/runs/`. Never touch other
sessions' processes or folders (l2-train, l7ns2, Ruled, v8proof, F:/l2_run, dagland, REFe, C:/Users/Admin/l2bce, F:/ntgate, ss_label,
x2pod, seq, a1x, r10_bindpf, TanitAstraResearch, EvalFlyWheel) or any python process you did not start.
