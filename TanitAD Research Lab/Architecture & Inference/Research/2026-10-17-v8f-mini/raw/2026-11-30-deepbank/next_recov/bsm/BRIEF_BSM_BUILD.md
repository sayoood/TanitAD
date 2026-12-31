# BRIEF: BSM mechanism build in a scratch tree (MM, 2026-12-19)

## Operating rules (binding)
1. STAGE NOTHING, PUSH NOTHING. No `git add`, commit, push or branch switch anywhere. Write only under
   `F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsm/` and the new tree `F:/TanitAD-scratch/rollhist/deepbank/tree_bsm/`;
   own scratch under `F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsm/tmp/`. The MM banks and lands.
2. END WITH A DELIVERABLE MANIFEST (every artifact, where it lives, single-copy items marked).
3. QUOTE ONLY PRIMARY SOURCES (file:line, raw JSON). Mark anything unchecked UNVERIFIED.
4. FAIL LOUD. Do not narrow scope silently.
5. TOKEN BUDGET. grep / head / sed -n only; never read a large file whole (the trainer is ~4,500 lines). Hand-back <= 300 words + paths.
6. Delete only your own temp, by literal absolute path, each logged (path, size) in `F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log`.
7. CPU ONLY, LOW MEMORY. `CUDA_VISIBLE_DEVICES=-1`; never touch `C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock`; no real-data run, no
   bank load; synthetic batches only. Free commit is about 3 GiB now (a kernel pool leak; other sessions' jobs are waiting too).
   ⛔ Run pytest ONLY when free commit (`powershell -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB"`, GiB)
   is >= 8.0 at the moment you start. Below that, do not run it: write the gated driver of step 6 instead and say so in the hand-back.
8. Never type `python -` (stdin) in any form. Scripts with quotes or backslashes go through a file. Python is
   `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -X utf8 <file>`. pytest `--basetemp` needs its parent folder created first.
9. No foreground sleep loops. Do not wait on anything longer than 4 minutes: write the driver and end.

## Goal
The design is frozen in `F:/TanitAD-scratch/rollhist/deepbank/next_recov/l2/PREREG_L2_BSM.md` (sha256 8d24c57c...). Read its
"Mechanism", "Controls C2/C3" and "Changes" sections first and build exactly that, no more. One new trainer flag
`--along-sup-code {any, own}` (default `any`): at `own`, the B-s head's supervised term counts only rows where the code O read in that
loss call equals T's own code in that call. Nothing trains.

Read first (do not edit): `next_recov/bs/SCOUT_BS.md` (how B-s was built, the hop trace), `next_recov/bs/run_bs_mutants.py`,
`tree_bs/stack/scripts/v8f_mini_train.py` lines ~1845-1960 (along_sup_labels, along_sup_term, AlongSup, make_along_sup, bad_along_sup)
and the loop lines that call them (grep `asup`), `tree_bs/stack/tests/test_v8f_along_sup.py`, and in
`tree_bs/stack/tanitad/models/v8f_mini.py` `_forward` (~line 863: `use_t`, `code`, `self.run_t`, `self.run_o`) and `code_mix_probe`
in the trainer (~line 2127, it already captures T's own code by wrapping `run_t`). All paths under `F:/TanitAD-scratch/rollhist/deepbank/`.

## What to build
1. `tree_bsm` = a copy of `tree_bs` (stack 160 MB, plus `taniteval` and `TanitAD Research Lab` as in tree_bs). Record the sha256 of every
   file you change or add, before and after, in `bsm/TREE_BSM_DIFF.json`. ⛔ The model file `stack/tanitad/models/v8f_mini.py` stays
   byte-identical (check its sha256 at the end).
2. THE PATCH in `tree_bsm/stack/scripts/v8f_mini_train.py` only:
   * argparse `--along-sup-code`, choices `("any", "own")`, default `any`; its FLAG_CHECKS entry next to `w_along_sup`
     (`"along_sup_code": "alongsup:along_sup_code"`), and the dest in `WM_ONLY_DEFAULT_DESTS` if `along_sup_windows` is there.
   * The stage captures, on the LIVE model, T's own code (`model._code_pred(<run_t output>)`) and the `code` argument handed to `run_o`,
     by instance-attribute wrappers attached in `attach` and removed in `detach` (after every probe, like the hook). Exactly one capture of
     each per loss call, else raise with a unique marker string. `own_row = (code_read == own_code).all(-1)`.
   * At `own`, the mask passed to `along_sup_term` is `ok & own_row`; new log key `along_sup_tf` = swapped rows removed by the mask in the
     log interval (reported as 0 at `any`, but only on lever-ON runs, exactly as `along_sup_n` is). `built_levers()` gains `along_sup_code`.
   * `bad_along_sup` refusals: `own` with W 0; `own` with a p_gt schedule constant at 0; `own` with `--o-interface cut`; `own` with
     `--code-mix kind`; and declared `along_sup_code` != built.
   * ⛔ Add lines; do not change the text of existing lines unless unavoidable. Before you finish, grep `tree_bs/stack/tests` for the
     literal text of every existing line you changed (tests pin trainer source text, e.g. `test_v8f_t2bank.py` pins the
     `declared_vs_built(...)` call) and list each hit.
   * A probe function `along_sup_code_probe(model, batch, cfg)` for the GPU smoke (C2): a teacher-forced forward of a COPY of the built model
     at p_gt 0.5 (own generator), requiring every labelled row reads exactly own or exactly the label code (use `model._code_gt`), the mask True
     exactly on own and unlabelled rows, at least one row of each kind, and the masked term equal to a hand recomputation to 1e-6. Wire it where
     the B-s `along_sup` probe is wired in the selfcheck (grep `along_sup` near the selfcheck/probe code), lever-ON only.
3. TESTS `tree_bsm/stack/tests/test_v8f_along_sup_code.py`:
   (a) `any` gives tree_bs's total loss and gradients bit for bit on a synthetic batch (same seed);
   (b) at `own` with p_gt 0.5 the mask equals the probe's own-row classification exactly, removes at least one swapped row, keeps at least one;
   (c) at `own` with p_gt 0.0 (forced in the test) the term equals `any`'s exactly (no row is teacher-forced);
   (d) the head gets a non-zero gradient from the term at `own`; a parameter the term cannot reach reads exactly 0.0;
   (e) each refusal of step 2 raises or is listed by `bad_along_sup`;
   (f) the probe passes on a correct model and FAILS when the mask is replaced by all-True;
   (g) `test_v8f_along_sup.py` and `test_v8f_along_head.py` still pass on tree_bsm.
4. `bsm/run_bsm_mutants.py` (from `bs/run_bs_mutants.py`): at least 8 mutants on the new lines (mask not applied; mask inverted; wrappers never
   attached; own code captured from the label instead of T; `along_sup_tf` not logged; flag dropped from built_levers; a refusal deleted; the
   probe's own-row check deleted), each RED on `test_v8f_along_sup_code.py`; the unmutated control GREEN. Result `bsm/MUTANTS_RESULT_BSM.txt`.
5. `bsm/SCOUT_BSM.md`: the hop trace argparse -> namespace -> stage -> mask -> term -> total -> backward (file:line each hop); the MEASURED
   test table (or "not run: memory"); the pin grep list of step 2; the share of swapped rows the mask removes on a synthetic batch at p_gt 0.2;
   what the launch kit must add (G-DVB entry for `along_sup_code` in the kit checker; the probe in the GPU smoke; the run-record check of C3).
6. If memory kept you from running tests: `bsm/run_bsm_tests.cmd` + `bsm/run_bsm_tests.py` that wait (poll every 120 s, up to 12 h) until free
   commit >= 8.0 GiB on 3 polls in a row, then run, in order and stopping at the first failure: the three test files of step 3, then the
   mutants; writing `bsm/tests.out`, `bsm/tests.state` per step and `bsm/run_bsm_tests.rc` at the end (0 = all green). Do not launch it.

## Do not edit (read only)
`tree_bs`, `tree_l2b`, `read_tree_l2b`, `tree_recov_f`, every `kit*` folder, every other `next_recov/*` folder, `E:/Projects/TanitAD`,
`launch_gate.py`, every folder under `C:/Users/Admin/lever3/runs/`. Never touch other sessions' processes or folders (l2-train, l7ns2,
Ruled, v8proof, F:/l2_run, dagland, REFe, C:/Users/Admin/l2bce, F:/ntgate, ss_label, x2pod, seq, a1x, r10_bindpf, TanitAstraResearch,
EvalFlyWheel) or any running python process you did not start.
