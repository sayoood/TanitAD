# BRIEF: kit11, the B-hd launch kit (MM, 2026-12-10)

## Operating rules (binding)
1. STAGE, NEVER PUSH, and for THIS package: do NOT `git add` either. The deep-bank kits live on F: only; the MM banks them with its
   own lander. Do not commit, push or switch branches. Every file you write goes under
   `F:/TanitAD-scratch/rollhist/deepbank/kit11/` (records under `kit11/records/`), or own scratch under `F:/TanitAD-scratch/kit11_tmp/`.
2. END WITH A DELIVERABLE MANIFEST (every artifact and where it lives; mark single-copy items).
3. ESCALATE INTEGRATION in your hand-back headline; never "please merge" in a README.
4. QUOTE ONLY PRIMARY SOURCES (raw JSON, source code, frozen prereg). Mark anything unchecked UNVERIFIED.
5. FAIL LOUD. Do not narrow scope silently.
6. TOKEN BUDGET. A job > ~4 min runs detached (WMI launcher `kit10/launch_wmi.py <cmd>` as kit10 does); then write a <= 2k-token
   `kit11/HANDOFF_KIT11.md` (state, paths, exact next command) and END. Use grep/head/tail; never read a large file whole.
   Hand-back <= 300 words + file paths.
7. Delete only your own temp, by literal absolute path, each logged (path, size) in
   `F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log`.

## Goal
Build the launch kit for arms `BHD_s0`, `BHD_s1` of `F:/TanitAD-scratch/rollhist/deepbank/next_recov/l2/PREREG_L2_BHD.md`
(FROZEN, sha256 `7705a553...`; read it first, it binds). It is a port of `kit10/` (the L2B kit, run end to end on 2026-12-08: read
`kit10/KIT10_LAUNCH.md` and `kit10/HANDOFF_KIT10.md` first). The one design change: the base arm is **T9** (dose 0.5, label
speed_v1; argv of record `C:/Users/Admin/lever3/runs/T9_sK/argv.json`; kit `kit9/`), not T6. Nothing trains, mints a real token,
takes the GPU lock, creates `C:/Users/Admin/lever3/runs/BHD_s*`, or writes the go record.

## Do not edit (read only)
kit2 ... kit10, `tree_l2b`, `tree_recov_f`, `read_tree_l2b`, `E:/Projects/TanitAD`, `launch_gate.py`, every run folder under
`C:/Users/Admin/lever3/runs/`, `C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock` (never force it). Never touch other sessions'
processes or folders (l2-train, l7ns2, Ruled, v8proof, F:/l2_run, dagland, REFe, F:/ntgate, ss_label, x2pod, seq, a1x, r10_bindpf).

## What to build (each item mirrors a kit10 file; keep kit10's structure and names with l2b -> bhd)
1. `bhd_argv.py` render / verify / selftest: `BHD_sK` = T9_sK's argv of record with EXACTLY two changes, `--out` ->
   `C:/Users/Admin/lever3/runs/BHD_sK/train` and `--along-head on` appended. The T9 side is checked first by
   `kit9/t9_argv.verify_one` (imported read only). Pins: dose 0.5, T9's label flag(s) and label cache exactly as T9's, 3,000 steps,
   the seed, T6's deep bank by path + sha256. `render --out-dir DIR` trial renders only (no run folder). Mutant checks in the selftest.
2. The checker `dscale10k_check_bhd.py`, derived by asserted exact replacements (as `kit10/patch_checker_l2b.py` does) from the
   L2B or the T9 checker, whichever needs fewer replacements; say which and why. Kind `BHD`; pair = T9_sK; required check
   `C-BHD-PINS`: `--along-head` exactly [on]; dose [0.5]; the label / cache flags equal T9's; the bank by literal path + sha256;
   tree named `tree_l2b` with the 3 patched files at FULL sha256; the selfcheck pins of `C-L2B-PINS` (declared_vs_built PASS,
   along_head on, along_zero_init, along_head_probe pass / identity 0.0 / bias_x_err <= 1e-4 / loss_grad_last_layer > 0 /
   control_y_head_grad == 0.0 / control_prior_grad == 0.0, all recomputed from the numbers). **G-HYG MEASURED:** params = T9's
   groups + ALONG 262,657; take T9's groups and `n_params_trainable` from T9's own smoke selfcheck record (find it under
   `C:/Users/Admin/lever3/runs/T9_sK/selfcheck/` or `kit9/records/`), never from analysis. Any C5 / T9-share rule that kit9 had and
   kit10 removed: decide from the prereg and say what you did.
3. Tree identity `bhd_tree.py`: `tree_l2b` vs `F:/TanitAD-scratch/rollhist/deepbank/tree_recov_f` (kit10's `l2b_tree.py` points
   at `C:/Users/Admin/deepbank/tree_recov`, which was deleted on 2026-12-08 after a file-by-file sha256 check against tree_recov_f,
   `kit10/records/move_c_trees.json`): exactly the 3 patched files differ; manifest must equal `c81acc5a...` -> `records/TREE_OK_BHD.json`.
4. Records: prereg R6 reuses kit10's `records/gsuite_l2b.json`, `geval_l2b.json`, `gckpt_l2b.json` only if the tree_l2b manifest
   on disk equals the one they name. The records gate checks that, reading them in place (do not copy them).
5. Smoke recorder, mint / run wrappers, evidence builder (commit string `TREE_L2B@c81acc5a+along_head_BHD`), token-gated
   `bhd_arm_run.py` with prereg C3 (along_head.2.weight non-zero, every along_head.* parameter has optimiser state, strict load).
6. Chain `run_bhd_chain.py/.cmd` as kit10's: log `C:/Users/Admin/deepbank/bhd_chain.out`, rc `C:/Users/Admin/deepbank/bhd_chain.rc`,
   step logs `C:/Users/Admin/deepbank/bhd_logs/`, done markers `C:/Users/Admin/deepbank/done_bhd/`, ARM_DONE per arm. It refuses
   (`ZZ BHD CHAIN REFUSED ZZ`, rc 3) without `kit11/records/PI_GO_BHD.json`, which the MM alone writes (a test pins that no kit
   file writes it). Memory gates and retries as kit10.
7. Tests (all CPU, `CUDA_VISIBLE_DEVICES=-1`): argv selftest; `test_bhd_gate.py` whole file; mutants run (control green, every
   mutant RED; include: T9 argv under the BHD name, head off, dose 0.1, label missing, T6 as the pair, tree_recov as root, a probe
   bar broken, the probe missing); kit7 / kit8 / kit9 / kit10 gate tests against the BHD checker; dry mint plumbing green + its
   mutants; the chain dry test. Results in `kit11/*_RESULT_BHD.txt`.

## Environment traps (from this machine's memory)
* Python: `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I <file>`. NEVER `python -` or a stdin heredoc (it hangs as a REPL and
  fills C:). Write a script file, then run it.
* Windows PYTHONPATH separator is `;`. `subprocess.run(text=True)` needs `encoding="utf-8", errors="replace"`.
* pytest `--basetemp` on F: under `F:/TanitAD-scratch/kit11_tmp/` (C: is ~16 GB and shared; E: is full). Tests that create git
  repos fail on F: (Permission denied in fixtures): for those only, basetemp `C:/Users/Admin/deepbank/kit11_tmp_git/`, deleted after.
* No file named aux / con / prn / nul; no `*token.json` file names (use `*gatetok.json`).
* `torch.save` "badbit" means the drive is full.

## Hand-back
`kit11/KIT11_LAUNCH.md` (as KIT10_LAUNCH.md: the one launch command, the chain table, files, MEASURED test table, what remains),
`kit11/HANDOFF_KIT11.md`, and a <= 300-word reply with the manifest.
