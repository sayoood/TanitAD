# BRIEF: kit12, the B-s launch kit (MM, 2026-12-10)

## Operating rules (binding)
1. STAGE NOTHING, PUSH NOTHING. Do not `git add`, commit, push or switch branches. Every file you write goes under
   `F:/TanitAD-scratch/rollhist/deepbank/kit12/` (records under `kit12/records/`), or own scratch under
   `F:/TanitAD-scratch/rollhist/deepbank/kit12/tmp/`. The MM banks it.
2. END WITH A DELIVERABLE MANIFEST (every artifact and where it lives; mark single-copy items).
3. ESCALATE INTEGRATION in your hand-back headline; never "please merge" in a README.
4. QUOTE ONLY PRIMARY SOURCES (raw JSON, source code, records). Mark anything unchecked UNVERIFIED.
5. FAIL LOUD. Do not narrow scope silently.
6. TOKEN BUDGET. A job > ~4 min runs detached (WMI launcher `F:/TanitAD-scratch/rollhist/deepbank/kit10/launch_wmi.py <cmd>`);
   then write a <= 2k-token `kit12/HANDOFF_KIT12.md` (state, paths, exact next command) and END. Use grep/head/tail; never read a
   large file whole. Hand-back <= 300 words + file paths.
7. Delete only your own temp, by literal absolute path, each logged (path, size) in
   `F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log`.
8. NOTHING TRAINS, nothing mints a real token, nothing takes the GPU lock, nothing creates `C:/Users/Admin/lever3/runs/BS_s*`,
   and no kit file writes `kit12/records/PI_GO_BS.json` (the MM alone writes it after the PI's go; a test pins this).

## Goal
The launch kit for arms `BS_s0`, `BS_s1` of option 1 on `next_recov/PI_CARD_BHD_AFTER.md` (B-s: the along head with its own
supervised loss). It is a port of `kit11/` (the B-hd kit, run end to end on 2026-12-10; read `kit11/KIT11_LAUNCH.md`,
`kit11/HANDOFF_KIT11.md` and `kit11/BRIEF_KIT11.md` first). B-s itself is built and tested in `tree_bs`: read
`next_recov/bs/SCOUT_BS.md` and `next_recov/bs/TREE_BS_DIFF.json`. The PI's go has NOT been given; the kit must be ready for it.
(All relative paths are under `F:/TanitAD-scratch/rollhist/deepbank/`.)

## The design differences from kit11 (everything else mirrors kit11, names bhd -> bs)
1. ARGV: `BS_sK` = T9_sK's argv of record (`C:/Users/Admin/lever3/runs/T9_sK/argv.json`, checked first by kit9's verify) with
   `--out C:/Users/Admin/lever3/runs/BS_sK/train` and four flags appended: `--along-head on --w-along-sup W --along-sup-windows K`.
   W and K are parameters of render (defaults W 1.0, K swap; option 2 of the card is K all). Pin them in the argv record.
2. TREE: `tree_bs` = `tree_l2b` with `stack/scripts/v8f_mini_train.py` changed (sha 9be49cfa...) and
   `stack/tests/test_v8f_along_sup.py` added (sha 53c953b9...); `bs_tree.py` proves exactly that against `tree_l2b` and records
   the tree_bs manifest in `records/TREE_OK_BS.json`. Only `tree_bs/stack` exists; check how kit10 / kit11 handled taniteval for the
   gate (tree_l2b has it) and make the gate see the same taniteval (read only, by path, never copied unless the gate requires a
   real tree; then say so and copy into tree_bs with a sha check).
3. GATE RECORDS: the trainer changed, so kit10's `records/gsuite_l2b.json`, `geval_l2b.json`, `gckpt_l2b.json` do NOT carry over.
   Find the producers kit10 used for them, port them to tree_bs, and run them (detached if long; G-SUITE must be clean-tree with
   0 regressions against tree_l2b's own suite result, plus the 11 new tests). Records `records/gsuite_bs.json`, `geval_bs.json`,
   `gckpt_bs.json` naming the tree_bs manifest.
4. CHECKER `dscale10k_check_bs.py` derived by asserted exact replacements from kit11's BHD checker. Kind `BS`; pair = T9_sK;
   `C-BS-PINS` = C-BHD-PINS plus `--w-along-sup` exactly [W] and `--along-sup-windows` exactly [K]; G-DVB entries for BOTH new
   flags, read from the built run's selfcheck / summary levers (`levers.along_sup`, see SCOUT_BS.md), never from the argv alone;
   G-HYG params equal BHD's (7,477,152 trainable; the loss adds no parameters: verify, do not assume).
5. GPU SMOKE: kit11's smoke plus an `along_sup_probe` on the real argv: the term is finite and logged; on swapped rows it is
   non-zero; the head's gradient from the term alone is non-zero; a control parameter it cannot reach reads exactly 0.0; and the
   real-bank label check: for the rows the probe swaps, dv_tgt = logged speed minus the bank record's own speed, recomputed
   independently from the bank record and the logged kin3, max abs difference <= 1e-5. Record n rows, mean, median abs of dv_tgt.
6. RECORDS GATE: refuses unless `next_recov/l2/PREREG_L2_BS.md` exists and its sha256 equals `PREREG_L2_BS.sha256` (the MM writes
   both at the go), and `records/PI_GO_BS.json` exists with arms BS_s0/BS_s1 and W/K equal to the rendered argv.
7. CHAIN `run_bs_chain.py/.cmd` as kit11's: log `C:/Users/Admin/deepbank/bs_chain.out`, rc `C:/Users/Admin/deepbank/bs_chain.rc`,
   step logs `C:/Users/Admin/deepbank/bs_logs/`, ARM_DONE per arm, test basetemps on C: deleted at the end by literal path (as kit11).
   kit11's shim tests (kit7/8/9 gate tests pointed at the tree_recov junction) and the kit10 / kit11 gate tests run against the BS
   checker.
8. TESTS (CPU, `CUDA_VISIBLE_DEVICES=-1`): argv selftest; `test_bs_gate.py`; mutants (control green, every mutant RED; include: the
   BHD argv under the BS name, w 0.0, windows flipped, flag missing from levers, tree_l2b as root, the along_sup_probe missing, the
   real-bank check broken, the PI_GO_BS writer present in a kit file); the chain dry test. Results `kit12/*_RESULT_BS.txt`.
   `kit12/KIT12_LAUNCH.md`: the one launch command, the chain table, files, MEASURED test table, what remains.

## Do not edit (read only)
kit2 ... kit11, `tree_l2b`, `tree_recov_f`, `read_tree_l2b`, `tree_bs` (except a sha-checked taniteval copy if item 2 needs it),
`next_recov/`, `E:/Projects/TanitAD`, `launch_gate.py`, every folder under `C:/Users/Admin/lever3/runs/`,
`C:/Users/Admin/qland/` (all of it), `C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock` (never force it). Never touch other
sessions' processes or folders (l2-train, l7ns2, Ruled, v8proof, F:/l2_run, dagland, REFe, F:/ntgate, ss_label, x2pod, seq, a1x,
r10_bindpf) or any running python process.

## Environment traps (from this machine's memory)
* Python: `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I <file>`. NEVER `python -` or a stdin heredoc. Write a file, run it.
* `python -I` drops the script's own folder from sys.path, and pytest adds it, so tests cannot see a missing sibling import: every
  kit script that imports a sibling inserts its own folder into sys.path, and one test runs each entry script under `-I` as a
  subprocess (`--help` or a dry mode) to prove it imports. (The B-hd read crashed on exactly this today.)
* Windows PYTHONPATH separator is `;`. `subprocess.run(text=True)` needs `encoding="utf-8", errors="replace"`.
* pytest `--basetemp` under `kit12/tmp/`; tests that create git repos fail on F: (Permission denied): for those only, basetemp
  `C:/Users/Admin/deepbank/kit12_tmp_git/`, deleted after. C: has ~12 GB and F: ~9 GB free; keep temp small and delete it.
* Free commit: wait while below 14 GiB before any pytest or suite run (another session may be training on this box).
* No file named aux / con / prn / nul; no `*token.json` file names (use `*gatetok.json`). `torch.save` "badbit" = drive full.

## Hand-back
`kit12/KIT12_LAUNCH.md`, `kit12/HANDOFF_KIT12.md`, and a <= 300-word reply with the manifest.
