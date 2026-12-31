# HANDOFF_T8KIT (T8 launch kit, CPU build), written 2026-12-06 by the T8 kit agent

## State
* Kit built and tested in `F:/TanitAD-scratch/rollhist/deepbank/kit8/` (one page: `KIT8_LAUNCH.md`). Nothing trained, minted, launched, locked, staged, committed or pushed. PI-go record `records/PI_GO_T8.json` does NOT exist (only the MM writes it).
* Results: `MUTANTS_RESULT_T8.txt` (checker mutants), `T7GATE_ON_T8_CHECKER.txt` (kit7's gate tests against the T8 checker), `CHAIN_DRY_RESULT_T8.txt` (chain dry test + 6 chain mutants), `DRY_PLUMBING_T8_GREEN.txt` / `DRY_PLUMBING_T8_MUTANTS.txt` (real mint path on synthetic selfcheck + C5, real reused G-EVAL/CKPT/SUITE), `records/TREE_OK_T8.json`.

## Exact next step
After the PI's GPU go: the MM writes `records/PI_GO_T8.json` (schema in KIT8_LAUNCH.md), then
`python F:/TanitAD-scratch/rollhist/deepbank/kit8/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/kit8/run_t8_chain.cmd`
Watch `C:/Users/Admin/deepbank/t8_chain.out` (a fresh agent or a script; never a waiting agent). After `ARM_DONE` for both arms, the read agent follows the "Read side" list in KIT8_LAUNCH.md.

## Do not
Edit kit7, tree_recov, launch_gate.py, models/__init__.py, v8f_t1_eval.py; write a token or the go record by hand; touch `C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock`.

## Deletions
Own scratch (`C:/Users/Admin/t8kit_tmp`: pytest basetemps, trial mutant copies, dry-plumbing scratch) deleted at the end; each deletion is in `deepbank/DELETIONS.log`.
