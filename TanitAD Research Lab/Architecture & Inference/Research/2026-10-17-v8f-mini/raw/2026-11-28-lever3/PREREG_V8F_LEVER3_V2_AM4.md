# PREREG_V8F_LEVER3_V2 Amendment 4: the one file of the code commit outside `stack` and `taniteval`

**Frozen 2026-11-29 05:00Z, before any mint, training or rollout of this experiment.** Card of record: `PREREG_V8F_LEVER3_V2.md` (707c5225...), with Amendments 1 (64df96e4...), 2 (1b6af165...) and 3 (11122f83...). The two banks are being generated (CPU); nothing about them changes.

## Why
The card's code tree is commit `97fe0a56` exported as `stack` + `taniteval` (RH's `tree_cdb`). The trainer reads one more file of that commit: `DAGGER_EVAL_GRID` (`stack/scripts/v8f_mini_train.py:52-54`, check K-B3 at line 557) = `TanitAD Research Lab/Architecture & Inference/Research/2026-10-17-v8f-mini/raw/eval_grid_windows.json`. Without it the trainer refuses (*"the canonical eval-141 grid ... does not exist: the eval-disjointness check cannot run, and a check that cannot run is a refusal"*).

MEASURED 2026-11-29 04:52Z: the first GPU smoke (`kit/smoke_guarded.py`, dry root) was refused this way, with 27 MiB of GPU memory allocated and no step run. The pod met the same gap on 2026-11-21 and added the file to RH's `tree_cdb` (ROLLHIST Amendment 4, `raw/2026-11-20-rollhist/build/b7grid/fix_evalgrid.sh`). So RH's tree holds it, and this card's tree must hold it too.

## The change
* The dev-box tree `C:/Users/Admin/lever3/tree_cdb` gains that one file, written from the commit's own blob: `git cat-file blob 97fe0a56:<path>`.
  * git blob `c489b553fe9355cf50e6007bdf395bd4a07a6e9a`, the blob the pod's fix checked.
  * sha256 `659c3b65e364ea5de87a4e17d076eba5645df95cdcf39d8abc08caab1b2d594c`, the eval grid of Amendment 3 and of the bank generator's `--eval-grid`.
* The tree check `kit/l3_tree_prep.py` adds that path to `git ls-tree -r 97fe0a56 stack taniteval`. It still demands every blob equal and nothing extra.
  * Before the edit, the check read FAIL with exactly this path as the one extra file. That was its planted arm.
  * After the edit it reads OK: 3,408 of 3,408 files (`kit/tree_ok.json`; the prior record is `kit/tree_ok.json.before_am4`, 3,407).
* Nothing else changes: no code file, no argv, no data, no bar, no seed, no step count.

## What this does not change
The bank, the arms, the gate checks and the reads are as written in the card and Amendments 1 to 3. The file was always part of the commit the card names. This amendment makes the exported tree carry it, as RH's did.
