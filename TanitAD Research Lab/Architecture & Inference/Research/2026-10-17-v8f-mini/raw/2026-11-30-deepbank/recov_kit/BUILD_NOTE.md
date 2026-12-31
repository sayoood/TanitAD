# BUILD_NOTE: recov_v1 trainer tree (2026-12-03, CPU only; nothing trained, launched, minted, staged or committed)

**Integration needed (escalation):** `tree_recov` is a NEW trainer sha (4097a89e label route + recov_v1). Landing it into the repo, a fresh launch-gate token, and a PI go for the arm are the MM's. Two decisions are the MM's before an arm: (D1) ok records get recovery labels too (below); (D2) the re-anchor risk (below).

## Tree
`F:/TanitAD-scratch/rollhist/recov/tree_recov/`: tree_db layout; the 20 `stack/` files changed 97fe0a56..4097a89e are taken from 4097a89e (list: `changed_files.txt`). `check_tree_equal.py`: 3,426 files, every one blob-equal to tree_db (or 4097a89e for those 20) except the 5 edited (`EDITED.txt`); bad = []. (`logs/check_tree_equal.json`)

## Diff (recov_v1 only; existing kinds' outputs unchanged)
* `stack/tanitad/data/v8f_recovery.py` (+63): `"recov_v1"` in `DAGGER_LABELS`; `LABELLED_KINDS`; `recov_label_bank` (verbatim `recovery_label` from own pose `pose[-1,:3]` and `p10f[-1,0]` onto the logged grid, for reason ok / off_lat / off_head; slot -1 if refused); `recov_census`.
* `stack/tanitad/data/v8f_dagger.py` (21 lines): `attach_recovery(kind="recov_v1")` allows labels on off-route records and re-indexes eligibility to `ok | labelled` (line 316, runs on cache hit too); `label_kind` returns the stored kind; `LABEL_CACHE_KINDS`; cache clip-store hash covers off-route clips for recov_v1 only. `swap_rows` unchanged: it installs on `rl_has` (the install line is the existing `gt[rows[hm]] = ...`).
* `stack/scripts/v8f_mini_train.py` (18 lines): builder branch (666), attach branch (676), cache and probe/counter tuples now `DR.LABELLED_KINDS` (632, 651, 762, 3858, probe).
* `stack/tests/test_v8f_kinlab.py:84`: the pin `DAGGER_LABELS == (...)` gains `"recov_v1"` (one choice more; the only existing test edited).
* Frame: `label_own` is in the own frame; after the swap's rigid re-anchor the sample frame IS the own frame, so it installs as `gt` as it is (the human polyline is displaced by the own-minus-logged offset, as the brief asks).

## Tests (whole files, CPU, basetemp on C:)
Golden and route tests of the 6 commits on tree_recov: recovery 22, recovery_labeller 21, recovery_wiring 4, dagger_train 95 (+2 skipped: missing raw ref), kincache 24, kinlab 35, kinput 13, kintb 34, rolladd 25: **all pass, 0 fail**.
New `tests/test_v8f_recov_v1.py`: **16 passed**. (a) `:81` identity = human label bit for bit (straight and curved). (b) `:91` planted lateral/heading offsets (4 cases): first step leaves the origin, last 8 points on the polyline to <1e-6 m. (c) `:309` flag->argparse->labeller->`rl_has`->swap->`gt`->loss->gradient; control `human` reads exactly 0 replacements (`gt` the same object), same human batch twice reads exactly 0.0 gradient difference; measured: 24/24 rows changed, grad diff 145.1, ade 16.73 vs 17.92, 16 windows eligible only via an off-route label; `:315` real `TR.main` runs count replacements. (d) `:341` install-line mutant -> (c) RED ("gt of the swapped rows differs ... assert 0 > 0"); `:192` re-index mutant -> widening check RED. Real RED pytest run: `RECOV_MUTATE_INSTALL=1` -> `logs/pt_recov1_mutant_RED.log` (c fails; (d)'s own green-first step also fails, expected). (e) `:229`, `:237` default is `human`. G-DVB: `:329`.

## Kept fraction, real T6 bank s0 shard 0 (`real_bank_census.json`, seeded sample: 3,000 off-route + 1,000 ok per tick, all clips)
| tick | kept now | kept after (projected) | ceiling | off-route labelled |
|---|---|---|---|---|
| 1 | 84.6 % | 84.7 % | 85.0 % | 25.1 % of 877 |
| 2 | 66.8 % | 69.5 % | 75.7 % | 30.3 % |
| 3 | 46.7 % | 51.6 % | 74.7 % | 17.5 % |
Refusals concentrate in `no_logged_future` and `refused_infeasible`; end_edge never labelled. Runtime 5.3 ms/record on the sample (includes clip reads), projected 3,088 s for shard 0, an upper bound (clip reads not amortised): use `--dagger-label-cache`, compute outside the GPU lock.

## Open risks
* **D1 (decision):** per the brief, recovery_label runs on ok records too: 74-93 % of ok records get a recovery label (not the human one), so T6's on-route labels change. Restrict to off-route only by `RECOV_REASONS = (1, 2)` (one line). Not decided here.
* **D2:** the offset reaches no model input after the re-anchor (MM 2026-11-22 note); a 2026-12-03 probe contests it for 16-frame odometry. Not testable by wiring tests.
* Dose/draw: the eligible pool widens, so draws differ from T6 even where labels are human; the pair control is a T6 replicate.
* Refused off-route records stay cut (not given the human label). Cache header's `eligible_index_sha256` is the pre-widening index (the widening is fixed by the hashed `slot`).
* Not done: launch-gate checker edit (see `DRAFT_GDVB_recov_v1.md`), full-suite run, other 3 shards / s1 kept fractions.

## Deletions (literal paths)
`C:/Users/Admin/recov_tmp/` (pytest basetemps bt_dt, bt_recov1, bt_recov1mut, bt_recovery, bt_recovery_wiring, bt_v8f_dagger_train, bt_v8f_kincache, bt_v8f_kinlab, bt_v8f_kinput, bt_v8f_kintb, bt_v8f_rolladd; 4.2 GB total), my scratch files `probe_bank.py`, `fix1.py`, `/tmp/rec_orig.py`. Re-creatable. Nothing else.

## Manifest (all `F:/TanitAD-scratch/rollhist/recov/`, each in ONE place, not staged in the repo)
`tree_recov/` (tree), `BUILD_NOTE.md`, `DRAFT_GDVB_recov_v1.md`, `check_tree_equal.py`, `EDITED.txt`, `changed_files.txt`, `real_bank_census.py/.json`, `edit_dagger.py`, `edit_trainer.py`, `run_pytest.sh`, `run_rest.sh`, `logs/`.
