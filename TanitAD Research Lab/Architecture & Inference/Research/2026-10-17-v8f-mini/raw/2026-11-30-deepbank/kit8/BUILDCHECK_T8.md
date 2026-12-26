# BUILDCHECK_T8 (CPU only, 2026-12-06; nothing trained, minted, launched, staged or committed)

Serves `next_recov/PREREG_SPEEDDB.md` (arms T8_s0 / T8_s1 = T6's argv + `--dagger-label speed_v1`). Trainer tree checked: `C:/Users/Admin/deepbank/tree_recov` (T7's; blob-equal to `recov/tree_recov` per `kit7/TREE_OK.json`, MEASURED). Folder: `F:/TanitAD-scratch/rollhist/deepbank/kit8/`.

## Verdicts
| # | task | verdict |
|---|---|---|
| 1 | label identity | **IDENTICAL** for the labeller; the installer and attach path differ from RL's only by additive code whose defaults reproduce RL |
| 2 | tick-3 coverage | **COVERED**: speed_v1 labels 97.5 / 96.6 / 97.9 % of the sampled ok records at ticks 1 / 2 / 3 |
| 3 | reachability | **REACHABLE**, gradient difference non-zero, zero control exactly 0, install-line mutant RED; **no label-cache flag required** |
| 4 | argv | **PASS**: `t8_argv.py` render / verify / selftest (30 of 30 checks incl. 14 refused mutants per arm) |
| 5 | launch gate | trainer-side G-DVB entry **YES**; `launch_gate.py` carries no label-specific entry, and the arm checker has no T8 kind yet (see 5) |

## 1. Label identity (MEASURED)
* RL's code: RL_s0 checkpoint (`read/ckpts/RL_s0/ckpt_last.pt`, torch.load CPU) records `dagger = {dagger_label: speed_v1, dagger_p 0.1, dagger_bank_readout causal_g1x, ...}` and `dagger_totals = {n 15,411, label_replaced 15,038}`. The RL build's file hashes are listed in the RECLAB `CHANGED_FILES.txt` (sha256 prefixes a94d2b52 recovery, 6a9d50be dagger, 48cbec97 trainer); `git show cf27dbb7:` (the landing commit) hashes to exactly those three (`v8f_recovery.py a94d2b52...`, `v8f_dagger.py 6a9d50be...`, `v8f_mini_train.py 48cbec97...`). Chain: ckpt records the arm, CHANGED_FILES records the build, cf27dbb7 equals the build. The pod's own tree was not re-read (INHERITED link between the pod run and CHANGED_FILES).
* `t8_labeldiff.py` -> `LABELDIFF.json`, AST per top-level def / constant, cf27dbb7 vs tree_recov. `v8f_recovery.py`: every speed_v1 unit is `same` (`speed_label` rec:287, `label_steps` :266, `arc_from_label` :255, `label_bank` :333, `speed_census` :378, `violations` :82, `label_speed` :98, `human_label` :51, `A_LABEL` :263, `A_LIM/K_LIM/F_LIM/MARGIN/LADDER/...` :22-39, `SPEED_STATUSES` :252). Only differences: `DAGGER_LABELS` gains `kin_v1`, `recov_v1`, and added kin_v1 / recov_v1 code (28 units). `v8f_dagger.py`: the 70 same units include `DaggerBank.candidates` (:336); 24 differ or are new, all from later commits: KINCACHE (`write/read_label_cache`, `label_cache_identity`), ROLLADD (`DAGGER_MODES`, `append_rows`, `DaggerSwap.mode`), KINPUT (`DAGGER_BASES`, `swap_rows(..., base)`), KINLAB (`attach_recovery(kin, kind)`, `label_kind`, `rl_kin`). Read of each diff hunk (`diff cf27dbb7 vs tree`): `DEFAULT_MODE = swap` and `DEFAULT_BASE = own` reproduce RL's overwrite-in-place swap and own-state `base`; `label_kind` returns `speed_v1` when `kind` and `kin` are None; the install line `gt[rows[hm]] = ...` (`v8f_dagger.py:650`) and the `s_h` re-derive line (:651) are the same text as RL's.
* Numeric identity: `t8_census.py` runs BOTH `label_bank`s (tree_recov and RL's `rec_rl_cf27dbb7.py`) on the same 2,400 records: `slot`, `label`, `status_counts`, `census` all bit-identical (`CENSUS_T8.json: bit_identical_recov_vs_rl_on_sample`, MEASURED).
* Not covered by the identity: RL's TRAINER (cf27dbb7) vs tree_recov's trainer differ by later flags (cache, kin-tb, mode, base); each defaults to RL's behaviour (`--dagger-label-cache ""`, `--dagger-mode swap`, `--dagger-base own`), and the T6 argv of record names none of them.

## 2. Tick-3 coverage, T6 bank s0 shard 0 (`CENSUS_T8.json`, MEASURED; seeded sample 800 ok records per tick, rng seed 0, 28 s wall)
| tick | records | ok share of records | labelled in sample (emitted + identity) | speed_v1 label share of ok | projected share of ALL records | refusals (sample) |
|---|---|---|---|---|---|---|
| 1 | 246,239 | 84.6 % | 780 / 800 (343 relabelled, 437 identity) | 97.5 % | 82.5 % | path_exhausted 11, refused_infeasible 9 |
| 2 | 246,239 | 66.8 % | 773 / 800 (570, 203) | 96.6 % | 64.5 % | path_exhausted 13, refused_infeasible 14 |
| 3 | 246,239 | 46.7 % | 783 / 800 (639, 144) | 97.9 % | 45.7 % | path_exhausted 10, refused_infeasible 7 |
Reading: tick 3 is labelled at the same 97 to 98 % rate as ticks 1 and 2; the loss at tick 3 is the matcher's (ok share 46.7 %), not the labeller's. A refused ok record keeps its human label and stays eligible (speed_v1 leaves the eligible index unchanged, `ctl n_eligible_after == n_eligible` asserted in the test). Relabelled (differs from human) share of ok in the sample 64.7 %. Labeller cost: the cold sample took 28 s, almost all clip reads (the second, warm pass of RL's labeller 0.2 s for 2,400 records); a full-bank load without a cache is clip-read-bound (ESTIMATED, not run).

## 3. Reachability on tree_recov (`test_t8_speed_v1.py`, whole file, `pt_t8_r2.log`: 5 passed, 38 s, MEASURED)
Hops (file:line in tree_recov): `--dagger-label` argparse `v8f_mini_train.py:255` -> `make_dagger` / `load_dagger_bank` branch `:651`, `DR.label_bank` at `:669` -> `bank.attach_recovery(...)` `:679` -> `DaggerBank.rl` / `rl_has` (`v8f_dagger.py:295`, gather :354) -> `DaggerSwap.apply` -> `swap_rows` install `v8f_dagger.py:650` -> `gt`, `s_h` -> `model.loss` -> gradient; probe `v8f_mini_train.py:3000` (`rl_keys`), counter `:3858`.
* Reach (test_r): 24 rows replaced, 23 of 24 changed `gt`, `n_emitted` 364 (status: emitted 303, identity 61, path_exhausted 12, refused_infeasible 7), **gradient difference 2.0251 (> 0)**, ade 16.064 vs human 17.920, G-LIVE probe `rl_label_rows_changed > 0`.
* Zero control (test_z): `--dagger-label` human vs human: **exactly 0 replacements, `gt` the same object, ade difference 0.0, gradient difference exactly 0.0**; also the same human batch twice reads exactly 0.0 in test_r.
* Mutation (test_m): a copy of `v8f_dagger.py` with the single install line (`INSTALL_MARK`, :650) deleted -> `reach()` raises `gt of the swapped rows differs from the human label` = RED (`MUTANT_RED.txt`); the real code is green in the same test first.
* test_d: flag default is human; speed_v1 builds with NO `--dagger-label-cache` (`bank.label_cache is None`, G-DVB clean, labels attached); declared-speed_v1 / built-human, the reverse, and speed_v1 at `--dagger-p 0` are each refused by `dvb`.
* test_s: the trainer's own `TR.main` run (3 steps): `dagger_label_replaced > 0` under speed_v1, 0 under human.
* Cache requirement: `v8f_mini_train.py:632` and `:762` make the cache optional (valid WITH speed_v1, refused with human); the labeller runs at load otherwise (`:651` branch, `else: res = DR.label_bank`). So T8 needs **no** cache flag; one may be added for speed (T7 used one) but is not required, and adding it widens the argv diff.
* First run `pt_t8_r1.log`: 1 failed (my test read `last["n_label_replaced"]` after the G-LIVE probe had reset it); fixed in the test (capture before the probe), second run all green. The tree was not touched.

## 4. Argv (`t8_argv.py`; `argv_T8_s0.json`, `argv_T8_s1.json` rendered into kit8 only, `--out-dir`; the run folders under lever3/runs were NOT written)
T8_sK = T6_sK's argv of record (`C:/Users/Admin/lever3/runs/T6_sK/argv.json`) with `--out -> C:/Users/Admin/lever3/runs/T8_sK/train` and `--dagger-label speed_v1` appended. `verify`: T8_s0 PASS, T8_s1 PASS, only `--out` and `--dagger-label` differ from T6's tokens, T6's own control b4 holds. `selftest`: ZZ T8 ARGV SELFTEST PASS (clean + 14 mutants per arm all refused: T6 argv, label human / kin_v1 / recov_v1, second flag, dose, steps, seed, extra flag, cache added, dropped label, out = T6's, other bank, label twice).

## 5. Launch gate
* Trainer-side G-DVB: `FLAG_CHECKS["dagger_label"] = "dagger:dagger_label"` at `v8f_mini_train.py:103`; the declared-vs-built clause `bad_dagger` at `:737-741` (declared vs the built bank's label kind; non-default at `--dagger-p 0` refused). Proven for speed_v1 by test_d above and by `dvb(...) == []` in test_r.
* `scripts/launch_gate.py` (read-only grep): 0 hits for `dagger_label`, `speed_v1`, `recov_v1`, `kin_v1`; it has no per-label entry, the entry is the trainer's FLAG_CHECKS.
* The arm CHECKER (not launch_gate.py): `kit7/dscale10k_check_t7.py` pins RL's label (`RL_LABEL`, lines 984-985) and T7's (`T7_LABEL`, line 1001) by arm kind; the kind list (line 893) has no T8. A T8 launch needs a T8 kind there (pin `--dagger-label == speed_v1`, no cache flag, dose 0.1, T6 bank): the same patch shape as `kit7/patch_t7.py`. Not written here (outside this brief). Without that pin an argv missing the label would run T6 unchanged and pass every other gate (the R6 risk of `DRAFT_GDVB_recov_v1.md`).

## Blockers / MM decisions
* A T8 checker kind and a fresh gate token (MM, section 5); a PI GPU go (PREREG). Nothing in the tree needs a code change.
* Optional: label cache for T8 (speed; not required).

## Manifest (each only in `F:/TanitAD-scratch/rollhist/deepbank/kit8/`, not staged in the repo)
BUILDCHECK_T8.md, t8_labeldiff.py, LABELDIFF.json, t8_census.py, CENSUS_T8.json, rec_rl_cf27dbb7.py (cf27dbb7's `v8f_recovery.py`, sha256 a94d2b52...), peek_rl.py (RL checkpoint dagger record read), test_t8_speed_v1.py, run_t8_tests.sh, pt_t8_r1.log, pt_t8_r2.log, MUTANT_RED.txt, t8_argv.py, argv_T8_s0.json, argv_T8_s1.json.
Deleted: `C:/Users/Admin/t8_tmp/` (pytest basetemps bt_r1, bt_r2 and two git exports, 366 MB; re-creatable), logged in `deepbank/DELETIONS.log`.
