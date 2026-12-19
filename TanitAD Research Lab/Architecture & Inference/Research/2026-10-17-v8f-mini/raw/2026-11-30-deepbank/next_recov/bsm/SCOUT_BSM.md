# SCOUT_BSM: B-s with a supervision mask, `--along-sup-code {any, own}` (build agent, 2026-12-19; CPU only, nothing trained, nothing staged, NO TEST WAS RUN)

Tree `deepbank/tree_bsm` = copy of `tree_bs`. Changed: the trainer `stack/scripts/v8f_mini_train.py` (sha256 53c953b9... -> bc3376ac...) and the new `stack/tests/test_v8f_along_sup_code.py` (0e92a13f...). Model file `v8f_mini.py` byte-identical (976803aeb83f...). `diff -rq tree_bs tree_bsm` lists only those two paths. Hashes: `bsm/TREE_BSM_DIFF.json`.
The trainer patch is PURE INSERTION: `diff` shows 0 removed or changed lines (MEASURED, `diff tree_bs/.. tree_bsm/.. | grep -c '^<'` = 0).

## 1. Hop trace (all `tree_bsm/stack/scripts/v8f_mini_train.py`)
| hop | line |
|---|---|
| `ALONG_SUP_CODES = ("any","own")` | 69 |
| argparse `--along-sup-code` (default any) | 227 |
| G-DVB entry `"along_sup_code": "alongsup:along_sup_code"`; dest appended to `WM_ONLY_DEFAULT_DESTS` | 143; 1015 |
| namespace -> stage: `make_along_sup` returns `AlongSupCode(w, windows, "own")` at own, else B-s's `AlongSup` | 1968-1972; in main 3935 |
| stage: wrappers on LIVE `run_t` (captures `model._code_pred(output)`) and `run_o` (captures its `code` arg), attached in `attach`, removed in `detach`; `own_row` raises `ZZALONGSUPCODE-NOT-REACHEDZZ` unless exactly one of each | 1913-1960 |
| declared vs built + 4 refusals (own with W 0 at 1991; p_gt const 0 at 2015; o_interface cut at 2017; code_mix kind at 2019; declared != built at 2011) | `bad_along_sup` 1976-2021, called from `declared_vs_built` 2082 |
| mask: `AlongSupCode.add` -> `super().add(T, y, ok & own)` -> `along_sup_term` -> `total += w*term` | 1957-1962, 1898-1906, 1872 |
| loop: `T = asup.add(...)`, then `asup_tf["n"] += last_tf`; `T["total"].backward()` | 4267-4268, 4272 |
| log `along_sup_tf` per log interval (0 at any; lever-ON runs only) | 4311-4312 |
| record `levers.along_sup` = `asup.built_levers()` (gains `along_sup_code` AT OWN ONLY, see 2) | 4049 |
| G-LIVE probe `along_sup_code_probe` (C2) in the selfcheck, own only; stored as `selfcheck.json["along_sup_code_probe"]` | def 2024; call 4032; record 4091 |

## 2. Decisions the MM should know (deviation from the brief, flagged)
* `built_levers()` carries `along_sup_code` only at `own`. Reason: brief step 3(g) requires the old `test_v8f_along_sup.py` to pass, and its `test_e_...` asserts `levers.along_sup == {w, windows}` exactly at any. C3's `levers.along_sup == {W 1.0, swap, own}` holds at own. `bad_along_sup` reads a missing key as `any`.
* No `along_sup` PROBE exists in tree_bs's selfcheck (B-s only records the lever, SCOUT_BS 3); there was nothing to extend. The new probe is wired next to `along_head_probe`, own only. The brief's C2 wording "the `along_sup` probe" has no tree_bs referent: UNVERIFIED which probe the kit means.
* Wrappers are instance attributes; a `deepcopy` of the live model made while attached would copy closures that point at the live model. The loop makes no such copy (grep), and every probe runs before `attach` (as B-s's hook).
* Under `detach_upper` T's own code is still the pre-detach value; equality is on values, unaffected.

## 3. Tests: NOT RUN (free commit 2.67 GiB < 8.0 at the end of the build; brief rule 7)
Written, `py_compile` clean only. `tests/test_v8f_along_sup_code.py`: 12 test functions: flag/default/G-DVB entry; (a) any is B-s's class + loss and gradients equal the unmasked term, and a real 3-step trainer run equals tree_bs's log line for log line; (b) mask == independent own-row classification over 8 seeds, removes >=1 and keeps >=1 swapped row, wrappers removed on detach; add reports `last_tf` and masks the term; exactly-one-capture marker; (c) p_gt 0.0 own == any exactly; (d) head gradient non-zero, `head_o.2.*` exactly 0.0, all-False mask exactly 0.0; (e) refusals (W 0, p_gt const 0, cut, kind, built != declared both ways) + the real trainer refuses own without W; (f) probe passes, fails with an all-True mask; (g) end to end through `main` (tf key, levers, probe in selfcheck.json). UNVERIFIED: that the 24-row probe batch has swapped, labelled rows of both kinds (b, d, f, g depend on it).
Mutants: `run_bsm_mutants.py`, 15 mutants (M1-M15), every anchor occurs exactly once (checked); not run. Gated driver: `run_bsm_tests.py` + `run_bsm_tests.cmd` (not launched).

## 4. Pin grep (tests that read trainer source text)
Changed existing lines: NONE (pure insertion), so no pin text moved. The readers of trainer source: `test_v8f_t2bank.py:174-176` (declared_vs_built call, still matches `^\s+bad = declared_vs_built(...asup)$`), `test_v8f_dscale.py:122-127`, `test_v8f_flat.py:758-762`, `test_v8f_mixo.py:651-655`: all substring pins of lines that are untouched. `dests == set(FLAG_CHECKS)` pins (along_head, along_sup, dagger_train): satisfied by the new entry.

## 5. Share of swapped rows the mask removes at p_gt 0.2: NOT MEASURED (no run)
ESTIMATED (HYPOTHESIS, from `_forward` lines 1084-1085): a labelled row is teacher-forced with probability p_gt, so about 20 % of labelled swapped rows; unlabelled rows are never removed.

## 6. The launch kit must add
* G-DVB: the kit's declared-vs-built list needs `along_sup_code` (FLAG_CHECKS has it); the argv of BSM_sK must NAME `--along-sup-code own` (default any is how a lever silently does nothing).
* GPU smoke (C2): `selfcheck.json` must carry `along_head_probe` and `along_sup_code_probe` (own), both passing, on the real argv; the real-bank probe batch must hold labelled rows of both kinds (else the probe refuses and so does the launch).
* C3 run-record check: `along_sup_tf` > 0 in >= 50 of 60 log lines; `levers.along_sup == {w_along_sup 1.0, along_sup_windows swap, along_sup_code own}`; the B-s C3 items unchanged.
* New trainer sha256 and a new test file: re-run the launch_gate pin tests and G-SUITE against tree_bsm; mutants must be RED in the kit too.
