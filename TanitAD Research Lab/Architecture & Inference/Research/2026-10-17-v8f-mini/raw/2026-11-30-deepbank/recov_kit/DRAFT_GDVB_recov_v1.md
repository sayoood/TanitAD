# DRAFT G-DVB entry for `--dagger-label recov_v1` (NOT applied: `launch_gate.py` was not edited)

Status: DRAFT for the MM to land with the arm's gate patch. Evidence class: MEASURED in `tree_recov` (tests named below), INHERITED for the checker line numbers (CENSUS Q3 step 4, not re-read).

## 1. Trainer-side G-DVB (in `stack/scripts/v8f_mini_train.py`): already satisfied, no new FLAG_CHECKS row
`--dagger-label` is an existing flag with an existing row, `"dagger_label": "dagger:dagger_label"` (FLAG_CHECKS, about line 103). `recov_v1` is a new VALUE of it. declared = `a.dagger_label`; built = `DaggerSwap.built_levers()["dagger_label"]` = `DaggerBank.label_kind`, which now returns `rl["kind"]` = `"recov_v1"` (v8f_dagger.py `label_kind`). `bad_dagger` compares them and also refuses the value at `--dagger-p 0` ("declared and does nothing").
Proved by `test_v8f_recov_v1.py::test_g_dvb_refuses_recov_v1_declared_but_not_built_and_the_reverse_and_a_declaration_at_p_zero` (4 refusal directions) and by `dvb(...) == []` on the matched recov_v1 arm inside `reach_check`.

`--dagger-label-cache` (existing row `dagger_label_cache` + `dagger_label_cache_sha256`) now accepts `recov_v1` through `DR.LABELLED_KINDS`; its header covers the clip store of ok AND off-route records (test `test_cache_identity_covers_off_route_clips_round_trips_and_other_kinds_refuse_it`).

## 2. Checker-side pins (in the arm's launch-gate checker, e.g. `dscale10k_check_db.py`), proposed
| pin | value | why (risk in CENSUS Q4) |
|---|---|---|
| `--dagger-label` is in the arm's argv and equals `recov_v1` | exact | R6: the default `human` runs T6 unchanged and passes every other gate |
| `--dagger-p` | `0.1` (as T6) | dose parity with T6 |
| `--dagger-bank` / sha | the T6 bank `.../deepbank/bank/s<seed>` and its manifest sha | same bank as T6 |
| `--dagger-label-cache` | `.../recov_cache/s<seed>_recov_v1.npz` or absent; if present the file's sha256 equals `levers.dagger.dagger_label_cache_sha256` | R2/R3 |
| allowed difference to the T6 argv | exactly `--out`, `--dagger-label`, `--dagger-label-cache` | the arm is T6 plus the label |
| G-DAGGER stage | the trainer's own `--selfcheck-only`; it runs the probe, which now asserts the label reaches the batch for `recov_v1` | R5 |
| run record | `dagger_label_replaced > 0` and `dagger.speed_label.n_eligible_after > n_eligible` | R1: eligibility really widened, labels really drawn |
| profile fingerprints | the pin edit moves them: run all launch-gate test files after landing | memory note "pin edit moves profile fingerprints" |

Mutants the gate should carry (each is already a RED test in `tree_recov`): install line deleted (`test_d_mutation_deleting_the_install_line_turns_the_reachability_check_red`), re-index line deleted (`test_d_mutation_deleting_the_reindex_line_turns_the_widening_check_red`). Not covered yet: cache header not checked (the RK precedent has 25 mutants).
