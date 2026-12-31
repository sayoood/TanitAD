# HANDOFF (V1 kit build)
State: kit written in `C:/Users/Admin/v1kit_work/tree/` (export of mirror c3dbc0ea + new files). Files: stack/ops/r9e3_read/{r9_pr_v1,r9_pr_v1_rule,r9_pr_v1_train_inputs}.py, r9_pr_v1_thor.sh; stack/tests/test_r9_pr_v1{,_rule,_train_inputs}.py; this dir: V1_RUNBOOK.md, AMBIGUITIES_V1.md.
Tests: see the hand-back (rule tests pass; the torch-based tests need >= 6 GB commit headroom, which the dev box did not have on 2026-12-05).
Next step: run `pytest -q tests/test_r9_pr_v1.py tests/test_r9_pr_v1_train_inputs.py tests/test_r9_pr_v1_rule.py` from `stack/` under the memgate (`C:/Users/Admin/v1kit_work/bin/memgate.py 6`) with the tanitad venv `-I`; then the MM lands the files (3 modules + sh + 3 tests + the two docs) and, when Thor frees, follows V1_RUNBOOK.md.
Cleanup owed by the next session: `C:/Users/Admin/v1kit_work/{tree,bt1,bin}` (re-creatable by `git archive c3dbc0ea`; the kit files must be copied out first).

## MM addendum (2026-12-05 ~23:00Z)

* The torch tests HAVE now run: 31/31 pass (13 + 14 + 4), after four first-run fixes: `--expect-eval-clips`; the window-rule test value; the fit-test regime (diag_fit.log); a real S6 like-dump in the apply test.
* `select`: the digest is now over the RAW ids (AMENDMENT 2 sec. 2; check_digest.log MATCH). The rule-table gaps are mapped beside the sealed reading (AMENDMENT 2 sec. 1).
* Still unexecuted: the Thor runner (its smoke phase is the first real test).
