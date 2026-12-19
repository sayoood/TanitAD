"""MM check (no pytest, numpy only): the rewritten C2 code-probe rule on the trainer's real record shape, and the source pin of its keys."""
import re
import sys

sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr")
import bsm_read as R  # noqa: E402

GOOD = {"p_gt": 0.5, "n_labelled": 64, "n_own_rows": 20, "n_label_rows": 18, "max_abs_term_diff": 2e-8, "tol": 1e-6}
P = R.code_probe_problems
ok = []
ok.append(P({"along_sup_code_probe": GOOD}) == [])
ok.append(P({"probes": {"along_sup_code_probe": dict(GOOD)}}) == [])
ok.append(bool(P({"along_head_probe": {}})))
bad = lambda **kw: P({"along_sup_code_probe": dict(GOOD, **kw)})  # noqa: E731
ok += [bool(bad(**{"pass": False})), not bad(**{"pass": True}), bool(bad(n_own_rows=0)), bool(bad(n_label_rows=0)), bool(bad(n_labelled=0)),
       bool(bad(max_abs_term_diff=1.1e-6)), bool(bad(tol=1e-5)), bool(bad(tol=0.0)), bool(bad(p_gt=0.2)), not bad(max_abs_term_diff=1e-6),
       bool(bad(n_label_rows=True)), bool(bad(tol=float("nan")))]
for k in GOOD:
    ok.append(bool(P({"along_sup_code_probe": {x: v for x, v in GOOD.items() if x != k}})))
src = open("F:/TanitAD-scratch/rollhist/deepbank/tree_bsm/stack/scripts/v8f_mini_train.py", encoding="utf-8").read()
i = src.index("def along_sup_code_probe(")
j = src.index("\ndef ", i + 10)
rets = re.findall(r"\n    return (\{[^\n]*\})", src[i:j])
keys = re.findall(r'"(\w+)":', rets[0]) if len(rets) == 1 else []
ok.append(len(rets) == 1 and set(keys) == set(R.CODE_PROBE_REQUIRED) == set(GOOD))
print("checks", len(ok), "all true" if all(ok) else f"FALSE at {[n for n, v in enumerate(ok) if not v]}", "| trainer keys", keys)
sys.exit(0 if all(ok) else 1)
