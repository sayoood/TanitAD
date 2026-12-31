"""MM edit (2026-12-19): C2's code-probe check reads the trainer's REAL record. tree_bsm v8f_mini_train.py along_sup_code_probe returns
{"p_gt", "n_labelled", "n_own_rows", "n_label_rows", "max_abs_term_diff", "tol"} and has NO verdict key: a failed probe raises, and the
selfcheck exits with ZZDVB-REFUSEDZZ before selfcheck.json is written, so a written record is a passed one. The port's check required a
verdict key and would have failed every real record (BLOCKED). Counted, asserted replacements; backups *.before_mm_probe_schema."""
import shutil

D = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/"

NEW_FN = '''VERDICT_KEYS = ("pass", "passed", "ok")
#: the keys of the trainer's own record (tree_bsm/stack/scripts/v8f_mini_train.py, along_sup_code_probe's return); pinned against that source by a test
CODE_PROBE_REQUIRED = ("p_gt", "n_labelled", "n_own_rows", "n_label_rows", "max_abs_term_diff", "tol")
CODE_PROBE_P_GT, CODE_PROBE_TOL_MAX = 0.5, 1e-6


def code_probe_problems(sc):
    """C2 (c): the selfcheck's `along_sup_code_probe` (PREREG_L2_BSM C2: a teacher-forced forward of a COPY of the built model at p_gt 0.5; every labelled row reads exactly T's own code or exactly the label code; the mask is True
    exactly on the own rows and the unlabelled rows; at least one row of each kind; the masked term equals the hand-recomputed masked mean to 1e-6).  The key is looked up in CODE_PROBE_KEYS (top level or under `probes`); an ABSENT
    record FAILS.  The record is the trainer's own (CODE_PROBE_REQUIRED, no verdict key: a failed probe exits the selfcheck before selfcheck.json is written).  Every key must be present and its numbers are re-checked here:
    p_gt == 0.5, n_labelled / n_own_rows / n_label_rows >= 1, tol <= 1e-6, max_abs_term_diff <= tol.  A verdict key, if a record carries one, must be exactly True.  [] = pass."""
    if not isinstance(sc, dict):
        return ["selfcheck is not a record"]
    p = None
    for holder in (sc, sc.get("probes") if isinstance(sc.get("probes"), dict) else {}):
        for k in CODE_PROBE_KEYS:
            if isinstance(holder.get(k), dict):
                p = holder[k]
                break
        if p is not None:
            break
    if p is None:
        return [f"no along_sup_code probe in the selfcheck (looked for {', '.join(CODE_PROBE_KEYS)}): the mask has not been measured on the real argv for this arm"]
    missing = [k for k in CODE_PROBE_REQUIRED if k not in p]
    if missing:
        return [f"along_sup_code probe: keys {missing} missing (the trainer's record carries {list(CODE_PROBE_REQUIRED)})"]
    bad = []
    for k in VERDICT_KEYS:
        if k in p and p[k] is not True:
            bad.append(f"the along_sup_code probe's verdict {k} reads {p[k]!r}")
    for k in ("n_labelled", "n_own_rows", "n_label_rows"):
        if not (_num(p[k]) and p[k] >= 1):
            bad.append(f"along_sup_code probe: {k} reads {p[k]!r} (at least one row of each kind required)")
    if not (_num(p["p_gt"]) and p["p_gt"] == CODE_PROBE_P_GT):
        bad.append(f"along_sup_code probe: p_gt reads {p['p_gt']!r} (the prereg's probe runs at {CODE_PROBE_P_GT})")
    tol_ok = _num(p["tol"]) and 0.0 < p["tol"] <= CODE_PROBE_TOL_MAX
    if not tol_ok:
        bad.append(f"along_sup_code probe: tol reads {p['tol']!r} (at most {CODE_PROBE_TOL_MAX})")
    if not (_num(p["max_abs_term_diff"]) and p["max_abs_term_diff"] >= 0.0 and tol_ok and p["max_abs_term_diff"] <= p["tol"]):
        bad.append(f"along_sup_code probe: max_abs_term_diff reads {p['max_abs_term_diff']!r} against tol {p['tol']!r} (the masked term must equal the hand-recomputed masked mean)")
    return bad
'''

NEW_FIX = 'GOOD_CODE_PROBE = {"p_gt": 0.5, "n_labelled": 64, "n_own_rows": 20, "n_label_rows": 18, "max_abs_term_diff": 2e-8, "tol": 1e-6}     # the trainer\'s own record schema (no verdict key)\n'

NEW_RULES = '''    bad = lambda **kw: P({"along_sup_code_probe": dict(GOOD_CODE_PROBE, **kw)})  # noqa: E731
    assert bad(**{"pass": False}) and bad(**{"pass": "yes"}) and not bad(**{"pass": True}) and bad(n_own_rows=0) and bad(n_label_rows=0) and bad(n_labelled=0)
    assert bad(max_abs_term_diff=1.1e-6) and bad(tol=1e-5) and bad(tol=0.0) and bad(p_gt=0.2) and bad(max_abs_term_diff=-1e-9)
    assert not bad(max_abs_term_diff=1e-6) and not bad(n_own_rows=1, n_label_rows=1) and not bad(extra_key=3)
    for k in GOOD_CODE_PROBE:                                                                                          # every required key missing in turn fails
        assert P({"along_sup_code_probe": {x: v for x, v in GOOD_CODE_PROBE.items() if x != k}}), k
    assert bad(n_own_rows=float("nan")) and bad(max_abs_term_diff=None) and bad(tol=float("nan")) and bad(n_label_rows=True)


def test_c2_code_probe_schema_is_the_trainers_own_record():
    """The required keys are exactly the keys of the dict tree_bsm's along_sup_code_probe returns (read from source); the fixture carries them."""
    import re
    src = open("F:/TanitAD-scratch/rollhist/deepbank/tree_bsm/stack/scripts/v8f_mini_train.py", encoding="utf-8").read()
    i = src.index("def along_sup_code_probe(")
    j = src.index("\\ndef ", i + 10)
    rets = re.findall(r"\\n    return (\\{[^\\n]*\\})", src[i:j])
    assert len(rets) == 1, rets
    keys = re.findall(r'"(\\w+)":', rets[0])
    assert set(keys) == set(R.CODE_PROBE_REQUIRED) == set(GOOD_CODE_PROBE), (keys, R.CODE_PROBE_REQUIRED)
    assert "ZZDVB-REFUSEDZZ along-sup-code" in src                                                                    # a failed probe exits before the record is written
'''

OLD_RULES = '''    bad = lambda **kw: P({"along_sup_code_probe": dict(GOOD_CODE_PROBE, **kw)})  # noqa: E731
    assert bad(**{"pass": False}) and bad(**{"pass": "yes"}) and bad(n_own_rows=0) and bad(n_label_rows=0) and bad(n_neither_rows=1) and bad(term_hand_abs_diff=1.1e-6) and bad(mask_is_own_or_unlabelled=False)
    assert not bad(term_hand_abs_diff=1e-6) and not bad(n_own_rows=1, n_label_rows=1) and not bad(extra_key=3)
    assert P({"along_sup_code_probe": {"n_own_rows": 5}})                                                              # a record without a verdict key fails
    assert bad(n_own_rows=float("nan")) and bad(n_neither_rows=None) and bad(term_hand_abs_diff=float("nan"))
'''

NEW_MUT = '''    "M126_code_probe_tol_rule_dropped": (R, '    tol_ok = _num(p["tol"]) and 0.0 < p["tol"] <= CODE_PROBE_TOL_MAX\\n', '    tol_ok = True\\n'),
    "M127_code_probe_p_gt_rule_dropped": (R, '    if not (_num(p["p_gt"]) and p["p_gt"] == CODE_PROBE_P_GT):', '    if False:'),
    "M128_code_probe_missing_keys_pass": (R, '    if missing:\\n        return [f"along_sup_code probe: keys', '    if False:\\n        return [f"along_sup_code probe: keys'),
    "M129_code_probe_one_row_kind_enough": (R, '    for k in ("n_labelled", "n_own_rows", "n_label_rows"):\\n', '    for k in ("n_labelled", "n_own_rows"):\\n'),
}
'''


def sub(path, old, new, n=1):
    s = open(path, "rb").read().decode("utf-8")
    assert s.count(old) == n, (path, s.count(old), old[:80])
    return s.replace(old, new)


def write(path, s):
    shutil.copyfile(path, path + ".before_mm_probe_schema")
    open(path, "wb").write(s.encode("utf-8"))


# 1. bsm_read.py: the constants block + the function, replaced as one region
p = D + "bsm_read.py"
s = open(p, "rb").read().decode("utf-8")
a = s.index('VERDICT_KEYS = ("pass", "passed", "ok")\n')
f = s.index("def code_probe_problems(sc):", a)
e = s.index("\n    return bad\n", f) + len("\n    return bad\n")
assert s.count("def code_probe_problems(sc):") == 1 and a < f < e
s = s[:a] + NEW_FN + s[e:]
write(p, s)
print("bsm_read.py ok")

# 2. the tests
p = D + "test_bsm_read.py"
s = sub(p, 'GOOD_CODE_PROBE = {"pass": True, "n_own_rows": 20, "n_label_rows": 18, "n_neither_rows": 0, "term_hand_abs_diff": 2e-8, "mask_is_own_or_unlabelled": True}\n', NEW_FIX)
assert s.count(OLD_RULES) == 1
s = s.replace(OLD_RULES, NEW_RULES)
write(p, s)
print("test_bsm_read.py ok")

# 3. four new mutants
p = D + "run_bsm_read_mutants.py"
s = open(p, "rb").read().decode("utf-8")
assert s.count("\n}\n") == 1, s.count("\n}\n")
s = s.replace("\n}\n", "\n" + NEW_MUT, 1)
write(p, s)
print("run_bsm_read_mutants.py ok")
