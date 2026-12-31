"""edit_kit13h.py -- N09 survived at W 4.0: at W 1.0 the test value True (== 1.0) passed G-DVB and only this check refused it; at W 4.0 G-DVB refuses every wrong weight first. The check gets its own message test."""
p = "F:/TanitAD-scratch/rollhist/deepbank/kit13/test_bs_gate.py"
s = open(p, encoding="utf-8", newline="").read(); nl = "\r\n" if "\r\n" in s else "\n"
a = "def test_mm_asup_zero_swapped_rows_is_its_own_check():"
assert s.count(a) == 1
t = '''def test_mm13_lever_w_value_is_its_own_check():                                       # N09
    ck = _load("chk_mm13_n09", CHECKER_PATH)
    for w in (0.0, 0.5, 1.0, float(ck.BS_W) + 1.0, float("nan"), True, None, str(ck.BS_W)):
        bad = ck.bs_along_sup_lever_problems({"levers": {"along_sup": {"w_along_sup": w, "along_sup_windows": ck.BS_K}}})
        assert any("levers.along_sup.w_along_sup reads" in x for x in bad), (w, bad)
    assert ck.bs_along_sup_lever_problems({"levers": {"along_sup": {"w_along_sup": float(ck.BS_W), "along_sup_windows": ck.BS_K}}}) == []


'''
s = s.replace(a, t.replace("\n", nl) + a)
open(p, "w", encoding="utf-8", newline="").write(s)
