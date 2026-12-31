"""edits_am3.py -- ADD185 AM3 edits to the generated b2 read files (counted replacements). make_reads_b2.py must not be re-run after this (it would drop them)."""
import os
H = os.path.dirname(os.path.abspath(__file__))
def ed(f, reps):
    p = os.path.join(H, f); s = open(p, encoding="utf-8", newline="").read(); nl = "\r\n" if "\r\n" in s else "\n"; s = s.replace("\r\n", "\n")
    for a, b, n in reps:
        assert s.count(a) == n, (f, a[:70], s.count(a)); s = s.replace(a, b)
    open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", nl)); print("ok", f)
ed("card_b2.py", [
 ('    return PREFIX + "UNCLASSIFIED", "no row',
  '    if b1 is True and b2 is True and a["bars"].get("b4") is False:                # ADD185 AM3: reachable only through the data-dependent box-2 floor\n'
  '        return PREFIX + "INSIDE-FLOOR", "V2DB_s0 passes bars 1 and 2 and its shift over C0R0B_s0 is inside the box-2 floor: the response is not larger than the seed-to-seed spread", detail\n'
  '    return PREFIX + "UNCLASSIFIED", "no row', 1),
 ("OVER-LEVEL, LOW-LEVEL, UNRESOLVED. A situ", "OVER-LEVEL, LOW-LEVEL, UNRESOLVED, then AM3's INSIDE-FLOOR. A situ", 1)])
ed("assemble_b2.py", [
 ('    res = {"c_star_L2_k5": c, "pass": (None if c is None else bool(_isnum(c)))}',
  '    res = {"c_star_L2_k5": c, "reference_value_ADD184": CEIL_C0R0B_L2_REF, "pass": (None if c is None else bool(_isnum(c) and abs(c - CEIL_C0R0B_L2_REF) <= 1e-9))}      # ADD185 AM3', 1),
 ("CEIL_CARD_L2 = B.CEIL_CARD[2]", "CEIL_C0R0B_L2_REF = 0.17027958614785915      # RESULT_A184.json controls/C0R0b_s0_ceiling (ADD185 AM3)\nCEIL_CARD_L2 = B.CEIL_CARD[2]", 1),
 ("it must exist and be finite (None while absent)", "it must reproduce ADD184's value to 1e-9 (None while absent)", 1)])
ed("test_assemble_b2.py", [("c0b_ceiling=0.17,", "c0b_ceiling=0.17027958614785915,", 1)])
ed("test_card_b2.py", [('assert name(arm(b4=False), arm(), cells(), cells()) == P + "UNCLASSIFIED"', 'assert name(arm(b4=False), arm(), cells(), cells()) == P + "INSIDE-FLOOR"', 1),
 ("# no row covers: V2DB_s0 fails", "# AM3 row: V2DB_s0 fails", 1)])
ed("test_b2_rules.py", [
 ('"OVER-LEVEL", "LOW-LEVEL", "UNRESOLVED")}', '"OVER-LEVEL", "LOW-LEVEL", "UNRESOLVED", "INSIDE-FLOOR")}', 1),
 ('        if n == P + "UNCLASSIFIED":\n            unnamed.append((g, r))\n        else:\n            assert n in KNOWN, (g, n)', '        assert n in KNOWN, (g, n)                                   # AM3: no state is unnamed\n        if n == P + "INSIDE-FLOOR":\n            unnamed.append((g, r))', 1),
 ('assert r["card_name"] == P + "UNCLASSIFIED" and _is', 'assert r["card_name"] == P + "INSIDE-FLOOR" and _is', 1),
 ('assert r["card_name"] != P + "UNCLASSIFIED" and r', 'assert r["card_name"] != P + "INSIDE-FLOOR" and r', 1),
 ('def test_unclassified_is_loud_and_names_the_coordinator():', 'def test_inside_floor_says_why():', 1),
 ('assert "coordinator reads the bars" in r["card_name_why"]', 'assert "inside the box-2 floor" in r["card_name_why"]', 1),
 ("reachable, and it reads UNCLASSIFIED", "reachable, and it reads INSIDE-FLOOR", 1)])
# second step (run once, after the first test run): the clean-world value, and a planted wrong c* that must fail the control
ed("test_assemble_b2.py", [('["c_star_L2_k5"] == 0.17 and', '["c_star_L2_k5"] == 0.17027958614785915 and', 1)])
p = os.path.join(H, "test_assemble_b2.py")
open(p, "a", encoding="utf-8", newline="").write('''

def test_am3_pod_c0r0b_ceiling_must_reproduce(tmp_path, monkeypatch):
    """ADD185 AM3: a finite but different c* of the pod C0R0b_s0 (0.1712) fails the reader control, and the card reads INVALID"""
    r = run(tmp_path, monkeypatch, c0b_ceiling=0.1712)
    assert r["controls"]["C0R0b_s0_ceiling"]["pass"] is False and names(r)[2] == P + "INVALID"
''')
