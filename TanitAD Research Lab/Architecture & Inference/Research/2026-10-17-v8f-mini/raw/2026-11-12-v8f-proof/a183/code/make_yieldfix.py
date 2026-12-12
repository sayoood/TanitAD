"""make_yieldfix.py -- derives a183c_chain.py (from a183b_chain.py) and a185b_chain.py (from a185_chain.py), with their tests, by counted replacements. One change, in the projection only:
GPU seconds of an attempt that was stopped for PRIORITY_refcv9 are booked as realised (as before) but are not taken as the price of a later unit, nor as progress of the unit that lost them.
Every realised second still counts against the PI's line, and the hard stop on realised seconds is untouched."""
import os

V = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

HELPERS = '''def yield_loss():
    """{unit: GPU seconds of its attempts that were stopped for PRIORITY_refcv9}. Those seconds are realised (they count against the line); they are neither a price nor progress."""
    p = RUN + "/YIELD_LOSS.json"
    return json.load(open(p)) if os.path.isfile(p) else {}


def book_yield_loss(name, sec):
    d = yield_loss()
    d[name] = d.get(name, 0.0) + sec
    json.dump(d, open(RUN + "/YIELD_LOSS.json", "w"))


# ------------------------------------------------------------------ pace projection (pure)
def project('''


def derive(src, dst, sub):
    s = open(src, encoding="utf-8", newline="").read().replace("\r\n", "\n")
    for old, new in sub:
        assert s.count(old) == 1, (os.path.basename(src), s.count(old), old[:90])
        s = s.replace(old, new)
    open(dst, "w", encoding="utf-8", newline="\n").write(s)


COMMON = [
    ("# ------------------------------------------------------------------ pace projection (pure)\ndef project(", HELPERS),
    ("                        yielded = True\n", "                        yielded = True\n                        book_yield_loss(name, time.time() - t0)\n"),
]
derive(V + "/a183/code/a183b_chain.py", V + "/a183/code/a183c_chain.py", COMMON + [
    ("def project(ledger, remaining, est):\n" if False else "(ledger, remaining, est):\n    \"\"\"Projected GPU-s of the units still to run", "(ledger, remaining, est, loss=None):\n    \"\"\"Projected GPU-s of the units still to run"),
    ("    by_ph = {}\n", "    loss = yield_loss() if loss is None else loss\n    by_ph = {}\n"),
    ('            by_ph[SPEC[n]["phase"]] = v["gpu_s"]\n', '            x, ph = v["gpu_s"] - loss.get(n, 0.0), SPEC[n]["phase"]\n            by_ph[ph] = max(x, est[ph]) if loss.get(n) else x        # a resumed unit may have skipped steps: never priced under the smoke estimate\n'),
    ('        out += max(0.0, e - v.get("gpu_s", 0.0))\n', '        out += max(0.0, e - max(0.0, v.get("gpu_s", 0.0) - loss.get(n, 0.0)))\n'),
])
derive(V + "/a185/code/a185_chain.py", V + "/a185/code/a185b_chain.py", COMMON + [
    ("(ledger, remaining, smoke_est_s):\n    \"\"\"Projected GPU-s", "(ledger, remaining, smoke_est_s, loss=None):\n    \"\"\"Projected GPU-s"),
    ("    by_cls = {}\n", "    loss = yield_loss() if loss is None else loss\n    by_cls = {}\n"),
    ('            by_cls[(SPEC[n]["c1"], SPEC[n]["r1"])] = v["gpu_s"]\n', '            x = v["gpu_s"] - loss.get(n, 0.0)\n            by_cls[(SPEC[n]["c1"], SPEC[n]["r1"])] = max(x, smoke_est_s) if loss.get(n) else x        # a resumed run may have skipped steps: never priced under the smoke estimate\n'),
    ('        out += max(0.0, est - v.get("gpu_s", 0.0))\n', '        out += max(0.0, est - max(0.0, v.get("gpu_s", 0.0) - loss.get(n, 0.0)))\n'),
    ('    startup = max(0.0, used - by[60]["sec"])\n', '    startup = max(0.0, used - yield_loss().get(f"smoke {SMOKE_RUN} 60 steps", 0.0) - by[60]["sec"])\n'),
])

TEST = '''

# ---------------------------------------------------------------- yield accounting (a priority yield is realised, but is neither a price nor progress)
def _yf(monkeypatch, tmp_path):
    import importlib.util, os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "@MOD@.py")
    sp = importlib.util.spec_from_file_location("yieldfix_mod", p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    monkeypatch.setattr(m, "RUN", str(tmp_path))
    return m


def test_yield_loss_is_booked_and_adds_up(monkeypatch, tmp_path):
    m = _yf(monkeypatch, tmp_path)
    assert m.yield_loss() == {}
    m.book_yield_loss("x", 100.0); m.book_yield_loss("x", 60.0); m.book_yield_loss("y", 5.0)
    assert m.yield_loss() == {"x": 160.0, "y": 5.0}

'''
T183 = TEST + '''
def test_yield_projection_real_case(monkeypatch, tmp_path):
    """the 2026-12-12 state: INTW_s0_p1 lost 260.0 s to a yield before its first step."""
    m = _yf(monkeypatch, tmp_path)
    est = {"p1": 385.8969484567642, "p2": 936.0787835121155}
    whole = 4 * (est["p1"] + est["p2"])
    L = {"smoke_s": 600.017641544342, "runs": {"INTW_s0_p1": {"gpu_s": 260.0173749923706, "done": False}}}
    # without the loss file the lost seconds pass for progress: the projection is 260 s too low
    assert abs(m.budget_ok(L, m.UNITS, est)[2] - (whole - 260.0173749923706)) < 1e-6
    m.book_yield_loss("INTW_s0_p1", 260.0173749923706)
    ok, real, proj = m.budget_ok(L, m.UNITS, est)
    assert ok and abs(proj - whole) < 1e-6 and abs(real - 860.035016536713) < 1e-6
    # after the unit completes, its lost seconds stay realised but do not price the three other phase-1 units
    L["runs"]["INTW_s0_p1"] = {"gpu_s": 260.0173749923706 + 390.0, "done": True}
    ok, real, proj = m.budget_ok(L, m.UNITS, est)
    assert ok and abs(real - (600.017641544342 + 650.0173749923706)) < 1e-6 and abs(proj - (3 * 390.0 + 4 * est["p2"])) < 1e-6
    assert abs(m.project(L, m.UNITS, est, loss={}) - (3 * 650.0173749923706 + 4 * est["p2"])) < 1e-6          # the rule of a183b: a false STOP
    assert real + m.project(L, m.UNITS, est, loss={}) > m.BUDGET_S
    # a unit that resumed past some steps is never priced under the smoke estimate; a true overrun still stops the chain
    L["runs"]["INTW_s0_p1"]["gpu_s"] = 260.0173749923706 + 100.0
    assert abs(m.project(L, m.UNITS, est) - (3 * est["p1"] + 4 * est["p2"])) < 1e-6
    L["runs"]["INTW_s0_p1"]["gpu_s"] = 260.0173749923706 + 900.0
    assert not m.budget_ok(L, m.UNITS, est)[0]
'''
T185 = TEST + '''
def test_yield_projection_185(monkeypatch, tmp_path):
    m = _yf(monkeypatch, tmp_path)
    a, b = m.NAMES
    L = {"smoke_s": 260.0, "runs": {a: {"gpu_s": 250.0, "done": False}}}
    assert m.project(L, m.NAMES, 900.0) == 650.0 + 900.0
    m.book_yield_loss(a, 250.0)
    assert m.project(L, m.NAMES, 900.0) == 1800.0
    L["runs"][a] = {"gpu_s": 250.0 + 950.0, "done": True}
    assert m.project(L, m.NAMES, 900.0) == 950.0
    assert m.project(L, m.NAMES, 900.0, loss={}) == 1200.0
    L["runs"][a] = {"gpu_s": 250.0 + 300.0, "done": True}
    assert m.project(L, m.NAMES, 900.0) == 900.0
'''
for src, dst, a, b, extra in (("a183/code/test_a183b_chain.py", "a183/code/test_a183c_chain.py", "a183b_chain", "a183c_chain", T183),
                              ("a185/code/test_a185_chain.py", "a185/code/test_a185b_chain.py", "a185_chain", "a185b_chain", T185)):
    t = open(V + "/" + src, encoding="utf-8", newline="").read().replace("\r\n", "\n")
    assert t.count(a) >= 1
    open(V + "/" + dst, "w", encoding="utf-8", newline="\n").write(t.replace(a, b) + extra.replace("@MOD@", b))
print("OK a183c_chain.py a185b_chain.py and their tests")
