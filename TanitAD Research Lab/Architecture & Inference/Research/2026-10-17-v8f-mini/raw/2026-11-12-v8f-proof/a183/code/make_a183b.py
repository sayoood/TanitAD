"""make_a183b.py -- derives a183b_chain.py and test_a183b_chain.py from the landed ADD183 files by counted replacements (card ADD183 AM1).
Two changes only: BUDGET_S 5400 -> 6500, and smoke() re-judges the banked, completed smoke against the new line instead of running it again."""
import os

H = os.path.dirname(os.path.abspath(__file__))
s = open(H + "/a183_chain.py", encoding="utf-8").read()


def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (s.count(old), old[:80])
    s = s.replace(old, new)


rep("BUDGET_S = 5400.0", "BUDGET_S = 6500.0                              # ADD183 AM1, the PI's go of 2026-12-12 (the card's first line was 5,400)")
rep("5,400 GPU-s (the line asked in card section 8)", "6,500 GPU-s (ADD183 AM1; the card's first line was 5,400)")
rep('''def smoke():
    require_pass(f"{SMOKE_RUN}_p1")
    D = RUN + "/smoke"
    os.makedirs(D, exist_ok=True)
    L = ledger_load()
''', '''def banked_smoke(pace_rec, ledger):
    """AM1: the smoke of the first launch, if it completed both phases. Returns (per-phase GPU-s estimate, problems). The estimate is recomputed from the
    measured pace and startup; it must equal the recorded one and the ledger's, and the ledger must hold exactly the two phases' GPU seconds."""
    bad = []
    ph = (pace_rec or {}).get("phase") or {}
    if sorted(ph) != ["p1", "p2"]:
        return None, [f"banked smoke: phases {sorted(ph)}"]
    for k in ("p1", "p2"):
        for f in ("pace_s_per_step", "startup_s", "gpu_s"):
            v = ph[k].get(f)
            if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
                bad.append(f"banked smoke: {k}.{f} = {v!r}")
    if bad:
        return None, bad
    est = {"p1": ph["p1"]["startup_s"] + int(P1["--steps"]) * ph["p1"]["pace_s_per_step"], "p2": ph["p2"]["startup_s"] + P2_STEPS * ph["p2"]["pace_s_per_step"]}
    for k in ("p1", "p2"):
        if abs(est[k] - (pace_rec.get("per_phase_est_s") or {}).get(k, -1.0)) > 1e-6:
            bad.append(f"banked smoke: {k} estimate {est[k]} differs from SMOKE_PACE.json")
        if abs(est[k] - (ledger.get("smoke_est_s") or {}).get(k, -1.0)) > 1e-6:
            bad.append(f"banked smoke: {k} estimate {est[k]} differs from the ledger")
    if abs(ledger.get("smoke_s", 0.0) - ph["p1"]["gpu_s"] - ph["p2"]["gpu_s"]) > 1e-3:
        bad.append(f"banked smoke: ledger smoke_s {ledger.get('smoke_s')} is not the sum of the two phases")
    return est, bad


def smoke():
    require_pass(f"{SMOKE_RUN}_p1")
    D = RUN + "/smoke"
    os.makedirs(D, exist_ok=True)
    L = ledger_load()
    if os.path.isfile(D + "/SMOKE_PACE.json"):               # AM1: both phases completed in the first launch; re-judge, no GPU
        old = json.load(open(D + "/SMOKE_PACE.json"))
        est, problems = banked_smoke(old, L)
        for ph in ("p1", "p2"):
            if "DONE {" not in open(f"{D}/smoke_{ph}.log", errors="replace").read():
                problems.append(f"banked smoke: {ph} log has no DONE line")
        problems += [f"phase-1 artifact: {x}" for x in check_p1_artifact(SMOKE_RUN, D + "/p1/ckpt_last.pt")]
        if problems:
            stop(f"banked smoke refused: {problems}")
        ok, realised, proj = budget_ok(L, UNITS, est)
        say(f"SMOKE re-judged from the first launch (no GPU): projection over all units {realised + proj:.0f} GPU-s (bar {BUDGET_S:.0f})")
        if not ok:
            stop(f"smoke projection {realised + proj:.0f} GPU-s exceeds {BUDGET_S:.0f}")
        rec = {**old, "projected_total_gpu_s": realised + proj, "budget_s": BUDGET_S, "rejudged_under": "ADD183 AM1"}
        open(RUN + "/SMOKE_DONE", "w").write(json.dumps(rec) + "\\n")
        for ph in ("p1", "p2"):
            ck = f"{D}/{ph}/ckpt_last.pt"
            if os.path.isfile(ck):
                sz = os.path.getsize(ck)
                os.remove(ck)
                say(f"deleted own temp {ck} ({sz} bytes)")
        return
''')
if "import math" not in s and " math," not in s and ", math" not in s:
    raise SystemExit("math is not imported by a183_chain.py")
open(H + "/a183b_chain.py", "w", encoding="utf-8", newline="\n").write(s)

t = open(H + "/test_a183_chain.py", encoding="utf-8").read()
assert t.count("a183_chain") >= 1
t = t.replace("a183_chain", "a183b_chain")
for a, b in (('C.SMOKE_RUN == "INTW_s0" and C.BUDGET_S == 5400.0', 'C.SMOKE_RUN == "INTW_s0" and C.BUDGET_S == 6500.0'),
             ("# est that busts the 5,400 GPU-s line", "# est that busts the 6,500 GPU-s line (AM1)"),
             ('{"p1": 200.0, "p2": 1100.0})', '{"p1": 200.0, "p2": 1400.0})'),
             ("real + proj == 300 + 4 * 1300", "real + proj == 300 + 4 * 1600"),
             ('{"INTW_s0_p2": {"gpu_s": 5400.0, "done": False}}}, ["INTW_s0_p2"], est)', '{"INTW_s0_p2": {"gpu_s": 6500.0, "done": False}}}, ["INTW_s0_p2"], est)')):
    assert t.count(a) == 1, (t.count(a), a)
    t = t.replace(a, b)
t += '''

# ---------------------------------------------------------------- AM1: the banked smoke is re-judged, never re-run
_PACE = {"phase": {"p1": {"pace_s_per_step": 0.1954098880290985, "startup_s": 288.19200444221497, "gpu_s": 300.0057120323181},
                   "p2": {"pace_s_per_step": 0.21681212186813353, "startup_s": 285.64241790771484, "gpu_s": 300.0119295120239}},
         "per_phase_est_s": {"p1": 385.8969484567642, "p2": 936.0787835121155}}
_LEDGER = {"smoke_s": 600.017641544342, "smoke_est_s": {"p1": 385.8969484567642, "p2": 936.0787835121155}, "runs": {}}


def _am1():
    import importlib.util, os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "a183b_chain.py")
    sp = importlib.util.spec_from_file_location("a183b_am1", p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def test_am1_line_and_projection():
    m = _am1()
    assert m.BUDGET_S == 6500.0
    est, bad = m.banked_smoke(_PACE, _LEDGER)
    assert bad == []
    ok, realised, proj = m.budget_ok(_LEDGER, m.UNITS, est)
    assert ok and abs(realised + proj - 5887.920569419861) < 1e-3
    ok, _, _ = m.budget_ok(_LEDGER, m.UNITS, est, budget_s=5400.0)      # the first line still refuses it
    assert not ok


def test_am1_banked_smoke_refuses_what_does_not_add_up():
    import copy
    m = _am1()
    p = copy.deepcopy(_PACE); del p["phase"]["p2"]
    assert m.banked_smoke(p, _LEDGER)[1]
    p = copy.deepcopy(_PACE); p["phase"]["p2"]["pace_s_per_step"] = 0.1
    assert m.banked_smoke(p, _LEDGER)[1]
    p = copy.deepcopy(_PACE); p["phase"]["p1"]["pace_s_per_step"] = float("nan")
    assert m.banked_smoke(p, _LEDGER)[1]
    L = copy.deepcopy(_LEDGER); L["smoke_s"] = 300.0
    assert m.banked_smoke(_PACE, L)[1]
'''
open(H + "/test_a183b_chain.py", "w", encoding="utf-8", newline="\n").write(t)
print("OK a183b_chain.py, test_a183b_chain.py")
