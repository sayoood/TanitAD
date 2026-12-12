"""Pass/fail logic of a185b_chain.py (no pod, no GPU): a deliberately broken selfcheck record must stop it; the W is the card's (3 x ADD184's 4.8329e-06 = 1.44987e-05) and REFUSES anything else (placeholder, parent's own W,
x2 / x4 / x3 unrounded, wrong rule / parent / factor, unequal W on the two arms); the card's argv-diff controls (V2Db vs V2D: --seed and the run dir; V2D vs ADD184's V2T_s0: --w-act-cons and the run dir only)
refuse a swapped or extra token; the token diff of the real dry render against ADD184's own argv is exactly --w-act-cons and the run dir; the budget stops at the line; the W equality control."""
import copy, importlib.util, json, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("a185b_chain", os.path.join(HERE, "a185b_chain.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
PJ = json.load(open(os.path.join(HERE, "PROBES_ADD185.json")))
TESTW = "1.44987e-05"                                           # the card's W (ADD185 section 2)
C.PROBE, C.PPATH = PJ["probes"], PJ["probe_path"]
C.WSTR = {"V2D_s0": TESTW, "V2Db_s0": TESTW}
U2SHA = "03c9abe3ead900fe99713d458bebd68091f2f6bc5718bd123b1616f86b3d4f5b"
T, B = "V2D_s0", "V2Db_s0"
SRC = json.load(open(os.path.join(HERE, "fixtures", "CTL_s0.argv.json")))["argv"]
V2T184 = json.load(open(os.path.join(HERE, "fixtures", "V2T_s0.argv.json")))["argv"]      # ADD184's V2T_s0 argv (W 4.8329e-06, run_a184)


def good(r):
    s = C.SPEC[r]
    base = C.BASE_SHA[str(s["base"])]
    sc = {"declared_vs_built": "PASS", "live": {"pass": True, "missing_terms": [], "unexpected_terms": [], "terms": {"ade": 1.9, "total": 19.1}},
          "levers": {"dagger_p": 0, "dagger": {"dagger_p": 0}}, "info": {"init_ckpt": {"applied": True, "n_mismatch_after_load": 0, "sha256": base}}}
    pk = C.PROBE[r]
    p = {"act_cons": "on", "pass": True, "target": "vector", "n_valid": 40.0, "term": 0.3, "par": 0.2, "perp": 0.15, "grad_abs_sum_elsewhere": 0.0, "control_all_invalid_term": 0.0,
         "control_all_invalid_has_graph": False, "probe_sha256": pk}
    for k in C.REACH[s["level"]]:
        p[k] = 3.0
    sc["act_cons_probe"] = p
    sc["levers"].update(w_act_cons=float(C.WSTR[r]), act_cons_max=1.5, act_cons_probe_sha256=pk, probe_base_sha256=base, act_cons_target="vector")
    sc["act_cons"] = {"probe_base_sha256": base, "level": 2, "l2_k": 5, "probe_meta": {"card": "ADD180"}, "target": "vector", "beta_norm": 1.0 / C.W_NORM, "eps_m": 1e-6, "probe_form": "u_response_direction"}
    return sc


LOG = "SELFCHECK PASS {}"


def test_spec():
    assert C.NAMES == [T, B] and C.SMOKE_RUN == T
    assert all(C.SPEC[r]["level"] == 2 and C.SPEC[r]["base"] == 0 and C.SPEC[r]["c1"] and not C.SPEC[r]["r1"] for r in C.NAMES)
    assert C.SPEC[T]["seed"] == 0 and C.SPEC[B]["seed"] == 100 and C.SPEC[T]["arm"] == "V2D" and C.SPEC[B]["arm"] == "V2Db"
    assert abs(C.BUDGET_H * 3600 - C.BUDGET_S) < 1e-9 and 0.0 < C.BUDGET_S <= 3000.0
    assert C.PROBE == {T: U2SHA, B: U2SHA}
    assert all(C.PPATH[r] == "/workspace/v8proof/a180/probe/PROBE180_U2_RH_s0.pt" for r in C.NAMES)
    assert C.TREE == "/workspace/v8proof/a184/tree_a184" and C.EXPECTED_TREE == "/workspace/v8proof/a185/code/expected_tree.json"
    assert C.RUN == "/workspace/v8proof/run_a185" and C.DRY == "/workspace/v8proof/a185/dry"
    assert "stack/tanitad/models/act_cons_vec.py" in C.KEY_FILES and "stack/tests/test_v8f_act_cons_vec.py" in C.KEY_FILES
    assert not hasattr(C, "W_RATIO") and abs(C.W_NORM - 12.408699989318848) < 1e-12


def test_all_good_records_pass():
    for r in C.NAMES:
        assert C.judge_selfcheck(r, good(r), LOG, 0) == [], (r, C.judge_selfcheck(r, good(r), LOG, 0))


def broken_cases():
    out = []

    def m(r, f, why):
        sc = good(r); f(sc); out.append((r, sc, why))
    for r in (T, B):
        m(r, lambda s: s["act_cons_probe"].update(n_valid=0.0), "n_valid 0")
        m(r, lambda s: s["act_cons_probe"].update(grad_norm_macro_L2=0.0), "zero level-2 macro gradient")
        m(r, lambda s: s["act_cons_probe"].update(grad_norm_act_embed=0.0), "zero action-embedding gradient")
        m(r, lambda s: s["act_cons_probe"].update(grad_abs_sum_elsewhere=1e-9), "gradient elsewhere")
        m(r, lambda s: s["act_cons_probe"].update(grad_norm_predictor_L1=1.0), "level-1 reach keys on a level-2 arm")
        m(r, lambda s: s["levers"].update(w_act_cons=1.66717e-04), "the ADD180 U2 weight")
        m(r, lambda s: s["levers"].update(w_act_cons=4.8329e-06), "ADD184's own W (no step taken)")
        m(r, lambda s: s["levers"].update(act_cons_probe_sha256="0" * 64), "probe sha differs")
        m(r, lambda s: s["levers"].__setitem__("act_cons_level", 2), "a level key on a level-2 record")
        m(r, lambda s: s["act_cons"].update(level=1), "built level 1 on a level-2 arm")
        m(r, lambda s: s["act_cons_probe"].update(control_all_invalid_term=1e-12), "all-invalid control not exactly 0.0")
        m(r, lambda s: s["act_cons_probe"].update(control_all_invalid_has_graph=True), "all-invalid control with a graph")
        m(r, lambda s: s["levers"].update(probe_base_sha256=C.BASE_SHA["1"]), "probe base sha differs")
        m(r, lambda s: s["levers"].update(dagger_p=0.1), "dagger on")
        m(r, lambda s: s["info"]["init_ckpt"].update(n_mismatch_after_load=3), "step 0 differs from RH")
        m(r, lambda s: s["live"]["terms"].update(wm=float("nan")), "non-finite loss term")
        m(r, lambda s: s.__setitem__("declared_vs_built", "FAIL: lever"), "declared vs built")
        m(r, lambda s: s["levers"].__setitem__("wm_ladder_readback", {"built": {"k": [10, 7, 3]}}), "R1 built on an R0 arm")
        # ADD185: the vector form must have been built and must have run
        m(r, lambda s: s["act_cons"].update(target="scalar"), "built record target scalar on a vector arm")
        m(r, lambda s: s["act_cons"].pop("target"), "built record without a target (the ADD157 key set)")
        m(r, lambda s: s["act_cons"].update(beta_norm=1.0 / C.W_NORM * 1.001), "beta_norm differs from 1 / |w|")
        m(r, lambda s: s["act_cons"].update(beta_norm=None), "beta_norm missing")
        m(r, lambda s: s["act_cons"].update(eps_m=1e-3), "eps differs")
        m(r, lambda s: s["act_cons"].update(probe_form="forward_ridge"), "probe form differs")
        m(r, lambda s: s["levers"].pop("act_cons_target"), "levers carry no act_cons_target")
        m(r, lambda s: s["levers"].update(act_cons_target="scalar"), "levers.act_cons_target scalar")
        m(r, lambda s: s["act_cons_probe"].update(target="scalar"), "G-LIVE probe ran the scalar form")
        m(r, lambda s: s["act_cons_probe"].pop("par"), "G-LIVE probe without par")
        m(r, lambda s: s["act_cons_probe"].update(perp=0.0), "orthogonal part exactly 0 on real data (the vector term reduced to the scalar form)")
        m(r, lambda s: s["act_cons_probe"].update(par=0.5), "par above the term")
        m(r, lambda s: s["act_cons_probe"].update(perp=float("nan")), "perp not finite")
    return out


def test_every_broken_record_stops():
    cases = broken_cases()
    assert len(cases) >= 60
    for r, sc, why in cases:
        assert C.judge_selfcheck(r, sc, LOG, 0), (r, why)
    assert C.judge_selfcheck(T, good(T), "", 0)
    assert C.judge_selfcheck(T, good(T), LOG, 1)


def test_spec_w_constants_and_files():
    assert C.PARENT_W == "4.8329e-06" and C.FACTOR == 3 and C.W_V3 == "1.44987e-05" == f"{3 * 4.8329e-06:.6g}"
    assert PJ["w"] == {T: "1.44987e-05", B: "1.44987e-05"} and PJ["w_rule"] == "x3_of_add184" and PJ["w_parent_add184"] == "4.8329e-06" and PJ["w_factor"] == 3
    assert C.w_problems(PJ["w"], PJ["w_rule"], PJ["w_parent_add184"], PJ["w_factor"]) == []
    assert C.w_problems_now() == [] or C.WSTR != PJ["w"]                                 # (module state may be patched by other tests; the file itself is checked above)
    # the tree list is ADD184's, byte for byte
    a184 = os.path.join(HERE, "..", "..", "a184", "code", "expected_tree.json")
    if os.path.isfile(a184):
        assert open(a184, "rb").read() == open(os.path.join(HERE, "expected_tree.json"), "rb").read()
    assert len(json.load(open(os.path.join(HERE, "expected_tree.json")))) == 873


def test_w_equal_control():
    w = float(TESTW)
    assert C.w_equal_bad(w, w) is None
    assert C.w_equal_bad(w, w * 1.001) and C.w_equal_bad(w, 4.8329e-06) and C.w_equal_bad(w, 0.0) and C.w_equal_bad(None, w) and C.w_equal_bad(w, float("nan"))


def test_w_refuses_anything_but_3x_add184():
    good = {T: "1.44987e-05", B: "1.44987e-05"}
    ok = lambda w=good, rule="x3_of_add184", parent="4.8329e-06", factor=3: C.w_problems(w, rule, parent, factor)
    assert ok() == []
    for bad in ("4.8329e-06",                       # ADD184's own W: no step
                "1.44987e-5x", "1.4499e-05", "1.44988e-05", "1.449870e-05",   # not the rounded 3 x parent (string compare is exact)
                "9.6658e-06",                       # x2
                "1.93316e-05",                      # x4
                "1.44987000001e-05", "0.0000144987",
                "1.66717e-05",                      # U2D10_s0's W (the scalar twin), the tempting near value
                "5.55723e-06", "1.4e-05", "0", "-1.44987e-05", "nan", "inf", "@@FILL_W_V@@", "", None):
        assert ok({T: bad, B: bad}), bad
    assert ok({T: "1.44987e-05", B: "4.8329e-06"})                                     # one arm moved only
    assert ok({T: "1.44987e-05", B: "1.44987e-05 "}) and ok({T: "1.44987e-05"}) and ok({T: "1.44987e-05", B: "1.44987e-05", "X": "1"})
    assert ok(rule="rho") and ok(rule="x3_of_add185") and ok(rule=None) and ok(rule="@@FILL@@")
    assert ok(parent="5.55723e-06") and ok(parent=None) and ok(parent="4.8329e-6")
    assert ok(factor=2) and ok(factor=3.5) and ok(factor=None) and ok(factor=True) and ok(factor="3")
    # a self-consistent forgery (W, parent and factor all edited in the file) still fails against the chain's own constants
    assert ok({T: "9.6658e-06", B: "9.6658e-06"}, factor=2) and ok({T: "9.6658e-06", B: "9.6658e-06"}, parent="4.8329e-06", factor=2)
    assert C.w_problems({T: "1.93316e-05", B: "1.93316e-05"}, "x3_of_add184", "4.8329e-06", 4)


def test_dry_mode_refuses_a_wrong_w(tmp_path):
    old = C.WSTR, C.W_RULE, C.W_PARENT, C.W_FACTOR
    try:
        for badw in ("@@FILL_W_V@@", "4.8329e-06", "1.66717e-05"):
            C.WSTR = {T: badw, B: badw}
            assert C.dry_render(str(tmp_path / "d"), os.path.join(HERE, "fixtures", "CTL_s0.argv.json")) == 1
            assert not (tmp_path / "d").exists()
    finally:
        C.WSTR, C.W_RULE, C.W_PARENT, C.W_FACTOR = old
    assert C.dry_render(str(tmp_path / "ok"), os.path.join(HERE, "fixtures", "CTL_s0.argv.json"), os.path.join(HERE, "fixtures", "V2T_s0.argv.json")) == 0
    assert C.dry_render(str(tmp_path / "bad"), os.path.join(HERE, "fixtures", "CTL_s0.argv.json"), os.path.join(HERE, "fixtures", "CTL_s0.argv.json")) == 1      # a wrong ADD184 fixture refuses


def render_pair():
    return C.render_arm(T, SRC), C.render_arm(B, SRC)


def test_render_shape_and_card_argv_diffs():
    vt, vb = render_pair()
    for r, n in ((T, vt), (B, vb)):
        assert n[n.index("--init-ckpt") + 1].endswith("/rh/RH_s0/ckpt_last.pt") and n[n.index("--dagger-p") + 1] == "0"
        assert "--wm-rollout-k" not in n and n[-4:] == ["--act-cons-level", "2", "--act-cons-target", "vector"]
        assert n[n.index("--w-act-cons") + 1] == TESTW and n[n.index("--act-cons-probe") + 1] == C.PPATH[r] and n[n.index("--act-cons-probe-sha256") + 1] == U2SHA
        assert n[n.index("--out") + 1] == f"/workspace/v8proof/run_a185/runs/{r}/train"
    assert vt[vt.index("--seed") + 1] == "0" and vb[vb.index("--seed") + 1] == "100"
    assert C.card_diff_problems(vt, vb, V2T184) == []
    # the card's token diff vs ADD184's own argv: --w-act-cons and the run dir, nothing else (same length)
    assert len(vt) == len(V2T184) and [V2T184[i] for i in range(len(vt)) if vt[i] != V2T184[i]] == ["/workspace/v8proof/run_a184/runs/V2T_s0/train", "4.8329e-06"]
    d = C.token_diff(vt, V2T184)
    assert [(x[1], x[2]) for x in d] == [("/workspace/v8proof/run_a185/runs/V2D_s0/train", "/workspace/v8proof/run_a184/runs/V2T_s0/train"), ("1.44987e-05", "4.8329e-06")], d
    # the shipped dry render IS this render
    for r, n in ((T, vt), (B, vb)):
        assert json.load(open(os.path.join(HERE, "dry", f"{r}.argv.json")))["argv"] == n
        assert json.load(open(os.path.join(HERE, "dry", "RENDER_ADD185.json")))[r]["argv_sha256"] == C.argv_sha(n)


def test_card_argv_diff_controls_refuse_swapped_or_extra_tokens():
    vt, vb = render_pair()
    ok = C.card_diff_problems
    def mod(a, f):
        a = list(a); f(a); return a
    assert ok(mod(vt, lambda a: a.__setitem__(a.index("--lr") + 1, "2e-4")), vb, V2T184)                       # a changed lr on V2D (also differs from V2Db)
    assert ok(vt, mod(vb, lambda a: a.__setitem__(a.index("--lr") + 1, "2e-4")), V2T184)
    assert ok(vt, mod(vb, lambda a: a.__setitem__(a.index("--seed") + 1, "7")), V2T184)                        # wrong replicate seed
    assert ok(vt, mod(vb, lambda a: a.__setitem__(a.index("--w-act-cons") + 1, "1e-5")), V2T184)               # the replicate with another W
    assert ok(vt, mod(vb, lambda a: a.extend(["--extra", "1"])), V2T184)                                        # an extra token
    assert ok(mod(vt, lambda a: a.__setitem__(-1, "scalar")), mod(vb, lambda a: a.__setitem__(-1, "scalar")), V2T184)   # target not vector (differs from V2T184)
    assert ok(mod(vt, lambda a: a.__setitem__(a.index("--batch") + 1, "32")), mod(vb, lambda a: a.__setitem__(a.index("--batch") + 1, "32")), V2T184)   # V2D and V2Db alike but off V2T
    assert ok(vt, vb, mod(V2T184, lambda a: a.__setitem__(a.index("--lr") + 1, "2e-4")))
    assert ok(mod(vt, lambda a: a.extend(["--act-cons-target", "vector"])), mod(vb, lambda a: a.extend(["--act-cons-target", "vector"])), V2T184)
    assert ok(vb, vt, V2T184)                                                                                     # swapped arms (seed 100 first)
    assert ok(vt, vb, vt)                                                                                         # ADD184's argv equal to V2D: W not stepped
    assert ok(vt, vb, mod(V2T184, lambda a: a.__setitem__(a.index("--w-act-cons") + 1, "5.55723e-06")))           # the parent fixture is not ADD184's W
    assert ok(mod(vt, lambda a: a.__setitem__(a.index("--w-act-cons") + 1, "9.6658e-06")), mod(vb, lambda a: a.__setitem__(a.index("--w-act-cons") + 1, "9.6658e-06")), V2T184)   # x2
    assert ok(vt[:-2], vb[:-2], V2T184) and ok([], [], [])


def test_pass_record_binding():
    cur = {"argv_sha256": "a", "tree_manifest_sha256": "t", "tree_key_shas": {"x": "1"}, "cache_manifest_sha256": "c", "probe_sha256": "p"}
    rec = {"run": T, "PASS": True, **cur}
    assert C.check_pass_record(T, rec, cur) == []
    for k in cur:
        c2 = copy.deepcopy(cur); c2[k] = "changed" if k != "tree_key_shas" else {"x": "2"}
        assert C.check_pass_record(T, rec, c2), k
    assert C.check_pass_record(B, rec, cur)


def test_budget_stop():
    L = {"smoke_s": 474.0, "runs": {}}                       # the contended smoke of ADD182 AM1
    ok, real, proj = C.budget_ok(L, C.NAMES, 960.0)          # 474 + 2 x 960 = 2,394 <= 2,600
    assert ok and abs(proj - 1920.0) < 1e-6
    ok, _, _ = C.budget_ok({"smoke_s": 240.0, "runs": {}}, C.NAMES, 1160.0)    # 240 + 2 x 1,160 = 2,560 <= 2,600
    assert ok
    ok, _, _ = C.budget_ok({"smoke_s": 474.0, "runs": {}}, C.NAMES, 1070.0)    # 474 + 2,140 = 2,614 > 2,600
    assert not ok
    ok, _, _ = C.budget_ok({"smoke_s": 240.0, "runs": {T: {"gpu_s": 960.0, "done": True}}}, C.NAMES, 1400.0)   # T done at 960: B priced at the done run's pace: 240 + 960 + 960 = 2,160
    assert ok


# ---------------------------------------------------------------- yield accounting (a priority yield is realised, but is neither a price nor progress)
def _yf(monkeypatch, tmp_path):
    import importlib.util, os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "a185b_chain.py")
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
