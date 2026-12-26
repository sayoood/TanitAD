"""Pass/fail logic of a184_chain.py (no pod, no GPU): a deliberately broken selfcheck record must stop it; the W file REFUSES placeholders; the W rule (rho / u2d30_exact) is enforced; the card's argv-diff controls
(V2Tb vs V2T: --seed and the run dir; V2T vs U2D30_s0: --w-act-cons, the run dir and the appended `--act-cons-target vector`) refuse a swapped or extra token; the budget stops at the line; the W equality control."""
import copy, importlib.util, json, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("a184_chain", os.path.join(HERE, "a184_chain.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
PJ = json.load(open(os.path.join(HERE, "PROBES_ADD184.json")))
TESTW = "5.55723e-06"                                           # a TEST value (the real W is frozen by the coordinator from rho); every test below sets it explicitly
C.PROBE, C.PPATH = PJ["probes"], PJ["probe_path"]
C.WSTR = {"V2T_s0": TESTW, "V2Tb_s0": TESTW}
U2SHA = "03c9abe3ead900fe99713d458bebd68091f2f6bc5718bd123b1616f86b3d4f5b"
T, B = "V2T_s0", "V2Tb_s0"
SRC = json.load(open(os.path.join(HERE, "fixtures", "CTL_s0.argv.json")))["argv"]
U2D30 = json.load(open(os.path.join(HERE, "fixtures", "U2D30_s0.argv.json")))["argv"]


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
    assert C.SPEC[T]["seed"] == 0 and C.SPEC[B]["seed"] == 100 and C.SPEC[T]["arm"] == "V2T" and C.SPEC[B]["arm"] == "V2Tb"
    assert abs(C.BUDGET_H * 3600 - C.BUDGET_S) < 1e-9 and 0.0 < C.BUDGET_S <= 3000.0
    assert C.PROBE == {T: U2SHA, B: U2SHA}
    assert all(C.PPATH[r] == "/workspace/v8proof/a180/probe/PROBE180_U2_RH_s0.pt" for r in C.NAMES)
    assert C.TREE == "/workspace/v8proof/a184/tree_a184" and C.EXPECTED_TREE == "/workspace/v8proof/a184/code/expected_tree.json"
    assert C.RUN == "/workspace/v8proof/run_a184" and C.DRY == "/workspace/v8proof/a184/dry" and C.RHO_JSON == "/workspace/v8proof/a184/code/RHO_A184.json"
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
        # ADD184: the vector form must have been built and must have run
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


def test_w_equal_control():
    w = float(TESTW)
    assert C.w_equal_bad(w, w) is None
    assert C.w_equal_bad(w, w * 1.001) and C.w_equal_bad(w, 1.66717e-05) and C.w_equal_bad(w, 0.0) and C.w_equal_bad(None, w) and C.w_equal_bad(w, float("nan"))


RHO_OK = {"median_rho": 0.8, "gate_pass": True}


def test_w_file_refuses_placeholders_and_enforces_the_rule():
    # the shipped file as it stands: every W placeholder => refused
    placeholder = C.w_problems({"V2T_s0": "@@FILL_W_V@@", "V2Tb_s0": "@@FILL_W_V@@"}, "@@FILL_rho_or_u2d30_exact@@", None, False)
    assert placeholder and any("placeholder" in x or "@@" in x for x in placeholder), placeholder
    wv = f"{5.55723e-06 / 0.8:.6g}"
    ok = {T: wv, B: wv}
    assert C.w_problems(ok, "rho", RHO_OK, True) == []
    assert C.w_problems({T: "5.55723e-06", B: "5.55723e-06"}, "u2d30_exact", RHO_OK, True) == []
    assert C.w_problems({T: "5.55723e-06", B: "5.55723e-06"}, "rho", RHO_OK, True)             # the exact parent W is not the rho rule's W
    assert C.w_problems(ok, "u2d30_exact", RHO_OK, True)
    assert C.w_problems({T: wv, B: f"{5.55723e-06 / 0.9:.6g}"}, "rho", RHO_OK, True)           # the two arms carry one W
    assert C.w_problems({T: wv}, "rho", RHO_OK, True)                                          # an arm missing
    assert C.w_problems({T: wv, B: "0"}, "rho", RHO_OK, True) and C.w_problems({T: "-1e-6", B: "-1e-6"}, "rho", RHO_OK, True) and C.w_problems({T: "nan", B: "nan"}, "rho", RHO_OK, True)
    assert C.w_problems(ok, "rho", RHO_OK, False)                                               # rho file missing / sha differs
    assert C.w_problems(ok, "@@FILL_rho_or_u2d30_exact@@", RHO_OK, True) and C.w_problems(ok, None, RHO_OK, True)
    assert C.w_problems(ok, "rho", {"median_rho": 5.0, "gate_pass": False}, True)               # rho outside [0.25, 4]
    assert C.w_problems(ok, "rho", {"median_rho": 0.8}, True) and C.w_problems(ok, "rho", None, True)
    assert C.w_problems({T: "@@FILL_W_V@@", B: "@@FILL_W_V@@"}, "rho", RHO_OK, True)


def test_dry_mode_refuses_a_placeholder_w(tmp_path, capsys):
    old = C.WSTR, C.W_RULE, C.RHO_SHA
    try:
        C.WSTR, C.W_RULE, C.RHO_SHA = {"V2T_s0": "@@FILL_W_V@@", "V2Tb_s0": "@@FILL_W_V@@"}, "@@FILL_rho_or_u2d30_exact@@", "@@FILL@@"
        assert C.dry_render(str(tmp_path / "d"), os.path.join(HERE, "fixtures", "CTL_s0.argv.json")) == 1
        assert not (tmp_path / "d").exists()
    finally:
        C.WSTR, C.W_RULE, C.RHO_SHA = old


def render_pair():
    return C.render_arm(T, SRC), C.render_arm(B, SRC)


def test_render_shape_and_card_argv_diffs():
    vt, vb = render_pair()
    for r, n in ((T, vt), (B, vb)):
        assert n[n.index("--init-ckpt") + 1].endswith("/rh/RH_s0/ckpt_last.pt") and n[n.index("--dagger-p") + 1] == "0"
        assert "--wm-rollout-k" not in n and n[-4:] == ["--act-cons-level", "2", "--act-cons-target", "vector"]
        assert n[n.index("--w-act-cons") + 1] == TESTW and n[n.index("--act-cons-probe") + 1] == C.PPATH[r] and n[n.index("--act-cons-probe-sha256") + 1] == U2SHA
        assert n[n.index("--out") + 1] == f"/workspace/v8proof/run_a184/runs/{r}/train"
    assert vt[vt.index("--seed") + 1] == "0" and vb[vb.index("--seed") + 1] == "100"
    assert C.card_diff_problems(vt, vb, U2D30) == []
    # the card's second control, constructed from the ADD182 render with the parent's own W / out dir: V2T = U2D30_s0 with W, out and the appended tokens only
    assert len(vt) == len(U2D30) + 2
    # a W different from the parent's (the rho rule): --w-act-cons differs too, and the control still holds
    old = C.WSTR
    try:
        C.WSTR = {T: "6.9e-06", B: "6.9e-06"}
        wt, wb = render_pair()
        assert wt[wt.index("--w-act-cons") + 1] == "6.9e-06" and C.card_diff_problems(wt, wb, U2D30) == []
    finally:
        C.WSTR = old


def test_card_argv_diff_controls_refuse_swapped_or_extra_tokens():
    vt, vb = render_pair()
    ok = C.card_diff_problems
    def mod(a, f):
        a = list(a); f(a); return a
    assert ok(mod(vt, lambda a: a.__setitem__(a.index("--lr") + 1, "2e-4")), vb, U2D30)                        # a changed lr on V2T (also differs from V2Tb)
    assert ok(vt, mod(vb, lambda a: a.__setitem__(a.index("--lr") + 1, "2e-4")), U2D30)
    assert ok(vt, mod(vb, lambda a: a.__setitem__(a.index("--seed") + 1, "7")), U2D30)                         # wrong replicate seed
    assert ok(vt, mod(vb, lambda a: a.__setitem__(a.index("--w-act-cons") + 1, "1e-5")), U2D30)                # the replicate with another W
    assert ok(vt, mod(vb, lambda a: a.extend(["--extra", "1"])), U2D30)                                         # an extra token
    assert ok(mod(vt, lambda a: a.__setitem__(-1, "scalar")), mod(vb, lambda a: a.__setitem__(-1, "scalar")), U2D30)   # target not vector
    assert ok(mod(vt, lambda a: a.__setitem__(a.index("--batch") + 1, "32")), mod(vb, lambda a: a.__setitem__(a.index("--batch") + 1, "32")), U2D30)   # V2T and V2Tb alike but off U2D30
    assert ok(vt, vb, mod(U2D30, lambda a: a.__setitem__(a.index("--lr") + 1, "2e-4")))
    assert ok(mod(vt, lambda a: a.extend(["--act-cons-target", "vector"])), mod(vb, lambda a: a.extend(["--act-cons-target", "vector"])), U2D30)
    assert ok(vb, vt, U2D30)                                                                                      # swapped arms (seed 100 first)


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
