"""Pass/fail logic of a180_chain.py (no pod, no GPU). A deliberately broken selfcheck record must stop it; the render equals the dry render; the budget stops at 2,580 GPU-s."""
import copy, importlib.util, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("a180_chain", os.path.join(HERE, "a180_chain.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
PJ = json.load(open(os.path.join(HERE, "a180code", "PROBES_ADD180.json")))
C.PROBE, C.WSTR, C.PPATH = PJ["probes"], PJ["w"], PJ["probe_path"]


def good(r):
    s = C.SPEC[r]
    base = C.BASE_SHA[str(s["base"])]
    sc = {"declared_vs_built": "PASS", "live": {"pass": True, "missing_terms": [], "unexpected_terms": [], "terms": {"ade": 1.9, "total": 19.1}},
          "levers": {"dagger_p": 0, "dagger": {"dagger_p": 0}}, "info": {"init_ckpt": {"applied": True, "n_mismatch_after_load": 0, "sha256": base}}}
    pk = C.PROBE[r]
    p = {"act_cons": "on", "pass": True, "n_valid": 40.0, "term": 0.3, "grad_abs_sum_elsewhere": 0.0, "control_all_invalid_term": 0.0, "control_all_invalid_has_graph": False,
         "probe_sha256": pk}
    for k in C.REACH[s["level"]]:
        p[k] = 3.0
    sc["act_cons_probe"] = p
    sc["levers"].update(w_act_cons=float(C.WSTR[r]), act_cons_max=1.5, act_cons_probe_sha256=pk, probe_base_sha256=base)
    if s["level"] == 1:
        sc["act_cons"] = {"probe_base_sha256": base, "level": 1, "l1_k": 10, "probe_level": 1, "probe_meta": {"level": 1}, "reads": [[6, 1.2], [10, 2.0]]}
        sc["levers"]["act_cons_level"] = 1
    else:
        sc["act_cons"] = {"probe_base_sha256": base, "level": 2, "l2_k": 5, "probe_meta": {"card": "ADD179"}}
    return sc


LOG = "SELFCHECK PASS {}"


def test_spec():
    assert C.NAMES == ["L1F_s0", "U2_s0"] and C.SMOKE_RUN == "L1F_s0"
    assert C.SPEC["L1F_s0"]["level"] == 1 and C.SPEC["U2_s0"]["level"] == 2
    assert abs(C.BUDGET_H * 3600 - 2580.0) < 1e-9
    assert C.WSTR["U2_s0"] == "0.000166717"                          # W_C1P x norm(w_PROBE179) / norm(w_U2), actcons180/probe/U2PROBE180_s0.json
    assert C.PROBE["U2_s0"] == "03c9abe3ead900fe99713d458bebd68091f2f6bc5718bd123b1616f86b3d4f5b"   # PROBE180_U2_RH_s0.pt
    assert C.PPATH["L1F_s0"].endswith("/a180/probe/PROBE180_L1_RH_s0.pt") and C.PPATH["U2_s0"].endswith("/a180/probe/PROBE180_U2_RH_s0.pt")


def test_all_good_records_pass():
    for r in C.NAMES:
        assert C.judge_selfcheck(r, good(r), LOG, 0) == [], (r, C.judge_selfcheck(r, good(r), LOG, 0))


def broken_cases():
    l1, l2 = "L1F_s0", "U2_s0"
    out = []

    def m(r, f, why):
        sc = good(r); f(sc); out.append((r, sc, why))
    m(l1, lambda s: s["act_cons_probe"].update(n_valid=0.0), "n_valid 0")
    m(l1, lambda s: s["act_cons_probe"].update(grad_norm_predictor_L1=0.0), "zero level-1 predictor gradient")
    m(l1, lambda s: s["act_cons_probe"].update(grad_norm_act_embed=0.0), "zero action-embedding gradient")
    m(l1, lambda s: s["act_cons_probe"].update(grad_abs_sum_elsewhere=1e-9), "gradient elsewhere")
    m(l1, lambda s: s["act_cons_probe"].update(grad_norm_predictor_L2=4.0), "level-2 reach keys on the level-1 arm (the level-2 term ran)")
    m(l1, lambda s: s["act_cons"].update(level=2), "built level 2 on the level-1 arm")
    m(l1, lambda s: s["act_cons"].update(probe_level=None), "a level-2 probe on the level-1 arm")
    m(l1, lambda s: s["levers"].pop("act_cons_level"), "no level lever on the level-1 arm")
    m(l1, lambda s: s["act_cons"].update(reads=[[3, 1.2], [5, 2.0]]), "level-2 reads on the level-1 arm")
    m(l1, lambda s: s["levers"].update(w_act_cons=float(C.WSTR["U2_s0"])), "the U2 arm weight on the level-1 arm")
    m(l1, lambda s: s["levers"].update(act_cons_probe_sha256=C.PROBE["U2_s0"]), "the level-2 probe sha on the level-1 arm")
    m(l1, lambda s: s["act_cons_probe"].update(control_all_invalid_term=1e-12), "all-invalid control not exactly 0.0")
    m(l1, lambda s: s["act_cons_probe"].update(control_all_invalid_has_graph=True), "all-invalid control with a graph")
    m(l2, lambda s: s["act_cons_probe"].update(grad_norm_macro_L2=0.0), "zero level-2 macro gradient")
    m(l2, lambda s: s["act_cons_probe"].update(grad_norm_predictor_L1=1.0), "level-1 reach keys on the level-2 arm")
    m(l2, lambda s: s["levers"].update(w_act_cons=2.36e-05), "ADD179 C1P weight on the U2 arm")
    m(l2, lambda s: s["levers"].__setitem__("act_cons_level", 2), "a level key on a level-2 record (the ADD157 key set changed)")
    m(l2, lambda s: s["act_cons"].update(level=1), "built level 1 on the level-2 arm")
    m(l2, lambda s: s["levers"].update(probe_base_sha256=C.BASE_SHA["1"]), "probe base sha differs")
    m(l2, lambda s: s["levers"].update(dagger_p=0.1), "dagger on")
    m(l2, lambda s: s["info"]["init_ckpt"].update(n_mismatch_after_load=3), "step 0 differs from RH")
    m(l2, lambda s: s["live"]["terms"].update(wm=float("nan")), "non-finite loss term")
    m(l2, lambda s: s.__setitem__("declared_vs_built", "FAIL: lever"), "declared vs built")
    m(l2, lambda s: s["levers"].__setitem__("wm_ladder_readback", {"built": {"k": [10, 7, 3]}}), "R1 built on an R0 arm")
    return out


def test_every_broken_record_stops():
    for r, sc, why in broken_cases():
        assert C.judge_selfcheck(r, sc, LOG, 0), why
    assert C.judge_selfcheck("L1F_s0", good("L1F_s0"), "", 0)
    assert C.judge_selfcheck("L1F_s0", good("L1F_s0"), LOG, 1)


def test_pass_record_binding():
    cur = {"argv_sha256": "a", "tree_manifest_sha256": "t", "tree_key_shas": {"x": "1"}, "cache_manifest_sha256": "c", "probe_sha256": "p"}
    rec = {"run": "L1F_s0", "PASS": True, **cur}
    assert C.check_pass_record("L1F_s0", rec, cur) == []
    for k in cur:
        c2 = copy.deepcopy(cur); c2[k] = "changed" if k != "tree_key_shas" else {"x": "2"}
        assert C.check_pass_record("L1F_s0", rec, c2), k
    assert C.check_pass_record("U2_s0", rec, cur)                  # a PASS record of another run


def test_render_equals_dry_and_tokens():
    dry_dir = os.path.join(HERE, "dry_add180")
    R = json.load(open(os.path.join(dry_dir, "RENDER_ADD180.json")))
    src = json.load(open(os.path.join(HERE, "pulled", "CTL_s0.argv.json")))["argv"]
    for r in C.NAMES:
        s = C.SPEC[r]
        n = C.render_arm(r, src)
        dry = json.load(open(os.path.join(dry_dir, f"{r}.argv.json")))["argv"]
        assert C.token_diff(n, dry) == [], r
        assert C.argv_sha(dry) == R[r]["argv_sha256"]
        assert n[n.index("--init-ckpt") + 1].endswith("/rh/RH_s0/ckpt_last.pt") and n[n.index("--seed") + 1] == "0" and n[n.index("--dagger-p") + 1] == "0"
        assert "--wm-rollout-k" not in n
        assert n[n.index("--w-act-cons") + 1] == C.WSTR[r] and n[n.index("--act-cons-level") + 1] == str(s["level"])
        assert n[n.index("--act-cons-probe") + 1] == C.PPATH[r] and n[n.index("--act-cons-probe-sha256") + 1] == C.PROBE[r]
    # U2_s0 differs from ADD179 C1P_s0 only in the run dir, the probe path, the probe sha256, the weight, plus the declared level flag
    a179 = json.load(open(os.path.join(HERE, "dry_add179", "C1P_s0.argv.json")))["argv"]
    nx = json.load(open(os.path.join(dry_dir, "U2_s0.argv.json")))["argv"]
    assert nx[:len(a179)] != a179 and len(nx) == len(a179) + 2 and nx[-2:] == ["--act-cons-level", "2"]
    diff = {(a, b) for a, b in zip(a179, nx) if a != b}
    pk = lambda v: {"--act-cons-probe": v, "--act-cons-probe-sha256": v}
    chg = {(a, b) for a, b in diff if "run_a179" not in a}
    assert chg == {(a179[a179.index("--w-act-cons") + 1], C.WSTR["U2_s0"]), (a179[a179.index("--act-cons-probe") + 1], C.PPATH["U2_s0"]), (a179[a179.index("--act-cons-probe-sha256") + 1], C.PROBE["U2_s0"])}, chg
    assert all("run_a179" in a and "run_a180" in b for a, b in diff if (a, b) not in chg), diff
    # L1F_s0 differs from U2_s0 only in the act-cons weight, probe path, probe sha, level and run dir
    l1 = json.load(open(os.path.join(dry_dir, "L1F_s0.argv.json")))["argv"]
    d2 = {(a, b) for a, b in zip(nx, l1) if a != b}
    assert len(l1) == len(nx) and len(d2) <= 5, d2


def test_budget_stop():
    L = {"smoke_s": 260.0, "runs": {}}
    ok, real, proj = C.budget_ok(L, C.NAMES, 940.0)                   # 260 + 2 x 940 = 2,140 <= 2,580
    assert ok and abs(proj - 1880.0) < 1e-6
    ok, _, _ = C.budget_ok(L, C.NAMES, 1200.0)                        # 260 + 2 x 1,200 = 2,660 > 2,580
    assert not ok
