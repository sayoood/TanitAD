"""Pass/fail logic of a182_chain.py (no pod, no GPU). A deliberately broken selfcheck record must stop it; the render equals the dry render; the budget stops at
3,000 GPU-s (AM1); the card control on the built W ratio (30 / 10 = 3) refuses a swapped argv."""
import copy, importlib.util, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("a182b_chain", os.path.join(HERE, "a182b_chain.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
PJ = json.load(open(os.path.join(HERE, "a182code", "PROBES_ADD182.json")))
C.PROBE, C.WSTR, C.PPATH = PJ["probes"], PJ["w"], PJ["probe_path"]
U2SHA = "03c9abe3ead900fe99713d458bebd68091f2f6bc5718bd123b1616f86b3d4f5b"   # PROBE180_U2_RH_s0.pt (ADD180)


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
    sc["act_cons"] = {"probe_base_sha256": base, "level": 2, "l2_k": 5, "probe_meta": {"card": "ADD180"}}
    return sc


LOG = "SELFCHECK PASS {}"


def test_spec():
    assert C.NAMES == ["U2D10_s0", "U2D30_s0"] and C.SMOKE_RUN == "U2D10_s0"
    assert all(C.SPEC[r]["level"] == 2 and C.SPEC[r]["seed"] == 0 and C.SPEC[r]["base"] == 0 and C.SPEC[r]["c1"] and not C.SPEC[r]["r1"] for r in C.NAMES)
    assert abs(C.BUDGET_H * 3600 - 3000.0) < 1e-9
    assert C.WSTR == {"U2D10_s0": "1.66717e-05", "U2D30_s0": "5.55723e-06"}         # 1.66717e-04 / 10 and / 30 (card section 2)
    assert C.PROBE == {"U2D10_s0": U2SHA, "U2D30_s0": U2SHA}
    assert all(C.PPATH[r] == "/workspace/v8proof/a180/probe/PROBE180_U2_RH_s0.pt" for r in C.NAMES)
    assert C.TREE == "/workspace/v8proof/a180/tree_a180" and C.EXPECTED_TREE == "/workspace/v8proof/a180/code/expected_tree.json"
    assert C.RUN == "/workspace/v8proof/run_a182" and C.DRY == "/workspace/v8proof/a182/dry"


def test_all_good_records_pass():
    for r in C.NAMES:
        assert C.judge_selfcheck(r, good(r), LOG, 0) == [], (r, C.judge_selfcheck(r, good(r), LOG, 0))


def broken_cases():
    hi, lo = "U2D10_s0", "U2D30_s0"
    out = []

    def m(r, f, why):
        sc = good(r); f(sc); out.append((r, sc, why))
    m(hi, lambda s: s["act_cons_probe"].update(n_valid=0.0), "n_valid 0")
    m(hi, lambda s: s["act_cons_probe"].update(grad_norm_macro_L2=0.0), "zero level-2 macro gradient")
    m(hi, lambda s: s["act_cons_probe"].update(grad_norm_act_embed=0.0), "zero action-embedding gradient")
    m(hi, lambda s: s["act_cons_probe"].update(grad_abs_sum_elsewhere=1e-9), "gradient elsewhere")
    m(hi, lambda s: s["act_cons_probe"].update(grad_norm_predictor_L1=1.0), "level-1 reach keys on a level-2 arm")
    m(hi, lambda s: s["levers"].update(w_act_cons=float(C.WSTR[lo])), "the U2D30 weight on the U2D10 arm")
    m(lo, lambda s: s["levers"].update(w_act_cons=float(C.WSTR[hi])), "the U2D10 weight on the U2D30 arm")
    m(lo, lambda s: s["levers"].update(w_act_cons=1.66717e-04), "the ADD180 U2 weight on the U2D30 arm")
    m(lo, lambda s: s["levers"].update(act_cons_probe_sha256="0" * 64), "probe sha differs")
    m(lo, lambda s: s["levers"].__setitem__("act_cons_level", 2), "a level key on a level-2 record (the ADD157 key set changed)")
    m(lo, lambda s: s["act_cons"].update(level=1), "built level 1 on a level-2 arm")
    m(lo, lambda s: s["act_cons_probe"].update(control_all_invalid_term=1e-12), "all-invalid control not exactly 0.0")
    m(lo, lambda s: s["act_cons_probe"].update(control_all_invalid_has_graph=True), "all-invalid control with a graph")
    m(lo, lambda s: s["levers"].update(probe_base_sha256=C.BASE_SHA["1"]), "probe base sha differs")
    m(lo, lambda s: s["levers"].update(dagger_p=0.1), "dagger on")
    m(lo, lambda s: s["info"]["init_ckpt"].update(n_mismatch_after_load=3), "step 0 differs from RH")
    m(lo, lambda s: s["live"]["terms"].update(wm=float("nan")), "non-finite loss term")
    m(lo, lambda s: s.__setitem__("declared_vs_built", "FAIL: lever"), "declared vs built")
    m(lo, lambda s: s["levers"].__setitem__("wm_ladder_readback", {"built": {"k": [10, 7, 3]}}), "R1 built on an R0 arm")
    return out


def test_every_broken_record_stops():
    for r, sc, why in broken_cases():
        assert C.judge_selfcheck(r, sc, LOG, 0), why
    assert C.judge_selfcheck("U2D10_s0", good("U2D10_s0"), "", 0)
    assert C.judge_selfcheck("U2D10_s0", good("U2D10_s0"), LOG, 1)


def test_w_ratio_control():
    hi, lo = float(C.WSTR["U2D10_s0"]), float(C.WSTR["U2D30_s0"])
    assert C.w_ratio_bad(hi, lo) is None                                  # 1.66717e-05 / 5.55723e-06 = 3.00000
    assert C.w_ratio_bad(lo, hi)                                          # swapped argv
    assert C.w_ratio_bad(1.66717e-04, lo)                                 # the ADD180 weight in place of U2D10
    assert C.w_ratio_bad(5.55723e-05, lo)                                 # the ADD181 U2D3 weight in place of U2D10
    assert C.w_ratio_bad(hi, hi) and C.w_ratio_bad(hi, 0.0) and C.w_ratio_bad(None, lo) and C.w_ratio_bad(hi, float("nan"))


def test_pass_record_binding():
    cur = {"argv_sha256": "a", "tree_manifest_sha256": "t", "tree_key_shas": {"x": "1"}, "cache_manifest_sha256": "c", "probe_sha256": "p"}
    rec = {"run": "U2D10_s0", "PASS": True, **cur}
    assert C.check_pass_record("U2D10_s0", rec, cur) == []
    for k in cur:
        c2 = copy.deepcopy(cur); c2[k] = "changed" if k != "tree_key_shas" else {"x": "2"}
        assert C.check_pass_record("U2D10_s0", rec, c2), k
    assert C.check_pass_record("U2D30_s0", rec, cur)                  # a PASS record of another run


def test_render_equals_dry_and_differs_from_u2_only_in_w_and_run_dir():
    dry_dir = os.path.join(HERE, "dry_add182")
    R = json.load(open(os.path.join(dry_dir, "RENDER_ADD182.json")))
    src = json.load(open(os.path.join(HERE, "pulled", "CTL_s0.argv.json")))["argv"]
    u2 = json.load(open(os.path.join(HERE, "dry_add180", "U2_s0.argv.json")))["argv"]
    for r in C.NAMES:
        n = C.render_arm(r, src)
        dry = json.load(open(os.path.join(dry_dir, f"{r}.argv.json")))["argv"]
        assert C.token_diff(n, dry) == [], r
        assert C.argv_sha(dry) == R[r]["argv_sha256"]
        assert n[n.index("--init-ckpt") + 1].endswith("/rh/RH_s0/ckpt_last.pt") and n[n.index("--seed") + 1] == "0" and n[n.index("--dagger-p") + 1] == "0"
        assert "--wm-rollout-k" not in n and n[-2:] == ["--act-cons-level", "2"]
        assert n[n.index("--w-act-cons") + 1] == C.WSTR[r]
        assert n[n.index("--act-cons-probe") + 1] == C.PPATH[r] and n[n.index("--act-cons-probe-sha256") + 1] == U2SHA
        # ONE lever moved against ADD180's U2_s0: the weight; plus the run dir
        assert len(n) == len(u2)
        d = {(a, b) for a, b in zip(u2, n) if a != b}
        assert d == {("0.000166717", C.WSTR[r]), ("/workspace/v8proof/run_a180/runs/U2_s0/train", f"/workspace/v8proof/run_a182/runs/{r}/train")}, d


def test_budget_stop():
    L = {"smoke_s": 260.0, "runs": {}}
    ok, real, proj = C.budget_ok(L, C.NAMES, 940.0)                   # 260 + 2 x 940 = 2,140 <= 3,000
    assert ok and abs(proj - 1880.0) < 1e-6
    ok, _, _ = C.budget_ok(L, C.NAMES, 1100.0)                        # 260 + 2 x 1,100 = 2,460 <= 3,000 (stopped under 2,400)
    assert ok
    ok, _, _ = C.budget_ok(L, C.NAMES, 1400.0)                        # 260 + 2 x 1,400 = 3,060 > 3,000
    assert not ok
    L2 = {"smoke_s": 500.006 + 240.0, "runs": {}}                    # AM1 relaunch: the stopped smoke stays booked
    ok, _, _ = C.budget_ok(L2, C.NAMES, 946.0)                        # 740 + 2 x 946 = 2,632 <= 3,000
    assert ok
