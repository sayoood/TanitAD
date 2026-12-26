"""Pass/fail logic of a179_chain.py (no pod, no GPU). A deliberately broken selfcheck record must stop it."""
import copy, importlib.util, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("a179_chain", os.path.join(HERE, "a179_chain.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
PJ = json.load(open(os.path.join(HERE, "a179code", "PROBES_ADD179.json")))
C.PROBE, C.WSTR = PJ["probes"], PJ["w"]


def good(r):
    s = C.SPEC[r]
    base = C.BASE_SHA[str(s["base"])]
    sc = {"declared_vs_built": "PASS", "live": {"pass": True, "missing_terms": [], "unexpected_terms": [], "terms": {"ade": 1.9, "total": 19.1}},
          "levers": {"dagger_p": 0, "dagger": {"dagger_p": 0}}, "info": {"init_ckpt": {"applied": True, "n_mismatch_after_load": 0, "sha256": base}}}
    if s["c1"]:
        pk = C.PROBE[C.probe_key(r)]
        sc["act_cons_probe"] = {"act_cons": "on", "pass": True, "n_valid": 40.0, "term": 0.3, "grad_norm_predictor_L2": 5.0, "grad_norm_macro_L2": 2.0, "grad_norm_act_embed": 1.0,
                                "grad_abs_sum_elsewhere": 0.0, "control_all_invalid_term": 0.0, "control_all_invalid_has_graph": False, "probe_sha256": pk}
        sc["act_cons"] = {"probe_base_sha256": base}
        sc["levers"].update(w_act_cons=float(C.WSTR[C.probe_key(r)]), act_cons_max=1.5, act_cons_probe_sha256=pk, probe_base_sha256=base)
    return sc


LOG = "SELFCHECK PASS {}"


def test_spec():
    assert C.NAMES == ["C1P_s0", "NEG3_s0", "C1P_s1", "C0R0_s2", "C1P_s2"]
    assert C.probe_key("NEG3_s0") == "s0_N3" and C.probe_key("C1P_s2") == "s2"
    assert abs(C.BUDGET_H * 3600 - 7320.0) < 1e-9
    assert C.WSTR == {"s0": "2.36e-05", "s1": "2.49e-05", "s2": "2.35e-05", "s0_N3": "0.0003"}


def test_all_good_records_pass():
    for r in C.NAMES:
        assert C.judge_selfcheck(r, good(r), LOG, 0) == [], r


def broken_cases():
    c1, c0, ng = "C1P_s0", "C0R0_s2", "NEG3_s0"
    out = []
    def m(r, f, why):
        sc = good(r); f(sc); out.append((r, sc, why))
    m(c1, lambda s: s["act_cons_probe"].update(n_valid=0.0), "n_valid 0")
    m(c1, lambda s: s["act_cons_probe"].update(grad_norm_predictor_L2=0.0), "zero predictor gradient")
    m(c1, lambda s: s["act_cons_probe"].update(grad_abs_sum_elsewhere=1e-9), "gradient elsewhere")
    m(c1, lambda s: s["levers"].update(probe_base_sha256=C.BASE_SHA["1"]), "probe base sha differs")
    m(c1, lambda s: s["levers"].update(act_cons_probe_sha256="0" * 64), "probe sha differs")
    m(c1, lambda s: s["levers"].update(w_act_cons=0.0001), "ADD157 weight instead of the calibrated one")
    m(ng, lambda s: s["levers"].update(w_act_cons=2.36e-05), "NEG3 with the C1P weight")
    m(ng, lambda s: s["levers"].update(act_cons_probe_sha256=C.PROBE["s0"]), "NEG3 with the C1P probe")
    m(c1, lambda s: s["act_cons_probe"].update(**{"pass": False}), "probe pass false")
    m(c0, lambda s: s["levers"].update(dagger_p=0.1), "dagger on")
    m(c0, lambda s: s.__setitem__("act_cons_probe", {"pass": True}), "C0 carries act-cons keys")
    m(c0, lambda s: s["info"]["init_ckpt"].update(sha256=C.BASE_SHA["1"]), "C0R0_s2 starts from RH_s1")
    m(c0, lambda s: s["info"]["init_ckpt"].update(n_mismatch_after_load=3), "step 0 differs from RH")
    m(c0, lambda s: s["live"]["terms"].update(wm=float("nan")), "non-finite loss term")
    m(c0, lambda s: s["live"].update(missing_terms=["cons"]), "missing term")
    m(c0, lambda s: s.__setitem__("declared_vs_built", "FAIL: lever"), "declared vs built")
    m(c0, lambda s: s["levers"].__setitem__("wm_ladder_readback", {"built": {"k": [10, 7, 3]}}), "R1 built on an R0 arm")
    return out


def test_every_broken_record_stops():
    for r, sc, why in broken_cases():
        assert C.judge_selfcheck(r, sc, LOG, 0), why
    assert C.judge_selfcheck("C0R0_s2", good("C0R0_s2"), "", 0)
    assert C.judge_selfcheck("C0R0_s2", good("C0R0_s2"), LOG, 1)


def test_pass_record_binding():
    cur = {"argv_sha256": "a", "tree_manifest_sha256": "t", "tree_key_shas": {"x": "1"}, "cache_manifest_sha256": "c", "probe_sha256": "p"}
    rec = {"run": "C1P_s0", "PASS": True, **cur}
    assert C.check_pass_record("C1P_s0", rec, cur) == []
    for k in cur:
        c2 = copy.deepcopy(cur); c2[k] = "changed" if k != "tree_key_shas" else {"x": "2"}
        assert C.check_pass_record("C1P_s0", rec, c2), k
    rec0 = {"PASS": True, "run": "C0R0_s2", **{**cur, "probe_sha256": None}}
    assert C.check_pass_record("C0R0_s2", rec0, {**cur, "probe_sha256": None}) == []
    assert C.check_pass_record("C1P_s0", {**rec0, "run": "C1P_s0"}, {**cur, "probe_sha256": None})


def test_render_equals_dry_and_tokens():
    dry_dir = os.path.join(HERE, "dry_add179")
    R = json.load(open(os.path.join(dry_dir, "RENDER_ADD179.json")))
    for r in C.NAMES:
        s = C.SPEC[r]
        src = json.load(open(os.path.join(HERE, "pulled", f"CTL_s{min(s['base'], 1)}.argv.json")))["argv"]
        n = C.render_arm(r, src)
        dry = json.load(open(os.path.join(dry_dir, f"{r}.argv.json")))["argv"]
        assert C.token_diff(n, dry) == [], r
        assert C.argv_sha(dry) == R[r]["argv_sha256"]
        assert n[n.index("--init-ckpt") + 1].endswith(f"/rh/RH_s{s['base']}/ckpt_last.pt")
        assert n[n.index("--seed") + 1] == str(s["seed"]) and n[n.index("--dagger-p") + 1] == "0"
        assert "--wm-rollout-k" not in n
        if s["c1"]:
            assert n[n.index("--w-act-cons") + 1] == C.WSTR[C.probe_key(r)]
            assert n[n.index("--act-cons-probe") + 1].endswith(f"/a179/probe/PROBE179_RH_{C.probe_key(r)}.pt")
        else:
            assert "--w-act-cons" not in n
    # C1P_s0 differs from ADD157's C1R0_s0 only in the probe path, its sha and the weight (one lever: the target)
    a157 = json.load(open(os.path.join(HERE, "dry_add157", "C1R0_s0.argv.json")))["argv"]
    n179 = json.load(open(os.path.join(dry_dir, "C1P_s0.argv.json")))["argv"]
    diff = {a for a, b in zip(a157, n179) if a != b}
    assert len(a157) == len(n179)
    assert all(("run_a157" in x) or ("PROBE_RH_s0" in x) or x in ("0.0001", "22defd35f030222b4fc52237ade36cda5d87ac3e70828f6633e81a239cedbfab") for x in diff), diff


def test_budget_stop():
    L = {"smoke_s": 300.0, "runs": {}}
    ok, real, proj = C.budget_ok(L, C.NAMES, 1300.0)
    assert ok and abs(proj - 6500.0) < 1e-6
    ok, _, _ = C.budget_ok(L, C.NAMES, 1500.0)        # 300 + 5 x 1500 = 7,800 s > 7,320
    assert not ok
