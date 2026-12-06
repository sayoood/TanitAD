"""Pass/fail logic of a157_chain.py (no pod, no GPU). A deliberately broken selfcheck record must stop it."""
import copy, importlib.util, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("a157_chain", os.path.join(HERE, "a157_chain.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


def good(r):
    s = C.SPEC[r]
    base = C.BASE_SHA[str(s["base"])]
    sc = {"declared_vs_built": "PASS", "live": {"pass": True, "missing_terms": [], "unexpected_terms": [], "terms": {"ade": 1.9, "total": 19.1}},
          "levers": {"dagger_p": 0, "dagger": {"dagger_p": 0}}, "info": {"init_ckpt": {"applied": True, "n_mismatch_after_load": 0, "sha256": base}}}
    if s["r1"]:
        sc["levers"]["wm_ladder_readback"] = {"declared": {"wm_rollout_k": [10, 7, 3]}, "built": {"k": [10, 7, 3]}}
    if s["c1"]:
        pk = C.PROBE[C.probe_key(r)]
        sc["act_cons_probe"] = {"act_cons": "on", "pass": True, "n_valid": 40.0, "term": 0.3, "grad_norm_predictor_L2": 5.0, "grad_norm_macro_L2": 2.0, "grad_norm_act_embed": 1.0,
                                "grad_abs_sum_elsewhere": 0.0, "control_all_invalid_term": 0.0, "control_all_invalid_has_graph": False, "probe_sha256": pk}
        sc["act_cons"] = {"probe_base_sha256": base}
        sc["levers"].update(w_act_cons=0.0001, act_cons_max=1.5, act_cons_probe_sha256=pk, probe_base_sha256=base)
    return sc


LOG = "SELFCHECK PASS {}"


def test_all_ten_good_records_pass():
    for r in C.NAMES:
        assert C.judge_selfcheck(r, good(r), LOG, 0) == [], r


def broken_cases():
    c1, c0 = "C1R1_s0", "C0R0_s0"
    out = []
    def m(r, f, why):
        sc = good(r); f(sc); out.append((r, sc, why))
    m(c1, lambda s: s["act_cons_probe"].update(n_valid=0.0), "n_valid 0")
    m(c1, lambda s: s["act_cons_probe"].update(grad_norm_predictor_L2=0.0), "zero predictor gradient")
    m(c1, lambda s: s["act_cons_probe"].update(grad_abs_sum_elsewhere=1e-9), "gradient elsewhere")
    m(c1, lambda s: s["levers"].update(probe_base_sha256=C.BASE_SHA["1"]), "probe base sha differs")
    m(c1, lambda s: s["levers"].update(act_cons_probe_sha256="0" * 64), "probe sha differs")
    m(c1, lambda s: s["act_cons_probe"].update(**{"pass": False}), "probe pass false")
    m(c0, lambda s: s["levers"].update(dagger_p=0.1), "dagger on")
    m(c0, lambda s: s.__setitem__("act_cons_probe", {"pass": True}), "C0 carries act-cons keys")
    m(c0, lambda s: s["info"]["init_ckpt"].update(n_mismatch_after_load=3), "step 0 differs from RH")
    m(c0, lambda s: s["live"]["terms"].update(wm=float("nan")), "non-finite loss term")
    m(c0, lambda s: s["live"].update(missing_terms=["cons"]), "missing term")
    m(c0, lambda s: s.__setitem__("declared_vs_built", "FAIL: lever"), "declared vs built")
    m("C0R1_s0", lambda s: s["levers"].pop("wm_ladder_readback"), "R1 arm without ladder readback")
    m("C0R1_s0", lambda s: s["levers"]["wm_ladder_readback"]["built"].update(k=[1, 1, 1]), "R1 not built")
    return out


def test_every_broken_record_stops():
    for r, sc, why in broken_cases():
        assert C.judge_selfcheck(r, sc, LOG, 0), why
    assert C.judge_selfcheck("C0R0_s0", good("C0R0_s0"), "", 0)          # no SELFCHECK PASS line
    assert C.judge_selfcheck("C0R0_s0", good("C0R0_s0"), LOG, 1)         # rc != 0


def test_pass_record_binding():
    cur = {"argv_sha256": "a", "tree_manifest_sha256": "t", "tree_key_shas": {"x": "1"}, "cache_manifest_sha256": "c", "probe_sha256": "p"}
    rec = {"run": "C1R1_s0", "PASS": True, **cur}
    assert C.check_pass_record("C1R1_s0", rec, cur) == []
    for k in cur:
        c2 = copy.deepcopy(cur); c2[k] = "changed" if k != "tree_key_shas" else {"x": "2"}
        assert C.check_pass_record("C1R1_s0", rec, c2), k
    assert C.check_pass_record("C1R1_s0", {**rec, "PASS": False}, cur)
    assert C.check_pass_record("C1R1_s0", {k: v for k, v in rec.items() if k != "probe_sha256"}, cur)


def test_render_equals_dry_with_empty_diff():
    dry_dir = os.path.join(HERE, "dry_add157")
    for r in C.NAMES:
        src = json.load(open(os.path.join(HERE, "pulled", f"CTL_s{C.SPEC[r]['base']}.argv.json")))["argv"]
        n = C.render_arm(r, src)
        dry = json.load(open(os.path.join(dry_dir, f"{r}.argv.json")))["argv"]
        assert C.token_diff(n, dry) == [], r
        assert C.argv_sha(dry) == json.load(open(os.path.join(dry_dir, "RENDER_ADD157.json")))[r]["argv_sha256"]
    # a changed token is detected
    assert C.token_diff(["a", "b"], ["a", "c"]) and C.token_diff(["a"], ["a", "b"])


def test_budget_stop():
    est = 1400.0                                     # per-run estimate, s
    L = {"smoke_s": 200.0, "runs": {}}
    ok, real, proj = C.budget_ok(L, C.NAMES, est)
    assert ok and abs(proj - 14000.0) < 1e-6
    ok, _, _ = C.budget_ok(L, C.NAMES, 2000.0)       # 10 x 2000 s = 5.56 h > 5.0
    assert not ok
    L = {"smoke_s": 200.0, "runs": {"C0R0_s0": {"gpu_s": 900.0, "done": True}, "C1R1_s0": {"gpu_s": 3000.0, "done": True}}}
    ok, real, proj = C.budget_ok(L, C.NAMES[2:], est)
    assert real == 4100.0
    assert ok and proj == 4 * 1400.0 + 2 * 900.0 + 2 * 3000.0   # unmeasured classes: smoke est; C0R0 class 900 (x2), C1R1 class 3000 (x2)
    L["runs"]["C1R0_s0"] = {"gpu_s": 5000.0, "done": False}   # realised keeps counting an unfinished run
    ok, real, proj = C.budget_ok(L, C.NAMES[2:], est)
    assert real == 9100.0

def test_pass_record_c0_arm_probe_none():
    rec = {"PASS": True, "run": "C0R0_s0", "argv_sha256": "a", "tree_manifest_sha256": "m", "tree_key_shas": {"k": "v"}, "cache_manifest_sha256": "c", "probe_sha256": None}
    cur = {k: v for k, v in rec.items() if k not in ("PASS", "run")}
    assert C.check_pass_record("C0R0_s0", rec, cur) == []
    assert C.check_pass_record("C0R0_s0", {**rec, "probe_sha256": "x"}, cur)
    assert C.check_pass_record("C0R0_s0", rec, {**cur, "probe_sha256": "x"})
    assert C.check_pass_record("C0R0_s0", {k: v for k, v in rec.items() if k != "probe_sha256"}, cur)
    assert C.check_pass_record("C0R0_s0", {**rec, "argv_sha256": "b"}, cur)
    # a C1 arm still refuses a None probe
    assert C.check_pass_record("C1R1_s0", {**rec, "run": "C1R1_s0"}, cur)
