"""Logic of b2_a186_chain.py on the dev box (no GPU, no box 2): the four argv equal the pod argv except paths + the W value, and ADD185's own box-2 argv except --w-act-cons + --out; W refusals; card argv-diff controls;
selfcheck judge (good + broken records); PASS binding; the ADD185 gate (tree, cache manifest, torch) with planted faults; budget stop at 5 GPU-h; the box-2 busy lock; attempt booking; reboot resume; smoke records peak VRAM."""
import copy, importlib.util, json, math, os, sys
import pytest
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("b2_a186_chain", os.path.join(HERE, "b2_a186_chain.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
SRC = {k: json.load(open(os.path.join(HERE, "src_argv", f"{k}.argv.json")))["argv"] for k in ("V2D_s0", "V2Db_s0")}
PULLED = "C:/Users/Admin/v8proof_runs"
PARENT = {k: json.load(open(f"{PULLED}/A185B2_{k}/argv.json"))["argv"] for k in ("V2DB_s0", "V2DBb_s0")}
A185_PASS = json.load(open(f"{PULLED}/A185B2_C0R0B_s0/PASS.json"))
A185_REC = json.load(open(f"{PULLED}/A185B2_C0R0B_s0/RUN_RECORD.json"))


def render_all():
    return {r: C.render_arm(r, SRC[C.SPEC[r]["src"]]) for r in C.NAMES}


# ------------------------------------------------------------------ spec + render
def test_spec_and_paths():
    assert C.NAMES == ["V2E_s0", "V2Eb_s0", "V2F_s0", "V2Fb_s0"] and C.SMOKE_RUN == "V2E_s0"
    assert [C.SPEC[r]["seed"] for r in C.NAMES] == [0, 100, 0, 100] and all(C.SPEC[r]["c1"] and not C.SPEC[r]["r1"] and C.SPEC[r]["level"] == 2 and C.SPEC[r]["base"] == 0 for r in C.NAMES)
    assert [C.SPEC[r]["dose"] for r in C.NAMES] == ["E", "E", "F", "F"] and [C.SPEC[r]["src"] for r in C.NAMES] == ["V2D_s0", "V2Db_s0", "V2D_s0", "V2Db_s0"]
    assert C.BUDGET_S == 18000.0 and C.BUDGET_H == 5.0 and C.OWNER == "A186"
    assert C.ROOT == "D:/tanitad/a186" and C.RUN == "D:/tanitad/a186/run_a186" and C.CODE == "D:/tanitad/a186/code"
    assert C.TREE == "D:/tanitad/a185b2/tree_a184" and C.P185 == "D:/tanitad/a185b2" and C.CACHE_MANIFEST == "D:/tanitad/cache_union/train/manifest.jsonl"
    assert C.BUSY == "D:/tanitad/rhacc10k/BOX2_BUSY.txt"
    assert not hasattr(C, "LOCK") and not hasattr(C, "PRIO")
    src = open(os.path.join(HERE, "b2_a186_chain.py")).read()
    for tok in ("fcntl", "PRIORITY_refcv9", "preexec_fn", "os.nice"):
        assert tok not in src.replace("No pod lock, no PRIORITY file", ""), tok
    assert 'PYTHONPATH=";".join' in src and 'CUDA_VISIBLE_DEVICES"] = "-1"' in src
    assert "A186_CHAIN.DONE" in src and "A185B2_CHAIN.DONE" in src       # own marker; ADD185's marker is only read
    # nothing writes under ADD185's root: every write path in the file is under RUN / ROOT / B2 + /tmp
    for line in src.splitlines():
        if "P185" in line and ("open(" in line and ", \"w\"" in line):
            raise AssertionError("a write into ADD185's root: " + line)


def test_source_argv_shas_and_pod_identity():
    for k, a in SRC.items():
        assert C.argv_sha(a) == C.SRC_ARGV_SHA[k], k
    assert set(C.SRC_ARGV_SHA) == {"V2D_s0", "V2Db_s0"}
    assert C.argv_sha(SRC["V2D_s0"]).startswith("07f2250b") and C.argv_sha(SRC["V2Db_s0"]).startswith("5e110c4e")


def test_render_differs_from_pod_only_in_paths_and_w_and_from_add185_only_in_w_and_out():
    av = render_all()
    for r in C.NAMES:
        pod = SRC[C.SPEC[r]["src"]]
        assert C.argv_problems(r, pod, av[r]) == [], (r, C.argv_problems(r, pod, av[r]))
        assert all(not t.startswith(C.POD) for t in av[r])
        d = C.token_diff(pod, av[r])
        ok = lambda a, b: (a.startswith(C.POD) and b.startswith("D:/tanitad/")) or (a == "1.44987e-05" and b == C.WSTR[r])
        assert d and all(ok(a, b) for _, a, b in d), d
        assert av[r][av[r].index("--out") + 1] == f"{C.RUN}/runs/{r}/train"
        par = PARENT[C.PARENT_RUN[r]]
        assert C.parent_diff_problems(r, av[r], par) == [], C.parent_diff_problems(r, av[r], par)
        diff = [i for i in range(len(par)) if par[i] != av[r][i]]
        assert [par[i - 1] for i in diff] == ["--out", "--w-act-cons"] or [par[i - 1] for i in diff] == ["--w-act-cons", "--out"], diff
        assert av[r][av[r].index("--init-ckpt") + 1] == "D:/tanitad/a185b2/rh/RH_s0/ckpt_last.pt" and av[r][av[r].index("--cache-dir") + 1] == "D:/tanitad/cache_union"
    assert C.card_diff_problems(av) == []
    w = lambda r: av[r][av[r].index("--w-act-cons") + 1]
    assert [w(r) for r in C.NAMES] == ["4.34961e-05", "4.34961e-05", "2.51125e-05", "2.51125e-05"]
    assert [av[r][av[r].index("--seed") + 1] for r in C.NAMES] == ["0", "100", "0", "100"]


def test_non_path_difference_refused():
    av = render_all()
    pod = SRC["V2D_s0"]
    for mut in (lambda a: a.__setitem__(a.index("--batch") + 1, "32"), lambda a: a.__setitem__(a.index("--lr") + 1, "2e-4"), lambda a: a.__setitem__(a.index("--device") + 1, "cpu"),
                lambda a: a.append("--extra"), lambda a: a.__setitem__(a.index("--w-acc") + 1, "1"), lambda a: a.__setitem__(a.index("--steps") + 1, "3001"), lambda a: a.__setitem__(a.index("--seed") + 1, "7")):
        b = list(av["V2E_s0"]); mut(b)
        assert C.argv_problems("V2E_s0", pod, b), "a non-path change must be refused"
    # the extra difference against ADD185's own argv is refused by the parent comparison too
    b = list(av["V2E_s0"]); b[b.index("--lr") + 1] = "2e-4"
    assert C.parent_diff_problems("V2E_s0", b, PARENT["V2DB_s0"])
    b = list(av["V2E_s0"]); b.append("--extra")
    assert C.parent_diff_problems("V2E_s0", b, PARENT["V2DB_s0"]) and C.parent_diff_problems("V2E_s0", av["V2E_s0"], None)
    # an arm that carries ADD185's own W: the dose step is missing
    b = list(av["V2E_s0"]); b[b.index("--w-act-cons") + 1] = "1.44987e-05"
    assert C.argv_problems("V2E_s0", pod, b) and C.parent_diff_problems("V2E_s0", b, PARENT["V2DB_s0"])
    # a pod path that survives
    b = list(av["V2E_s0"]); b[b.index("--p10") + 1] = pod[pod.index("--p10") + 1]
    assert any("still a pod path" in x or "not a path" in x for x in C.argv_problems("V2E_s0", pod, b))
    with pytest.raises(ValueError):
        C.map_tok(C.POD + "/elsewhere/x.pt")
    b = list(av["V2E_s0"]); b[b.index("--batch") + 1] = "D:/tanitad/x"
    assert C.argv_problems("V2E_s0", pod, b)
    # an arm rendered with the other dose's W on the right seed and run dir
    b = list(av["V2E_s0"]); b[b.index("--w-act-cons") + 1] = "2.51125e-05"
    assert C.argv_problems("V2E_s0", pod, b)


def test_card_controls_refuse_swapped_or_extra():
    av = render_all()
    sw = lambda a, r, f, v: a[r].__setitem__(a[r].index(f) + 1, v)
    for f in (lambda a: sw(a, "V2Eb_s0", "--lr", "2e-4"), lambda a: sw(a, "V2Eb_s0", "--seed", "7"),
              lambda a: sw(a, "V2F_s0", "--w-act-cons", "4.34961e-05"), lambda a: a["V2Fb_s0"].append("--x"),
              lambda a: sw(a, "V2E_s0", "--act-cons-level", "1"), lambda a: sw(a, "V2F_s0", "--act-cons-target", "scalar"),
              lambda a: sw(a, "V2E_s0", "--seed", "100"),                                          # swapped seeds: V2E_s0 and V2Eb_s0 both 100
              lambda a: (sw(a, "V2E_s0", "--seed", "100"), sw(a, "V2Eb_s0", "--seed", "0")),         # swapped seeds, the twin relation still holds
              lambda a: (sw(a, "V2F_s0", "--seed", "100"), sw(a, "V2Fb_s0", "--seed", "0")),
              lambda a: (sw(a, "V2E_s0", "--seed", "100"), sw(a, "V2Eb_s0", "--seed", "0"), sw(a, "V2F_s0", "--seed", "100"), sw(a, "V2Fb_s0", "--seed", "0")),         # every seed swapped: only the seed values can see it
              lambda a: (sw(a, "V2E_s0", "--w-act-cons", "2.51125e-05"), sw(a, "V2Eb_s0", "--w-act-cons", "2.51125e-05"), sw(a, "V2F_s0", "--w-act-cons", "4.34961e-05"), sw(a, "V2Fb_s0", "--w-act-cons", "4.34961e-05")),
              lambda a: sw(a, "V2Fb_s0", "--out", "D:/tanitad/a186/run_a186/runs/V2F_s0/train")):
        x = copy.deepcopy(av); f(x)
        assert C.card_diff_problems(x), "a broken card control must refuse"
    x = copy.deepcopy(av); del x["V2Fb_s0"]
    assert C.card_diff_problems(x)


# ------------------------------------------------------------------ W
def test_w_refuses_anything_but_the_card_values():
    ok = dict(C.WSTR)
    assert C.w_problems(ok, C.W_RULE_NAME, "4.8329e-06", dict(C.W_FACTOR)) == []
    for w in (dict(ok, V2E_s0="@@FILL"), dict(ok, V2Eb_s0="4.3496e-05"), dict(ok, V2F_s0="2.5e-05", V2Fb_s0="2.5e-05"), dict(ok, V2E_s0="4.8329e-06", V2Eb_s0="4.8329e-06"),
              dict(ok, V2E_s0="1.44987e-05", V2Eb_s0="1.44987e-05"), dict(ok, V2F_s0="4.34961e-05", V2Fb_s0="4.34961e-05"), {k: v for k, v in ok.items() if k != "V2Fb_s0"}, dict(ok, C0R0B_s0="0"),
              dict(ok, V2E_s0="4.349610e-05", V2Eb_s0="4.349610e-05"), dict(ok, V2Fb_s0="2.51126e-05"), dict(ok, V2F_s0="nan", V2Fb_s0="nan"), dict(ok, V2E_s0="-4.34961e-05", V2Eb_s0="-4.34961e-05")):
        assert C.w_problems(w, C.W_RULE_NAME, "4.8329e-06", dict(C.W_FACTOR)), w
    f = dict(C.W_FACTOR)
    assert C.w_problems(ok, "x3_of_add184", "4.8329e-06", f) and C.w_problems(ok, C.W_RULE_NAME, "5.55723e-06", f)
    for bad_f in ({"E": 9, "F": 3 * math.sqrt(3) * 1.001}, {"E": 3, "F": 5.196152422706632}, {"E": 9}, 3, True, {"E": True, "F": 5.196152422706632}, None):
        assert C.w_problems(ok, C.W_RULE_NAME, "4.8329e-06", bad_f), bad_f
    assert C.w_problems_now() == []
    # the factor of the card's literals is what the rule says, to 1e-5
    assert abs(float(C.W_CARD["E"]) / 4.8329e-06 / 9 - 1) < 1e-5 and abs(float(C.W_CARD["F"]) / 4.8329e-06 / (3 * math.sqrt(3)) - 1) < 1e-5


def test_w_wrong_on_one_arm_refuses_render_and_dry(tmp_path, monkeypatch):
    monkeypatch.setitem(C.WSTR, "V2Fb_s0", "2.51126e-05")
    assert C.w_problems_now()
    assert C.dry_render(str(tmp_path / "d1")) == 1 and not os.path.exists(tmp_path / "d1")
    monkeypatch.setitem(C.WSTR, "V2Fb_s0", "2.51125e-05")
    monkeypatch.setitem(C.WSTR, "V2E_s0", "1.44987e-05")
    assert C.dry_render(str(tmp_path / "d2")) == 1


def test_dry_mode_and_refusals(tmp_path, monkeypatch):
    assert C.dry_render(str(tmp_path / "d"), PULLED) == 0
    rec = json.load(open(tmp_path / "d" / "RENDER_A186.json"))
    assert set(rec) == set(C.NAMES) and all(len(v["argv_sha256"]) == 64 and v["a185_parent_check"].startswith("equal") for v in rec.values())
    assert C.dry_render(str(tmp_path / "d0")) == 0 and json.load(open(tmp_path / "d0" / "RENDER_A186.json"))["V2E_s0"]["a185_parent_check"].startswith("skipped")
    monkeypatch.setitem(C.SRC_ARGV_SHA, "V2D_s0", "0" * 64)
    assert C.dry_render(str(tmp_path / "d3")) == 1


# ------------------------------------------------------------------ selfcheck judge
def good(r):
    s = C.SPEC[r]
    base = C.BASE_SHA["0"]
    sc = {"declared_vs_built": "PASS", "live": {"pass": True, "missing_terms": [], "unexpected_terms": [], "terms": {"ade": 1.9, "total": 19.1}},
          "levers": {"dagger_p": 0, "dagger": {"dagger_p": 0}}, "info": {"init_ckpt": {"applied": True, "n_mismatch_after_load": 0, "sha256": base}}}
    pk = C.PROBE[r]
    p = {"act_cons": "on", "pass": True, "target": "vector", "n_valid": 40.0, "term": 0.3, "par": 0.2, "perp": 0.15, "grad_abs_sum_elsewhere": 0.0, "control_all_invalid_term": 0.0,
         "control_all_invalid_has_graph": False, "probe_sha256": pk}
    for k in C.REACH[2]:
        p[k] = 3.0
    sc["act_cons_probe"] = p
    sc["levers"].update(w_act_cons=float(C.WSTR[r]), act_cons_max=1.5, act_cons_probe_sha256=pk, probe_base_sha256=base, act_cons_target="vector")
    sc["act_cons"] = {"probe_base_sha256": base, "level": 2, "l2_k": 5, "probe_meta": {"card": "ADD180"}, "target": "vector", "beta_norm": 1.0 / C.W_NORM, "eps_m": 1e-6, "probe_form": "u_response_direction"}
    return sc


LOG = "SELFCHECK PASS {}"


def test_all_good_records_pass():
    for r in C.NAMES:
        assert C.judge_selfcheck(r, good(r), LOG, 0) == [], (r, C.judge_selfcheck(r, good(r), LOG, 0))


def test_every_broken_record_stops():
    cases = []

    def m(r, f, why):
        sc = good(r); f(sc); cases.append((r, sc, why))
    for r in C.NAMES:
        m(r, lambda s: s["levers"].update(dagger_p=0.1), "dagger on")
        m(r, lambda s: s["info"]["init_ckpt"].update(n_mismatch_after_load=3), "step 0 differs from RH_s0")
        m(r, lambda s: s["info"]["init_ckpt"].update(sha256="0" * 64), "wrong init sha")
        m(r, lambda s: s["live"]["terms"].update(wm=float("nan")), "non-finite term")
        m(r, lambda s: s.__setitem__("declared_vs_built", "FAIL: lever"), "declared vs built")
        m(r, lambda s: s["live"].__setitem__("pass", False), "G-LIVE")
        m(r, lambda s: s["levers"].__setitem__("wm_ladder_readback", {"built": {"k": [10, 7, 3]}}), "R1 on an R0 arm")
        m(r, lambda s: s["act_cons_probe"].update(n_valid=0.0), "n_valid 0")
        m(r, lambda s: s["act_cons_probe"].update(grad_norm_macro_L2=0.0), "zero macro gradient")
        m(r, lambda s: s["act_cons_probe"].update(grad_abs_sum_elsewhere=1e-9), "gradient elsewhere")
        m(r, lambda s: s["levers"].update(w_act_cons=1.44987e-05), "ADD185's W")
        m(r, lambda s: s["levers"].update(w_act_cons=4.8329e-06), "ADD184's W")
        m(r, lambda s: s["levers"].update(w_act_cons=2.51125e-05 if C.SPEC[r]["dose"] == "E" else 4.34961e-05), "the other dose's W")
        m(r, lambda s: s["levers"].update(act_cons_probe_sha256="0" * 64), "probe sha")
        m(r, lambda s: s["act_cons"].update(target="scalar"), "scalar built")
        m(r, lambda s: s["act_cons"].update(beta_norm=0.5), "beta_norm")
        m(r, lambda s: s["act_cons_probe"].update(par=None), "par missing")
        m(r, lambda s: s["act_cons_probe"].update(perp=0.0), "perp zero")
        m(r, lambda s: s["levers"].update(act_cons_target="scalar"), "levers target")
        m(r, lambda s: s.pop("act_cons_probe"), "no probe record")
    assert len(cases) >= 80
    for r, sc, why in cases:
        assert C.judge_selfcheck(r, sc, LOG, 0), (r, why)
    assert C.judge_selfcheck("V2E_s0", good("V2E_s0"), "no pass line", 0) and C.judge_selfcheck("V2E_s0", good("V2E_s0"), LOG, 1)


def test_w_equal_control(rt, monkeypatch):
    assert C.w_equal_bad(4.34961e-05, 4.34961e-05) is None
    assert C.w_equal_bad(4.34961e-05, 4.3e-05) and C.w_equal_bad(float("nan"), 1.0) and C.w_equal_bad(0.0, 0.0)

    def put(ws):
        for r, v in ws.items():
            os.makedirs(f"{rt}/selfcheck/{r}", exist_ok=True)
            json.dump({"levers": {"w_act_cons": v}}, open(f"{rt}/selfcheck/{r}/selfcheck.json", "w"))
    ok = {"V2E_s0": 4.34961e-05, "V2Eb_s0": 4.34961e-05, "V2F_s0": 2.51125e-05, "V2Fb_s0": 2.51125e-05}
    put(ok)
    C.w_equal_check()
    for bad in (dict(ok, V2Eb_s0=2.51125e-05), dict(ok, V2Fb_s0=4.34961e-05), dict(ok, V2E_s0=1.44987e-05, V2Eb_s0=1.44987e-05), dict(ok, V2F_s0=4.8329e-06, V2Fb_s0=4.8329e-06)):
        put(bad)
        with pytest.raises(SystemExit):
            C.w_equal_check()
        os.remove(str(rt) + "/STOP.txt")


# ------------------------------------------------------------------ the ADD185 gate: tree, cache manifest, torch
def cur_now():
    exp = json.load(open(os.path.join(HERE, "expected_tree.json")))
    import hashlib
    man = hashlib.sha256("\n".join(f"{p} {exp[p]}" for p in sorted(exp)).encode()).hexdigest()
    return {"tree_manifest_sha256": man, "tree_key_shas": {p: exp[p] for p in C.KEY_FILES}, "cache_manifest_sha256": C.CACHE_MANIFEST_SHA}


def test_add185_records_equal_what_this_chain_computes():
    cur = cur_now()
    assert cur["tree_manifest_sha256"] == A185_PASS["tree_manifest_sha256"] and cur["tree_key_shas"] == A185_PASS["tree_key_shas"] and cur["cache_manifest_sha256"] == A185_PASS["cache_manifest_sha256"]
    assert "torch" not in A185_REC and "torch" not in A185_PASS                      # ADD185's records hold no torch version: the pin of PROBES_A186.json is the reference
    assert C.TORCH_PIN == "2.11.0+cu128"
    assert C.add185_problems(A185_PASS, A185_REC, cur, "2.11.0+cu128", C.TORCH_PIN) == []


def test_add185_gate_planted_faults_each_refuse():
    cur = cur_now()
    P, R, T = A185_PASS, A185_REC, C.TORCH_PIN
    assert C.add185_problems(P, R, dict(cur, tree_manifest_sha256="0" * 64), T, T)                                  # a changed tree file changes the manifest sha
    k = dict(cur["tree_key_shas"]); k["stack/scripts/v8f_mini_train.py"] = "0" * 64
    assert C.add185_problems(P, R, dict(cur, tree_key_shas=k), T, T)
    assert C.add185_problems(P, R, dict(cur, cache_manifest_sha256="0" * 64), T, T)                                  # a different cache manifest
    assert C.add185_problems(P, R, cur, "2.10.0+cu128", T) and C.add185_problems(P, R, cur, "2.11.0+cpu", T) and C.add185_problems(P, R, cur, None, T)       # a different / unreadable torch
    assert C.add185_problems(P, R, cur, T, None) and C.add185_problems(P, R, cur, T, "2.10.0+cu128")              # no pin, or a pin that is not the box-2 torch
    assert C.add185_problems(P, dict(R, torch="2.10.0"), cur, T, T)                                                   # an ADD185 record that names another torch
    assert C.add185_problems(dict(P, PASS=False), R, cur, T, T) and C.add185_problems(dict(P, run="V2DB_s0"), R, cur, T, T) and C.add185_problems(None, R, cur, T, T)
    assert C.add185_problems(P, {}, cur, T, T) and C.add185_problems(P, R, cur, T, T, done=False)


def test_add185_gate_runtime_stops_before_any_gpu_step(rt, tmp_path, monkeypatch):
    a = tmp_path / "a185"
    (a / "selfcheck" / "C0R0B_s0").mkdir(parents=True)
    (a / "runs" / "C0R0B_s0").mkdir(parents=True)
    json.dump(A185_PASS, open(a / "selfcheck" / "C0R0B_s0" / "PASS.json", "w"))
    json.dump(A185_REC, open(a / "runs" / "C0R0B_s0" / "RUN_RECORD.json", "w"))
    open(a / "A185B2_CHAIN.DONE", "w").write("x")
    for n, p in (("A185_PASS", a / "selfcheck" / "C0R0B_s0" / "PASS.json"), ("A185_RECORD", a / "runs" / "C0R0B_s0" / "RUN_RECORD.json"), ("A185_DONE", a / "A185B2_CHAIN.DONE")):
        monkeypatch.setattr(C, n, str(p))
    cur = cur_now()
    orig_sha = C.sha_f
    monkeypatch.setattr(C, "tree_state", lambda: ([], cur["tree_manifest_sha256"], cur["tree_key_shas"]))
    monkeypatch.setattr(C, "sha_f", lambda p: cur["cache_manifest_sha256"] if p == C.CACHE_MANIFEST else orig_sha(p))
    monkeypatch.setattr(C, "torch_now", lambda: "2.11.0+cu128")
    C.add185_gate()                                                                       # all equal: passes
    assert not os.path.exists(str(rt) + "/STOP.txt")

    def refuse(why):
        with pytest.raises(SystemExit):
            C.add185_gate()
        assert os.path.exists(str(rt) + "/STOP.txt") and "ADD185 gate" in open(str(rt) + "/STOP.txt").read(), why
        os.remove(str(rt) + "/STOP.txt")
    monkeypatch.setattr(C, "torch_now", lambda: "2.12.0+cu128")
    refuse("torch")
    monkeypatch.setattr(C, "torch_now", lambda: "2.11.0+cu128")
    monkeypatch.setattr(C, "tree_state", lambda: (["stack/scripts/v8f_mini_train.py"], cur["tree_manifest_sha256"], cur["tree_key_shas"]))
    refuse("a changed tree file")
    monkeypatch.setattr(C, "tree_state", lambda: ([], "0" * 64, cur["tree_key_shas"]))
    refuse("tree manifest")
    monkeypatch.setattr(C, "tree_state", lambda: ([], cur["tree_manifest_sha256"], cur["tree_key_shas"]))
    monkeypatch.setattr(C, "sha_f", lambda p: "1" * 64 if p == C.CACHE_MANIFEST else orig_sha(p))
    refuse("cache manifest")
    monkeypatch.setattr(C, "sha_f", lambda p: cur["cache_manifest_sha256"] if p == C.CACHE_MANIFEST else orig_sha(p))
    os.remove(C.A185_DONE)
    refuse("ADD185 not done")


def test_tree_state_detects_a_changed_file(tmp_path, monkeypatch):
    tree = tmp_path / "t"
    files = {p: f"content of {p}\n".encode() for p in C.KEY_FILES}
    import hashlib
    exp = {}
    for p, b in files.items():
        f = tree / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b)
        exp[p] = hashlib.sha256(b).hexdigest()
    ep = tmp_path / "expected_tree.json"
    json.dump(exp, open(ep, "w"))
    monkeypatch.setattr(C, "TREE", str(tree))
    monkeypatch.setattr(C, "EXPECTED_TREE", str(ep))
    bad, man, keys = C.tree_state()
    assert bad == [] and set(keys) == set(C.KEY_FILES)
    (tree / C.KEY_FILES[0]).write_bytes(b"changed\n")
    bad, man2, _ = C.tree_state()
    assert bad == [C.KEY_FILES[0]]
    (tree / C.KEY_FILES[0]).write_bytes(files[C.KEY_FILES[0]])
    os.makedirs(tree / "stack/tanitad/data", exist_ok=True)
    (tree / "stack/tanitad/data/leadspeed.py").write_text("x")
    assert C.tree_state()[0]                                                         # a file that must be absent


# ------------------------------------------------------------------ binding, budget
def test_pass_record_binding():
    cur = {"argv_sha256": "a", "tree_manifest_sha256": "b", "tree_key_shas": {"k": "1"}, "cache_manifest_sha256": "c", "probe_sha256": "d"}
    rec = dict(cur, PASS=True, run="V2E_s0")
    assert C.check_pass_record("V2E_s0", rec, cur) == []
    for k in cur:
        assert C.check_pass_record("V2E_s0", dict(rec, **{k: "x"}), cur), k
    assert C.check_pass_record("V2E_s0", dict(rec, PASS=False), cur) and C.check_pass_record("V2F_s0", rec, cur)


def test_budget_stops_over_5_gpu_hours(monkeypatch):
    monkeypatch.setattr(C, "yield_loss", lambda: {})
    L = {"smoke_s": 100.0, "runs": {}}
    ok, real, proj = C.budget_ok(L, C.NAMES, 4400.0)           # 4 x 4400 = 17,600 + 100 <= 18,000
    assert ok and abs(proj - 17600.0) < 1e-6
    ok, real, proj = C.budget_ok(L, C.NAMES, 4500.0)           # 18,000 + 100 > 18,000
    assert not ok
    L2 = {"smoke_s": 100.0, "runs": {"V2E_s0": {"gpu_s": 5000.0, "done": True}, "V2Eb_s0": {"gpu_s": 10000.0, "done": False}}}
    ok, real, proj = C.budget_ok(L2, C.NAMES[1:], 4000.0)
    assert not ok and real == 15100.0


# ------------------------------------------------------------------ runtime pieces on a temp RUN
@pytest.fixture
def rt(tmp_path, monkeypatch):
    run = tmp_path / "run"
    for d in ("done", "logs", "argv", "selfcheck", "runs"):
        (run / d).mkdir(parents=True)
    monkeypatch.setattr(C, "RUN", str(run))
    monkeypatch.setattr(C, "BUSY", str(tmp_path / "rhacc10k" / "BOX2_BUSY.txt"))
    monkeypatch.setattr(C, "yield_loss", lambda: {})
    monkeypatch.setattr(C.atexit, "register", lambda f: None)
    return run


def test_busy_lock_other_owner_refuses_and_dead_own_chain_is_taken_over(rt, tmp_path):
    os.makedirs(os.path.dirname(C.BUSY))
    open(C.BUSY, "w").write("card ADD183 queue started. Do NOT launch box 2 jobs while this file exists.\n")
    with pytest.raises(SystemExit) as e:
        C.lock_take()
    assert e.value.code == 4 and open(C.BUSY).read().startswith("card ADD183") and not os.path.exists(str(rt) + "/STOP.txt")
    open(C.BUSY, "w").write("A185B2 chain pid 4242 started 2026-12-13T00:00:00Z. Do NOT launch\n")        # ADD185's chain is another owner
    with pytest.raises(SystemExit):
        C.lock_take()
    open(C.BUSY, "w").write("A186 chain pid 4242 started 2026-12-13T00:00:00Z. Do NOT launch\n")
    orig = C.pid_alive
    try:
        C.pid_alive = lambda pid: True
        with pytest.raises(SystemExit):
            C.lock_take()                                            # a live own chain: refuse
        C.pid_alive = lambda pid: False                              # a reboot: the old pid is gone
        C.lock_take()
        assert open(C.BUSY).read().startswith(f"A186 chain pid {os.getpid()} ")
        C.lock_release()
        assert not os.path.exists(C.BUSY)
        C.lock_take()
        assert os.path.exists(C.BUSY)
        C.lock_release()
    finally:
        C.pid_alive = orig


def test_attempt_booking_and_gpu_job_abort(rt, tmp_path, monkeypatch):
    tree = tmp_path / "tree"
    (tree / "stack" / "scripts").mkdir(parents=True)
    monkeypatch.setattr(C, "TREE", str(tree))
    monkeypatch.setattr(C, "gpu_mem_used_mib", lambda: 1500)
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    rc, used = C.gpu_job("t ok", [sys.executable, "-c", "print('DONE {')"], str(tmp_path / "ok.log"), lambda el: None)
    assert rc == 0 and "DONE {" in open(tmp_path / "ok.log").read()
    rc, used = C.gpu_job("t abort", [sys.executable, "-c", "import time; time.sleep(30)"], str(tmp_path / "ab.log"), lambda el: "budget")
    assert isinstance(rc, str) and rc.startswith("ABORT:budget")
    rows = [json.loads(x) for x in open(str(rt) + "/ATTEMPTS.jsonl")]
    assert [r["unit"] for r in rows] == ["t ok", "t abort"] and rows[1]["note"] == "budget" and all(r["sec"] >= 0 for r in rows) and rows[0]["peak_mem_used_mib"] is not None
    assert "ADD186" in open(str(rt) + "/SHARING.log").read()


def test_gpu_busy_gate_waits(rt, monkeypatch, tmp_path):
    seq = iter([5000, 4000, 1400, 1400, 1400])
    tree = tmp_path / "tree"
    (tree / "stack" / "scripts").mkdir(parents=True)
    monkeypatch.setattr(C, "TREE", str(tree))
    monkeypatch.setattr(C, "gpu_mem_used_mib", lambda: next(seq, 1400))
    waits = []
    monkeypatch.setattr(C.time, "sleep", lambda s: waits.append(s))
    rc, used = C.gpu_job("gate", [sys.executable, "-c", "pass"], str(tmp_path / "g.log"), lambda el: None)
    assert rc == 0 and waits[:2] == [120, 120]


def _fake_run_env(rt, monkeypatch, name):
    D = f"{rt}/runs/{name}"
    os.makedirs(D + "/train", exist_ok=True)
    os.makedirs(f"{rt}/selfcheck/{name}", exist_ok=True)
    json.dump({"run": name, "PASS": True, "argv_sha256": "x"}, open(f"{rt}/selfcheck/{name}/PASS.json", "w"))
    monkeypatch.setattr(C, "require_pass", lambda r: None)
    return D


def test_reboot_resume_keeps_seconds_of_the_killed_attempt(rt, monkeypatch):
    r = "V2E_s0"
    D = _fake_run_env(rt, monkeypatch, r)
    json.dump({"smoke_s": 50.0, "smoke_est_s": 1000.0, "runs": {}}, open(f"{rt}/GPU_LEDGER.json", "w"))
    state = {"n": 0}

    def fake(name, args, log, on_tick):
        state["n"] += 1
        open(log, "a").close()
        on_tick(600.0)
        if state["n"] == 1:
            raise SystemExit(99)
        open(D + "/train/ckpt_last.pt", "wb").write(b"x")
        open(log, "a").write("DONE {}\n")
        return 0, 400.0
    monkeypatch.setattr(C, "gpu_job", fake)
    monkeypatch.setattr(C, "argv_of", lambda r: ["--x"])
    with pytest.raises(SystemExit):
        C.one_run(r)
    assert not os.path.exists(str(rt) + "/STOP.txt")
    L = json.load(open(f"{rt}/GPU_LEDGER.json"))
    assert abs(L["runs"][r]["gpu_s"] - 600.0) < 1e-6 and not L["runs"][r]["done"]
    C.one_run(r)
    L = json.load(open(f"{rt}/GPU_LEDGER.json"))
    assert abs(L["runs"][r]["gpu_s"] - 1000.0) < 1e-6 and L["runs"][r]["done"]
    assert json.load(open(D + "/RUN_RECORD.json"))["gpu"] == "RTX 4060 8 GB (box 2)"


def test_smoke_books_peak_vram_and_stops_over_budget(rt, monkeypatch):
    r = "V2E_s0"
    D = f"{rt}/smoke/{r}"
    monkeypatch.setattr(C, "require_pass", lambda r_: None)
    av = ["--arm", "M2b", "--out", "D:/x", "--steps", "3000"]
    monkeypatch.setattr(C, "argv_of", lambda r_: list(av))

    def fake_factory(pace):
        def fake(name, args, log, on_tick):
            os.makedirs(D + "/train", exist_ok=True)
            C.PEAK.update(mib=6100, base=1500, n=20)
            with open(D + "/train/train_log.jsonl", "w") as f:
                for s in (10, 20, 30, 40, 50, 60):
                    f.write(json.dumps({"step": s, "sec": 5.0 + s * pace, "act_cons": 0.1, "act_cons_n": 5, "act_cons_par": 0.05, "act_cons_perp": 0.04}) + "\n")
            open(log, "w").write("DONE {}\n")
            open(D + "/train/ckpt_last.pt", "wb").write(b"x")
            return 0, 5.0 + 60 * pace + 30.0
        return fake
    monkeypatch.setattr(C, "gpu_job", fake_factory(1.0))                     # 1 s/step -> ~3000 s per run, 4 runs = 12,000 s: fine
    C.smoke()
    rec = json.load(open(D + "/SMOKE_PACE.json"))
    assert rec["peak_vram_mib_total"] == 6100 and rec["peak_vram_mib_over_baseline"] == 4600 and abs(rec["pace_s_per_step"] - 1.0) < 1e-9 and rec["gpu"] == "RTX 4060 8 GB" and rec["budget_h"] == 5.0
    assert os.path.exists(str(rt) + "/SMOKE_DONE") and not os.path.exists(D + "/train/ckpt_last.pt")
    os.remove(str(rt) + "/SMOKE_DONE")
    json.dump({"smoke_s": 0.0, "smoke_est_s": None, "runs": {}}, open(f"{rt}/GPU_LEDGER.json", "w"))
    monkeypatch.setattr(C, "gpu_job", fake_factory(1.6))                     # 1.6 s/step -> ~4,800 s per run x 4 > 5 GPU-h
    with pytest.raises(SystemExit):
        C.smoke()
    assert "exceeds" in open(str(rt) + "/STOP.txt").read() and not os.path.exists(str(rt) + "/SMOKE_DONE")


def test_step_skips_done_and_stop_writes_file(rt):
    ran = []
    C.step("x", lambda: ran.append(1))
    C.step("x", lambda: ran.append(2))
    assert ran == [1]
    with pytest.raises(SystemExit):
        C.stop("because")
    assert "because" in open(str(rt) + "/STOP.txt").read() and "A186" in open(str(rt) + "/logs/chain.log").read()


def test_main_order_gate_before_render_and_marker(rt, monkeypatch):
    order = []
    monkeypatch.setattr(C, "lock_take", lambda: None)
    monkeypatch.setattr(C, "add185_gate", lambda: order.append("gate"))
    monkeypatch.setattr(C, "render", lambda: order.append("render"))
    monkeypatch.setattr(C, "cache_check", lambda: order.append("cache"))
    monkeypatch.setattr(C, "selfcheck_all", lambda: order.append("selfcheck"))
    monkeypatch.setattr(C, "w_equal_check", lambda: order.append("w"))
    monkeypatch.setattr(C, "smoke", lambda: order.append("smoke"))
    monkeypatch.setattr(C, "one_run", lambda r: order.append("run " + r))
    monkeypatch.setattr(C, "B2", str(rt.parent))
    C.main()
    assert order == ["gate", "render", "cache", "selfcheck", "w", "smoke", "run V2E_s0", "run V2Eb_s0", "run V2F_s0", "run V2Fb_s0"]
    assert os.path.exists(str(rt) + "/A186_CHAIN.DONE")


def test_no_word_the_lander_refuses_in_any_file_of_the_folder():
    words = ["vo" + "id", "super" + "seded", "retr" + "acted", "for" + "merly", "corr" + "ection", "with" + "drawn", "no lo" + "nger", "closed" + " loop"]
    root = os.path.dirname(HERE)
    hits = []
    for d, _, fs in os.walk(root):
        for f in fs:
            if f.endswith((".py", ".sh", ".cmd", ".json", ".md", ".txt", ".log", ".sftp")) and f != "BRIEF_BUILD.md":
                low = open(os.path.join(d, f), encoding="utf-8", errors="replace").read().lower()
                hits += [(os.path.join(d, f), w) for w in words if w in low]
    assert hits == [], hits
