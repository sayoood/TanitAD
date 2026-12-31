"""Logic of b2_a187_chain.py on the dev box (no GPU, no box 2): the two argv equal the parents' real box-2 argv except --seed and --out; W refusals; card argv-diff controls; selfcheck judge (good + broken records);
PASS binding; the parents' gate (tree, cache manifest, torch) with planted faults; the disk floor; budget stop at 2.5 GPU-h; the box-2 busy lock; attempt booking; reboot resume; smoke records peak VRAM; a mutation battery on a copy of the chain."""
import copy, hashlib, importlib.util, json, math, os, shutil, sys
import pytest
HERE = os.path.dirname(os.path.abspath(__file__))
CHAIN = os.path.join(HERE, "b2_a187_chain.py")


def load(path, name="b2_a187_chain"):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C = load(CHAIN)
PULLED = "C:/Users/Admin/v8proof_runs"
SRC = {k: json.load(open(os.path.join(HERE, "src_argv", f"{k}.argv.json")))["argv"] for k in ("C0R0B_s0", "V2F_s0")}
PARENT_FILE = {"C0R0Bc_s0": f"{PULLED}/A185B2_C0R0B_s0", "V2Fc_s0": f"{PULLED}/A186_V2F_s0"}
PARENT = {r: json.load(open(p + "/argv.json"))["argv"] for r, p in PARENT_FILE.items()}
P185_PASS, P185_REC = (json.load(open(f"{PULLED}/A185B2_C0R0B_s0/{f}")) for f in ("PASS.json", "RUN_RECORD.json"))
P186_PASS, P186_REC = (json.load(open(f"{PULLED}/A186_V2F_s0/{f}")) for f in ("PASS.json", "RUN_RECORD.json"))
TMP = "F:/TanitAD-scratch/v8proof/a187/tmp_chain"


def render_all(M=C):
    return {r: M.render_arm(r, SRC[M.SPEC[r]["src"]]) for r in M.NAMES}


def sw(a, f, v):
    a[a.index(f) + 1] = v


# ------------------------------------------------------------------ spec + render
def test_spec_and_paths():
    assert C.NAMES == ["C0R0Bc_s0", "V2Fc_s0"] and C.SMOKE_RUN == "V2Fc_s0"
    assert [C.SPEC[r]["seed"] for r in C.NAMES] == [200, 200] and [C.SPEC[r]["c1"] for r in C.NAMES] == [False, True]
    assert all(not C.SPEC[r]["r1"] and C.SPEC[r]["level"] == 2 and C.SPEC[r]["base"] == 0 for r in C.NAMES)
    assert [C.SPEC[r]["src"] for r in C.NAMES] == ["C0R0B_s0", "V2F_s0"]
    assert C.BUDGET_S == 9000.0 and C.BUDGET_H == 2.5 and C.OWNER == "A187"
    assert C.ROOT == "D:/tanitad/a187" and C.RUN == "D:/tanitad/a187/run_a187" and C.CODE == "D:/tanitad/a187/code"
    assert C.WSTR == {"V2Fc_s0": "2.51125e-05"} and set(C.PROBE) == {"V2Fc_s0"} and set(C.PPATH) == {"V2Fc_s0"}
    src = open(CHAIN, encoding="utf-8").read()
    for tok in ("fcntl", "PRIORITY_refcv9", "preexec_fn", "os.nice"):
        assert tok not in src.replace("No pod lock, no PRIORITY file", ""), tok
    assert 'PYTHONPATH=";".join' in src and 'CUDA_VISIBLE_DEVICES"] = "-1"' in src
    assert "A187_CHAIN.DONE" in src and "A185B2_CHAIN.DONE" in src and "A186_CHAIN.DONE" in src          # own marker; the parents' markers are only read
    for line in src.splitlines():                               # nothing writes under a parent's root
        if ("P185" in line or "P186" in line or "A185_" in line or "A186_" in line) and "open(" in line and ", \"w\"" in line:
            raise AssertionError("a write into a parent's root: " + line)
    assert "text=True" not in src.replace('text=True, encoding="utf-8"', "")


def test_source_argv_are_the_parents_real_files_and_shas():
    for k, a in SRC.items():
        assert C.argv_sha(a) == C.SRC_ARGV_SHA[k], k
    assert set(C.SRC_ARGV_SHA) == {"C0R0B_s0", "V2F_s0"}
    assert SRC["C0R0B_s0"] == PARENT["C0R0Bc_s0"] and SRC["V2F_s0"] == PARENT["V2Fc_s0"]
    assert C.argv_sha(SRC["C0R0B_s0"]) == P185_PASS["argv_sha256"] == P185_REC["argv_sha256"]
    assert C.argv_sha(SRC["V2F_s0"]) == P186_PASS["argv_sha256"] == P186_REC["argv_sha256"]


def test_render_differs_from_both_parents_only_in_seed_and_out():
    av = render_all()
    for r in C.NAMES:
        src = SRC[C.SPEC[r]["src"]]
        assert C.argv_problems(r, src, av[r]) == [], C.argv_problems(r, src, av[r])
        par = PARENT[r]
        assert C.parent_diff_problems(r, av[r], par) == []
        diff = [i for i in range(len(par)) if par[i] != av[r][i]]
        assert [par[i - 1] for i in diff] == ["--seed", "--out"] and len(par) == len(av[r])
        assert [av[r][i] for i in diff] == ["200", f"{C.RUN}/runs/{r}/train"] and [par[i] for i in diff][0] == "0"
        assert av[r][av[r].index("--init-ckpt") + 1] == "D:/tanitad/a185b2/rh/RH_s0/ckpt_last.pt" and av[r][av[r].index("--cache-dir") + 1] == "D:/tanitad/cache_union"
        assert av[r][av[r].index("--steps") + 1] == "3000"
    assert C.card_diff_problems(av) == []
    assert "--w-act-cons" not in av["C0R0Bc_s0"] and av["V2Fc_s0"][av["V2Fc_s0"].index("--w-act-cons") + 1] == "2.51125e-05"
    assert av["V2Fc_s0"][:len(av["C0R0Bc_s0"])][:5] == av["C0R0Bc_s0"][:5]


def test_wrong_seed_refused():
    av = render_all()
    for r in C.NAMES:
        src = SRC[C.SPEC[r]["src"]]
        for bad in ("0", "100", "199", "201", "2000"):
            b = list(av[r]); sw(b, "--seed", bad)
            assert C.argv_problems(r, src, b), (r, bad)
    x = copy.deepcopy(av); sw(x["V2Fc_s0"], "--seed", "100")
    assert C.card_diff_problems(x)
    x = copy.deepcopy(av); sw(x["C0R0Bc_s0"], "--seed", "0")
    assert C.card_diff_problems(x)
    x = copy.deepcopy(av); sw(x["C0R0Bc_s0"], "--seed", "199"); sw(x["V2Fc_s0"], "--seed", "199")
    assert C.card_diff_problems(x)


def test_third_difference_refused():
    av = render_all()
    muts = [("--batch", "32"), ("--lr", "2e-4"), ("--device", "cpu"), ("--w-acc", "1"), ("--steps", "3001"), ("--init-ckpt", "D:/tanitad/a185b2/rh/RH_s1/ckpt_last.pt"), ("--dagger-p", "0.1"),
            ("--cache-dir", "D:/tanitad/cache_other"), ("--p10", "D:/tanitad/a185b2/inputs/p10/other.pt"), ("--grid", "pool4x5"), ("--arm", "M2"), ("--warmup", "50")]
    for r in C.NAMES:
        src = SRC[C.SPEC[r]["src"]]
        for f, v in muts:
            b = list(av[r]); sw(b, f, v)
            assert C.argv_problems(r, src, b), (r, f)
            assert C.parent_diff_problems(r, b, PARENT[r]), (r, f)
        b = list(av[r]) + ["--extra"]
        assert C.argv_problems(r, src, b) and C.parent_diff_problems(r, b, PARENT[r])
        b = list(av[r]); b.remove("--fit-join")
        assert C.argv_problems(r, src, b) and C.parent_diff_problems(r, b, PARENT[r])
        assert C.parent_diff_problems(r, av[r], None)
    # the control with an act-cons flag, the V2F arm without one or with the wrong level / target / probe
    b = list(av["C0R0Bc_s0"]) + ["--w-act-cons", "2.51125e-05"]
    assert C.argv_problems("C0R0Bc_s0", SRC["C0R0B_s0"], b)
    for f, v in (("--act-cons-level", "1"), ("--act-cons-target", "scalar"), ("--act-cons-probe-sha256", "0" * 64), ("--act-cons-probe", "D:/tanitad/x.pt")):
        b = list(av["V2Fc_s0"]); sw(b, f, v)
        assert C.argv_problems("V2Fc_s0", SRC["V2F_s0"], b), f
    # cross-wiring: the V2F source for the control and the other way round
    assert C.argv_problems("C0R0Bc_s0", SRC["V2F_s0"], av["V2Fc_s0"]) and C.argv_problems("V2Fc_s0", SRC["C0R0B_s0"], av["C0R0Bc_s0"])
    # a run dir other than the run's own
    b = list(av["V2Fc_s0"]); sw(b, "--out", f"{C.RUN}/runs/C0R0Bc_s0/train")
    assert C.argv_problems("V2Fc_s0", SRC["V2F_s0"], b)


def test_card_controls_refuse_swapped_or_extra():
    av = render_all()
    for f in (lambda a: sw(a["V2Fc_s0"], "--lr", "2e-4"), lambda a: sw(a["C0R0Bc_s0"], "--lr", "2e-4"), lambda a: sw(a["V2Fc_s0"], "--w-act-cons", "4.34961e-05"),
              lambda a: sw(a["V2Fc_s0"], "--w-act-cons", "2.51126e-05"), lambda a: a["V2Fc_s0"].append("--x"), lambda a: a["C0R0Bc_s0"].append("--x"),
              lambda a: sw(a["V2Fc_s0"], "--act-cons-level", "1"), lambda a: sw(a["V2Fc_s0"], "--act-cons-target", "scalar"),
              lambda a: sw(a["V2Fc_s0"], "--out", f"{C.RUN}/runs/C0R0Bc_s0/train"), lambda a: sw(a["C0R0Bc_s0"], "--out", "D:/tanitad/a185b2/run_a185b2/runs/C0R0B_s0/train"),
              lambda a: a.__setitem__("V2Fc_s0", a["V2Fc_s0"][:-2]), lambda a: a.__setitem__("V2Fc_s0", a["C0R0Bc_s0"]),
              lambda a: a["C0R0Bc_s0"].extend(["--w-act-cons", "2.51125e-05"])):
        x = copy.deepcopy(av); f(x)
        assert C.card_diff_problems(x), "a broken card control must refuse"
    x = copy.deepcopy(av); del x["V2Fc_s0"]
    assert C.card_diff_problems(x)


# ------------------------------------------------------------------ W
def test_w_refuses_anything_but_the_card_value():
    ok = dict(C.WSTR)
    assert C.w_problems(ok, C.W_RULE_NAME, "4.8329e-06", dict(C.W_FACTOR)) == []
    for w in ({"V2Fc_s0": "@@FILL"}, {"V2Fc_s0": "2.51126e-05"}, {"V2Fc_s0": "2.5e-05"}, {"V2Fc_s0": "4.34961e-05"}, {"V2Fc_s0": "1.44987e-05"}, {"V2Fc_s0": "4.8329e-06"}, {}, dict(ok, C0R0Bc_s0="0"),
              {"V2Fc_s0": "2.511250e-05"}, {"V2Fc_s0": "nan"}, {"V2Fc_s0": "-2.51125e-05"}, {"V2Fc_s0": None}, {"V2Fc_s0": "0"}):
        assert C.w_problems(w, C.W_RULE_NAME, "4.8329e-06", dict(C.W_FACTOR)), w
    f = dict(C.W_FACTOR)
    assert C.w_problems(ok, "x9_of_add184", "4.8329e-06", f) and C.w_problems(ok, C.W_RULE_NAME, "5.55723e-06", f)
    for bad_f in ({"F": 3 * math.sqrt(3) * 1.001}, {"F": 9}, {"E": 9, "F": 5.196152422706632}, 3, True, {"F": True}, None, {}):
        assert C.w_problems(ok, C.W_RULE_NAME, "4.8329e-06", bad_f), bad_f
    assert C.w_problems_now() == []
    assert abs(float(C.W_CARD) / 4.8329e-06 / (3 * math.sqrt(3)) - 1) < 1e-5


def test_w_wrong_refuses_render_and_dry(tmp_path, monkeypatch):
    monkeypatch.setitem(C.WSTR, "V2Fc_s0", "2.51126e-05")
    assert C.w_problems_now()
    assert C.dry_render(str(tmp_path / "d1")) == 1 and not os.path.exists(tmp_path / "d1")
    monkeypatch.setitem(C.WSTR, "V2Fc_s0", "4.34961e-05")
    assert C.dry_render(str(tmp_path / "d2")) == 1
    monkeypatch.setitem(C.WSTR, "V2Fc_s0", "2.51125e-05")
    monkeypatch.setitem(C.WSTR, "C0R0Bc_s0", "0")
    assert C.dry_render(str(tmp_path / "d3")) == 1


def test_dry_mode_and_refusals(tmp_path, monkeypatch):
    assert C.dry_render(str(tmp_path / "d"), PULLED) == 0
    rec = json.load(open(tmp_path / "d" / "RENDER_A187.json"))
    assert set(rec) == set(C.NAMES) and all(len(v["argv_sha256"]) == 64 and v["parent_check"].startswith("equal") and v["changed_tokens_vs_source"] == [3, 7] for v in rec.values())
    for r in C.NAMES:
        assert json.load(open(tmp_path / "d" / f"{r}.argv.json"))["argv"] == render_all()[r]
    assert C.dry_render(str(tmp_path / "d0")) == 0 and json.load(open(tmp_path / "d0" / "RENDER_A187.json"))["V2Fc_s0"]["parent_check"].startswith("skipped")
    monkeypatch.setitem(C.SRC_ARGV_SHA, "V2F_s0", "0" * 64)
    assert C.dry_render(str(tmp_path / "d3")) == 1
    monkeypatch.setitem(C.SRC_ARGV_SHA, "V2F_s0", C.argv_sha(SRC["V2F_s0"]))
    # a pulled parent whose argv differs in a third token: refused
    bad = tmp_path / "pp"
    for r, p in PARENT_FILE.items():
        d = bad / os.path.basename(p)
        d.mkdir(parents=True)
        a = copy.deepcopy(json.load(open(p + "/argv.json")))
        if r == "V2Fc_s0":
            sw(a["argv"], "--lr", "2e-4")
        json.dump(a, open(d / "argv.json", "w"))
    assert C.dry_render(str(tmp_path / "d4"), str(bad)) == 1


# ------------------------------------------------------------------ selfcheck judge
def good(r):
    s = C.SPEC[r]
    base = C.BASE_SHA["0"]
    sc = {"declared_vs_built": "PASS", "live": {"pass": True, "missing_terms": [], "unexpected_terms": [], "terms": {"ade": 1.9, "total": 19.1}},
          "levers": {"dagger_p": 0, "dagger": {"dagger_p": 0}}, "info": {"init_ckpt": {"applied": True, "n_mismatch_after_load": 0, "sha256": base}}}
    if not s["c1"]:
        return sc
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


def test_real_parent_selfchecks_pass_the_judge():
    """The judge on the parents' REAL selfcheck.json (control: ADD185's C0R0B_s0; V2F: ADD186's V2F_s0), judged as this card's arms."""
    for r in C.NAMES:
        sc = json.load(open(PARENT_FILE[r] + "/selfcheck.json"))
        assert C.judge_selfcheck(r, sc, LOG, 0) == [], (r, C.judge_selfcheck(r, sc, LOG, 0))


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
    for r in ("V2Fc_s0",):
        m(r, lambda s: s["act_cons_probe"].update(n_valid=0.0), "n_valid 0")
        m(r, lambda s: s["act_cons_probe"].update(grad_norm_macro_L2=0.0), "zero macro gradient")
        m(r, lambda s: s["act_cons_probe"].update(grad_abs_sum_elsewhere=1e-9), "gradient elsewhere")
        m(r, lambda s: s["levers"].update(w_act_cons=1.44987e-05), "ADD185's W")
        m(r, lambda s: s["levers"].update(w_act_cons=4.34961e-05), "ADD186's other dose")
        m(r, lambda s: s["levers"].update(act_cons_probe_sha256="0" * 64), "probe sha")
        m(r, lambda s: s["act_cons"].update(target="scalar"), "scalar built")
        m(r, lambda s: s["act_cons"].update(beta_norm=0.5), "beta_norm")
        m(r, lambda s: s["act_cons_probe"].update(par=None), "par missing")
        m(r, lambda s: s["act_cons_probe"].update(perp=0.0), "perp zero")
        m(r, lambda s: s["levers"].update(act_cons_target="scalar"), "levers target")
        m(r, lambda s: s.pop("act_cons_probe"), "no probe record")
    m("C0R0Bc_s0", lambda s: s["levers"].update(w_act_cons=2.51125e-05), "control built a W")
    m("C0R0Bc_s0", lambda s: s.__setitem__("act_cons_probe", {"act_cons": "on"}), "control built a probe")
    assert len(cases) >= 25
    for r, sc, why in cases:
        assert C.judge_selfcheck(r, sc, LOG, 0), (r, why)
    assert C.judge_selfcheck("V2Fc_s0", good("V2Fc_s0"), "no pass line", 0) and C.judge_selfcheck("V2Fc_s0", good("V2Fc_s0"), LOG, 1)


def test_w_equal_control(rt):
    def put(ws):
        for r, v in ws.items():
            os.makedirs(f"{rt}/selfcheck/{r}", exist_ok=True)
            json.dump({"levers": ({} if v is None else {"w_act_cons": v})}, open(f"{rt}/selfcheck/{r}/selfcheck.json", "w"))
    put({"C0R0Bc_s0": None, "V2Fc_s0": 2.51125e-05})
    C.w_equal_check()
    for bad in ({"C0R0Bc_s0": None, "V2Fc_s0": 4.34961e-05}, {"C0R0Bc_s0": None, "V2Fc_s0": 1.44987e-05}, {"C0R0Bc_s0": 2.51125e-05, "V2Fc_s0": 2.51125e-05}, {"C0R0Bc_s0": None, "V2Fc_s0": float("nan")},
                {"C0R0Bc_s0": None, "V2Fc_s0": None}):
        put(bad)
        with pytest.raises(SystemExit):
            C.w_equal_check()
        os.remove(str(rt) + "/STOP.txt")


# ------------------------------------------------------------------ the parents' gate: tree, cache manifest, torch
def cur_now():
    exp = json.load(open(os.path.join(HERE, "expected_tree.json")))
    man = hashlib.sha256("\n".join(f"{p} {exp[p]}" for p in sorted(exp)).encode()).hexdigest()
    return {"tree_manifest_sha256": man, "tree_key_shas": {p: exp[p] for p in C.KEY_FILES}, "cache_manifest_sha256": C.CACHE_MANIFEST_SHA}


def recs(p5=None, r5=None, p6=None, r6=None, d5=True, d6=True):
    return {"ADD185": (P185_PASS if p5 is None else p5, P185_REC if r5 is None else r5, d5, "C0R0B_s0"), "ADD186": (P186_PASS if p6 is None else p6, P186_REC if r6 is None else r6, d6, "V2F_s0")}


def test_both_parents_records_equal_what_this_chain_computes():
    cur = cur_now()
    for P in (P185_PASS, P186_PASS):
        assert cur["tree_manifest_sha256"] == P["tree_manifest_sha256"] and cur["tree_key_shas"] == P["tree_key_shas"] and cur["cache_manifest_sha256"] == P["cache_manifest_sha256"]
    for R in (P185_REC, P186_REC, P185_PASS, P186_PASS):
        assert "torch" not in R and "torch_version" not in R
    assert C.TORCH_PIN == "2.11.0+cu128"
    assert C.parents_problems(recs(), cur, "2.11.0+cu128", C.TORCH_PIN) == []


def test_parents_gate_planted_faults_each_refuse():
    cur = cur_now()
    T = C.TORCH_PIN
    assert C.parents_problems(recs(), dict(cur, tree_manifest_sha256="0" * 64), T, T)                                 # a changed tree file changes the manifest sha
    k = dict(cur["tree_key_shas"]); k["stack/scripts/v8f_mini_train.py"] = "0" * 64
    assert C.parents_problems(recs(), dict(cur, tree_key_shas=k), T, T)
    assert C.parents_problems(recs(), dict(cur, cache_manifest_sha256="0" * 64), T, T)                                # a different cache manifest
    for tv in ("2.10.0+cu128", "2.11.0+cpu", None, ""):                                                              # a different / unreadable torch
        assert C.parents_problems(recs(), cur, tv, T), tv
    assert C.parents_problems(recs(), cur, T, None) and C.parents_problems(recs(), cur, T, "2.10.0+cu128")           # no pin, or a pin that is not the box-2 torch
    assert C.parents_problems(recs(r6=dict(P186_REC, torch="2.10.0")), cur, T, T) and C.parents_problems(recs(p5=dict(P185_PASS, torch_version="2.10.0")), cur, T, T)
    # either parent alone disagreeing refuses
    assert C.parents_problems(recs(p6=dict(P186_PASS, tree_manifest_sha256="0" * 64)), cur, T, T)
    assert C.parents_problems(recs(p5=dict(P185_PASS, cache_manifest_sha256="0" * 64)), cur, T, T)
    assert C.parents_problems(recs(p5=dict(P185_PASS, PASS=False)), cur, T, T) and C.parents_problems(recs(p6=dict(P186_PASS, run="V2E_s0")), cur, T, T)
    assert C.parents_problems(recs(p5={"x": 1}), cur, T, T) and C.parents_problems({**recs(), "ADD186": (None, P186_REC, True, "V2F_s0")}, cur, T, T)
    assert C.parents_problems(recs(r5={"run": "C0R0B_s0"}), cur, T, T) and C.parents_problems(recs(r6={"x": 1}), cur, T, T)
    assert C.parents_problems(recs(d5=False), cur, T, T) and C.parents_problems(recs(d6=False), cur, T, T)
    assert C.parents_problems(recs(p6=dict(P186_PASS, argv_sha256="0" * 64)), cur, T, T)                              # the PASS record names another argv than the pinned source


def stage_parents(tmp_path, monkeypatch):
    for lab, key, P, R, done in (("a185", "A185", P185_PASS, P185_REC, "A185B2_CHAIN.DONE"), ("a186", "A186", P186_PASS, P186_REC, "A186_CHAIN.DONE")):
        run = "C0R0B_s0" if lab == "a185" else "V2F_s0"
        a = tmp_path / lab
        (a / "selfcheck" / run).mkdir(parents=True)
        (a / "runs" / run).mkdir(parents=True)
        json.dump(P, open(a / "selfcheck" / run / "PASS.json", "w"))
        json.dump(R, open(a / "runs" / run / "RUN_RECORD.json", "w"))
        open(a / done, "w").write("x")
        monkeypatch.setattr(C, f"{key}_PASS", str(a / "selfcheck" / run / "PASS.json"))
        monkeypatch.setattr(C, f"{key}_RECORD", str(a / "runs" / run / "RUN_RECORD.json"))
        monkeypatch.setattr(C, f"{key}_DONE", str(a / done))


def test_parents_gate_runtime_stops_before_any_gpu_step(rt, tmp_path, monkeypatch):
    stage_parents(tmp_path, monkeypatch)
    cur = cur_now()
    orig_sha = C.sha_f
    monkeypatch.setattr(C, "tree_state", lambda: ([], cur["tree_manifest_sha256"], cur["tree_key_shas"]))
    monkeypatch.setattr(C, "sha_f", lambda p: cur["cache_manifest_sha256"] if p == C.CACHE_MANIFEST else orig_sha(p))
    monkeypatch.setattr(C, "torch_now", lambda: "2.11.0+cu128")
    monkeypatch.setattr(C, "free_gib_now", lambda: 4.5)
    C.parents_gate()                                                                       # all equal, 4.5 GiB free: passes
    assert not os.path.exists(str(rt) + "/STOP.txt")

    def refuse(why):
        with pytest.raises(SystemExit):
            C.parents_gate()
        assert os.path.exists(str(rt) + "/STOP.txt") and "parents gate" in open(str(rt) + "/STOP.txt").read(), why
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
    monkeypatch.setattr(C, "free_gib_now", lambda: 1.0)
    refuse("disk below the floor")
    monkeypatch.setattr(C, "free_gib_now", lambda: 4.5)
    C.parents_gate()
    os.remove(C.A186_DONE)
    refuse("ADD186 not done")
    open(C.A186_DONE, "w").write("x")
    os.remove(C.A185_DONE)
    refuse("ADD185 not done")


def test_disk_floor_passes_at_4_5_gib_and_refuses_below():
    assert C.DISK_FLOOR_GIB <= 4.5 and C.disk_problem(4.5) is None and C.disk_problem(4.49) is None and C.disk_problem(100.0) is None
    assert C.disk_problem(1.99) and C.disk_problem(0.0) and C.disk_problem(None) and C.disk_problem(float("nan")) and C.disk_problem("4.5")


def test_tree_state_detects_a_changed_file(tmp_path, monkeypatch):
    tree = tmp_path / "t"
    files = {p: f"content of {p}\n".encode() for p in C.KEY_FILES}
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


def test_expected_tree_is_the_parents_873_files():
    exp = json.load(open(os.path.join(HERE, "expected_tree.json")))
    assert len(exp) == 873
    assert exp == json.load(open("F:/TanitAD-scratch/v8proof/a186/code/expected_tree.json"))


# ------------------------------------------------------------------ binding, budget, out
def test_pass_record_binding():
    cur = {"argv_sha256": "a", "tree_manifest_sha256": "b", "tree_key_shas": {"k": "1"}, "cache_manifest_sha256": "c", "probe_sha256": "d"}
    rec = dict(cur, PASS=True, run="V2Fc_s0")
    assert C.check_pass_record("V2Fc_s0", rec, cur) == []
    for k in cur:
        assert C.check_pass_record("V2Fc_s0", dict(rec, **{k: "x"}), cur), k
    assert C.check_pass_record("V2Fc_s0", dict(rec, PASS=False), cur) and C.check_pass_record("C0R0Bc_s0", rec, cur)
    c0 = dict(cur, probe_sha256=None)
    assert C.check_pass_record("C0R0Bc_s0", dict(c0, PASS=True, run="C0R0Bc_s0"), c0) == []
    assert C.check_pass_record("C0R0Bc_s0", dict(c0, PASS=True, run="C0R0Bc_s0", probe_sha256="d"), c0)


def test_budget_stops_over_2_5_gpu_hours(monkeypatch):
    monkeypatch.setattr(C, "yield_loss", lambda: {})
    L = {"smoke_s": 100.0, "runs": {}}
    ok, real, proj = C.budget_ok(L, C.NAMES, 4400.0)           # 2 x 4400 = 8,800 + 100 <= 9,000
    assert ok and abs(proj - 8800.0) < 1e-6
    ok, real, proj = C.budget_ok(L, C.NAMES, 4500.0)           # 9,000 + 100 > 9,000
    assert not ok
    L2 = {"smoke_s": 100.0, "runs": {"C0R0Bc_s0": {"gpu_s": 6000.0, "done": True}}}
    ok, real, proj = C.budget_ok(L2, C.NAMES[1:], 3000.0)      # 6,100 realised + 3,000 projected
    assert not ok and real == 6100.0
    ok, real, proj = C.budget_ok({"smoke_s": 100.0, "runs": {"C0R0Bc_s0": {"gpu_s": 2038.0, "done": True}}}, C.NAMES[1:], 2300.0)
    assert ok                                                    # the parents' real pace (2,038 s and 2,261 s) is far inside the line


def test_out_must_be_new(rt, monkeypatch):
    assert C.out_problems() == []
    os.makedirs(f"{C.RUN}/runs/V2Fc_s0/train")
    assert C.out_problems() == []                                  # an empty dir is new
    open(f"{C.RUN}/runs/V2Fc_s0/train/ckpt_last.pt", "wb").write(b"x")
    assert C.out_problems()
    shutil.rmtree(f"{C.RUN}/runs/V2Fc_s0/train")
    monkeypatch.setattr(C, "RUN", C.P185 + "/run_a187")
    assert C.out_problems()                                        # under a parent's root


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
    for other in ("A185B2", "A186"):
        open(C.BUSY, "w").write(f"{other} chain pid 4242 started 2026-12-13T00:00:00Z. Do NOT launch\n")        # a parent's chain is another owner
        with pytest.raises(SystemExit):
            C.lock_take()
    open(C.BUSY, "w").write("A187 chain pid 4242 started 2026-12-14T00:00:00Z. Do NOT launch\n")
    orig = C.pid_alive
    try:
        C.pid_alive = lambda pid: True
        with pytest.raises(SystemExit):
            C.lock_take()                                            # a live own chain: refuse
        C.pid_alive = lambda pid: False                              # a reboot: the old pid is gone
        C.lock_take()
        assert open(C.BUSY).read().startswith(f"A187 chain pid {os.getpid()} ")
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
    assert "ADD187" in open(str(rt) + "/SHARING.log").read()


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
    r = "V2Fc_s0"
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
    r = "V2Fc_s0"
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
    monkeypatch.setattr(C, "gpu_job", fake_factory(0.5))                     # 0.5 s/step -> ~1500 s per run, 2 runs = 3,000 s: fine
    C.smoke()
    rec = json.load(open(D + "/SMOKE_PACE.json"))
    assert rec["peak_vram_mib_total"] == 6100 and rec["peak_vram_mib_over_baseline"] == 4600 and abs(rec["pace_s_per_step"] - 0.5) < 1e-9 and rec["gpu"] == "RTX 4060 8 GB" and rec["budget_h"] == 2.5
    assert os.path.exists(str(rt) + "/SMOKE_DONE") and not os.path.exists(D + "/train/ckpt_last.pt")
    os.remove(str(rt) + "/SMOKE_DONE")
    json.dump({"smoke_s": 0.0, "smoke_est_s": None, "runs": {}}, open(f"{rt}/GPU_LEDGER.json", "w"))
    monkeypatch.setattr(C, "gpu_job", fake_factory(1.6))                     # 1.6 s/step -> ~4,800 s per run x 2 > 2.5 GPU-h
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
    assert "because" in open(str(rt) + "/STOP.txt").read() and "A187" in open(str(rt) + "/logs/chain.log").read()


def test_main_order_gate_before_render_and_marker(rt, monkeypatch):
    order = []
    monkeypatch.setattr(C, "lock_take", lambda: None)
    monkeypatch.setattr(C, "parents_gate", lambda: order.append("gate"))
    monkeypatch.setattr(C, "render", lambda: order.append("render"))
    monkeypatch.setattr(C, "cache_check", lambda: order.append("cache"))
    monkeypatch.setattr(C, "selfcheck_all", lambda: order.append("selfcheck"))
    monkeypatch.setattr(C, "w_equal_check", lambda: order.append("w"))
    monkeypatch.setattr(C, "smoke", lambda: order.append("smoke"))
    monkeypatch.setattr(C, "one_run", lambda r: order.append("run " + r))
    monkeypatch.setattr(C, "B2", str(rt.parent))
    C.main()
    assert order == ["gate", "render", "cache", "selfcheck", "w", "smoke", "run C0R0Bc_s0", "run V2Fc_s0"]
    assert os.path.exists(str(rt) + "/A187_CHAIN.DONE")


# ------------------------------------------------------------------ mutation battery on a copy of the chain
def battery(M):
    """Names of the planted faults the module M does NOT refuse (empty = every fault is refused and the good path passes)."""
    miss = []
    av = render_all(M)
    src = {r: SRC[M.SPEC[r]["src"]] for r in M.NAMES}
    cur = cur_now()
    T = M.TORCH_PIN

    def need(name, cond):
        if not cond:
            miss.append(name)
    need("good argv", all(M.argv_problems(r, src[r], av[r]) == [] and M.parent_diff_problems(r, av[r], PARENT[r]) == [] for r in M.NAMES) and M.card_diff_problems(av) == [])
    need("good gate", M.parents_problems(recs(), cur, T, T) == [])
    b = list(av["V2Fc_s0"]); sw(b, "--w-act-cons", "2.51126e-05")
    need("wrong W in argv", bool(M.argv_problems("V2Fc_s0", src["V2Fc_s0"], b)))
    need("wrong W in file", bool(M.w_problems({"V2Fc_s0": "2.51126e-05"}, M.W_RULE_NAME, "4.8329e-06", dict(M.W_FACTOR))))
    need("wrong W (ADD186 other dose)", bool(M.w_problems({"V2Fc_s0": "4.34961e-05"}, M.W_RULE_NAME, "4.8329e-06", dict(M.W_FACTOR))))
    b = list(av["V2Fc_s0"]); sw(b, "--seed", "199")
    need("wrong seed", bool(M.argv_problems("V2Fc_s0", src["V2Fc_s0"], b)))
    x = copy.deepcopy(av); sw(x["V2Fc_s0"], "--seed", "199"); sw(x["C0R0Bc_s0"], "--seed", "199")
    need("wrong seed (card controls)", bool(M.card_diff_problems(x)))
    b = list(av["V2Fc_s0"]); sw(b, "--lr", "2e-4")
    need("third argv difference (source)", bool(M.argv_problems("V2Fc_s0", src["V2Fc_s0"], b)))
    need("third argv difference (parent)", bool(M.parent_diff_problems("V2Fc_s0", b, PARENT["V2Fc_s0"])))
    x = copy.deepcopy(av); sw(x["C0R0Bc_s0"], "--lr", "2e-4")
    need("third argv difference (card)", bool(M.card_diff_problems(x)))
    need("changed tree", bool(M.parents_problems(recs(), dict(cur, tree_manifest_sha256="0" * 64), T, T)))
    k = dict(cur["tree_key_shas"]); k["stack/scripts/v8f_mini_train.py"] = "0" * 64
    need("changed key file", bool(M.parents_problems(recs(), dict(cur, tree_key_shas=k), T, T)))
    need("changed cache", bool(M.parents_problems(recs(), dict(cur, cache_manifest_sha256="0" * 64), T, T)))
    need("other torch", bool(M.parents_problems(recs(), cur, "2.10.0+cu128", T)))
    need("disk 1 GiB", bool(M.disk_problem(1.0)))
    need("disk 4.5 GiB passes", M.disk_problem(4.5) is None)
    need("budget", not M.budget_ok({"smoke_s": 0.0, "runs": {}}, M.NAMES, 4600.0)[0])
    return miss


MUTANTS = [
    ("torch compare dropped", "    elif torch_v and torch_v != torch_pin:\n", "    elif False:\n"),
    ("tree/cache compare dropped", "        if pass_rec.get(k) is None or pass_rec.get(k) != cur.get(k):\n", "        if False:\n"),
    ("seed compare dropped", "        if box[box.index(\"--seed\") + 1] != str(s[\"seed\"]):\n", "        if False:\n"),
    ("card seed compare dropped", "        if [tok(c, \"--seed\"), tok(v, \"--seed\")] != [\"200\", \"200\"]:\n", "        if False:\n"),
    ("W literal compare dropped", "        if v != W_CARD:\n", "        if False:\n"),
    ("third difference tolerated", "    return [] if d == want else", "    return [] if set(want) <= set(d) else"),
    ("disk floor dropped", "    return None if free_gib >= DISK_FLOOR_GIB else", "    return None if True else"),
    ("disk floor too high", "DISK_FLOOR_GIB = 2.0 ", "DISK_FLOOR_GIB = 5.0 "),
    ("budget line moved", "BUDGET_S = 9000.0 ", "BUDGET_S = 90000.0 "),
]


@pytest.mark.parametrize("name,old,new", MUTANTS)
def test_mutation_turns_the_battery_red(name, old, new, tmp_path):
    assert battery(C) == []
    src = open(CHAIN, encoding="utf-8").read()
    assert src.count(old) == 1, (name, src.count(old))
    d = os.path.join(TMP, "mut")
    os.makedirs(d, exist_ok=True)
    shutil.copy(os.path.join(HERE, "PROBES_A187.json"), d)
    if not os.path.isdir(os.path.join(d, "src_argv")):
        shutil.copytree(os.path.join(HERE, "src_argv"), os.path.join(d, "src_argv"))
    p = os.path.join(d, "mut_chain.py")
    open(p, "w", encoding="utf-8", newline="\n").write(src.replace(old, new))
    M = load(p, "mut_chain")
    assert battery(M), f"mutation {name!r} was not detected by the battery"


def test_budget_mutation_is_budget_item(tmp_path):
    """The battery item for the budget reads the module constant: a parent-sized line (5 GPU-h) is not accepted."""
    assert C.budget_ok({"smoke_s": 0.0, "runs": {}}, C.NAMES, 4600.0)[0] is False
    assert C.budget_ok({"smoke_s": 0.0, "runs": {}}, C.NAMES, 4500.0)[0] is True


def test_no_word_the_lander_refuses_in_any_file_of_the_folder():
    words = ["vo" + "id", "super" + "seded", "retr" + "acted", "for" + "merly", "corr" + "ection", "with" + "drawn", "no lo" + "nger", "closed" + " loop"]
    root = os.path.dirname(HERE)
    hits = []
    for d, _, fs in os.walk(root):
        if os.path.basename(d).startswith("tmp_") or d.startswith(os.path.join(root, "reads")):
            continue
        for f in fs:
            if f.endswith((".py", ".sh", ".cmd", ".json", ".md", ".txt", ".log", ".sftp")) and f != "BRIEF_BUILD.md":
                low = open(os.path.join(d, f), encoding="utf-8", errors="replace").read().lower()
                hits += [(os.path.join(d, f), w) for w in words if w in low]
    assert hits == [], hits


def test_files_have_no_ip_port_host_and_are_not_empty_and_paths_short():
    import re
    root = os.path.dirname(HERE)
    for d, _, fs in os.walk(os.path.join(root, "code")):
        if os.path.basename(d).startswith("tmp_"):
            continue
        for f in fs:
            p = os.path.join(d, f)
            assert os.path.getsize(p) > 0, p
            assert len("F:/TanitAD-scratch/v8proof/a187/code/" + f) <= 200
            if f.endswith((".py", ".sh", ".json")):
                txt = open(p, encoding="utf-8", errors="replace").read()
                assert not re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", txt.replace("2.11.0", "").replace("3.13.13", "")) or f == "test_b2_a187_chain.py", p
    sh = open(os.path.join(HERE, "drive_a187.sh"), "rb").read()
    assert b"\r" not in sh and b"\r" not in open(os.path.join(HERE, "ship_a187.sh"), "rb").read()
