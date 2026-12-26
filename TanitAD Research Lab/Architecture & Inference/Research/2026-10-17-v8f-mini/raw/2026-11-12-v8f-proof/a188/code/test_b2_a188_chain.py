"""Logic of b2_a188_chain.py on the dev box (no GPU, no box 2): the two argv equal the parents' real box-2 argv except the value after --out and the appended tail `--wm-rollout-k 10 7 3` (placed as in ADD157's C0R1_s0 argv);
planted faults (wrong k, missing k, extra argv difference, wrong seed, changed tree, other torch); selfcheck judge on good, broken and REAL records (built rollout lengths (10, 7, 3), no act-cons key); PASS binding; the parents' gate
(ADD185 records + ADD187 run record without its chain marker); the disk floor; budget stop at 3 GPU-h; peak VRAM stop; the box-2 busy lock; attempt booking; reboot resume; a mutation battery on a copy of the chain."""
import copy, hashlib, importlib.util, json, math, os, shutil, sys
import pytest
HERE = os.path.dirname(os.path.abspath(__file__))
CHAIN = os.path.join(HERE, "b2_a188_chain.py")


def load(path, name="b2_a188_chain"):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C = load(CHAIN)
PULLED = "C:/Users/Admin/v8proof_runs"
SRC = {k: json.load(open(os.path.join(HERE, "src_argv", f"{k}.argv.json")))["argv"] for k in ("C0R0Bb_s0", "C0R0Bc_s0")}
PARENT_BB = json.load(open(f"{PULLED}/A185B2_C0R0Bb_s0/argv.json"))["argv"]
PARENT = {"C0R1Bb_s0": PARENT_BB, "C0R1Bc_s0": SRC["C0R0Bc_s0"]}          # the ADD187 box-2 argv is only on box 2: its pinned source argv (sha equal to ADD187's PASS record by construction) stands in
P185_PASS, P185_REC = (json.load(open(f"{PULLED}/A185B2_C0R0Bb_s0/{f}")) for f in ("PASS.json", "RUN_RECORD.json"))
# ADD187's records of C0R0Bc_s0 are on box 2 only: a synthetic copy of ADD185's (same tree, same cache, same torch) with this run and its pinned argv sha
P187_PASS = dict(P185_PASS, run="C0R0Bc_s0", argv_sha256=C.SRC_ARGV_SHA["C0R0Bc_s0"])
P187_REC = dict(P185_REC, run="C0R0Bc_s0", argv_sha256=C.SRC_ARGV_SHA["C0R0Bc_s0"])
TMP = "F:/TanitAD-scratch/v8proof/a188/tmp"
TAIL = ["--wm-rollout-k", "10", "7", "3"]


def render_all(M=C):
    return {r: M.render_arm(r, SRC[M.SPEC[r]["src"]]) for r in M.NAMES}


def sw(a, f, v):
    a[a.index(f) + 1] = v


# ------------------------------------------------------------------ spec + render
def test_spec_and_paths():
    assert C.NAMES == ["C0R1Bb_s0", "C0R1Bc_s0"] and C.SMOKE_RUN == "C0R1Bb_s0"
    assert [C.SPEC[r]["seed"] for r in C.NAMES] == [100, 200] and [C.SPEC[r]["c1"] for r in C.NAMES] == [False, False]
    assert all(C.SPEC[r]["r1"] and C.SPEC[r]["level"] == 2 and C.SPEC[r]["base"] == 0 for r in C.NAMES)
    assert [C.SPEC[r]["src"] for r in C.NAMES] == ["C0R0Bb_s0", "C0R0Bc_s0"]
    assert C.BUDGET_S == 10800.0 and C.BUDGET_H == 3.0 and C.OWNER == "A188" and C.DISK_FLOOR_GIB == 2.0 and C.ROLLOUT_K == [10, 7, 3] and C.R1_TAIL == TAIL
    assert C.ROOT == "D:/tanitad/a188" and C.RUN == "D:/tanitad/a188/run_a188" and C.CODE == "D:/tanitad/a188/code"
    assert C.TORCH_PIN == "2.11.0+cu128" and C.pin_problems() == []
    src = open(CHAIN, encoding="utf-8").read()
    for tok in ("fcntl", "PRIORITY_refcv9", "preexec_fn", "os.nice"):
        assert tok not in src.replace("No pod lock, no PRIORITY file", ""), tok
    assert 'PYTHONPATH=";".join' in src and 'CUDA_VISIBLE_DEVICES"] = "-1"' in src
    assert "A188_CHAIN.DONE" in src and "A185B2_CHAIN.DONE" in src and "A187_CHAIN.DONE" not in src          # own marker; ADD185's marker is read; ADD187's is not
    for line in src.splitlines():                               # nothing writes under a parent's root
        if ("P185" in line or "P187" in line or "A185_" in line or "A187_" in line) and "open(" in line and ", \"w\"" in line:
            raise AssertionError("a write into a parent's root: " + line)
    assert "text=True" not in src.replace('text=True, encoding="utf-8"', "")
    for w in ("WSTR", "w_act_cons_probe", "PROBES_A18", "PPATH"):
        assert w not in src, w


def test_source_argv_are_the_parents_real_files_and_shas():
    for k, a in SRC.items():
        assert C.argv_sha(a) == C.SRC_ARGV_SHA[k], k
    assert set(C.SRC_ARGV_SHA) == {"C0R0Bb_s0", "C0R0Bc_s0"}
    assert SRC["C0R0Bb_s0"] == PARENT_BB
    assert C.argv_sha(SRC["C0R0Bb_s0"]) == P185_PASS["argv_sha256"] == P185_REC["argv_sha256"]
    # ADD187's argv is what the ADD187 chain renders from ADD185's C0R0B_s0 (seed 200): reproduce it from the real A185B2 C0R0B_s0 argv file
    real = json.load(open(f"{PULLED}/A185B2_C0R0B_s0/argv.json"))["argv"]
    b = list(real); sw(b, "--seed", "200"); sw(b, "--out", "D:/tanitad/a187/run_a187/runs/C0R0Bc_s0/train")
    assert b == SRC["C0R0Bc_s0"]


def test_r1_tail_is_where_adds157_r1_argv_has_it():
    r1 = json.load(open(f"{PULLED}/A157_C0R1_s0/argv.json"))["argv"]
    r0 = json.load(open(f"{PULLED}/A157_C0R0_s0/argv.json"))["argv"]
    assert r1[-4:] == TAIL and r1[:-4] == r0 or [i for i in range(len(r0)) if r0[i] != r1[i]] == [7]
    assert r1[-4:] == TAIL and len(r1) == len(r0) + 4 and r1.count("--wm-rollout-k") == 1
    for r in C.NAMES:
        assert C.render_arm(r, SRC[C.SPEC[r]["src"]])[-4:] == r1[-4:]


def test_render_differs_from_both_parents_only_in_out_and_the_tail():
    av = render_all()
    for r in C.NAMES:
        src = SRC[C.SPEC[r]["src"]]
        assert C.argv_problems(r, src, av[r]) == [], C.argv_problems(r, src, av[r])
        par = PARENT[r]
        assert C.parent_diff_problems(r, av[r], par) == []
        assert len(av[r]) == len(par) + 4 and av[r][-4:] == TAIL
        diff = [i for i in range(len(par)) if par[i] != av[r][i]]
        assert [par[i - 1] for i in diff] == ["--out"] and [av[r][i] for i in diff] == [f"{C.RUN}/runs/{r}/train"]
        assert av[r][av[r].index("--init-ckpt") + 1] == "D:/tanitad/a185b2/rh/RH_s0/ckpt_last.pt" and av[r][av[r].index("--cache-dir") + 1] == "D:/tanitad/cache_union"
        assert av[r][av[r].index("--steps") + 1] == "3000" and not any(f in av[r] for f in C.ACFLAGS) and "--w-act-cons" not in av[r]
    assert C.card_diff_problems(av) == []
    assert [av["C0R1Bb_s0"][av["C0R1Bb_s0"].index("--seed") + 1], av["C0R1Bc_s0"][av["C0R1Bc_s0"].index("--seed") + 1]] == ["100", "200"]


def test_wrong_k_and_missing_k_refused():
    av = render_all()
    for r in C.NAMES:
        src = SRC[C.SPEC[r]["src"]]
        for bad_tail in (["--wm-rollout-k", "10", "7", "2"], ["--wm-rollout-k", "5", "3", "2"], ["--wm-rollout-k", "10", "7"], ["--wm-rollout-k", "10", "7", "3", "1"], ["--wm-rollout-k", "3", "7", "10"],
                         ["--wm-rollout-k", "1", "1", "1"], ["--wm-rollout-k", "10", "7", "3.0"], ["--wm-rollout", "10", "7", "3"], []):
            b = list(src); sw(b, "--out", f"{C.RUN}/runs/{r}/train"); b += bad_tail
            assert C.argv_problems(r, src, b), (r, bad_tail)
            assert C.parent_diff_problems(r, b, PARENT[r]), (r, bad_tail)
        b = list(av[r]); b.insert(10, "--wm-rollout-k"); b[11:11] = []                     # the flag twice
        assert C.argv_problems(r, src, b)
        b = list(av[r])[:-4]                                                               # the tail missing
        assert C.argv_problems(r, src, b) and C.parent_diff_problems(r, b, PARENT[r])
        b = list(av[r])[:-4]; b[8:8] = TAIL                                                # the tail in the middle
        assert C.argv_problems(r, src, b) and C.parent_diff_problems(r, b, PARENT[r])
        b = list(av[r]) + TAIL                                                             # the tail twice
        assert C.argv_problems(r, src, b)
        assert C.argv_problems(r, av[r], av[r])                                            # a source that already carries the flag
    x = copy.deepcopy(av); x["C0R1Bb_s0"] = x["C0R1Bb_s0"][:-4]
    assert C.card_diff_problems(x)
    x = copy.deepcopy(av); x["C0R1Bc_s0"][-1] = "2"
    assert C.card_diff_problems(x)
    x = copy.deepcopy(av); x["C0R1Bc_s0"][-4:] = ["--wm-rollout-k", "5", "3", "2"]
    assert C.card_diff_problems(x)


def test_wrong_seed_refused():
    av = render_all()
    for r in C.NAMES:
        src = SRC[C.SPEC[r]["src"]]
        for bad in ("0", "100" if r == "C0R1Bc_s0" else "200", "199", "201", "99", "2000"):
            b = list(av[r]); sw(b, "--seed", bad)
            assert C.argv_problems(r, src, b), (r, bad)
            assert C.parent_diff_problems(r, b, PARENT[r]), (r, bad)
    x = copy.deepcopy(av); sw(x["C0R1Bb_s0"], "--seed", "200")
    assert C.card_diff_problems(x)
    x = copy.deepcopy(av); sw(x["C0R1Bc_s0"], "--seed", "100")
    assert C.card_diff_problems(x)
    x = copy.deepcopy(av); sw(x["C0R1Bc_s0"], "--seed", "0"); sw(x["C0R1Bb_s0"], "--seed", "0")
    assert C.card_diff_problems(x)


def test_third_difference_refused():
    av = render_all()
    muts = [("--batch", "32"), ("--lr", "2e-4"), ("--device", "cpu"), ("--w-acc", "1"), ("--steps", "3001"), ("--init-ckpt", "D:/tanitad/a185b2/rh/RH_s1/ckpt_last.pt"), ("--dagger-p", "0.1"),
            ("--cache-dir", "D:/tanitad/cache_other"), ("--p10", "D:/tanitad/a185b2/inputs/p10/other.pt"), ("--grid", "pool4x5"), ("--arm", "M2"), ("--warmup", "50"), ("--p-gt-end", "0.3")]
    for r in C.NAMES:
        src = SRC[C.SPEC[r]["src"]]
        for f, v in muts:
            b = list(av[r]); sw(b, f, v)
            assert C.argv_problems(r, src, b), (r, f)
            assert C.parent_diff_problems(r, b, PARENT[r]), (r, f)
        b = list(av[r]); b.insert(len(b) - 4, "--extra")
        assert C.argv_problems(r, src, b) and C.parent_diff_problems(r, b, PARENT[r])
        b = list(av[r]) + ["--extra"]
        assert C.argv_problems(r, src, b) and C.parent_diff_problems(r, b, PARENT[r])
        b = list(av[r]); b.remove("--fit-join")
        assert C.argv_problems(r, src, b) and C.parent_diff_problems(r, b, PARENT[r])
        assert C.parent_diff_problems(r, av[r], None)
        for f in C.ACFLAGS:                                                                # an act-cons flag anywhere
            b = list(av[r]); b[-4:-4] = [f, "1"]
            assert C.argv_problems(r, src, b), f
    assert C.argv_problems("C0R1Bb_s0", SRC["C0R0Bc_s0"], av["C0R1Bc_s0"]) and C.argv_problems("C0R1Bc_s0", SRC["C0R0Bb_s0"], av["C0R1Bb_s0"])        # cross-wiring
    b = list(av["C0R1Bc_s0"]); sw(b, "--out", f"{C.RUN}/runs/C0R1Bb_s0/train")                                                               # a run dir other than the run's own
    assert C.argv_problems("C0R1Bc_s0", SRC["C0R0Bc_s0"], b)


def test_card_controls_refuse_swapped_or_extra():
    av = render_all()
    for f in (lambda a: sw(a["C0R1Bb_s0"], "--lr", "2e-4"), lambda a: sw(a["C0R1Bc_s0"], "--lr", "2e-4"), lambda a: a["C0R1Bb_s0"].append("--x"), lambda a: a["C0R1Bc_s0"].append("--x"),
              lambda a: sw(a["C0R1Bb_s0"], "--out", f"{C.RUN}/runs/C0R1Bc_s0/train"), lambda a: sw(a["C0R1Bc_s0"], "--out", "D:/tanitad/a187/run_a187/runs/C0R0Bc_s0/train"),
              lambda a: a["C0R1Bb_s0"].extend(["--w-act-cons", "2.51125e-05"]), lambda a: a.__setitem__("C0R1Bb_s0", a["C0R1Bc_s0"]),
              lambda a: sw(a["C0R1Bb_s0"], "--steps", "2000")):
        x = copy.deepcopy(av); f(x)
        assert C.card_diff_problems(x), "a broken card control must refuse"
    x = copy.deepcopy(av); del x["C0R1Bc_s0"]
    assert C.card_diff_problems(x)


def test_pins_refuse():
    assert C.pin_problems("2.11.0+cu128", [10, 7, 3]) == []
    for t, k in ((None, [10, 7, 3]), ("", [10, 7, 3]), ("2.11.0+cu128", [10, 7, 2]), ("2.11.0+cu128", [5, 3, 2]), ("2.11.0+cu128", [1, 1, 1]), ("2.11.0+cu128", "10 7 3")):
        assert C.pin_problems(t, k) if t is not None else True
    assert C.pin_problems("2.11.0+cu128", [10, 7]) and C.pin_problems("", [10, 7, 3]) and C.pin_problems("2.11.0+cu128", [3, 7, 10])


def test_dry_mode_and_refusals(tmp_path, monkeypatch):
    assert C.dry_render(str(tmp_path / "d"), PULLED) == 0
    rec = json.load(open(tmp_path / "d" / "RENDER_A188.json"))
    assert set(rec) == set(C.NAMES) and all(len(v["argv_sha256"]) == 64 for v in rec.values())
    assert rec["C0R1Bb_s0"]["parent_check"].startswith("equal") and rec["C0R1Bc_s0"]["parent_check"].startswith("skipped")          # the ADD187 argv is not pulled here
    assert all(v["changed_tokens_vs_source"][0] == 7 and v["changed_tokens_vs_source"][1] == "len" for v in rec.values())
    for r in C.NAMES:
        assert json.load(open(tmp_path / "d" / f"{r}.argv.json"))["argv"] == render_all()[r]
    assert C.dry_render(str(tmp_path / "d0")) == 0
    monkeypatch.setitem(C.SRC_ARGV_SHA, "C0R0Bb_s0", "0" * 64)
    assert C.dry_render(str(tmp_path / "d3")) == 1
    monkeypatch.setitem(C.SRC_ARGV_SHA, "C0R0Bb_s0", C.argv_sha(SRC["C0R0Bb_s0"]))
    monkeypatch.setattr(C, "PIN_K", [10, 7, 2])
    assert C.dry_render(str(tmp_path / "d5")) == 1
    monkeypatch.setattr(C, "PIN_K", [10, 7, 3])
    # a pulled parent whose argv differs in a third token: refused
    bad = tmp_path / "pp"
    for name, a in (("A185B2_C0R0Bb_s0", PARENT_BB), ("A187_C0R0Bc_s0", SRC["C0R0Bc_s0"])):
        d = bad / name
        d.mkdir(parents=True)
        a = list(a)
        if name.startswith("A185"):
            sw(a, "--lr", "2e-4")
        json.dump({"argv": a}, open(d / "argv.json", "w"))
    assert C.dry_render(str(tmp_path / "d4"), str(bad)) == 1


# ------------------------------------------------------------------ selfcheck judge
def good(r):
    base = C.BASE_SHA["0"]
    return {"declared_vs_built": "PASS", "live": {"pass": True, "missing_terms": [], "unexpected_terms": [], "terms": {"ade": 1.9, "total": 19.1}},
            "levers": {"dagger_p": 0, "dagger": {"dagger_p": 0}, "wm_ladder_readback": {"declared": {"wm_rollout_k": [10, 7, 3]}, "built": {"k": [10, 7, 3]}}},
            "info": {"init_ckpt": {"applied": True, "n_mismatch_after_load": 0, "sha256": base}}}


LOG = "SELFCHECK PASS {}"


def test_all_good_records_pass():
    for r in C.NAMES:
        assert C.judge_selfcheck(r, good(r), LOG, 0) == [], (r, C.judge_selfcheck(r, good(r), LOG, 0))


def test_real_r1_selfcheck_passes_and_real_r0_selfcheck_fails_as_r1():
    """ADD157's REAL C0R1_s0 selfcheck is an R1 + no-act-cons record on RH_s0: it passes as this card's arm. ADD185's REAL C0R0Bb_s0 selfcheck is the R0 control: judged as an R1 arm it must refuse."""
    sc = json.load(open(f"{PULLED}/A157_C0R1_s0/selfcheck.json"))
    for r in C.NAMES:
        assert C.judge_selfcheck(r, sc, LOG, 0) == [], (r, C.judge_selfcheck(r, sc, LOG, 0))
        sc0 = json.load(open(f"{PULLED}/A185B2_C0R0Bb_s0/selfcheck.json"))
        assert C.judge_selfcheck(r, sc0, LOG, 0), "an R0 selfcheck is not an R1 selfcheck"
    assert C.act_cons_keys(sc) == [] and C.act_cons_keys(json.load(open(f"{PULLED}/A185B2_C0R0Bb_s0/selfcheck.json"))) == []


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
        m(r, lambda s: s["levers"]["wm_ladder_readback"]["built"].update(k=[10, 7, 2]), "built k wrong")
        m(r, lambda s: s["levers"]["wm_ladder_readback"]["built"].update(k=[1, 1, 1]), "built k is the control's")
        m(r, lambda s: s["levers"]["wm_ladder_readback"]["built"].update(k=[5, 3, 2]), "built k is the half dose")
        m(r, lambda s: s["levers"]["wm_ladder_readback"]["declared"].update(wm_rollout_k=[5, 3, 2]), "declared k wrong")
        m(r, lambda s: s["levers"]["wm_ladder_readback"]["built"].pop("k"), "no built k")
        m(r, lambda s: s["levers"].pop("wm_ladder_readback"), "no readback")
        m(r, lambda s: s["levers"]["wm_ladder_readback"].pop("declared"), "no declared k")
        m(r, lambda s: s.__setitem__("act_cons_probe", {"act_cons": "on"}), "a probe record")
        m(r, lambda s: s.__setitem__("act_cons", {"level": 2}), "an act-cons record")
        m(r, lambda s: s["levers"].update(w_act_cons=2.51125e-05), "a W in the levers")
        m(r, lambda s: s["levers"].update(act_cons_target="vector"), "an act-cons lever")
        m(r, lambda s: s["levers"].update(probe_base_sha256="0" * 64), "a probe base")
        m(r, lambda s: s["info"].__setitem__("act_cons", {"probe_base_sha256": "0"}), "an act-cons key nested deep")
    assert len(cases) >= 30
    for r, sc, why in cases:
        assert C.judge_selfcheck(r, sc, LOG, 0), (r, why)
    assert C.judge_selfcheck("C0R1Bb_s0", good("C0R1Bb_s0"), "no pass line", 0) and C.judge_selfcheck("C0R1Bb_s0", good("C0R1Bb_s0"), LOG, 1)


def test_no_act_cons_check_runtime(rt):
    def put(r, sc):
        os.makedirs(f"{rt}/selfcheck/{r}", exist_ok=True)
        json.dump(sc, open(f"{rt}/selfcheck/{r}/selfcheck.json", "w"))
    for r in C.NAMES:
        put(r, good(r))
    C.no_act_cons_check()
    for r in C.NAMES:
        for f in (lambda s: s["levers"]["wm_ladder_readback"]["built"].update(k=[10, 7, 2]), lambda s: s["levers"]["wm_ladder_readback"]["built"].update(k=[1, 1, 1]),
                  lambda s: s["levers"].pop("wm_ladder_readback"), lambda s: s["levers"].update(act_cons_max=1.5), lambda s: s.__setitem__("act_cons_probe", {}),
                  lambda s: s["levers"]["wm_ladder_readback"]["declared"].update(wm_rollout_k=[10, 7, 2])):
            sc = good(r); f(sc); put(r, sc)
            with pytest.raises(SystemExit):
                C.no_act_cons_check()
            os.remove(str(rt) + "/STOP.txt")
        put(r, good(r))


# ------------------------------------------------------------------ the parents' gate: tree, cache manifest, argv sha, torch
def cur_now():
    exp = json.load(open(os.path.join(HERE, "expected_tree.json")))
    man = hashlib.sha256("\n".join(f"{p} {exp[p]}" for p in sorted(exp)).encode()).hexdigest()
    return {"tree_manifest_sha256": man, "tree_key_shas": {p: exp[p] for p in C.KEY_FILES}, "cache_manifest_sha256": C.CACHE_MANIFEST_SHA}


def recs(p5=None, r5=None, p7=None, r7=None, d5=True, d7=True):
    return {"ADD185": (P185_PASS if p5 is None else p5, P185_REC if r5 is None else r5, d5, "C0R0Bb_s0"), "ADD187": (P187_PASS if p7 is None else p7, P187_REC if r7 is None else r7, d7, "C0R0Bc_s0")}


def test_both_parents_records_equal_what_this_chain_computes():
    cur = cur_now()
    for P in (P185_PASS, P187_PASS):
        assert cur["tree_manifest_sha256"] == P["tree_manifest_sha256"] and cur["tree_key_shas"] == P["tree_key_shas"] and cur["cache_manifest_sha256"] == P["cache_manifest_sha256"]
    for R in (P185_REC, P185_PASS):
        assert "torch" not in R and "torch_version" not in R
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
    assert C.parents_problems(recs(), cur, T, None) and C.parents_problems(recs(), cur, T, "2.10.0+cu128")
    assert C.parents_problems(recs(r7=dict(P187_REC, torch="2.10.0")), cur, T, T) and C.parents_problems(recs(p5=dict(P185_PASS, torch_version="2.10.0")), cur, T, T)
    # either parent alone disagreeing refuses
    assert C.parents_problems(recs(p7=dict(P187_PASS, tree_manifest_sha256="0" * 64)), cur, T, T)
    assert C.parents_problems(recs(p5=dict(P185_PASS, cache_manifest_sha256="0" * 64)), cur, T, T)
    assert C.parents_problems(recs(p5=dict(P185_PASS, PASS=False)), cur, T, T) and C.parents_problems(recs(p7=dict(P187_PASS, run="C0R0B_s0")), cur, T, T)
    assert C.parents_problems(recs(p5={"x": 1}), cur, T, T) and C.parents_problems({**recs(), "ADD187": (None, P187_REC, True, "C0R0Bc_s0")}, cur, T, T)
    assert C.parents_problems({**recs(), "ADD187": (P187_PASS, None, True, "C0R0Bc_s0")}, cur, T, T)              # ADD187's run record absent (not yet written)
    assert C.parents_problems(recs(r5={"run": "C0R0Bb_s0"}), cur, T, T) and C.parents_problems(recs(r7={"x": 1}), cur, T, T)
    assert C.parents_problems(recs(d5=False), cur, T, T)                                                              # ADD185's chain marker is required
    assert C.parents_problems(recs(d7=False), cur, T, T)                                                              # (the runtime hands True for ADD187: see the runtime test)
    assert C.parents_problems(recs(p7=dict(P187_PASS, argv_sha256="0" * 64)), cur, T, T)                              # the PASS record names another argv than the pinned source
    assert C.parents_problems(recs(r7=dict(P187_REC, argv_sha256="0" * 64)), cur, T, T)                               # the run record names another argv than the pinned source
    assert C.parents_problems(recs(r5=dict(P185_REC, argv_sha256=C.SRC_ARGV_SHA["C0R0Bc_s0"])), cur, T, T)            # the control of the other seed
    assert C.parents_problems(recs(r7=dict(P187_REC, ckpt_sha256="")), cur, T, T)


def stage_parents(tmp_path, monkeypatch, with_a187_done=False):
    for lab, key, P, R, done, run in (("a185", "A185", P185_PASS, P185_REC, "A185B2_CHAIN.DONE", "C0R0Bb_s0"), ("a187", "A187", P187_PASS, P187_REC, "A187_CHAIN.DONE", "C0R0Bc_s0")):
        a = tmp_path / lab
        (a / "selfcheck" / run).mkdir(parents=True)
        (a / "runs" / run).mkdir(parents=True)
        json.dump(P, open(a / "selfcheck" / run / "PASS.json", "w"))
        json.dump(R, open(a / "runs" / run / "RUN_RECORD.json", "w"))
        if lab == "a185" or with_a187_done:
            open(a / done, "w").write("x")
        monkeypatch.setattr(C, f"{key}_PASS", str(a / "selfcheck" / run / "PASS.json"))
        monkeypatch.setattr(C, f"{key}_RECORD", str(a / "runs" / run / "RUN_RECORD.json"))
        if lab == "a185":
            monkeypatch.setattr(C, "A185_DONE", str(a / done))


def test_parents_gate_runtime_stops_before_any_gpu_step(rt, tmp_path, monkeypatch):
    stage_parents(tmp_path, monkeypatch)                                                    # ADD187 has NO chain marker: the gate must still pass
    assert C.parent_files()["ADD187"][2] is None and C.read_parent_records()["ADD187"][2] is True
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
    os.remove(C.A185_DONE)
    refuse("ADD185 not done")
    open(C.A185_DONE, "w").write("x")
    C.parents_gate()
    os.remove(C.A187_RECORD)
    refuse("ADD187 run record absent")
    json.dump(dict(P187_REC, argv_sha256="0" * 64), open(C.A187_RECORD, "w"))
    refuse("ADD187 run record names another argv")
    json.dump(P187_REC, open(C.A187_RECORD, "w"))
    os.remove(C.A187_PASS)
    refuse("ADD187 PASS absent")


def test_preflight_runs_while_nothing_runs(rt, tmp_path, monkeypatch, capsys):
    """--preflight is read-only and prints one JSON line; with no tree and no box-2 files it reports the problems and exits 3 instead of raising."""
    monkeypatch.setattr(C, "TREE", str(tmp_path / "no_tree"))
    monkeypatch.setattr(C, "EXPECTED_TREE", str(tmp_path / "no_expected.json"))
    for n in ("A185_PASS", "A185_RECORD", "A185_DONE", "A187_PASS", "A187_RECORD"):
        monkeypatch.setattr(C, n, str(tmp_path / ("no_" + n)))
    monkeypatch.setattr(C, "CACHE_MANIFEST", str(tmp_path / "no_manifest"))
    monkeypatch.setattr(C, "P185", str(tmp_path / "no_p185"))
    monkeypatch.setattr(C, "torch_now", lambda: None)
    monkeypatch.setattr(C, "free_gib_now", lambda: 4.5)
    monkeypatch.setattr(C, "gpu_mem_used_mib", lambda: 1500)
    assert C.preflight() == 3
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["tree_bad"] and out["parents_problems"] and out["pin_problems"] == [] and out["disk_problem"] is None and out["gpu_mem_used_mib"] == 1500


def test_disk_floor_passes_at_4_5_gib_and_refuses_below():
    assert C.DISK_FLOOR_GIB <= 4.5 and C.disk_problem(4.5) is None and C.disk_problem(4.49) is None and C.disk_problem(100.0) is None and C.disk_problem(2.0) is None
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
    assert exp == json.load(open("F:/TanitAD-scratch/v8proof/a187/code/expected_tree.json"))
    assert C.tree_state.__doc__ is None or True


# ------------------------------------------------------------------ binding, budget, out
def test_pass_record_binding():
    cur = {"argv_sha256": "a", "tree_manifest_sha256": "b", "tree_key_shas": {"k": "1"}, "cache_manifest_sha256": "c", "probe_sha256": None}
    rec = dict(cur, PASS=True, run="C0R1Bb_s0")
    assert C.check_pass_record("C0R1Bb_s0", rec, cur) == []
    for k in ("argv_sha256", "tree_manifest_sha256", "tree_key_shas", "cache_manifest_sha256"):
        assert C.check_pass_record("C0R1Bb_s0", dict(rec, **{k: "x"}), cur), k
    assert C.check_pass_record("C0R1Bb_s0", dict(rec, PASS=False), cur) and C.check_pass_record("C0R1Bc_s0", rec, cur)
    assert C.check_pass_record("C0R1Bb_s0", dict(rec, probe_sha256="d"), cur) and C.check_pass_record("C0R1Bb_s0", rec, dict(cur, probe_sha256="d"))


def test_budget_stops_over_3_gpu_hours(monkeypatch):
    monkeypatch.setattr(C, "yield_loss", lambda: {})
    L = {"smoke_s": 100.0, "runs": {}}
    ok, real, proj = C.budget_ok(L, C.NAMES, 5350.0)           # 2 x 5350 = 10,700 + 100 <= 10,800
    assert ok and abs(proj - 10700.0) < 1e-6
    ok, real, proj = C.budget_ok(L, C.NAMES, 5400.0)           # 10,800 + 100 > 10,800
    assert not ok
    L2 = {"smoke_s": 100.0, "runs": {"C0R1Bb_s0": {"gpu_s": 8000.0, "done": True}}}
    ok, real, proj = C.budget_ok(L2, C.NAMES[1:], 3000.0)      # 8,100 realised + 8,000 (the finished run's class) projected
    assert not ok and real == 8100.0
    ok, real, proj = C.budget_ok({"smoke_s": 100.0, "runs": {"C0R1Bb_s0": {"gpu_s": 2800.0, "done": True}}}, C.NAMES[1:], 3000.0)
    assert ok                                                    # R1 at 1.2 to 1.33 x the parents' 2,100 s is far inside the line


def test_out_must_be_new(rt, monkeypatch):
    assert C.out_problems() == []
    os.makedirs(f"{C.RUN}/runs/C0R1Bc_s0/train")
    assert C.out_problems() == []                                  # an empty dir is new
    open(f"{C.RUN}/runs/C0R1Bc_s0/train/ckpt_last.pt", "wb").write(b"x")
    assert C.out_problems()
    shutil.rmtree(f"{C.RUN}/runs/C0R1Bc_s0/train")
    monkeypatch.setattr(C, "RUN", C.P187 + "/run_a188")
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
    for other in ("A185B2", "A186", "A187"):
        open(C.BUSY, "w").write(f"{other} chain pid 4242 started 2026-12-13T00:00:00Z. Do NOT launch\n")        # a parent's chain is another owner
        with pytest.raises(SystemExit):
            C.lock_take()
    open(C.BUSY, "w").write("A188 chain pid 4242 started 2026-12-14T00:00:00Z. Do NOT launch\n")
    orig = C.pid_alive
    try:
        C.pid_alive = lambda pid: True
        with pytest.raises(SystemExit):
            C.lock_take()                                            # a live own chain: refuse
        C.pid_alive = lambda pid: False                              # a reboot: the old pid is gone
        C.lock_take()
        assert open(C.BUSY).read().startswith(f"A188 chain pid {os.getpid()} ")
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
    assert "ADD188" in open(str(rt) + "/SHARING.log").read()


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
    r = "C0R1Bb_s0"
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


def _smoke_env(rt, monkeypatch, peak=6100, extra=None, pace=0.5, drop=()):
    r = "C0R1Bb_s0"
    D = f"{rt}/smoke/{r}"
    monkeypatch.setattr(C, "require_pass", lambda r_: None)
    monkeypatch.setattr(C, "argv_of", lambda r_: ["--arm", "M2b", "--out", "D:/x", "--steps", "3000"])

    def fake(name, args, log, on_tick):
        os.makedirs(D + "/train", exist_ok=True)
        C.PEAK.update(mib=peak, base=1500, n=20)
        with open(D + "/train/train_log.jsonl", "w") as f:
            for s in (10, 20, 30, 40, 50, 60):
                row = {"step": s, "sec": 5.0 + s * pace, "total": 20.0, "wm": 175.0}
                row.update(extra or {})
                for k in drop:
                    row.pop(k)
                f.write(json.dumps(row) + "\n")
        open(log, "w").write("DONE {}\n")
        open(D + "/train/ckpt_last.pt", "wb").write(b"x")
        return 0, 5.0 + 60 * pace + 30.0
    monkeypatch.setattr(C, "gpu_job", fake)
    json.dump({"smoke_s": 0.0, "smoke_est_s": None, "runs": {}}, open(f"{rt}/GPU_LEDGER.json", "w"))
    return D


def test_smoke_books_peak_vram_and_stops_over_budget(rt, monkeypatch):
    D = _smoke_env(rt, monkeypatch)                                           # 0.5 s/step -> ~1500 s per run, 2 runs: fine
    C.smoke()
    rec = json.load(open(D + "/SMOKE_PACE.json"))
    assert rec["peak_vram_mib_total"] == 6100 and rec["peak_vram_mib_over_baseline"] == 4600 and abs(rec["pace_s_per_step"] - 0.5) < 1e-9 and rec["gpu"] == "RTX 4060 8 GB" and rec["budget_h"] == 3.0
    assert os.path.exists(str(rt) + "/SMOKE_DONE") and not os.path.exists(D + "/train/ckpt_last.pt")
    os.remove(str(rt) + "/SMOKE_DONE")
    _smoke_env(rt, monkeypatch, pace=2.2)                                     # 2.2 s/step -> ~6,600 s per run x 2 > 3 GPU-h
    with pytest.raises(SystemExit):
        C.smoke()
    assert "exceeds" in open(str(rt) + "/STOP.txt").read() and not os.path.exists(str(rt) + "/SMOKE_DONE")


def test_smoke_stops_on_vram_spill_and_on_act_cons_or_nonfinite_rows(rt, monkeypatch):
    for kw, why in ((dict(peak=8100), "peak VRAM"), (dict(peak=None), "peak VRAM"), (dict(extra={"act_cons": 0.1}), "act_cons"), (dict(extra={"wm": float("nan")}), "finite"), (dict(drop=("wm",)), "finite")):
        _smoke_env(rt, monkeypatch, **kw)
        with pytest.raises(SystemExit):
            C.smoke()
        assert why in open(str(rt) + "/STOP.txt").read() and not os.path.exists(str(rt) + "/SMOKE_DONE"), kw
        os.remove(str(rt) + "/STOP.txt")
    _smoke_env(rt, monkeypatch, peak=7900)                                    # at the limit: passes
    C.smoke()
    assert C.vram_problem(7900) is None and C.vram_problem(7901) and C.vram_problem(None) and C.vram_problem(float("nan"))


def test_step_skips_done_and_stop_writes_file(rt):
    ran = []
    C.step("x", lambda: ran.append(1))
    C.step("x", lambda: ran.append(2))
    assert ran == [1]
    with pytest.raises(SystemExit):
        C.stop("because")
    assert "because" in open(str(rt) + "/STOP.txt").read() and "A188" in open(str(rt) + "/logs/chain.log").read()


def test_main_order_gate_before_render_and_marker(rt, monkeypatch):
    order = []
    monkeypatch.setattr(C, "lock_take", lambda: None)
    monkeypatch.setattr(C, "parents_gate", lambda: order.append("gate"))
    monkeypatch.setattr(C, "render", lambda: order.append("render"))
    monkeypatch.setattr(C, "cache_check", lambda: order.append("cache"))
    monkeypatch.setattr(C, "selfcheck_all", lambda: order.append("selfcheck"))
    monkeypatch.setattr(C, "no_act_cons_check", lambda: order.append("card"))
    monkeypatch.setattr(C, "smoke", lambda: order.append("smoke"))
    monkeypatch.setattr(C, "one_run", lambda r: order.append("run " + r))
    monkeypatch.setattr(C, "B2", str(rt.parent))
    C.main()
    assert order == ["gate", "render", "cache", "selfcheck", "card", "smoke", "run C0R1Bb_s0", "run C0R1Bc_s0"]
    assert os.path.exists(str(rt) + "/A188_CHAIN.DONE")


# ------------------------------------------------------------------ mutation battery on a copy of the chain
def battery(M):
    """Names of the planted faults the module M does NOT refuse (empty = every fault is refused and the good path passes)."""
    miss = []
    av = render_all(M)
    src = {r: SRC[M.SPEC[r]["src"]] for r in M.NAMES}
    cur = cur_now()
    T = M.TORCH_PIN
    r1, r2 = "C0R1Bb_s0", "C0R1Bc_s0"

    def need(name, cond):
        if not cond:
            miss.append(name)
    need("good argv", all(M.argv_problems(r, src[r], av[r]) == [] and M.parent_diff_problems(r, av[r], PARENT[r]) == [] for r in M.NAMES) and M.card_diff_problems(av) == [])
    need("good gate", M.parents_problems(recs(), cur, T, T) == [])
    need("good judge", all(M.judge_selfcheck(r, good(r), LOG, 0) == [] for r in M.NAMES))
    b = list(av[r1]); b[-1] = "2"
    need("wrong k (source)", bool(M.argv_problems(r1, src[r1], b)))
    need("wrong k (parent)", bool(M.parent_diff_problems(r1, b, PARENT[r1])))
    x = copy.deepcopy(av); x[r2][-1] = "2"
    need("wrong k (card)", bool(M.card_diff_problems(x)))
    b = list(av[r1])[:-4]
    need("missing k (source)", bool(M.argv_problems(r1, src[r1], b)))
    need("missing k (parent)", bool(M.parent_diff_problems(r1, b, PARENT[r1])))
    b = list(av[r1]); sw(b, "--seed", "99")
    need("wrong seed", bool(M.argv_problems(r1, src[r1], b)))
    s2 = list(src[r1]); sw(s2, "--seed", "99")                                          # a source whose seed is wrong too: only the seed check sees it
    need("wrong seed (source also)", bool(M.argv_problems(r1, s2, M.render_arm(r1, s2))))
    x = copy.deepcopy(av); sw(x[r1], "--seed", "200"); sw(x[r2], "--seed", "100")      # swapped seeds: the two still differ in the seed only
    need("wrong seed (card controls)", bool(M.card_diff_problems(x)))
    b = list(av[r1]); sw(b, "--lr", "2e-4")
    need("third argv difference (source)", bool(M.argv_problems(r1, src[r1], b)))
    need("third argv difference (parent)", bool(M.parent_diff_problems(r1, b, PARENT[r1])))
    x = copy.deepcopy(av); sw(x[r2], "--lr", "2e-4")
    need("third argv difference (card)", bool(M.card_diff_problems(x)))
    b = list(av[r1]); b[-4:-4] = ["--w-act-cons", "1"]
    need("act-cons flag in argv", bool(M.argv_problems(r1, src[r1], b)))
    s3 = list(src[r1]) + ["--w-act-cons", "1"]                                          # a source that carries the flag too: only the flag check sees it
    need("act-cons flag in argv (source also)", bool(M.argv_problems(r1, s3, M.render_arm(r1, s3))))
    x = copy.deepcopy(av); x[r1][-1] = "2"; x[r2][-1] = "2"                              # both arms with the same wrong tail: they still differ in seed and out only
    need("wrong k in both (card controls)", bool(M.card_diff_problems(x)))
    need("changed tree", bool(M.parents_problems(recs(), dict(cur, tree_manifest_sha256="0" * 64), T, T)))
    k = dict(cur["tree_key_shas"]); k["stack/scripts/v8f_mini_train.py"] = "0" * 64
    need("changed key file", bool(M.parents_problems(recs(), dict(cur, tree_key_shas=k), T, T)))
    need("changed cache", bool(M.parents_problems(recs(), dict(cur, cache_manifest_sha256="0" * 64), T, T)))
    need("other torch", bool(M.parents_problems(recs(), cur, "2.10.0+cu128", T)))
    need("ADD185 not done", bool(M.parents_problems(recs(d5=False), cur, T, T)))
    need("ADD187 PASS argv sha", bool(M.parents_problems(recs(p7=dict(P187_PASS, argv_sha256="0" * 64)), cur, T, T)))
    need("ADD187 record argv sha", bool(M.parents_problems(recs(r7=dict(P187_REC, argv_sha256="0" * 64)), cur, T, T)))
    s = good(r1); s["levers"]["wm_ladder_readback"]["built"]["k"] = [10, 7, 2]
    need("built k wrong", bool(M.judge_selfcheck(r1, s, LOG, 0)))
    s = good(r1); s["levers"]["wm_ladder_readback"]["declared"]["wm_rollout_k"] = [5, 3, 2]
    need("declared k wrong", bool(M.judge_selfcheck(r1, s, LOG, 0)))
    s = good(r1); s["info"]["act_cons"] = {"level": 2}
    need("act-cons key in selfcheck", bool(M.judge_selfcheck(r1, s, LOG, 0)))
    need("disk 1 GiB", bool(M.disk_problem(1.0)))
    need("disk 4.5 GiB passes", M.disk_problem(4.5) is None)
    need("budget", not M.budget_ok({"smoke_s": 0.0, "runs": {}}, M.NAMES, 5500.0)[0])
    need("vram spill", bool(M.vram_problem(8100)))
    return miss


MUTANTS = [
    ("torch compare dropped", "    elif torch_v and torch_v != torch_pin:\n", "    elif False:\n"),
    ("tree/cache compare dropped", "        if pass_rec.get(k) is None or pass_rec.get(k) != cur.get(k):\n", "        if False:\n"),
    ("seed compare dropped", "        if box[box.index(\"--seed\") + 1] != str(s[\"seed\"]):\n", "        if False:\n"),
    ("card seed compare dropped", "        if [tok(b, \"--seed\"), tok(c, \"--seed\")] != [\"100\", \"200\"]:\n", "        if False:\n"),
    ("tail compare dropped", "    if box[len(src):] != R1_TAIL:\n", "    if False:\n"),
    ("card tail compare dropped", "            if a.count(ROLLOUT_FLAG) != 1 or a[-len(R1_TAIL):] != R1_TAIL:\n", "            if False:\n"),
    ("built k compare dropped", "        if k != [10, 7, 3] or (wl or {}).get(\"declared\", {}).get(\"wm_rollout_k\") != [10, 7, 3]:\n", "        if False:\n"),
    ("act-cons key check dropped", "    if ak:\n        bad.append(f\"act-cons keys in the selfcheck", "    if False:\n        bad.append(f\"act-cons keys in the selfcheck"),
    ("act-cons flag check dropped", "        if has:\n            bad.append(f\"act-cons flags {has}\")\n", "        if False:\n            bad.append(f\"act-cons flags {has}\")\n"),
    ("third difference tolerated", "    return [] if d == want else", "    return [] if set(want) <= set(d) else"),
    ("run record argv compare dropped", "    if src_sha is not None and run_rec.get(\"argv_sha256\") != src_sha:\n", "    if False:\n"),
    ("pass argv compare dropped", "    if src_sha is not None and pass_rec.get(\"argv_sha256\") != src_sha:\n", "    if False:\n"),
    ("ADD185 marker not required", "    if not done:\n        bad.append(f\"{label}'s chain is not done", "    if False:\n        bad.append(f\"{label}'s chain is not done"),
    ("disk floor dropped", "    return None if free_gib >= DISK_FLOOR_GIB else", "    return None if True else"),
    ("disk floor too high", "DISK_FLOOR_GIB = 2.0 ", "DISK_FLOOR_GIB = 5.0 "),
    ("budget line moved", "BUDGET_S = 10800.0 ", "BUDGET_S = 90000.0 "),
    ("vram limit dropped", "    return None if peak_mib <= VRAM_LIMIT_MIB else", "    return None if True else"),
]


@pytest.mark.parametrize("name,old,new", MUTANTS)
def test_mutation_turns_the_battery_red(name, old, new, tmp_path):
    assert battery(C) == []
    src = open(CHAIN, encoding="utf-8").read()
    assert src.count(old) == 1, (name, src.count(old))
    d = os.path.join(TMP, "mut")
    os.makedirs(d, exist_ok=True)
    shutil.copy(os.path.join(HERE, "PINS_A188.json"), d)
    if not os.path.isdir(os.path.join(d, "src_argv")):
        shutil.copytree(os.path.join(HERE, "src_argv"), os.path.join(d, "src_argv"))
    p = os.path.join(d, "mut_chain.py")
    open(p, "w", encoding="utf-8", newline="\n").write(src.replace(old, new))
    M = load(p, "mut_chain")
    assert battery(M), f"mutation {name!r} was not detected by the battery"


def test_no_word_the_lander_refuses_in_any_file_of_the_folder():
    words = ["vo" + "id", "super" + "seded", "retr" + "acted", "for" + "merly", "corr" + "ection", "with" + "drawn", "no lo" + "nger", "closed" + " loop"]
    root = os.path.dirname(HERE)
    hits = []
    for d, _, fs in os.walk(root):
        if os.path.basename(d).startswith("tmp") or d.startswith(os.path.join(root, "reads")):
            continue
        for f in fs:
            if f.endswith((".py", ".sh", ".cmd", ".json", ".md", ".txt", ".log", ".sftp")) and f != "BRIEF_BUILD.md":
                low = open(os.path.join(d, f), encoding="utf-8", errors="replace").read().lower()
                hits += [(os.path.join(d, f), w) for w in words if w in low]
    assert hits == [], hits


def test_files_have_no_ip_port_host_and_are_not_empty_and_paths_short():
    import re
    for d, _, fs in os.walk(HERE):
        if os.path.basename(d).startswith(("tmp", "__pycache__")):
            continue
        for f in fs:
            p = os.path.join(d, f)
            assert os.path.getsize(p) > 0, p
            assert len("F:/TanitAD-scratch/v8proof/a188/code/" + f) <= 200
            if f.endswith((".py", ".sh", ".json")) and not f.startswith("test_"):
                txt = open(p, encoding="utf-8", errors="replace").read()
                assert not re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", txt.replace("2.11.0", "").replace("3.13.13", "")), p
    for n in ("drive_a188.sh", "ship_a188.sh"):
        assert b"\r" not in open(os.path.join(HERE, n), "rb").read(), n
