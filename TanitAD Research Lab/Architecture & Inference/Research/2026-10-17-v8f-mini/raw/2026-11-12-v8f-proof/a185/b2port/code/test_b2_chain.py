"""Logic of b2_a185_chain.py on the dev box (no GPU, no box 2): the five argv equal the pod argv except paths; W refusals; card argv-diff controls; selfcheck judge (good + broken records); PASS binding;
budget stop at 10 GPU-h; the box-2 busy lock (another owner refuses, a dead own chain is taken over); attempt booking; reboot resume (ledger seconds survive an aborted attempt); smoke records peak VRAM."""
import copy, importlib.util, json, math, os, sys
import pytest
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("b2_a185_chain", os.path.join(HERE, "b2_a185_chain.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
SRC = {k: json.load(open(os.path.join(HERE, "src_argv", f"{k}.argv.json")))["argv"] for k in ("C0R0_s0", "C0R0b_s0", "V2T_s0", "V2D_s0", "V2Db_s0")}
U2SHA = "03c9abe3ead900fe99713d458bebd68091f2f6bc5718bd123b1616f86b3d4f5b"


def render_all():
    return {r: C.render_arm(r, SRC[C.SPEC[r]["src"]]) for r in C.NAMES}


# ------------------------------------------------------------------ spec + render
def test_spec_and_paths():
    assert C.NAMES == ["C0R0B_s0", "V2DB_s0", "C0R0Bb_s0", "V2DBb_s0", "V2TB_s0"] and C.SMOKE_RUN == "V2DB_s0"
    assert [C.SPEC[r]["seed"] for r in C.NAMES] == [0, 0, 100, 100, 0] and [C.SPEC[r]["c1"] for r in C.NAMES] == [False, True, False, True, True]
    assert all(C.SPEC[r]["base"] == 0 and not C.SPEC[r]["r1"] for r in C.NAMES)
    assert C.BUDGET_S == 36000.0 and C.BUDGET_H == 10.0
    assert C.BUSY == "D:/tanitad/rhacc10k/BOX2_BUSY.txt" and C.TREE == "D:/tanitad/a185b2/tree_a184" and C.CACHE_MANIFEST == "D:/tanitad/cache_union/train/manifest.jsonl"
    assert not hasattr(C, "LOCK") and not hasattr(C, "PRIO")
    src = open(os.path.join(HERE, "b2_a185_chain.py")).read()
    for tok in ("fcntl", "PRIORITY_refcv9", "preexec_fn", "os.nice"):
        assert tok not in src.replace("No pod lock, no PRIORITY file", ""), tok
    assert 'PYTHONPATH=";".join' in src and 'CUDA_VISIBLE_DEVICES"] = "-1"' in src


def test_source_argv_shas_and_pod_identity():
    for k, a in SRC.items():
        assert C.argv_sha(a) == C.SRC_ARGV_SHA[k], k
    assert C.argv_sha(SRC["V2D_s0"]).startswith("07f2250b") and C.argv_sha(SRC["V2Db_s0"]).startswith("5e110c4e")     # ADD185's own dry render


def test_render_is_paths_only_and_card_controls_hold():
    av = render_all()
    for r in C.NAMES:
        pod = SRC[C.SPEC[r]["src"]]
        assert C.argv_problems(r, pod, av[r]) == [], (r, C.argv_problems(r, pod, av[r]))
        assert all(not t.startswith(C.POD) for t in av[r])
        d = C.token_diff(pod, av[r])
        assert d and all(a.startswith(C.POD) and b.startswith("D:/tanitad/") for _, a, b in d), d
        assert av[r][av[r].index("--out") + 1] == f"{C.RUN}/runs/{r}/train"
    assert C.card_diff_problems(av) == []
    assert av["V2DB_s0"][av["V2DB_s0"].index("--w-act-cons") + 1] == "1.44987e-05" and av["V2TB_s0"][av["V2TB_s0"].index("--w-act-cons") + 1] == "4.8329e-06"
    assert "--act-cons-probe" not in av["C0R0B_s0"] and av["C0R0Bb_s0"][av["C0R0Bb_s0"].index("--seed") + 1] == "100"


def test_non_path_difference_refused():
    av = render_all()
    pod = SRC["V2D_s0"]
    for mut in (lambda a: a.__setitem__(a.index("--batch") + 1, "32"), lambda a: a.__setitem__(a.index("--lr") + 1, "2e-4"), lambda a: a.__setitem__(a.index("--device") + 1, "cpu"),
                lambda a: a.append("--extra"), lambda a: a.__setitem__(a.index("--w-acc") + 1, "1")):
        b = list(av["V2DB_s0"]); mut(b)
        assert C.argv_problems("V2DB_s0", pod, b), "a non-path change must be refused"
    # a pod path that survives
    b = list(av["V2DB_s0"]); b[b.index("--p10") + 1] = pod[pod.index("--p10") + 1]
    assert any("still a pod path" in x or "not a path" in x for x in C.argv_problems("V2DB_s0", pod, b))
    with pytest.raises(ValueError):
        C.map_tok(C.POD + "/elsewhere/x.pt")
    # a path under a non-path flag is refused
    b = list(av["V2DB_s0"]); b[b.index("--batch") + 1] = "D:/tanitad/x"
    assert C.argv_problems("V2DB_s0", pod, b)


def test_card_controls_refuse_swapped_or_extra():
    av = render_all()
    for f in (lambda a: a["V2DBb_s0"].__setitem__(a["V2DBb_s0"].index("--lr") + 1, "2e-4"), lambda a: a["V2DBb_s0"].__setitem__(a["V2DBb_s0"].index("--seed") + 1, "7"),
              lambda a: a["V2TB_s0"].__setitem__(a["V2TB_s0"].index("--w-act-cons") + 1, "9e-06"), lambda a: a["C0R0Bb_s0"].append("--x"),
              lambda a: a["V2DB_s0"].__setitem__(a["V2DB_s0"].index("--act-cons-level") + 1, "1"), lambda a: a["V2TB_s0"].__setitem__(a["V2TB_s0"].index("--act-cons-target") + 1, "scalar"),
              lambda a: a["V2DB_s0"].__setitem__(a["V2DB_s0"].index("--seed") + 1, "100")):
        x = copy.deepcopy(av); f(x)
        assert C.card_diff_problems(x), "a broken card control must refuse"
    x = copy.deepcopy(av); del x["V2TB_s0"]
    assert C.card_diff_problems(x)


# ------------------------------------------------------------------ W
def test_w_refuses_anything_but_the_card_values():
    ok = dict(C.WSTR)
    assert C.w_problems(ok, "x3_of_add184", "4.8329e-06", 3) == []
    for w in (dict(ok, V2DB_s0="@@FILL"), dict(ok, V2DBb_s0="1.44987e-5"), dict(ok, V2DB_s0="1.4e-05", V2DBb_s0="1.4e-05"), dict(ok, V2DB_s0="4.8329e-06", V2DBb_s0="4.8329e-06"),
              dict(ok, V2TB_s0="1.44987e-05"), dict(ok, V2TB_s0="5.55723e-06"), {k: v for k, v in ok.items() if k != "V2TB_s0"}, dict(ok, C0R0B_s0="0"), dict(ok, V2DB_s0="1.449870e-05", V2DBb_s0="1.449870e-05")):
        assert C.w_problems(w, "x3_of_add184", "4.8329e-06", 3), w
    assert C.w_problems(ok, "rho", "4.8329e-06", 3) and C.w_problems(ok, "x3_of_add184", "5.55723e-06", 3) and C.w_problems(ok, "x3_of_add184", "4.8329e-06", 2) and C.w_problems(ok, "x3_of_add184", "4.8329e-06", True)
    assert C.w_problems_now() == []


def test_dry_mode_and_refusals(tmp_path, monkeypatch, capsys):
    assert C.dry_render(str(tmp_path / "d")) == 0
    rec = json.load(open(tmp_path / "d" / "RENDER_B2PORT.json"))
    assert set(rec) == set(C.NAMES) and all(len(v["argv_sha256"]) == 64 for v in rec.values())
    monkeypatch.setitem(C.WSTR, "V2TB_s0", "@@FILL")
    assert C.dry_render(str(tmp_path / "d2")) == 1 and not os.path.exists(tmp_path / "d2")
    monkeypatch.setitem(C.WSTR, "V2TB_s0", "4.8329e-06")
    monkeypatch.setitem(C.SRC_ARGV_SHA, "C0R0_s0", "0" * 64)
    assert C.dry_render(str(tmp_path / "d3")) == 1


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
        m(r, lambda s: s["live"].update(pass_=False) or s["live"].__setitem__("pass", False), "G-LIVE")
        m(r, lambda s: s["levers"].__setitem__("wm_ladder_readback", {"built": {"k": [10, 7, 3]}}), "R1 on an R0 arm")
    for r in ("V2DB_s0", "V2DBb_s0", "V2TB_s0"):
        m(r, lambda s: s["act_cons_probe"].update(n_valid=0.0), "n_valid 0")
        m(r, lambda s: s["act_cons_probe"].update(grad_norm_macro_L2=0.0), "zero macro gradient")
        m(r, lambda s: s["act_cons_probe"].update(grad_abs_sum_elsewhere=1e-9), "gradient elsewhere")
        m(r, lambda s: s["levers"].update(w_act_cons=1.66717e-04), "wrong W")
        m(r, lambda s: s["levers"].update(act_cons_probe_sha256="0" * 64), "probe sha")
        m(r, lambda s: s["act_cons"].update(target="scalar"), "scalar built")
        m(r, lambda s: s["act_cons"].update(beta_norm=0.5), "beta_norm")
        m(r, lambda s: s["act_cons_probe"].update(par=None), "par missing")
        m(r, lambda s: s["act_cons_probe"].update(perp=0.0), "perp zero")
        m(r, lambda s: s["levers"].update(act_cons_target="scalar"), "levers target")
    m("V2TB_s0", lambda s: s["levers"].update(w_act_cons=1.44987e-05), "V2TB with the V2DB W")
    m("V2DB_s0", lambda s: s["levers"].update(w_act_cons=4.8329e-06), "V2DB with the V2TB W")
    for r in ("C0R0B_s0", "C0R0Bb_s0"):
        m(r, lambda s: s.__setitem__("act_cons_probe", {"pass": True}), "act-cons keys on a C0 arm")
        m(r, lambda s: s["levers"].update(w_act_cons=1e-5), "w_act_cons on a C0 arm")
    assert len(cases) > 50
    for r, sc, why in cases:
        assert C.judge_selfcheck(r, sc, LOG, 0), (r, why)
    assert C.judge_selfcheck("V2DB_s0", good("V2DB_s0"), "no pass line", 0) and C.judge_selfcheck("V2DB_s0", good("V2DB_s0"), LOG, 1)


def test_w_equal_control():
    assert C.w_equal_bad(1.44987e-05, 1.44987e-05) is None
    assert C.w_equal_bad(1.44987e-05, 1.4e-05) and C.w_equal_bad(float("nan"), 1.0) and C.w_equal_bad(0.0, 0.0)


# ------------------------------------------------------------------ binding, budget
def test_pass_record_binding():
    cur = {"argv_sha256": "a", "tree_manifest_sha256": "b", "tree_key_shas": {"k": "1"}, "cache_manifest_sha256": "c", "probe_sha256": "d"}
    rec = dict(cur, PASS=True, run="V2DB_s0")
    assert C.check_pass_record("V2DB_s0", rec, cur) == []
    for k in cur:
        assert C.check_pass_record("V2DB_s0", dict(rec, **{k: "x"}), cur), k
    assert C.check_pass_record("V2DB_s0", dict(rec, PASS=False), cur) and C.check_pass_record("V2TB_s0", rec, cur)
    c0 = dict(cur, probe_sha256=None)
    assert C.check_pass_record("C0R0B_s0", dict(c0, PASS=True, run="C0R0B_s0"), c0) == [] and C.check_pass_record("C0R0B_s0", dict(rec, run="C0R0B_s0"), cur)


def test_budget_stops_over_10_gpu_hours(monkeypatch):
    monkeypatch.setattr(C, "yield_loss", lambda: {})
    L = {"smoke_s": 100.0, "runs": {}}
    ok, real, proj = C.budget_ok(L, C.NAMES, 7000.0)           # 5 x 7000 s = 35,000 s + 100 <= 36,000
    assert ok and abs(proj - 35000.0) < 1e-6
    ok, real, proj = C.budget_ok(L, C.NAMES, 7300.0)           # 36,500 + 100 > 36,000
    assert not ok
    L2 = {"smoke_s": 100.0, "runs": {"C0R0B_s0": {"gpu_s": 5000.0, "done": True}, "V2DB_s0": {"gpu_s": 20000.0, "done": False}}}
    ok, real, proj = C.budget_ok(L2, C.NAMES[1:], 7000.0)       # realised 25,100; V2DB has 20,000 of 7,000: floor 0; 3 other runs 21,000 -> over
    assert not ok and real == 25100.0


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


def test_busy_lock_other_owner_refuses_and_dead_own_chain_is_taken_over(rt, tmp_path, capsys):
    os.makedirs(os.path.dirname(C.BUSY))
    open(C.BUSY, "w").write("card ADD183 queue started. Do NOT launch box 2 jobs while this file exists.\n")
    with pytest.raises(SystemExit) as e:
        C.lock_take()
    assert e.value.code == 4 and open(C.BUSY).read().startswith("card ADD183") and not os.path.exists(str(rt) + "/STOP.txt")
    open(C.BUSY, "w").write("A185B2 chain pid 4242 started 2026-12-13T00:00:00Z. Do NOT launch\n")
    C.pid_alive_orig = C.pid_alive
    C.pid_alive = lambda pid: True
    with pytest.raises(SystemExit):
        C.lock_take()                                            # a live own chain: refuse
    C.pid_alive = lambda pid: False                              # a reboot: the old pid is gone
    C.lock_take()
    assert open(C.BUSY).read().startswith(f"A185B2 chain pid {os.getpid()} ")
    C.lock_release()
    assert not os.path.exists(C.BUSY)
    C.lock_take()                                                # free: plain create
    assert os.path.exists(C.BUSY)
    C.lock_release()
    C.pid_alive = C.pid_alive_orig


def test_attempt_booking_and_gpu_job_abort(rt, tmp_path, monkeypatch):
    tree = tmp_path / "tree"
    (tree / "stack" / "scripts").mkdir(parents=True)
    monkeypatch.setattr(C, "TREE", str(tree))
    monkeypatch.setattr(C, "gpu_mem_used_mib", lambda: 1500)
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    calls = []
    rc, used = C.gpu_job("t ok", [sys.executable, "-c", "print('DONE {')"], str(tmp_path / "ok.log"), lambda el: calls.append(el) or None)
    assert rc == 0 and "DONE {" in open(tmp_path / "ok.log").read()
    rc, used = C.gpu_job("t abort", [sys.executable, "-c", "import time; time.sleep(30)"], str(tmp_path / "ab.log"), lambda el: "budget")
    assert isinstance(rc, str) and rc.startswith("ABORT:budget")
    rows = [json.loads(x) for x in open(str(rt) + "/ATTEMPTS.jsonl")]
    assert [r["unit"] for r in rows] == ["t ok", "t abort"] and rows[1]["note"] == "budget" and all(r["sec"] >= 0 for r in rows) and rows[0]["peak_mem_used_mib"] is not None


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
    r = "V2DB_s0"
    D = _fake_run_env(rt, monkeypatch, r)
    json.dump({"smoke_s": 50.0, "smoke_est_s": 1000.0, "runs": {}}, open(f"{rt}/GPU_LEDGER.json", "w"))
    state = {"n": 0}

    def fake(name, args, log, on_tick):
        state["n"] += 1
        open(log, "a").close()
        on_tick(600.0)                                            # the 10 s tick writes the running total
        if state["n"] == 1:
            raise SystemExit(99)                                  # the process is killed by a reboot: nothing after the tick runs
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
    C.one_run(r)                                                  # the restart: prev 600 + 400
    L = json.load(open(f"{rt}/GPU_LEDGER.json"))
    assert abs(L["runs"][r]["gpu_s"] - 1000.0) < 1e-6 and L["runs"][r]["done"]
    assert json.load(open(D + "/RUN_RECORD.json"))["gpu"] == "RTX 4060 8 GB (box 2)"


def test_smoke_books_peak_vram_and_stops_over_budget(rt, monkeypatch):
    r = "V2DB_s0"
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
    monkeypatch.setattr(C, "gpu_job", fake_factory(1.0))                     # 1 s/step -> 3000 s per run, 5 runs = 15,000 s: fine
    C.smoke()
    rec = json.load(open(D + "/SMOKE_PACE.json"))
    assert rec["peak_vram_mib_total"] == 6100 and rec["peak_vram_mib_over_baseline"] == 4600 and abs(rec["pace_s_per_step"] - 1.0) < 1e-9 and rec["gpu"] == "RTX 4060 8 GB"
    assert os.path.exists(str(rt) + "/SMOKE_DONE") and not os.path.exists(D + "/train/ckpt_last.pt")
    os.remove(str(rt) + "/SMOKE_DONE")
    json.dump({"smoke_s": 0.0, "smoke_est_s": None, "runs": {}}, open(f"{rt}/GPU_LEDGER.json", "w"))
    monkeypatch.setattr(C, "gpu_job", fake_factory(3.0))                     # 3 s/step -> 9,000+ s per run x 5 > 10 GPU-h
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
    assert "because" in open(str(rt) + "/STOP.txt").read()
