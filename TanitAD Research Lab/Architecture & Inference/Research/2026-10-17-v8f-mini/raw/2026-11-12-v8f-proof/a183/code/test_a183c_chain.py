"""test_a183c_chain.py -- pure logic of a183c_chain.py: render (r4 token diffs), order, budget / projection, the selfcheck judge (r1 / r3 / K-B2 lineage), the artifact check, the PASS binding.
Fixtures: the pod's 4 ADD176 arm argv and INT_s0's real selfcheck.json (code/fixtures, read-only copies). No pod, no GPU."""
import copy, json, os, sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import a183c_chain as C  # noqa: E402

FX = HERE / "fixtures"
OUT, SRC = C.render_all(str(FX))
P1SHA = "ab" * 32


# ------------------------------------------------------------------ order / names
def test_order_and_units():
    assert C.RNAMES == ["INTW_s0", "CTLrW_s0", "INTW_s1", "CTLrW_s1"]
    assert C.UNITS == ["INTW_s0_p1", "INTW_s0_p2", "CTLrW_s0_p1", "CTLrW_s0_p2", "INTW_s1_p1", "INTW_s1_p2", "CTLrW_s1_p1", "CTLrW_s1_p2"]
    assert [C.SPEC[u]["phase"] for u in C.UNITS] == ["p1", "p2"] * 4
    assert C.SPEC["CTLrW_s1_p2"]["src_arm"] == "CTLr" and C.SPEC["CTLrW_s1_p2"]["base"] == 1 and C.SPEC["INTW_s0_p1"]["src_arm"] == "INT"
    assert C.SMOKE_RUN == "INTW_s0" and C.BUDGET_S == 6500.0


# ------------------------------------------------------------------ render, r4
def test_render_all_8_units_and_token_diffs_exact():
    assert set(OUT) == set(C.UNITS) and len(OUT) == 8
    for r in C.RNAMES:
        s = SRC[r]
        p1, p2 = OUT[f"{r}_p1"], OUT[f"{r}_p2"]
        d1 = {a: (x, y) for _, x, y in [(i, x, y) for i, x, y in C.token_diff(s, p1[:len(s)])] for a in [x]}
        # phase 2: only --init-ckpt and --out differ, same length
        d2 = C.token_diff(s, p2)
        assert len(p2) == len(s) and len(d2) == 2
        assert s[d2[0][0] - 1] == "--out" and s[d2[1][0] - 1] == "--init-ckpt" or {s[i - 1] for i, _, _ in d2} == {"--out", "--init-ckpt"}
        assert p2[p2.index("--init-ckpt") + 1] == f"/workspace/v8proof/run_a183/runs/{r}/p1/ckpt_last.pt"
        assert p2[p2.index("--out") + 1] == f"/workspace/v8proof/run_a183/runs/{r}/p2"
        # phase 1: steps / lr / warmup / out differ, + exactly the 2 appended tokens
        t1 = C.token_diff(s, p1[:len(s)])
        assert {s[i - 1] for i, _, _ in t1} == {"--steps", "--lr", "--warmup", "--out"} and len(t1) == 4
        assert p1[len(s):] == ["--train-only", "adapter"] and len(p1) == len(s) + 2
        assert p1[p1.index("--steps") + 1] == "500" and p1[p1.index("--lr") + 1] == "3e-4" and p1[p1.index("--warmup") + 1] == "50"
        assert p1[p1.index("--init-ckpt") + 1] == s[s.index("--init-ckpt") + 1] == f"/workspace/v8proof/rh/RH_s{C.RSPEC[r]['base']}/ckpt_last.pt"   # phase 1 starts at RH_s<b>
        assert p2[p2.index("--steps") + 1] == "3000" and p2[p2.index("--lr") + 1] == "1e-4" and p2[p2.index("--warmup") + 1] == "100"
        assert "--train-only" not in p2


def test_arm_sources_and_caches_and_seeds():
    for r in C.RNAMES:
        s = SRC[r]
        want = "cache_int" if C.RSPEC[r]["src_arm"] == "INT" else "cache_ctlr"
        assert s[s.index("--cache-dir") + 1].endswith("/" + want)
        assert s[s.index("--seed") + 1] == str(C.RSPEC[r]["seed"])
    # INTW and CTLrW of one base differ ONLY in --cache-dir and --out (the card's primary pair moves the encoder alone)
    for b in (0, 1):
        a, c = SRC[f"INTW_s{b}"], SRC[f"CTLrW_s{b}"]
        dd = {a[i - 1] for i, _, _ in C.token_diff(a, c)}
        assert dd == {"--cache-dir", "--out"}


def test_render_refuses_a_wrong_source(tmp_path):
    for f in FX.glob("*.argv.json"):
        (tmp_path / f.name).write_text(f.read_text())
    d = json.loads((tmp_path / "INT_s0.argv.json").read_text())
    d["argv"][d["argv"].index("--steps") + 1] = "2999"
    (tmp_path / "INT_s0.argv.json").write_text(json.dumps(d))
    with pytest.raises(AssertionError):
        C.render_all(str(tmp_path))


def test_allowed_diff_catches_a_changed_token_or_a_missing_append():
    s = SRC["INTW_s0"]
    p2 = list(OUT["INTW_s0_p2"])
    assert C.allowed_diff("INTW_s0_p2", s, p2) == []
    bad = list(p2)
    bad[bad.index("--lr") + 1] = "3e-4"
    assert C.allowed_diff("INTW_s0_p2", s, bad)
    p1 = list(OUT["INTW_s0_p1"])
    assert C.allowed_diff("INTW_s0_p1", s, p1) == []
    assert C.allowed_diff("INTW_s0_p1", s, p1[:-2])
    bad1 = list(p1)
    bad1[bad1.index("--w-acc") + 1] = "1.0"
    assert C.allowed_diff("INTW_s0_p1", s, bad1)
    assert C.allowed_diff("INTW_s0_p1", s, p1 + ["--x"])


def test_dry_mode_writes_8_argv_and_a_record(tmp_path):
    rec = C.dry(str(tmp_path), str(FX))
    assert sorted(f.name for f in tmp_path.glob("*.argv.json")) == sorted(f"{u}.argv.json" for u in C.UNITS) and (tmp_path / "RENDER_A183.json").is_file()
    for u in C.UNITS:
        a = json.loads((tmp_path / f"{u}.argv.json").read_text())["argv"]
        assert C.argv_sha(a) == rec["units"][u]["argv_sha256"]
        assert a == OUT[u]
    assert rec["units"]["INTW_s0_p1"]["appended"] == ["--train-only", "adapter"] and rec["units"]["INTW_s0_p2"]["appended"] == []


# ------------------------------------------------------------------ budget
def test_budget_constant_and_projection():
    est = {"p1": 180.0, "p2": 900.0}
    ok, real, proj = C.budget_ok({"smoke_s": 300.0, "runs": {}}, C.UNITS, est)
    assert ok and real == 300.0 and proj == 4 * (180 + 900) and real + proj == 4620.0
    # est that busts the 6,500 GPU-s line (AM1)
    ok, real, proj = C.budget_ok({"smoke_s": 300.0, "runs": {}}, C.UNITS, {"p1": 200.0, "p2": 1400.0})
    assert not ok and real + proj == 300 + 4 * 1600
    # a completed unit re-prices its phase
    L = {"smoke_s": 300.0, "runs": {"INTW_s0_p1": {"gpu_s": 150.0, "done": True}, "INTW_s0_p2": {"gpu_s": 1000.0, "done": True}}}
    ok, real, proj = C.budget_ok(L, C.UNITS, est)
    assert real == 1450.0 and proj == 3 * (150 + 1000) and ok is True        # 1450 + 3450 = 4900
    # a unit in progress counts its remainder only
    L2 = {"smoke_s": 0.0, "runs": {"CTLrW_s0_p2": {"gpu_s": 600.0, "done": False}}}
    assert C.project(L2, ["CTLrW_s0_p2"], est) == 300.0
    # realised alone over the line stops
    ok, real, proj = C.budget_ok({"smoke_s": 100.0, "runs": {"INTW_s0_p2": {"gpu_s": 6500.0, "done": False}}}, ["INTW_s0_p2"], est)
    assert not ok


# ------------------------------------------------------------------ judge (r1 / r3 / lineage)
BASE = json.loads((FX / "INT_s0.selfcheck.json").read_text())
INT_S0 = SRC["INTW_s0"]


def mk_p1():
    sc = copy.deepcopy(BASE)
    sc["steps_total"] = 500
    sc["levers"]["lr_schedule"] = {"lr": 3e-4, "warmup": 50, "total": 500}
    sc["levers"]["train_only"] = {"prefix": "adapter", "n_trainable_tensors": 4, "n_trainable_params": 275712, "trainable": list(C.ADAPTER), "n_frozen_tensors": 270, "n_params_total": 7214495,
                                  "optimiser_holds_exactly_trainable": True, "earlier_probes_run_thawed": True}
    sc["levers"]["n_params_trainable"] = 275712
    sc["train_only_probe"] = {"pass": True, "trainable_equals_want": True, "n_trainable": 4, "n_want": 4, "n_other": 272, "adapter_like_grad_zero_or_none": [], "n_other_with_grad": 0, "other_with_grad": [],
                              "other_weights_changed": [], "n_other_weights_changed": 0, "trainable_not_moved": [], "control_nontrainable_grad_sum": 0.0, "grad_abs_sum_trainable": 12.5}
    return sc


def mk_p2():
    sc = copy.deepcopy(BASE)
    b = C.BASE_SHA["0"]
    sc["info"]["init_ckpt"] = {**sc["info"]["init_ckpt"], "sha256": P1SHA, "source_train_only": "adapter", "source_init_sha256": b}
    sc["info"]["dagger"]["kb2"] = {"ckpt_sha256": b, "via_train_only_parent": True, "parent_sha256": b, "train_only_prefix": "adapter", "init_ckpt_sha256": P1SHA}
    return sc


def j(u, sc, argv, sha, rc=0, log="SELFCHECK PASS {}"):
    return C.judge_selfcheck(u, sc, log, rc, argv, sha)


def test_judge_passes_the_good_records():
    assert j("INTW_s0_p1", mk_p1(), OUT["INTW_s0_p1"], C.BASE_SHA["0"]) == []
    assert j("INTW_s0_p2", mk_p2(), OUT["INTW_s0_p2"], P1SHA) == []


@pytest.mark.parametrize("mut", [
    lambda s: s["train_only_probe"].update(pass_=1) or s["train_only_probe"].update({"pass": False}),               # r1 probe failed
    lambda s: s["train_only_probe"].update({"n_other_with_grad": 3}),                                              # a frozen param got a gradient
    lambda s: s["train_only_probe"].update({"adapter_like_grad_zero_or_none": ["adapter.0.bias"]}),                # a dead adapter tensor
    lambda s: s["train_only_probe"].update({"n_other_weights_changed": 1}),                                       # a frozen weight moved
    lambda s: s["train_only_probe"].update({"control_nontrainable_grad_sum": 1e-9}),                              # the exact-zero control is not zero
    lambda s: s["train_only_probe"].update({"n_trainable": 6, "n_want": 6}),
    lambda s: s["levers"]["train_only"].update({"trainable": list(C.ADAPTER) + ["pos"]}),
    lambda s: s["levers"].pop("train_only"),
    lambda s: s.pop("train_only_probe"),
    lambda s: s["levers"].update({"n_params_trainable": 7214495}),                                                 # the whole model trains (the flag did nothing)
    lambda s: s.update({"steps_total": 3000}),
    lambda s: s["levers"]["lr_schedule"].update({"lr": 1e-4}),
    lambda s: s["levers"]["lr_schedule"].update({"warmup": 100}),
    lambda s: s["info"]["init_ckpt"].update({"n_mismatch_after_load": 1}),
    lambda s: s["info"]["init_ckpt"].update({"sha256": "00" * 32}),
    lambda s: s["live"].update({"pass": False}),
    lambda s: s["live"].update({"control_prior_grad_sum": 1e-6}),
    lambda s: s["levers"].update({"dagger_p": 0.0}),
    lambda s: s["levers"].update({"w_acc": 1.0}),
    lambda s: s["info"]["dagger"]["kb2"].update({"via_train_only_parent": True}),
])
def test_judge_refuses_each_r1_arm(mut):
    sc = mk_p1()
    mut(sc)
    assert j("INTW_s0_p1", sc, OUT["INTW_s0_p1"], C.BASE_SHA["0"]), "the judge must go RED"


@pytest.mark.parametrize("mut", [
    lambda s: s["info"]["init_ckpt"].update({"sha256": "00" * 32}),                                                # r3: step 0 is not phase 1's checkpoint
    lambda s: s["info"]["init_ckpt"].update({"n_mismatch_after_load": 2}),
    lambda s: s["info"]["init_ckpt"].update({"applied": False, "skipped": "resume"}),
    lambda s: s["info"]["dagger"]["kb2"].pop("via_train_only_parent"),                                            # K-B2 read without the lineage hop
    lambda s: s["info"]["dagger"]["kb2"].update({"parent_sha256": "11" * 32}),
    lambda s: s["info"]["init_ckpt"].update({"source_train_only": None}),
    lambda s: s["info"]["init_ckpt"].update({"source_init_sha256": "22" * 32}),
    lambda s: s.update({"train_only_probe": {"pass": True}}),                                                     # phase 2 trains everything
    lambda s: s["levers"].update({"n_params_trainable": 275712}),                                                  # phase 2 inherited the freeze
    lambda s: s.update({"steps_total": 500}),
    lambda s: s["levers"]["lr_schedule"].update({"lr": 3e-4}),
])
def test_judge_refuses_each_r3_arm(mut):
    sc = mk_p2()
    mut(sc)
    assert j("INTW_s0_p2", sc, OUT["INTW_s0_p2"], P1SHA), "the judge must go RED"


def test_judge_refuses_a_bad_rc_and_a_missing_pass_line():
    assert j("INTW_s0_p1", mk_p1(), OUT["INTW_s0_p1"], C.BASE_SHA["0"], rc=1)
    assert j("INTW_s0_p1", mk_p1(), OUT["INTW_s0_p1"], C.BASE_SHA["0"], log="")


def test_judge_base_one_arms_read_rh_s1():
    sc = mk_p2()
    assert j("INTW_s1_p2", sc, OUT["INTW_s1_p2"], P1SHA), "an s1 arm must read the bank generator RH_s1, not RH_s0"
    b1 = C.BASE_SHA["1"]
    sc["info"]["init_ckpt"]["source_init_sha256"] = b1
    sc["info"]["dagger"]["kb2"].update({"ckpt_sha256": b1, "parent_sha256": b1})
    sc["levers"]["dagger_bank_sha256"] = C.flag_val(OUT["INTW_s1_p2"], "--dagger-bank-sha256")
    assert j("INTW_s1_p2", sc, OUT["INTW_s1_p2"], P1SHA) == []


# ------------------------------------------------------------------ artifact check (r1 on the checkpoint) and the PASS binding
def test_compare_state():
    torch = pytest.importorskip("torch")
    init = {k: torch.randn(3) for k in C.ADAPTER + ["pos", "head_o.2.weight", "wm.x"]}
    p1 = {k: v.clone() for k, v in init.items()}
    for k in C.ADAPTER:
        p1[k] = p1[k] + 1e-3
    assert C.compare_state(init, p1) == []
    p1b = {k: v.clone() for k, v in p1.items()}
    w = p1b["head_o.2.weight"]
    p1b["head_o.2.weight"] = torch.nextafter(w, w + 1.0)                      # one frozen tensor moved by ONE ULP: RED
    assert not torch.equal(w, p1b["head_o.2.weight"])
    assert C.compare_state(init, p1b)
    p1c = {k: v.clone() for k, v in p1.items()}
    p1c["adapter.0.bias"] = init["adapter.0.bias"].clone()                     # an adapter tensor did not move: RED
    assert C.compare_state(init, p1c)
    p1d = {k: v for k, v in p1.items() if k != "wm.x"}
    assert C.compare_state(init, p1d)


def test_pass_record_binding():
    cur = {"argv_sha256": "a", "tree_manifest_sha256": "b", "tree_key_shas": {"x": "1"}, "cache_manifest_sha256": "c"}
    rec = {"unit": "INTW_s0_p1", "PASS": True, **cur}
    assert C.check_pass_record("INTW_s0_p1", rec, cur) == []
    for k in cur:
        assert C.check_pass_record("INTW_s0_p1", rec, {**cur, k: "zz" if k != "tree_key_shas" else {"x": "2"}})
    assert C.check_pass_record("INTW_s0_p1", {**rec, "PASS": False}, cur)
    assert C.check_pass_record("INTW_s0_p2", rec, cur)                      # a phase-1 record is not a phase-2 record
    rec2 = {"unit": "INTW_s0_p2", "PASS": True, **cur, "init_ckpt_sha256": "i1"}
    assert C.check_pass_record("INTW_s0_p2", rec2, {**cur, "init_ckpt_sha256": "i1"}) == []
    assert C.check_pass_record("INTW_s0_p2", rec2, {**cur, "init_ckpt_sha256": "i2"})   # phase 1's checkpoint changed after the selfcheck
    assert C.check_pass_record("INTW_s0_p2", {k: v for k, v in rec2.items() if k != "init_ckpt_sha256"}, {**cur, "init_ckpt_sha256": "i1"})


def test_smoke_argv_changes_steps_out_and_init_only():
    a = OUT["INTW_s0_p2"]
    n = C.smoke_argv(a, "/x/smoke/p2", init="/x/smoke/p1/ckpt_last.pt")
    assert n[n.index("--steps") + 1] == "60" and n[n.index("--out") + 1] == "/x/smoke/p2" and n[n.index("--init-ckpt") + 1] == "/x/smoke/p1/ckpt_last.pt" and n[-4:] == ["--log-every", "10", "--ckpt-every", "1000"]
    assert {a[i - 1] for i, _, _ in C.token_diff(a, n[:len(a)])} == {"--steps", "--out", "--init-ckpt"}


def test_selftest_mode_imports_only(capsys):
    import subprocess
    r = subprocess.run([sys.executable, "-P", str(HERE / "a183c_chain.py"), "--selftest"], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0 and "import ok" in r.stdout


# ---------------------------------------------------------------- AM1: the banked smoke is re-judged, never re-run
_PACE = {"phase": {"p1": {"pace_s_per_step": 0.1954098880290985, "startup_s": 288.19200444221497, "gpu_s": 300.0057120323181},
                   "p2": {"pace_s_per_step": 0.21681212186813353, "startup_s": 285.64241790771484, "gpu_s": 300.0119295120239}},
         "per_phase_est_s": {"p1": 385.8969484567642, "p2": 936.0787835121155}}
_LEDGER = {"smoke_s": 600.017641544342, "smoke_est_s": {"p1": 385.8969484567642, "p2": 936.0787835121155}, "runs": {}}


def _am1():
    import importlib.util, os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "a183c_chain.py")
    sp = importlib.util.spec_from_file_location("a183b_am1", p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def test_am1_line_and_projection():
    m = _am1()
    assert m.BUDGET_S == 6500.0
    est, bad = m.banked_smoke(_PACE, _LEDGER)
    assert bad == []
    ok, realised, proj = m.budget_ok(_LEDGER, m.UNITS, est)
    assert ok and abs(realised + proj - 5887.920569419861) < 1e-3
    ok, _, _ = m.budget_ok(_LEDGER, m.UNITS, est, budget_s=5400.0)      # the first line still refuses it
    assert not ok


def test_am1_banked_smoke_refuses_what_does_not_add_up():
    import copy
    m = _am1()
    p = copy.deepcopy(_PACE); del p["phase"]["p2"]
    assert m.banked_smoke(p, _LEDGER)[1]
    p = copy.deepcopy(_PACE); p["phase"]["p2"]["pace_s_per_step"] = 0.1
    assert m.banked_smoke(p, _LEDGER)[1]
    p = copy.deepcopy(_PACE); p["phase"]["p1"]["pace_s_per_step"] = float("nan")
    assert m.banked_smoke(p, _LEDGER)[1]
    L = copy.deepcopy(_LEDGER); L["smoke_s"] = 300.0
    assert m.banked_smoke(_PACE, L)[1]


# ---------------------------------------------------------------- yield accounting (a priority yield is realised, but is neither a price nor progress)
def _yf(monkeypatch, tmp_path):
    import importlib.util, os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "a183c_chain.py")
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


def test_yield_projection_real_case(monkeypatch, tmp_path):
    """the 2026-12-12 state: INTW_s0_p1 lost 260.0 s to a yield before its first step."""
    m = _yf(monkeypatch, tmp_path)
    est = {"p1": 385.8969484567642, "p2": 936.0787835121155}
    whole = 4 * (est["p1"] + est["p2"])
    L = {"smoke_s": 600.017641544342, "runs": {"INTW_s0_p1": {"gpu_s": 260.0173749923706, "done": False}}}
    # without the loss file the lost seconds pass for progress: the projection is 260 s too low
    assert abs(m.budget_ok(L, m.UNITS, est)[2] - (whole - 260.0173749923706)) < 1e-6
    m.book_yield_loss("INTW_s0_p1", 260.0173749923706)
    ok, real, proj = m.budget_ok(L, m.UNITS, est)
    assert ok and abs(proj - whole) < 1e-6 and abs(real - 860.035016536713) < 1e-6
    # after the unit completes, its lost seconds stay realised but do not price the three other phase-1 units
    L["runs"]["INTW_s0_p1"] = {"gpu_s": 260.0173749923706 + 390.0, "done": True}
    ok, real, proj = m.budget_ok(L, m.UNITS, est)
    assert ok and abs(real - (600.017641544342 + 650.0173749923706)) < 1e-6 and abs(proj - (3 * 390.0 + 4 * est["p2"])) < 1e-6
    assert abs(m.project(L, m.UNITS, est, loss={}) - (3 * 650.0173749923706 + 4 * est["p2"])) < 1e-6          # the rule of a183b: a false STOP
    assert real + m.project(L, m.UNITS, est, loss={}) > m.BUDGET_S
    # a unit that resumed past some steps is never priced under the smoke estimate; a true overrun still stops the chain
    L["runs"]["INTW_s0_p1"]["gpu_s"] = 260.0173749923706 + 100.0
    assert abs(m.project(L, m.UNITS, est) - (3 * est["p1"] + 4 * est["p2"])) < 1e-6
    L["runs"]["INTW_s0_p1"]["gpu_s"] = 260.0173749923706 + 900.0
    assert not m.budget_ok(L, m.UNITS, est)[0]
