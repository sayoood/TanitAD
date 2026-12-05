"""Stage B reader v2: control writers, the pure read ``read_all`` (every sec. 9.2 row reachable from synthetic arrays), ``main`` refusals, deliberate-regression arms."""
import json
import os
import types

import numpy as np
import pytest
import torch

import l7ns4_head as H
import l7ns4_read as RA
import l7ns4_stats as ST
import l7ns4b_read as RB

KP, KT, NC_ = 4, 6, 10          # top-16 -> 4, top-32 -> 6, candidates -> 10 (toy sizes)
CFG = types.SimpleNamespace(k_pick=KP, k_train=KT, m_grid=(0.0, 0.02), saved_steps=(0, 625, 1250), n_folds=5)
STEPS = (625, 1250)
CTL_INPUT = ("C-MASK", "C-FAN", "C-FOLD", "C-REACH", "C-LEAKIN", "C-PASS", "C-STEP0", "C-FROZEN")


def _ctl(**over):
    c = {k: {"pass": True} for k in CTL_INPUT}
    for k, v in over.items():
        c[k] = {"pass": v}
    return c


def make_side(n_tokens, n_logs, kind, seed):
    """kind 'plain': random sub-scores; own = 2nd best of the top-KP by pdms (so an oracle gains and a random pick loses).
    kind 'adverse': candidate 0 = own (EP 1, TTC 0), candidate 1 = higher PDMS but EP 0.2 (the guard fails while PDMS improves), candidates 2.. gated (NC 0)."""
    rng = np.random.default_rng(seed)
    Yf = np.zeros((n_tokens, NC_, 7), np.float32)
    if kind == "plain":
        for j in (0, 1, 2, 3, 4):
            Yf[..., j] = rng.integers(0, 2, (n_tokens, NC_)).astype(np.float32) if j < 3 else rng.random((n_tokens, NC_)).astype(np.float32)
        Yf[..., 0] = 1.0
        Yf[..., 1] = (rng.random((n_tokens, NC_)) > 0.2).astype(np.float32)
        Yf[..., 2] = (rng.random((n_tokens, NC_)) > 0.3).astype(np.float32)
        Yf[..., 3] = 1.0
        Yf[..., 4] = rng.random((n_tokens, NC_)).astype(np.float32)
    else:
        Yf[..., 0], Yf[..., 1], Yf[..., 3] = 0.0, 1.0, 1.0
        Yf[:, :2, 0] = 1.0
        Yf[:, 0, 2], Yf[:, 0, 4] = 0.0, 1.0
        Yf[:, 1, 2], Yf[:, 1, 4] = 1.0, 0.2
    Yf[..., 5] = 1.0
    Yf[..., 6] = H.expected_pdms(Yf[..., :5])
    idx = np.tile(np.arange(KT), (n_tokens, 1)).astype(np.int64)
    if kind == "plain":
        order = np.argsort(-Yf[:, :KP, 6], axis=1, kind="stable")
        own_pos = order[:, 1]
    else:
        own_pos = np.zeros(n_tokens, np.int64)
    ar = np.arange(n_tokens)
    logs = [f"log{i % n_logs}" for i in range(n_tokens)]
    return dict(Y=Yf[ar[:, None], idx], valid=np.ones((n_tokens, KT), bool), own_pos=own_pos, logs=logs, idx=idx, pdms149=Yf[..., 6], sel=idx[ar, own_pos],
                tokens=[f"t{i}" for i in range(n_tokens)], _Yf=Yf)


def oracle(side):
    return side["Y"][..., 6].astype(np.float64)


def anti(side):
    return -oracle(side)


def rand_scores(side, seed):
    return np.random.default_rng(seed).random(side["Y"].shape[:2])


def cvsel_for(S_by_step, bank, ci, force_none=False):
    cell, tab = ST.select_cell({s: S_by_step[s][:, :KP] for s in STEPS}, bank["valid"][:, :KP], bank["Y"][:, :KP], bank["own_pos"], bank["logs"], ci, CFG.m_grid, list(STEPS))
    return {"full_model_cell": (None if (force_none or cell is None) else list(cell)), "table": json.loads(json.dumps(tab, default=float))}


def run(ci, kind="plain", oof_fn=oracle, ho_fn=oracle, a_pick="own", red_fn=None, untr_fn=None, ctl=None, seeds_differ=False):
    bank, s0, s1 = make_side(60, 12, kind, 1), make_side(40, 8, kind, 2), make_side(40, 8, kind, 3)
    oof = {sd: {s: oof_fn(bank) for s in STEPS} for sd in (0, 1)}
    cvsel = {sd: cvsel_for(oof[sd], bank, ci) for sd in (0, 1)}
    red_S = {s: (red_fn or (lambda b: rand_scores(b, 9)))(bank) for s in STEPS}
    red = cvsel_for(red_S, bank, ci)
    untr = (untr_fn or (lambda b: rand_scores(b, 11)))(bank)
    a_refit = {sd: (bank["idx"][np.arange(60), bank["own_pos"]] if a_pick == "own" else bank["idx"][np.arange(60), np.argmax(oracle(bank)[:, :KP], 1)]) for sd in (0, 1)}
    sample = {0: s0, 1: s1}
    a_ho = {(ts, ins): (sample[ins]["sel"] if a_pick == "own" else sample[ins]["idx"][np.arange(40), np.argmax(oracle(sample[ins])[:, :KP], 1)]) for ts in (0, 1) for ins in (0, 1)}
    return RB.read_all(cfg=CFG, bank=bank, oof=oof, cvsel=cvsel, a_refit_pick=a_refit, sample=sample, predict_ho=lambda ts, ins, step: {"S": ho_fn(sample[ins]), "P": None},
                       a_ho_pick=a_ho, controls=ctl or _ctl(), ci=ci, red_cvsel=red, untr_S0=untr)


# --------------------------------------------------------------------------------------------------------------------- outcome rows through read_all
def test_b_pass_reachable(ci):
    v = run(ci)
    assert v["controls"]["C-RED"]["pass"] and v["controls"]["C-UNTR"]["pass"] and v["controls"]["C-ID"]["pass"] and v["controls"]["C-FORM"]["pass"], v["controls"]
    assert v["B_CV"]["bars"]["all"] and v["B_HO"]["bars"]["all"], (v["B_CV"]["bars"], v["B_HO"]["bars"])
    assert v["outcome"]["outcome"] == "B-PASS"


def test_b_cv_only_reachable(ci):
    assert run(ci, ho_fn=anti)["outcome"]["outcome"] == "B-CV-ONLY"


def test_b_null_reachable_two_ways(ci):
    v = run(ci, oof_fn=lambda b: rand_scores(b, 5), ho_fn=lambda b: rand_scores(b, 6))
    assert v["outcome"]["outcome"] == "B-NULL" and not (v["B_CV"]["bars"]["a"] and v["B_CV"]["bars"]["b"])
    v = run(ci, a_pick="oracle")                                  # B == the oracle but A refit == the oracle: paired delta 0, (c) fails
    assert v["B_CV"]["bars"]["a"] and v["B_CV"]["bars"]["b"] and not v["B_CV"]["bars"]["c"] and v["outcome"]["outcome"] == "B-NULL"


def test_b_adverse_reachable_when_the_guard_fails_but_pdms_improves(ci):
    v = run(ci, kind="adverse")
    cv = v["B_CV"]["bars"]
    assert cv["a"] and cv["b"] and cv["c"] and not cv["d"], cv
    assert v["B_CV"]["G_cv"][0]["cv5m_chosen"] is None and "guard" in v["B_CV"]["G_cv"][0]["how"]      # sec. 7: no eligible cell, the arm IS A1 on held-out
    assert v["B_HO"]["bars"]["all"] is False
    assert v["outcome"]["outcome"] == "B-ADVERSE"


def test_invalid_precedes_everything(ci):
    for k in CTL_INPUT:
        assert run(ci, ctl=_ctl(**{k: False}))["outcome"]["outcome"] == "INVALID"
        c = _ctl()
        del c[k]
        assert run(ci, ctl=c)["outcome"]["outcome"] == "INVALID"


# --------------------------------------------------------------------------------------------------------------------- deliberate-regression arms (each must go RED)
def test_regression_red_arm_without_permutation_fails_c_red(ci):
    v = run(ci, red_fn=oracle)                                    # "B-RED" trained on the TRUE labels would score like B: the control must fail -> INVALID
    assert not v["controls"]["C-RED"]["pass"] and v["outcome"]["outcome"] == "INVALID"


def test_regression_untrained_head_that_already_wins_fails_c_untr(ci):
    v = run(ci, untr_fn=oracle)
    assert not v["controls"]["C-UNTR"]["pass"] and v["outcome"]["outcome"] == "INVALID"


def test_regression_c_id_and_c_form_go_red(ci):
    b = make_side(60, 12, "plain", 1)
    assert RA.c_id(b["Y"][:, :KP, 6], b["own_pos"], b["valid"][:, :KP])["pass"]
    bad = b["Y"].copy()
    bad[..., 6] += 1e-3                                           # the aggregator no longer reproduces PDMS within 1e-6
    assert not RA.c_form(bad, b["valid"], b["own_pos"], KP, 10.0, b["logs"], ci)["pass"]


def test_cv_select_and_oof_from_different_runs_is_refused(ci):
    bank = make_side(60, 12, "plain", 1)
    oofs = {s: oracle(bank) for s in STEPS}
    cv = cvsel_for(oofs, bank, ci)
    for r in cv["table"]:
        r["gain"] = float(r["gain"]) + 1.0
    with pytest.raises(SystemExit, match="REFUSED"):
        s0, s1 = make_side(40, 8, "plain", 2), make_side(40, 8, "plain", 3)
        RB.read_all(cfg=CFG, bank=bank, oof={0: oofs, 1: oofs}, cvsel={0: cv, 1: cv}, a_refit_pick={0: bank["sel"], 1: bank["sel"]}, sample={0: s0, 1: s1},
                    predict_ho=lambda ts, ins, st: {"S": oracle(s0), "P": None}, a_ho_pick={(t, i): s0["sel"] for t in (0, 1) for i in (0, 1)}, controls=_ctl(), ci=ci)


def test_decision_cell_rules():
    tab = [{"epoch": 625, "m": 0.0, "gain": 2.0, "lo": 0.5, "guard_ok": False}, {"epoch": 625, "m": 0.02, "gain": 3.0, "lo": -0.1, "guard_ok": True}]
    d = RB.decision_cell({"full_model_cell": None, "table": tab})
    assert d["cell"] == (625, 0.0) and "guard ignored" in d["how"]
    d = RB.decision_cell({"full_model_cell": [625, 0.02], "table": tab})
    assert d["cell"] == (625, 0.02) and d["how"] == "cv5m-eligible"
    d = RB.decision_cell({"full_model_cell": None, "table": [{**tab[1], "lo": -0.2}]})
    assert "overall" in d["how"]


# --------------------------------------------------------------------------------------------------------------------- control writers
def _ev(profile_ok=True):
    e = {k: {"status": "PASS"} for k in ("ARGV",) + RB.CHECKS_B_LITERAL}
    e.update({f"{c}/regression": {"status": "FAIL"} for c in RB.CHECKS_B_LITERAL})
    e.update({"G-LIVE/regression_detach": {"status": "FAIL"}, "G-LIVE/regression_nodropout": {"status": "FAIL"}})
    return e


def test_c_reach_writer_and_its_regressions():
    ev = {p: _ev() for p in RB.GATE_PROFILES_B}
    assert RB.c_reach_from_evidence(ev)["pass"]
    bad = {p: _ev() for p in RB.GATE_PROFILES_B}
    bad["l7ns4-b-s1"]["G-LIVE/regression_detach"] = {"status": "PASS"}        # a regression arm that did not go red
    assert not RB.c_reach_from_evidence(bad)["pass"]
    bad = {p: _ev() for p in RB.GATE_PROFILES_B}
    bad["l7ns4-b-s0red"]["G-DVB"] = {"status": "FAIL"}
    assert not RB.c_reach_from_evidence(bad)["pass"]
    bad = {p: _ev() for p in RB.GATE_PROFILES_B}
    del bad["l7ns4-b-s0red"]["G-PASS/regression"]
    assert not RB.c_reach_from_evidence(bad)["pass"]
    assert not RB.c_reach_from_evidence({"l7ns4-b-s0red": _ev()})["pass"]      # a profile with no evidence file


def test_evidence_key_list_is_pinned_to_the_gate():
    import l7ns4b_gate as GB
    assert RB.CHECKS_B_LITERAL == GB.CHECKS_B


def test_c_leakin_static_and_dynamic(tmp_path):
    code = os.path.dirname(os.path.abspath(RB.__file__))
    assert RB.c_leakin_static(code)["pass"]
    p = tmp_path / "leaky.py"
    p.write_text("from navsim.x import y\n")
    assert not RB.c_leakin_static(str(tmp_path), files=("leaky.py",))["pass"]
    mc = tmp_path / "metric_cache"
    mc.mkdir()
    (mc / "a.txt").write_text("1")
    clean = lambda: np.arange(6, dtype=np.float32)                            # noqa: E731
    assert RB.c_leakin_dynamic(clean, str(mc))["pass"]

    def reads_cache():
        return np.asarray([float(open(mc / "a.txt").read())], np.float32)
    r = RB.c_leakin_dynamic(reads_cache, str(mc))                              # the deliberate regression: a builder that reads the cache
    assert not r["pass"] and r["attempts_on_forbidden_path"]

    def peeks_exists():
        return np.asarray([float(os.path.exists(mc / "a.txt"))], np.float32)
    assert not RB.c_leakin_dynamic(peeks_exists, str(mc))["pass"]              # output changes (and the attempt is logged)


def test_c_pass_writer_needs_both_profiles(tmp_path):
    for p in RB.GATE_PROFILES_B:
        json.dump(_ev(), open(tmp_path / f"evidence_{p}.json", "w"))
    out = tmp_path / "c.json"
    seal = "a" * 64
    c = RB.make_control(str(tmp_path), os.path.dirname(os.path.abspath(RB.__file__)), str(out), seal)
    assert c["C-REACH"]["pass"] and c["C-PASS"]["pass"] and c["seal_sha256"] == seal
    assert c["C-LEAKIN"]["pass"] is False and c["C-STEP0"]["pass"] is False      # not run -> never a pass
    e = _ev()
    e["G-PASS/regression"] = {"status": "PASS"}
    json.dump(e, open(tmp_path / "evidence_l7ns4-b-s1.json", "w"))
    assert not RB.make_control(str(tmp_path), os.path.dirname(os.path.abspath(RB.__file__)), str(out), seal)["C-PASS"]["pass"]
    with pytest.raises(SystemExit, match="REFUSED"):
        RB.make_control(str(tmp_path), "x", str(out), "")


def test_c_step0_fixture_writer_and_mutation():
    pytest.importorskip("tanitad.refs.refc")
    import l7ns4b_gate as GB
    template = GB.tiny_scoredec(0, 16, 2)
    g = torch.Generator().manual_seed(0)
    n, N, d = 6, 9, 16
    r = lambda *s: torch.randn(*s, generator=g)                                 # noqa: E731
    sc = {"x_in149": r(n, N, 4, 2) * 3, "kv": r(n, 5, d), "cond": r(n, d), "agents": r(n, 3, d), "agent_pad": torch.zeros(n, 3, dtype=torch.bool), "bev": r(n, 6, 12, 8),
          "phi149": r(n, N, 5), "t": torch.zeros(n, 1)}
    with torch.no_grad():
        sc["q_ref149"] = template.forward_split(sc["x_in149"], sc["kv"], sc["cond"], sc["agents"], sc["agent_pad"], sc["bev"], sc["phi149"], sc["t"].reshape(-1), 6)

    class R:
        def get(self, ix, fields=None):
            ix = torch.as_tensor(np.asarray(ix), dtype=torch.long)
            return {k: v[ix] for k, v in sc.items() if fields is None or k in fields}
    ok = RB.c_step0_fixture(template, R(), n, n_base=6)
    assert ok["pass"] and ok["mutation_rows_permuted_fails"] and ok["max_abs"] <= 1e-5
    sc["q_ref149"] = sc["q_ref149"] + 1e-3                                       # the deliberate regression: a reference that disagrees
    assert not RB.c_step0_fixture(template, R(), n, n_base=6)["pass"]


def test_c_pass_live_identity_and_regression():
    pytest.importorskip("tanitad.refs.refc")
    assert RB.c_pass_live(os.path.dirname(os.path.abspath(RB.__file__)))["pass"]


def test_main_refuses_without_a_seal():
    flags = ["--run-dir", "x", "--bank-fan", "x", "--bank-q", "x", "--bank-scores", "x", "--bank-tokens", "x", "--navsim-ci", "x", "--sample-tokens", "x", "--sample-scores-s0", "x",
             "--sample-scores-s1", "x", "--sample-fan-s0", "x", "--sample-q-s0", "x", "--sample-fan-s1", "x", "--sample-q-s1", "x", "--sample-cache-s0", "x", "--sample-cache-s1", "x",
             "--a1-ckpt", "x", "--a-refit-dir", "x", "--a-ho-picks-dir", "x", "--control-json", "x", "--fan-control-dirs", "x", "--excluded-logs", "x", "--out", "x", "--py", "x"]
    with pytest.raises(SystemExit, match="sealed-card"):
        RB.main(flags + ["--seal-sha256", "abc"])
    with pytest.raises(SystemExit):
        RB.main(flags)                                                          # --seal-sha256 absent: argparse refuses
