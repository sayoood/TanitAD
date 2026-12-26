"""The Stage B gate checks and their deliberate-regression arms; profiles and the argv builder."""
import dataclasses
import os

import numpy as np
import pytest

pytest.importorskip("timm")
import l7ns4_gate as G  # noqa: E402
import l7ns4b_gate as GB  # noqa: E402
import l7ns4b_train as TB  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return GB.toy_data(n=20)


def _prof(cfg):
    e = dict(GB.RECIPE_B, arms=",".join(cfg.arms), seed=str(cfg.seed))
    e.update({"k-pick": str(cfg.k_pick), "k-train": str(cfg.k_train), "m-grid": ",".join(str(x) for x in cfg.m_grid), "lr-dec": str(cfg.lr_dec), "lr-head": str(cfg.lr_head),
              "warmup": str(cfg.warmup), "batch-tokens": str(cfg.batch_tokens), "epochs": str(cfg.epochs), "saved-steps": ",".join(str(x) for x in cfg.saved_steps),
              "cand-dropout": str(cfg.cand_dropout), "hidden1": str(cfg.hidden1), "hidden2": str(cfg.hidden2), "dec-heads": str(cfg.dec_heads)})
    return {"expect": e}


def test_profiles_carry_the_sealed_recipe_literals():
    p = GB.profiles_b()
    assert set(p) == {"l7ns4-b-s0red", "l7ns4-b-s1"}
    e = p["l7ns4-b-s0red"]["expect"]
    assert (e["lr-dec"], e["lr-head"], e["wd"], e["warmup"], e["batch-tokens"], e["epochs"], e["saved-steps"], e["cand-dropout"], e["k-train"], e["k-pick"], e["m-grid"]) == \
        ("2e-5", "1e-3", "0.01", "200", "8", "3", "0,625,1250,2500,5000,7500", "0.5", "32", "16", "0,0.02,0.05")
    assert e["arms"] == "b-sub,b-red" and p["l7ns4-b-s1"]["expect"]["arms"] == "b-sub" and p["l7ns4-b-s1"]["expect"]["seed"] == "1"
    assert all(pr["runner"] == "l7ns4b" and pr["trainer"] == "l7ns4b_train.py" for pr in p.values())


def test_hyg_passes_and_its_lax_regression_fails(data):
    d = {f.name: getattr(data["cfg"], f.name) for f in dataclasses.fields(data["cfg"])}
    assert GB.check_hyg(d)["status"] == "PASS" and GB.check_hyg(d, lax=True)["status"] == "FAIL"


def test_dvb_passes_and_a_changed_lever_regression_fails(data):
    cfg = data["cfg"]
    ok = GB.check_dvb(cfg, data, _prof(cfg))
    assert ok["status"] == "PASS", ok["reasons"]
    assert GB.check_dvb(cfg, data, _prof(cfg), {"lr-dec": "5e-2"})["status"] == "FAIL"
    assert GB.check_dvb(cfg, data, _prof(cfg), {"cand-dropout": "0.0"})["status"] == "FAIL"
    assert GB.check_dvb(cfg, data, _prof(cfg), {"warmup": "50"})["status"] == "FAIL"
    assert GB.check_dvb(cfg, data, _prof(cfg), {"dec-heads": "8"})["status"] == "FAIL"


def test_eval_and_ckpt_checks_and_regressions(data):
    cfg = data["cfg"]
    assert GB.eval_check(cfg, data)["status"] == "PASS" and GB.eval_check(cfg, data, perturb=True)["status"] == "FAIL"
    assert GB.ckpt_check(cfg, data)["status"] == "PASS" and GB.ckpt_check(cfg, data, perturb=True)["status"] == "FAIL"


def test_clock_extension_checks_the_cache_token_order():
    n = 6
    tok = [f"t{i}" for i in range(n)]
    ep = np.random.default_rng(0).random((n, 7))
    traj = np.cumsum(np.random.default_rng(1).random((n, 7, 4, 2)), 2)
    c = dict(tokens_fan=tok, tokens_q=tok, tokens_lab=tok, seeds=np.arange(n), ref_seeds=np.arange(n), traj=traj, ep=ep, tokens_cache=tok)
    assert GB.clock_check(c)["status"] == "PASS" and GB.clock_check(c, shifted=True)["status"] == "FAIL"
    assert GB.clock_check(dict(c, tokens_cache=tok[::-1]))["status"] == "FAIL"


def test_argv_builder_names_every_lever_and_passes_the_argv_rule():
    if not (os.environ.get("L7NS4_LAUNCH_GATE_DIR") and os.path.isdir(os.environ["L7NS4_LAUNCH_GATE_DIR"])):
        pytest.skip("L7NS4_LAUNCH_GATE_DIR not set")
    import build_argv_b as BA
    for name, prof in GB.profiles_b().items():
        argv = BA.build(name, {p: f"C:/x/{p}" for p in TB.PATHS})
        assert GB.argv_reasons(prof, argv) == []
        ns = GB.parse_argv(argv)
        assert ns is not None and TB.cfg_from_args(ns).arms == tuple(prof["arms"].split(","))
        assert GB.parse_argv(argv + ["--token", "x"]) is not None and any("--token" in r for r in GB.argv_reasons(prof, argv + ["--token", "x"]))
    with pytest.raises(ValueError):
        BA.build("l7ns4-b-s1", {"out": "x"})


def test_judge_marks_a_blind_regression_arm_as_a_gate_failure():
    ev = {"G-X": {"status": "PASS", "reasons": []}, "G-X/regression": {"status": "PASS", "reasons": []}}
    v, why = G.judge(ev)
    assert v == "FAIL" and "blind" in why[0]


def test_run_checks_end_to_end_on_the_toy_fixture_every_check_passes_and_every_regression_arm_fails(tmp_path):
    """The whole orchestration (``run_checks`` + ``judge``) on the toy fixture, with a profile that states the toy values; G-SUITE runs a one-test dir (the real suite would recurse)."""
    if not (os.environ.get("L7NS4_LAUNCH_GATE_DIR") and os.path.isdir(os.environ["L7NS4_LAUNCH_GATE_DIR"])):
        pytest.skip("L7NS4_LAUNCH_GATE_DIR not set")
    (tmp_path / "test_one.py").write_text("def test_ok():\n    assert True\n")
    toy = GB.toy_cfg()
    prof = {**GB.profiles_b()["l7ns4-b-s0red"], "expect": _prof(toy)["expect"]}
    argv = [t for lev in TB.LEVERS for t in ("--" + lev, prof["expect"][lev])] + [t for p in TB.PATHS for t in ("--" + p, f"C:/x/{p}")]
    cfg = TB.cfg_from_args(GB.parse_argv(argv))
    n, k = 20, 6
    tok = [f"tok{i}" for i in range(n)]
    d = GB.toy_data(n=n, k=k, cfg=cfg)
    d["clock"] = dict(tokens_fan=tok, tokens_q=tok, tokens_lab=tok, seeds=np.arange(n), ref_seeds=np.arange(n), traj=np.cumsum(np.random.default_rng(1).random((n, k, 4, 2)), 2),
                      ep=np.random.default_rng(0).random((n, k)), tokens_cache=tok)
    ev = GB.run_checks(prof, argv, str(tmp_path), __import__("sys").executable, data=d)
    verdict, reasons = G.judge(ev)
    assert (verdict, reasons) == ("PASS", []), reasons
    for k_ in ("G-HYG", "G-DVB", "G-LIVE", "G-CLOCK", "G-EVAL", "G-CKPT", "G-PASS", "G-SUITE"):
        assert ev[k_]["status"] == "PASS", (k_, ev[k_].get("reasons"))
        assert ev[k_ + "/regression"]["status"] == "FAIL", k_
    assert ev["G-LIVE/regression_detach"]["status"] == "FAIL" and ev["G-LIVE/regression_nodropout"]["status"] == "FAIL"
