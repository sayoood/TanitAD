"""The gate: pass on a correct fixture, every deliberate-regression arm goes RED, mint -> verify round trip, token tamper refused.  Run WHOLE; skipped inside G-SUITE (recursion)."""
import json
import os
import shutil

import numpy as np
import pytest

import l7ns4_gate as G
import l7ns4_head as H
from conftest import make_cfg, synth
from test_reach_a import _argv

pytestmark = pytest.mark.skipif(os.environ.get("L7NS4_IN_SUITE") == "1", reason="the gate's own test calls the gate")
PY = os.environ.get("PYTHON_EXE", __import__("sys").executable)


def _data(n=24, k=6):
    X, Y, valid, own = synth(n, k)
    rng = np.random.default_rng(0)
    traj = np.cumsum(np.abs(rng.normal(size=(n, 149, 8, 2))), 2).astype(np.float32)
    seg = np.linalg.norm(np.diff(np.concatenate([np.zeros_like(traj[:, :, :1]), traj], 2), axis=2), axis=-1).sum(-1)
    ep = (np.argsort(np.argsort(seg, 1), 1) / 148.0).astype(np.float32)          # EP ~ progress: aligned labels
    toks = [f"t{i}" for i in range(n)]
    clock = dict(tokens_fan=toks, tokens_q=list(toks), tokens_lab=list(toks), seeds=np.arange(n), ref_seeds=np.arange(n), traj=traj, ep=ep)
    return {"X": X, "Y": Y, "valid": valid, "own_pos": own, "clock": clock}


@pytest.fixture
def tests_dir(tmp_path):
    d = tmp_path / "t"
    d.mkdir()
    (d / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    return str(d)


def test_each_check_passes_and_each_regression_arm_fails(tests_dir):
    d = _data()
    cfg = make_cfg()
    X, Y, valid, own = d["X"], d["Y"], d["valid"], d["own_pos"]
    cfg_dict = {k: getattr(cfg, k) for k in cfg.__slots__}
    assert G.check_hyg(cfg_dict)["status"] == "PASS" and G.check_hyg(cfg_dict, lax=True)["status"] == "FAIL"
    assert G.live_probe(cfg, X, Y, valid)["status"] == "PASS"
    assert G.live_probe(cfg, X, Y, valid, loss_fn=G.loss_without_dac)["status"] == "FAIL"
    assert G.clock_check(**d["clock"])["status"] == "PASS"
    assert G.clock_check(**d["clock"], shifted=True)["status"] == "FAIL"
    assert G.eval_check(cfg, X, Y, valid, own)["status"] == "PASS"
    assert G.eval_check(cfg, X, Y, valid, own, perturb=True)["status"] == "FAIL"
    assert G.ckpt_check(cfg, X, Y, valid)["status"] == "PASS"
    assert G.ckpt_check(cfg, X, Y, valid, perturb=True)["status"] == "FAIL"
    assert G.suite_check(tests_dir, PY)["status"] == "PASS"
    assert G.suite_check(tests_dir, PY, inject_failure=True)["status"] == "FAIL"


def test_dvb_flags_a_built_vs_declared_difference():
    cfg = make_cfg(hidden1=512, hidden2=256)
    ns = None
    prof = G.profiles()["l7ns4-a-s0"]
    prof = dict(prof, expect=dict(prof["expect"], arm="a-sub", seed="0", **{"k-pick": "4", "k-train": "6", "m-grid": "0.0,0.02", "batch-tokens": "8", "epochs": "3",
                                                                         "saved-epochs": "0,1,3", "hidden1": "512", "hidden2": "256", "lr": "1e-3", "wd": "0.01", "dropout": "0.1"}))
    assert G.check_dvb(ns, cfg, prof)["status"] == "PASS"
    assert G.check_dvb(ns, cfg, prof, {"lr": "5e-2"})["status"] == "FAIL"
    assert G.check_dvb(ns, make_cfg(hidden1=64), prof)["status"] == "FAIL"        # declared 512, built 64


def test_mint_verify_roundtrip_and_tamper(tmp_path, tests_dir):
    argv = _argv()
    data_dir = tmp_path / "x"
    data_dir.mkdir()
    for n in ("fan.npz", "q.npz", "t.json", "ci.py"):
        (data_dir / n).write_text("x" + n)
    (data_dir / "scores").mkdir()
    (data_dir / "scores" / "a.npz").write_text("s")
    sub = {"C:/x/fan.npz": "fan.npz", "C:/x/q.npz": "q.npz", "C:/x/t.json": "t.json", "C:/x/ci.py": "ci.py", "C:/x/scores": "scores"}
    argv = [(str(data_dir / sub[x]).replace("\\", "/") if x in sub else x) for x in argv]
    argv_file = tmp_path / "argv.json"
    argv_file.write_text(json.dumps(argv))
    key = tmp_path / "key.hex"
    out = tmp_path / "tok"
    v, path, reasons = G.mint("l7ns4-a-s0", argv, "a" * 40, str(out), str(key), tests_dir, PY, data=_data_real_shape(argv))
    assert v == "PASS", reasons                      # sealed-recipe argv + fixture smoke data: every check PASSes and every regression arm FAILs
    L = G._L()
    tok = L.read_json(path)
    ok, why, _ = G.verify(path, argv, str(key))
    assert ok, why
    ok, why, _ = G.verify(path, argv[:-1] + [argv[-1] + "x"], str(key))
    assert not ok and any("argv differs" in w for w in why)
    tok2 = L.read_json(path)
    tok2["binding"]["commit"] = "b" * 40
    L.write_json(path, tok2)
    ok, why, _ = G.verify(path, argv, str(key))
    assert not ok and any("HMAC" in w for w in why)
    (data_dir / "q.npz").write_text("changed")
    tok2["binding"]["commit"] = "a" * 40
    L.write_json(path, tok)
    ok, why, _ = G.verify(path, argv, str(key))
    assert not ok and any("data differs" in w for w in why)


def _data_real_shape(argv):
    return _data()


def test_clock_is_exact_on_stored_label_tokens_and_the_statistic_does_not_decide():
    """G-CLOCK exact form (MM 2026-12-04): the real bank's Spearman did not separate aligned from shifted labels (0.158 vs 0.133), so the
    check now compares the token stored in each label file with the fan's order.  Uncorrelated EP must still PASS when tokens align;
    one wrong stored token must FAIL; the one-token shift must FAIL."""
    d = _data()
    rng = np.random.default_rng(1)
    clk = dict(d["clock"], ep=rng.random(d["clock"]["ep"].shape).astype(np.float32))
    ok = G.clock_check(**clk)
    assert ok["status"] == "PASS" and "spearman_aligned_diagnostic" in ok
    assert G.clock_check(**clk, shifted=True)["status"] == "FAIL"
    bad = list(clk["tokens_lab"])
    bad[3] = "t_not_this_token"
    r = G.clock_check(**dict(clk, tokens_lab=bad))
    assert r["status"] == "FAIL" and "1 of" in r["reasons"][0]
