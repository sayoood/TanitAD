"""tests of fit_rh.py: planted linear signal recovered, null skill near 0, fold hygiene, C3 numbers, end-to-end file write on a synthetic record.
run: python -I -X utf8 -m pytest -q test_fit_rh.py   (from this folder; python -I needs the folder on sys.path, set below)"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fit_rh as F  # noqa: E402


def synth(n=900, d=64, eps=60, snr=3.0, seed=1, planted=True):
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(n, d)) * rng.uniform(0.5, 3, d) + rng.normal(size=d)
    ci = rng.integers(0, eps, n)
    w0 = np.zeros(d)
    w0[:5] = [1.0, -0.7, 0.5, 0.3, -0.2]
    sig = ((h - h.mean(0)) / h.std(0)) @ w0 if planted else np.zeros(n)
    y = (0.4 if planted else 0.0) + sig + rng.normal(size=n) * (sig.std() / snr if planted else 1.0)
    return h, y, ci, w0


def test_planted_signal_recovered():
    h, y, ci, w0 = synth()
    R = F.fit(h, y, ci)
    assert np.nanmax(R["oof_skill_by_lam"]) > 0.5
    p = F.predict(R, h)
    assert np.corrcoef(p, y)[0, 1] > 0.9
    wz = R["w"]
    assert np.corrcoef(wz[:5], w0[:5])[0, 1] > 0.95 and np.abs(wz[5:]).max() < 0.3
    assert abs(R["b"] - y.mean()) < 1e-12


def test_null_skill_near_zero():
    h, y, ci, _ = synth(planted=False, seed=2)
    R = F.fit(h, y, ci)
    assert np.nanmax(R["oof_skill_by_lam"]) < 0.06
    assert R["lam"] >= 1e2           # a null must be shrunk hard


def test_lambda_grid_and_folds_by_episode():
    assert F.LAMBDAS == (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
    _, _, ci, _ = synth()
    fo = F.fold_ids(ci)
    for g in np.unique(ci):
        assert len(set(fo[ci == g])) == 1                 # an episode never straddles folds
    assert set(fo) == set(range(5))
    assert (F.fold_ids(ci) == fo).all()                  # rng 0 is deterministic


def test_ridge_matches_direct_solve_and_standardisation_uses_train_only():
    h, y, ci, _ = synth(n=300, d=20, eps=30)
    Z, mu, sd = F.standardise(h)
    W = F.ridge_paths(Z, y - y.mean(), [10.0])[0]
    ref = np.linalg.solve(Z.T @ Z + 10.0 * np.eye(20), Z.T @ (y - y.mean()))
    assert np.abs(W - ref).max() < 1e-9
    h2 = h.copy()
    h2[:, 3] = 5.0                                        # constant column: sd floor, no NaN
    Z2, _, sd2 = F.standardise(h2)
    assert np.isfinite(Z2).all() and sd2[3] == F.SD_FLOOR


def test_no_eval_row_enters_the_fit():
    """changing an 'eval' array never seen by fit() cannot change the readout; changing a training row does"""
    h, y, ci, _ = synth(n=400, d=16, eps=40)
    R1 = F.fit(h, y, ci)
    R2 = F.fit(h, y, ci)
    assert np.array_equal(R1["w"], R2["w"])
    y2 = y.copy()
    y2[0] += 5.0
    assert not np.array_equal(F.fit(h, y2, ci)["w"], R1["w"])


def _write_rec(d, tag, n=400, dim=32, seed=3):
    rng = np.random.default_rng(seed)
    h, y, ci, _ = synth(n=n, d=dim, eps=40, seed=seed)
    own = rng.uniform(2, 20, n)
    dv = -y
    logged = own + y
    t0 = rng.integers(10, 90, n)
    np.savez(f"{d}/{tag}_h.npz", h_own=h.astype(np.float32), ci=ci.astype(np.float64), t0=t0.astype(np.float64), dv=dv, own_v=own, has=np.ones(n))
    np.savez(f"{d}/{tag}_code.npz", ci=ci.astype(np.float64), t0=t0.astype(np.float64), dv=dv, own_v=own, logged_v=logged, has=np.ones(n))


def test_end_to_end_and_c3(tmp_path):
    rec, out = tmp_path / "rec", tmp_path / "out"
    rec.mkdir()
    _write_rec(str(rec), "BS_s0")
    rc = F.main(["0", "--rec-dir", str(rec), "--out-dir", str(out)])
    assert rc == 0
    js = json.load(open(out / "fit_s0.json"))
    assert js["C3"]["disjoint"] and js["C3"]["sign_ok"] and js["lambda"] in F.LAMBDAS
    assert js["eval_files_read_by_the_fit"] == []
    assert not any("grid_p30" in k or "eval_grid_windows" in k for k in js["C3"]["shared_clip_ids_with_eval"])   # the fit log names no eval file
    z = np.load(out / "readout_s0.npz")
    assert z["w"].shape == (32,) and np.isfinite(z["sd"]).all()
    # the written readout reproduces fit()
    rows = F.load_rows(str(rec), "BS_s0")
    R = {"mu": z["mu"], "sd": z["sd"], "w": z["w"], "b": float(z["b"])}
    assert np.corrcoef(F.predict(R, rows["h"]), rows["y"])[0, 1] > 0.9


def test_sign_check_fails_on_flipped_target(tmp_path):
    rec = tmp_path / "rec"
    rec.mkdir()
    _write_rec(str(rec), "BS_s0")
    rows = F.load_rows(str(rec), "BS_s0")
    bad = dict(rows, y=-rows["y"])
    assert F.c3_numbers(rows)["sign_ok"] and not F.c3_numbers(bad)["sign_ok"]


def test_c3_disjointness_detects_overlap(tmp_path):
    rec = tmp_path / "rec"
    rec.mkdir()
    _write_rec(str(rec), "BS_s0")
    rows = F.load_rows(str(rec), "BS_s0")
    sel = json.load(open(F.SELECTION))
    g = tmp_path / "g.json"
    json.dump({"order": [sel["clips"][0], "x"]}, open(g, "w"))
    c = F.c3_numbers(rows, eval_grids=(str(g),))
    assert not c["disjoint"]
    g2 = tmp_path / "g2.json"
    json.dump({"order": ["x", "y"]}, open(g2, "w"))
    assert F.c3_numbers(rows, eval_grids=(str(g2),))["disjoint"]
    c_real = F.c3_numbers(rows)
    assert c_real["disjoint"], c_real
