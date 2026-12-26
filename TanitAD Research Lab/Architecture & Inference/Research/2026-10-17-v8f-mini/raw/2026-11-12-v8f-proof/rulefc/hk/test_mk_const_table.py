"""Tests of mk_const_table.py (card ADD154), synthetic data only."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mk_const_table as M  # noqa: E402


def logs(tmp, n=3000, runs=M.RUNS, val=-1.0):
    for r in runs:
        for kind in ("rule_log_%s.npz", "rule_log_mid_%s.npz"):
            pr = np.arange(n) % 2 == 0
            eo = np.arange(n) % 3 != 0
            c = np.where(pr & eo, val, 99.0)            # values outside present & est_ok must not count
            np.savez(tmp / (kind % r), c_src=c, present=pr, est_ok=eo)


def test_constant_mean_on_present_est_ok(tmp_path):
    logs(tmp_path)
    K, info = M.constant(str(tmp_path))
    assert K == -1.0 and info["rule"].startswith("mean") and info["looks"] == 12 * 1000


def test_constant_fallback_on_missing_run(tmp_path):
    logs(tmp_path, runs=M.RUNS[:5])
    K, info = M.constant(str(tmp_path))
    assert K == M.FALLBACK and info["rule"] == "fallback"


def test_constant_fallback_on_too_few_looks(tmp_path):
    logs(tmp_path, n=30)
    assert M.constant(str(tmp_path))[0] == M.FALLBACK


def test_const_table_support(tmp_path):
    p = tmp_path / "h.npz"
    np.savez(p, clip_index=np.array([0, 0, 1]), frame=np.array([0, 9, 9]), est=np.array([np.nan, -3.0, 2.0]))
    t = M.const_table(str(p), -1.234)
    assert np.isnan(t["est"][0]) and (t["est"][1:] == -1.234).all() and list(t["frame"]) == [0, 9, 9]
