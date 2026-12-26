"""code/thor_backend_check.py -- the numeric bar of AMENDMENT_B_THOR.md, on the BANKED A1X-C read (both seeds), with RED arms (a Thor read shifted past the bar must read DIVERGENT)."""
import csv
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

import thor_backend_check as BC
from conftest import BANKED, CODE


def _copy(tmp_path, name="thor"):
    d = tmp_path / name
    shutil.copytree(BANKED, d, ignore=shutil.ignore_patterns("families", "selection_sample", "controls_pod", "*.json", "*.log"))
    shutil.copytree(os.path.join(BANKED, "navtest_seams"), d / "navtest_seams", dirs_exist_ok=True)
    return d


def _shift(d, arm, pts):
    p = d / "navtest_scores" / f"r8nt_xc_{arm}" / f"r8nt_xc_{arm}.csv"
    rows = list(csv.reader(open(p, encoding="utf-8", newline="")))
    h = rows[0]
    si = h.index("score")
    for r in rows[1:]:
        if r[h.index("token")] != "average":
            r[si] = repr(float(r[si]) + pts / 100.0)
    with open(p, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)


def test_the_committed_bar_is_three_se_of_the_banked_seed_floor():
    ref = BC.bar_from_banked(BANKED)
    assert ref["n"] == 12146 and abs(ref["bar_pts"] - BC.BAR_PTS) < BC.BAR_TOL
    assert abs(ref["sd_per_token_diff_pts"] - 16.3857) < 1e-3 and abs(ref["mean_diff_pts_seed1_minus_seed0"] - (-0.0709321)) < 1e-5


def test_identical_reads_are_comparable_with_zero_everything():
    rec = BC.run(BANKED, BANKED)
    assert rec["verdict"] == "BACKEND_COMPARABLE"
    for s in rec["per_seed"]:
        assert s["mean_diff_pts_thor_minus_pod"] == 0.0 and s["max_plan_diff_m"] == 0.0 and s["share_changed_picks_gt_0.5m"] == 0.0


def test_a_shift_inside_the_bar_is_comparable(tmp_path):
    d = _copy(tmp_path)
    _shift(d, "R8_LEGAL", 0.40)
    assert BC.run(str(d), BANKED)["verdict"] == "BACKEND_COMPARABLE"


@pytest.mark.parametrize("arm,pts", [("R8_LEGAL", 0.50), ("R8_LEGAL_s1", -0.50)])
def test_RED_a_shift_past_the_bar_at_either_seed_is_divergent(tmp_path, arm, pts):
    d = _copy(tmp_path)
    _shift(d, arm, pts)
    rec = BC.run(str(d), BANKED)
    assert rec["verdict"] == "BACKEND_DIVERGENT" and "do not quote" in rec["next_step"]


def test_RED_a_different_token_set_is_divergent(tmp_path):
    d = _copy(tmp_path)
    p = d / "navtest_scores" / "r8nt_xc_R8_LEGAL" / "r8nt_xc_R8_LEGAL.csv"
    rows = list(csv.reader(open(p, encoding="utf-8", newline="")))
    del rows[5]
    with open(p, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)
    assert BC.run(str(d), BANKED)["verdict"] == "BACKEND_DIVERGENT"


def test_the_plan_statistics_see_a_moved_plan(tmp_path):
    d = _copy(tmp_path)
    z = np.load(d / "navtest_seams" / "seam_R8_LEGAL.npz", allow_pickle=False)
    a = {k: z[k] for k in z.files}
    a["poses"] = a["poses"].copy()
    a["poses"][:100, :, 0] += 2.0
    np.savez(d / "navtest_seams" / "seam_R8_LEGAL.npz", **a)
    s = BC.seed_compare(str(d), BANKED, "R8_LEGAL")
    assert abs(s["max_plan_diff_m"] - 2.0) < 1e-4 and abs(s["share_changed_picks_gt_0.5m"] - 100 / 12146) < 1e-9


def test_RED_a_drifted_bar_refuses(monkeypatch):
    monkeypatch.setattr(BC, "BAR_PTS", 0.30)
    with pytest.raises(BC.Refusal):
        BC.run(BANKED, BANKED)


def test_the_script_runs_isolated_as_the_runbook_calls_it(tmp_path):
    out = tmp_path / "bc.json"
    r = subprocess.run([sys.executable, "-I", os.path.join(CODE, "thor_backend_check.py"), "--thor-dir", BANKED, "--pod-dir", BANKED, "--out", str(out)], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0 and out.exists() and "BACKEND_COMPARABLE" in r.stdout
    r = subprocess.run([sys.executable, "-I", os.path.join(CODE, "thor_backend_check.py"), "--thor-dir", str(tmp_path), "--pod-dir", BANKED], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 2 and "ZZREFUSE_backend_check" in r.stdout
