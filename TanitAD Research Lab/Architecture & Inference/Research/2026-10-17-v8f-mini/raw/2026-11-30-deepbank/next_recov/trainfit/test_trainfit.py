"""test_trainfit.py -- pure-function tests + the three controls on a tiny smoke (T6 vs T6 only).  Run the whole file (module fixtures)."""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import trainfit as TF  # noqa: E402

DG_SRC = "C:/Users/Admin/deepbank/tree_recov/stack/tanitad/data/v8f_dagger.py"


def _tr(n=5, v=3.0):
    t = (np.arange(30) + 1) * 0.2
    return np.stack([np.stack([v * t, 0 * t], -1)] * n)


def test_along_err_known():
    tgt = _tr()
    plan = tgt + np.array([0.5, 0.7])          # 0.5 along, 0.7 cross
    e, ok, a = TF.along_err(plan, tgt)
    assert ok.all() and np.allclose(e, 0.5) and np.allclose(a, 0.5)


def test_along_err_stationary_target_invalid():
    e, ok, a = TF.along_err(_tr(2, 0.0) + 1.0, _tr(2, 0.0))
    assert not ok.any()


def test_boot_and_identity():
    rng = np.random.default_rng(1)
    d = rng.normal(0, 1, 400)
    g = np.repeat(np.arange(40), 10)
    ci = TF.boot_paired(d, g)
    assert ci[0] < d.mean() < ci[1]
    assert TF.boot_paired(np.zeros(400), g) == [0.0, 0.0]
    e = rng.random(400)
    s = np.repeat([0, 1], 200)
    st = TF.pair_stats(e, e.copy(), np.ones(400, bool), g, s)
    assert st["D"] == 0.0 and st["per_seed"] == [0.0, 0.0]


def test_verdict_names():
    assert TF.verdict(-0.3, [-0.4, -0.2], 1.0, [-0.3, -0.3], [1000, 1000], True) == "LABEL-LEARNED"
    assert TF.verdict(0.01, [-0.05, 0.07], 1.0, [0.0, 0.02], [1000, 1000], True) == "LABEL-NOT-LEARNED"
    assert TF.verdict(-0.15, [-0.3, 0.0], 1.0, [-0.1, -0.2], [1000, 1000], True) == "UNRESOLVED"
    assert TF.verdict(-0.3, [-0.4, -0.2], 1.0, [-0.3, 0.1], [1000, 1000], True) == "UNRESOLVED"
    assert TF.verdict(-0.3, [-0.4, -0.2], 1.0, [-0.3, -0.3], [1000, 1000], False) == "BLOCKED"
    assert TF.verdict(-0.3, [-0.4, -0.2], 1.0, [-0.3, -0.3], [100, 1000], True) == "BLOCKED"


def test_label_bits_green_and_red():
    lab = np.random.default_rng(0).normal(size=(32, 30, 2)).astype(np.float32)
    hum = lab + 1.0
    assert TF.label_bits(lab.copy(), lab.astype(np.float64), hum)["pass"]
    assert not TF.label_bits(hum.copy(), lab.astype(np.float64), hum)["pass"]       # the mutant case: the human label stays
    lab2 = lab.copy(); lab2[3, 4, 1] += 1e-6
    assert not TF.label_bits(lab2, lab.astype(np.float64), hum)["pass"]


def test_make_mutant_one_line(tmp_path):
    d = tmp_path / "m.py"
    info = TF.make_mutant(DG_SRC, str(d))
    a, b = open(DG_SRC, encoding="utf-8").read().split("\n"), d.read_text(encoding="utf-8").split("\n")
    assert len(a) - len(b) == 1 and "gt[rows[hm]]" in info["deleted_line"]
    compile(d.read_text(encoding="utf-8"), "m", "exec")


def test_replaced_by_tick():
    d, r = TF.replaced_by_tick([0, 1, 2, -1], np.array([1, 2, 3]), np.array([0, -1, 5]))
    assert d == {1: 1, 2: 1, 3: 1} and r == {1: 1, 3: 1}


def test_beta_recovers_slope():
    dv = np.random.default_rng(0).normal(0, 2, 300)
    kk = (np.arange(30) + 1) * 0.2
    a = 0.9 * dv[:, None] * kk[None]
    assert abs(TF.beta_fit(dv, a, np.ones(300, bool))["beta"] - 0.9) < 1e-9


@pytest.mark.skipif(not os.path.isdir("E:/TanitAD-scratch/lever3/cache_union"), reason="needs the trainer's cache")
def test_smoke_t6_vs_t6():
    """tiny real-path smoke: full build (a bank is refused under --max-clips: K-B3), 15 batches, T6 only; controls C-A, C-B(i), C-C must hold"""
    import subprocess
    out = os.path.join(HERE, "tmp", "smoke_out")
    os.makedirs(out, exist_ok=True)
    py = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONPATH="")
    r = subprocess.run([py, "-I", os.path.join(HERE, "trainfit.py"), "--out", out, "--arms", "T6", "--seeds", "0", "--max-batches", "15", "--cap", "60"], env=env, capture_output=True, text=True, encoding="utf-8", timeout=1500)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    import json
    j = json.load(open(os.path.join(out, "RESULT_TRAINFIT.json")))
    s = j["seeds"]["0"]
    assert s["C_B_i"]["pass"] and s["C_C_mutant_on_C_B_i"]["RED"] and s["C_A_run"]["pass"]
    assert j["controls"]["C_A_identity_pair_stats"]["pass"]
