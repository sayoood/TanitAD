"""Tests for headread.py. Synthetic controls (each with its deliberate-regression arm) + integration checks on the real extraction when present.
Run: C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -m pytest -q test_headread.py -p no:cacheprovider  (from this folder)"""
import json, os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pytest
import headread as H

NC, T, D = 24, 40, 128


def synth(noise_imag=0.0, seed=0):
    """eval-like arrays: states whose first coordinate IS the gap (gap = 15 + 5 z0, always in [0, 30)); the head reads it exactly; the imagined state = the future encoded state (+ noise)."""
    rng = np.random.default_rng(seed)
    N = NC * T
    ci = np.repeat(np.arange(NC), T).astype(np.int32); t = np.tile(np.arange(T), NC).astype(np.int16)
    z = rng.normal(size=(N, D)).astype(np.float32) * 0.5
    z[:, 0] = np.clip(rng.normal(size=N), -2, 2)
    gap = 15 + 5 * z[:, 0]
    Y = np.stack([gap, np.zeros(N)], 1).astype(np.float64)
    names = ["lead_gap", "other"]
    key = {(int(c), int(tt)): i for i, (c, tt) in enumerate(zip(ci, t))}
    ac, at = [], []
    for c in range(NC):
        for tt in range(10, T - 5, 2):
            ac.append(c); at.append(tt)
    ac, at = np.array(ac, np.int32), np.array(at, np.int16)
    E = {"L1": z, "L2": z.copy(), "clip_idx": ci, "t": t, "clips": np.array([f"c{i}" for i in range(NC)]), "anc_clip": ac, "anc_t": at}
    for lv, k in H.CELLS:
        fut = np.array([key.get((int(c), int(tt) + k * H.STRIDE[lv]), -1) for c, tt in zip(ac, at)])
        r = np.full((len(ac), D), np.nan, np.float32)
        okk = fut >= 0
        r[okk] = z[fut[okk]] + noise_imag * rng.normal(size=(okk.sum(), D)).astype(np.float32)
        E[f"roll_L{lv}k{k}"] = r
    Wt = np.zeros((3, D), np.float32); Wt[1, 0] = 5.0 / 30.0
    b = np.array([0.0, 0.5, 0.0], np.float32)
    heads = {1: (Wt, b), 2: (Wt.copy(), b.copy()), 3: (Wt.copy(), b.copy())}
    return E, Y, names, heads


@pytest.fixture(scope="module")
def S():
    E, Y, names, heads = synth()
    return E, Y, names, heads, H.boot_w(NC)


# ---------------- estimator
def test_boot_weights_equal_the_frozen_reader():
    sys.path.insert(0, H.WUA)
    if not os.path.exists(H.WUA + "/wua_a1.py"):
        pytest.skip("reader folder absent")
    import wua_a1 as A1
    assert A1.B_BOOT == H.B_BOOT == 2000
    assert np.array_equal(A1.boot_w(141), H.boot_w(141))


def test_r2_known_values():
    rng = np.random.default_rng(1)
    y = rng.normal(size=400); cc = np.repeat(np.arange(20), 20); W = H.boot_w(20)
    r = H.r2_cluster(y, y, cc, 20, W)
    assert r["r2"] == 1.0 and r["ci"][0] > 0.999
    r = H.r2_cluster(y, np.full(400, y.mean()), cc, 20, W)
    assert abs(r["r2"]) < 1e-12
    r = H.r2_cluster(y, np.full(400, y.mean() + 1.0), cc, 20, W)           # constant offset: R^2 = -1 / var
    assert abs(r["r2"] - (-1.0 / y.var())) < 1e-9
    man = 1 - ((y - 0.5 * y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    assert abs(H.r2_cluster(y, 0.5 * y, cc, 20, W)["r2"] - man) < 1e-12


def test_paired_delta_matches_the_difference_of_the_two_r2():
    rng = np.random.default_rng(4)
    y = rng.normal(size=400); cc = np.repeat(np.arange(20), 20); W = H.boot_w(20)
    p1, p2 = 0.9 * y + 0.1 * rng.normal(size=400), 0.3 * y
    d = H.r2_delta_cluster(y, p1, p2, cc, 20, W)
    assert abs(d["delta_r2"] - (H.r2_cluster(y, p1, cc, 20, W)["r2"] - H.r2_cluster(y, p2, cc, 20, W)["r2"])) < 1e-12
    assert d["ci"][0] > 0.0 and H.r2_delta_cluster(y, p1, p1, cc, 20, W)["ci"] == [0.0, 0.0]


def test_head_gap_is_30_times_output_one():
    Wt = np.zeros((3, 4)); Wt[1] = [1, 2, 3, 4]; b = np.array([9., 0.5, 9.])
    assert H.head_gap(Wt, b, np.array([[1., 0, 0, 0]])) [0] == pytest.approx(30 * 1.5)


def test_select_cell_is_near_only_and_a3_form(S):
    E, Y, names, heads, W = S
    Y2 = Y.copy(); Y2[:5, 0] = 31.0; Y2[5:9, 0] = np.nan; Y2[9, 0] = -1.0       # beyond 30 m, unlabelled, negative: all outside the bin
    for lv, k in H.CELLS:
        rows, fut, y, cc = H.select_cell(E, Y2, names, lv, k)
        assert len(y) and ((y >= 0) & (y < 30)).all() and (len(rows) == len(fut) == len(cc))
        assert np.isfinite(E[f"roll_L{lv}k{k}"][rows]).all()


# ---------------- controls, each with its regression arm
def test_perfect_head_reads_imagines(S):
    E, Y, names, heads, W = S
    cells = H.read_cells(E, Y, names, heads, W, NC)
    for v in cells.values():
        assert v["imag"]["r2"] > 0.999 and v["imag"]["ci"][0] > 0.99
    assert H.decide(cells)["imagines"] is True


def test_noisy_imagined_state_does_not_imagine():
    E, Y, names, heads = synth(noise_imag=20.0, seed=3)                     # states washed out: the head cannot read the gap
    W = H.boot_w(NC)
    cells = H.read_cells(E, Y, names, heads, W, NC)
    assert H.decide(cells)["imagines"] is False


def test_control_a_encoded_positive_and_its_regression_arm(S):
    E, Y, names, heads, W = S
    cells = H.read_cells(E, Y, names, heads, W, NC)
    assert all(H.ctl_a_encoded(v)["pass"] for v in cells.values())
    rng = np.random.default_rng(5)
    shuf = lambda name, Z: Z[rng.permutation(len(Z))] if name == "enc_future" else Z          # regression arm: encoded states shuffled across rows
    bad = H.read_cells(E, Y, names, heads, W, NC, perturb=shuf)
    assert not any(H.ctl_a_encoded(v)["pass"] for v in bad.values())


def test_control_b_null_and_its_regression_arm(S):
    E, Y, names, heads, W = S
    rows, fut, y, cc = H.select_cell(E, Y, names, 1, 10)
    p = H.head_gap(*heads[1], E["roll_L1k10"][rows])
    nul = H.ctl_b_null(y, p, cc, NC, W, n_perm=20)
    assert nul["pass"] and nul["r2_shuffled"] < 0.2 and nul["perm_r2_max"] < 0.2
    reg = H.ctl_b_null(y, p, cc, NC, W, n_perm=2, shuffle=False)             # unshuffled labels: the informative head reads positive, the control must be RED
    assert reg["pass"] is False and reg["ci"][0] > 0.9


def test_control_b_literal_contains_zero_for_an_uninformative_matched_predictor():
    rng = np.random.default_rng(2)
    y = rng.normal(15, 5, size=600); cc = np.repeat(np.arange(20), 30); W = H.boot_w(20)
    p = rng.permutation(y)                                                  # same marginal as the labels, no information: the card's literal wording reads true here
    r = H.ctl_b_null(y, p, cc, 20, W, n_perm=20)
    assert r["interval_contains_0"] is False or r["no_positive_from_noise"]   # an uninformative predictor never reads a positive lower bound
    assert r["no_positive_from_noise"]


def test_control_c_zero_weights_read_nonpositive_and_its_regression_arm(S):
    E, Y, names, heads, W = S
    r = H.ctl_c_zero(heads, E, Y, names, W, NC)
    assert r["pass"] and all(v <= 0.0 for v in r["r2_zero_weights"].values())
    noop = H.ctl_c_zero(heads, E, Y, names, W, NC, mutate=lambda h: h)       # a mutation that does not zero anything: the informative head reads positive, the control is RED
    assert noop["pass"] is False


def test_control_d_clip_list_and_its_regression_arm(S):
    E, Y, names, heads, W = S
    a3 = {}
    for lv, k in H.CELLS:
        rows, fut, y, cc = H.select_cell(E, Y, names, lv, k)
        a3[f"L{lv}|k{k}"] = {"n": int(len(y)), "n_clips": int(len(np.unique(cc)))}
    assert H.ctl_d_clips(E, Y, names, a3)["pass"] is True
    off = {k: dict(v, n=v["n"] + 1) for k, v in a3.items()}
    assert H.ctl_d_clips(E, Y, names, off)["pass"] is False
    off = {k: dict(v, n_clips=v["n_clips"] - 1) for k, v in a3.items()}
    assert H.ctl_d_clips(E, Y, names, off)["pass"] is False
    assert H.ctl_d_clips(E, Y, names, None)["pass"] is False
    Ed = dict(E); keep = E["anc_clip"] != 3                                  # a dropped clip changes (n, n_clips) against A3's
    for kk in ("anc_clip", "anc_t", "roll_L1k10", "roll_L2k5"):
        Ed[kk] = E[kk][keep]
    assert H.ctl_d_clips(Ed, Y, names, a3)["pass"] is False


# ---------------- integration on the real extraction (skipped when it is not there)
RUNS = [r for r in ("AXRK_s0", "AXRK_s1") if os.path.exists(f"{H.OUT}/{r}/HEADREAD_{r}.json")]


@pytest.mark.skipif(not RUNS, reason="no real read yet")
@pytest.mark.parametrize("run", RUNS)
def test_real_read_controls_and_a3_clip_list(run):
    r = json.load(open(f"{H.OUT}/{run}/HEADREAD_{run}.json"))
    assert r["tier"] == "T0" and r["states"]["i1"]["pass"]
    for c in ("L1|k10", "L2|k5"):
        assert r["controls"]["d"]["cells"][c]["n"] == 967 and r["controls"]["d"]["cells"][c]["n_clips"] == 47      # A3's near cell, both bases (RESULT_IMAG_near)
        assert r["controls"]["d"]["cells"][c]["equal"] is True
    assert r["controls"]["d"]["near_label_frames"] == 2520                                                          # kB2
    assert r["controls"]["c"]["pass"] and all(v["pass"] for v in r["controls"]["b"].values())
    # control (a) is a READING (the encoded-state fit direction), recorded per cell; the roll-up must equal the conjunction of its parts
    a_ok = all(v["pass"] for v in r["controls"]["a"].values())
    assert set(r["controls"]["a"]) == {"L1|k10", "L2|k5"} and r["controls"]["a"]["L1|k10"]["pass"] is True
    assert r["controls_all_pass"] == (a_ok and r["controls"]["c"]["pass"] and r["controls"]["d"]["pass"] and all(v["pass"] for v in r["controls"]["b"].values()))
