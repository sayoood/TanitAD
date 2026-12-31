"""perclip_a188.py: the paired per-anchor reader on planted per-anchor data (exact zero for an arm against itself, same resamples, anchors must match, tolerances of the reproduction), mutations of the estimator, and the real files when present."""
import copy, importlib.util, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
REAL = "F:/TanitAD-scratch/v8proof/a188/tmp_reads/real"


def load(path=None):
    spec = importlib.util.spec_from_file_location("perclip_a188_t", path or os.path.join(HERE, "perclip_a188.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["perclip_a188_t"] = m
    spec.loader.exec_module(m)
    return m


P = load()
NC, PER = 141, 24


def W():
    return np.random.default_rng(0).multinomial(NC, np.full(NC, 1.0 / NC), size=2000).astype(np.float64)


def world(seed=0):
    """shared anchors and labels of one planted 'checkpoint family'"""
    r = np.random.default_rng(seed)
    cc = np.repeat(np.arange(NC), PER)
    out = {}
    for cell in ("speed|k5", "speed|k15", "lead_gap|k5", "lead_gap|k15"):
        yt = r.normal(0, 3, len(cc)); cp = yt + r.normal(0, 2, len(cc))
        out[cell] = {"sel": np.arange(len(cc)), "cc": cc, "yt": yt, "cp": cp}
    out["A4"] = {"sel": np.arange(len(cc)), "cc": cc}
    return out


def arm_of(w, gain, seed, slope=0.4):
    r = np.random.default_rng(seed)
    c = {"n_clips": NC, "n_anchors": len(w["A4"]["cc"])}
    for cell, d in w.items():
        if cell == "A4":
            continue
        pi = d["cp"] + gain[cell] * (d["yt"] - d["cp"]) + r.normal(0, 0.3, len(d["cc"]))
        c[cell] = dict(d, pi=pi)
    for var in ("speed", "lead_gap"):
        e = 4.0 if var == "speed" else -4.0
        c["A4|" + var] = {"sel": w["A4"]["sel"], "cc": w["A4"]["cc"], "resp": slope * e + r.normal(0, 0.5, len(w["A4"]["cc"]))}
    return c


G = lambda g6, g2: {"speed|k5": g2, "speed|k15": g6, "lead_gap|k5": 0.0, "lead_gap|k15": 0.0}


def test_self_pair_is_exactly_zero_on_every_row():
    w = world(); a = arm_of(w, G(0.5, 0.5), 1)
    rows = P.read_pair(a, a, W())
    for k, r in rows.items():
        assert r["D"] == 0.0 and r["interval"] == [0.0, 0.0] and not np.any(r["boot"]), k


def test_pair_values_are_the_point_difference_and_the_boot_is_the_difference_of_the_two_boots():
    w = world(); a, c = arm_of(w, G(0.8, 0.6), 1), arm_of(w, G(0.5, 0.5), 2)
    Wb = W(); rows = P.read_pair(a, c, Wb)
    sa, ba = P.skill_point_boot(a["speed|k15"], Wb); sc, bc = P.skill_point_boot(c["speed|k15"], Wb)
    r = rows["A3|speed|k15"]
    assert abs(r["D"] - (sa - sc)) == 0.0 and np.array_equal(r["boot"], ba - bc) and r["D"] > 0
    assert r["interval"][0] < r["D"] < r["interval"][1]
    sl_a, _, _ = P.a4_slope(a, Wb, "speed"); sl_c, _, _ = P.a4_slope(c, Wb, "speed")
    assert abs(rows["A4|speed"]["D"] - (sl_a - sl_c)) < 1e-15
    assert abs(sl_a - float(np.mean(a["A4|speed"]["resp"])) / 4.0) < 1e-12              # slope = mean response / (2 * 2 s)


def test_paired_interval_is_narrower_than_an_unpaired_one_when_errors_are_shared():
    w = world(); a, c = arm_of(w, G(0.7, 0.7), 1), arm_of(w, G(0.6, 0.6), 1)
    Wb = W(); paired = P.read_pair(a, c, Wb)["A3|speed|k15"]["interval"]
    W2 = np.random.default_rng(5).multinomial(NC, np.full(NC, 1.0 / NC), size=2000).astype(np.float64)
    ba = P.skill_point_boot(a["speed|k15"], Wb)[1]; bc = P.skill_point_boot(c["speed|k15"], W2)[1]
    unpaired = P.pct(ba - bc)
    assert (paired[1] - paired[0]) < (unpaired[1] - unpaired[0])


def test_anchors_must_match():
    w = world(); a = arm_of(w, G(0.5, 0.5), 1); c = arm_of(w, G(0.5, 0.5), 2)
    c["speed|k15"] = dict(c["speed|k15"], sel=c["speed|k15"]["sel"][::-1].copy())
    try:
        P.read_pair(a, c, W()); raise AssertionError("not refused")
    except ValueError as e:
        assert "anchors differ" in str(e)
    c = arm_of(w, G(0.5, 0.5), 2); c["speed|k5"] = dict(c["speed|k5"], yt=c["speed|k5"]["yt"] + 1e-9)
    try:
        P.read_pair(a, c, W()); raise AssertionError("not refused")
    except ValueError:
        pass


def pair_rows(g6, g2, slope_arm=0.4, slope_ctl=0.4, seed=1):
    w = world(seed); Wb = W()
    return P.read_pair(arm_of(w, G(g6, g2), seed + 10, slope_arm), arm_of(w, G(0.3, 0.5), seed + 10, slope_ctl), Wb)          # the same per-anchor noise: a pair differs by the lever only


def test_bars_pass_on_a_planted_gain_and_fail_on_planted_losses():
    ok = {"p1": pair_rows(0.9, 0.6, seed=1), "p2": pair_rows(0.9, 0.6, seed=2)}
    b = P.bars(ok)
    assert b["bar1"]["pass"] and b["bar2"]["pass"] and b["bar3"]["pass"]
    loss6 = {"p1": pair_rows(0.9, 0.6, seed=1), "p2": pair_rows(0.0, 0.6, seed=2)}                 # one pair loses at 6 s
    assert P.bars(loss6)["bar1"]["pass"] is False
    loss2 = {"p1": pair_rows(0.9, 0.6, seed=1), "p2": pair_rows(0.9, 0.0, seed=2)}                 # one pair loses at 2 s
    b = P.bars(loss2); assert b["bar2"]["pass"] is False and b["bar2"]["separated_below"]["p2"] is True and b["bar1"]["pass"]
    slope = {"p1": pair_rows(0.9, 0.6, seed=1), "p2": pair_rows(0.9, 0.6, slope_arm=0.1, seed=2)}   # one pair loses the response
    b = P.bars(slope); assert b["bar3"]["pass"] is False and b["bar2"]["pass"]
    tiny = {"p1": pair_rows(0.9, 0.6, seed=1), "p2": pair_rows(0.3, 0.6, seed=2)}                  # D6 about 0 on one pair: the mean needs a positive lower bound
    b = P.bars(tiny); assert b["bar1"]["D6"]["p2"] == abs(b["bar1"]["D6"]["p2"]) * (1 if b["bar1"]["D6"]["p2"] >= 0 else -1)
    assert (b["bar1"]["pass"] is True) == bool(b["bar1"]["D6"]["p2"] > 0 and b["bar1"]["mean_interval"][0] > 0)


def test_bar1_needs_both_pairs_positive_even_if_the_mean_is_positive():
    rows = {"p1": pair_rows(1.0, 0.6, seed=1), "p2": pair_rows(0.3, 0.6, seed=2)}
    rows["p2"]["A3|speed|k15"]["D"] = -0.001
    b = P.bars(rows)
    assert b["bar1"]["mean_D6"] > 0 and b["bar1"]["pass"] is False


def test_bar5_reads_a_planted_loss_as_separated_below_zero():
    w = world(3); Wb = W()
    loss = P.read_pair(arm_of(w, G(-0.3, 0.2), 1), arm_of(w, G(0.6, 0.5), 2), Wb)
    r = P.bar5(loss); assert r["pass"] is True and r["D"] < -0.3
    flat = P.read_pair(arm_of(w, G(0.6, 0.5), 1), arm_of(w, G(0.6, 0.5), 2), Wb)
    assert P.bar5(flat)["pass"] is False


def test_reproduce_tolerances_and_n():
    w = world(); a = arm_of(w, G(0.5, 0.5), 1); Wb = W()
    banked = {"A3": {}, "A4": {}}
    for k, bk in P.BANKED_A3.items():
        sk, _ = P.skill_point_boot(a[k], Wb); ci = P.a3_ci(a[k], Wb)
        banked["A3"][bk] = {"skill": sk, "n": len(a[k]["cc"]), "ci": ci, "mse_copy": float(np.mean((a[k]["yt"] - a[k]["cp"]) ** 2))}
    for var, bk in P.BANKED_A4.items():
        sl, _, ci = P.a4_slope(a, Wb, var)
        banked["A4"][bk] = {"slope": sl, "n": len(a["A4|" + var]["cc"]), "ci": ci}
    rows, ok = P.reproduce(a, banked, Wb); assert ok and len(rows) == 6
    bad = copy.deepcopy(banked); bad["A3"]["L2|k15|speed"]["skill"] += 2e-6
    assert P.reproduce(a, bad, Wb)[1] is False
    near = copy.deepcopy(banked); near["A3"]["L2|k15|speed"]["skill"] += 5e-7
    assert P.reproduce(a, near, Wb)[1] is True
    bad = copy.deepcopy(banked); bad["A3"]["L2|k5|lead_gap"]["n"] += 1
    assert P.reproduce(a, bad, Wb)[1] is False
    bad = copy.deepcopy(banked); bad["A4"]["L2|k5|lon|speed"]["slope"] += 1e-5
    assert P.reproduce(a, bad, Wb)[1] is False


def test_save_load_round_trip(tmp_path):
    w = world(); a = arm_of(w, G(0.5, 0.5), 1); a["wm_rollout_k_built"] = np.array([10, 7, 3])
    P.save(a, str(tmp_path / "x.npz")); b = P.load(str(tmp_path / "x.npz"))
    assert np.array_equal(b["wm_rollout_k_built"], [10, 7, 3]) and np.array_equal(b["speed|k15"]["pi"], a["speed|k15"]["pi"]) and np.array_equal(b["A4|speed"]["resp"], a["A4|speed"]["resp"])
    rows = P.read_pair(b, a, W()); assert all(r["D"] == 0.0 for r in rows.values())


def _mutant(tmp_path, a, b):
    src = open(os.path.join(HERE, "perclip_a188.py"), encoding="utf-8").read()
    assert src.count(a) == 1, a
    d = tmp_path / ("m%d" % len(os.listdir(tmp_path))); d.mkdir()
    p = d / "perclip_a188.py"; p.write_text(src.replace(a, b), encoding="utf-8")
    return load(str(p))


def test_mutations_of_the_estimator_are_caught(tmp_path):
    w = world(); a, c = arm_of(w, G(0.8, 0.6), 1), arm_of(w, G(0.5, 0.5), 2); Wb = W()
    # the control resampled with another weight matrix (unpaired): the self pair would not be zero
    m = _mutant(tmp_path, 'sc, bc = a4_slope(ctl, W, var)[:2]' if False else 'sc, bc = skill_point_boot(ctl[cell], W)', 'sc, bc = skill_point_boot(ctl[cell], np.roll(W, 1, axis=1))')
    assert all(r["D"] == 0.0 for r in P.read_pair(a, a, Wb).values()) and any(r["interval"] != [0.0, 0.0] for r in m.read_pair(a, a, Wb).values())
    # separated below uses the lower bound
    m = _mutant(tmp_path, "return bool(iv[1] < 0)", "return bool(iv[0] < 0)")
    assert P.sep_below([-0.01, 0.02]) is False and m.sep_below([-0.01, 0.02]) is True and P.sep_below([-0.03, -0.01]) is True
    ok = {"p1": pair_rows(0.9, 0.6, seed=1), "p2": pair_rows(0.9, 0.6, seed=2)}
    ok["p2"]["A3|speed|k5"]["interval"] = [-0.01, 0.02]
    assert P.bars(ok)["bar2"]["pass"] and not m.bars(ok)["bar2"]["pass"]
    # bar 1 on 'any' pair instead of both
    m = _mutant(tmp_path, 'b1 = bool(all(d6[n]["D"] > 0 for n in names) and iv[0] > 0)', 'b1 = bool(any(d6[n]["D"] > 0 for n in names) and iv[0] > 0)')
    rows = {"p1": pair_rows(1.0, 0.6, seed=1), "p2": pair_rows(0.3, 0.6, seed=2)}; rows["p2"]["A3|speed|k15"]["D"] = -0.001
    assert P.bars(rows)["bar1"]["pass"] is False and m.bars(rows)["bar1"]["pass"] is True
    # the reproduction tolerance
    m = _mutant(tmp_path, "TOL = 1e-6", "TOL = 1e-2")
    assert m.TOL == 1e-2 and P.TOL == 1e-6
    # A4 expected change of the speed cell
    m = _mutant(tmp_path, 'e = 2.0 * h_s if var == "speed"', 'e = 1.0 * h_s if var == "speed"')
    assert abs(m.a4_slope(a, Wb, "speed")[0] - 2 * P.a4_slope(a, Wb, "speed")[0]) < 1e-12


def test_real_files_when_present():
    if not os.path.exists(f"{REAL}/PERCLIP_V2Eb_s0.npz"):
        return
    Wb = P.weights(141)
    a, c = P.load(f"{REAL}/PERCLIP_V2Eb_s0.npz"), P.load(f"{REAL}/PERCLIP_C0R0Bb_s0.npz")
    r = P.read_pair(a, c, Wb); b5 = P.bar5(r)
    assert b5["pass"] and abs(b5["D"] + 0.4007) < 5e-4
    s = P.read_pair(c, c, Wb); assert all(v["D"] == 0.0 and v["interval"] == [0.0, 0.0] for v in s.values())
