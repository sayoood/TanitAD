"""Synthetic tests for regret_l2.py: known-value controls, first-worse-term order, additivity, the 25 % bar, and a cross-check against
the frozen oracle_decomp.py rule written out in plain Python."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regret_l2 as R  # noqa: E402


def pdms(lab):
    w = (5 * lab["ep"] + 5 * lab["ttc"] + 2 * lab["c"]) / 12
    return lab["nc"] * lab["dac"] * lab["ddc"] * w


def rand_lab(n=300, seed=1):
    rng = np.random.default_rng(seed)
    lab = {k: (rng.random((n, 64)) > 0.1).astype(np.float64) for k in ("nc", "dac", "ddc", "ttc", "c")}
    lab["nc"] = np.where(rng.random((n, 64)) < 0.05, 0.5, lab["nc"])
    lab["ep"] = rng.random((n, 64))
    lab["pdms"] = pdms(lab)
    return lab


def plain(lab, pick):
    """oracle_decomp.py's loop, verbatim logic."""
    out = []
    for t in range(len(pick)):
        pd = list(lab["pdms"][t]); i = int(pick[t]); m = max(pd); j = pd.index(m)
        c = -1
        if m - pd[i] > 1e-9:
            c = len(R.ORDER)
            for q, k in enumerate(R.ORDER):
                if lab[k][t][i] < lab[k][t][j] - 1e-9:
                    c = q; break
        out.append(c)
    return np.array(out)


def test_oracle_pick_has_zero_regret():
    lab = rand_lab()
    d = R.decompose(lab, lab["pdms"].argmax(1))
    assert np.all(d["regret"] == 0) and np.all(d["cause"] == -1)
    s = R.summarize(d, np.array(["L%d" % (i % 7) for i in range(300)]))
    assert s["mean_regret_x100"] == 0 and s["tokens_with_regret"] == 0


def test_matches_frozen_rule():
    lab = rand_lab()
    pick = np.random.default_rng(3).integers(0, 64, 300)
    d = R.decompose(lab, pick)
    assert np.array_equal(d["cause"], plain(lab, pick))


def test_additive():
    lab = rand_lab()
    pick = np.random.default_rng(4).integers(0, 64, 300)
    s = R.summarize(R.decompose(lab, pick), np.array(["L%d" % (i % 11) for i in range(300)]))
    tot = sum(v["regret_x100"] for v in s["by_first_worse_term"].values())
    assert abs(tot - s["mean_regret_x100"]) < 1e-9
    assert abs(sum(v["share"] for v in s["by_first_worse_term"].values()) - 1) < 1e-9
    assert s["by_first_worse_term"]["none"]["tokens"] == 0          # PDMS is a function of the subs: no regret without a worse sub


def test_order_dac_before_ep():
    n = 1
    lab = {k: np.ones((n, 64)) for k in ("nc", "dac", "ddc", "ttc", "c")}
    lab["ep"] = np.full((n, 64), 0.5); lab["ep"][0, 0] = 1.0
    lab["dac"][0, 1] = 0.0; lab["ep"][0, 1] = 0.2                    # pick 1: worse on dac AND ep -> charged to dac
    lab["pdms"] = pdms(lab)
    d = R.decompose(lab, np.array([1]))
    assert R.ORDER[d["cause"][0]] == "dac"
    d2 = R.decompose(lab, np.array([2]))                             # pick 2: safe, slower -> ep
    assert R.ORDER[d2["cause"][0]] == "ep"


def test_ep_bar():
    n = 4
    lab = {k: np.ones((n, 64)) for k in ("nc", "dac", "ddc", "ttc", "c")}
    lab["ep"] = np.ones((n, 64)); lab["ep"][:, 1] = 0.0               # proposal 1: progress miss
    lab["ttc"][:, 2] = 0.0                                           # proposal 2: ttc miss
    lab["pdms"] = pdms(lab)
    log = np.array(["a", "b", "c", "d"])
    s1 = R.summarize(R.decompose(lab, np.array([1, 2, 2, 2])), log)  # ep regret 5/12, ttc 3 x 5/12 -> share 0.25 exactly
    assert abs(s1["ep_share"] - 0.25) < 1e-12 and s1["ep_decision"].startswith("EP-HEAD-L2 ELIGIBLE")
    s2 = R.summarize(R.decompose(lab, np.array([0, 2, 2, 2])), log)
    assert s2["ep_share"] == 0 and s2["ep_decision"].startswith("EP LEVER CLOSED")


def test_mutation_order_goes_red():
    """Deliberate regression: an order with ep first must disagree with the frozen rule on a token worse on both dac and ep."""
    lab = {k: np.ones((1, 64)) for k in ("nc", "dac", "ddc", "ttc", "c")}
    lab["ep"] = np.full((1, 64), 0.5); lab["ep"][0, 0] = 1.0; lab["dac"][0, 1] = 0.0; lab["ep"][0, 1] = 0.2
    lab["pdms"] = pdms(lab)
    keep = R.ORDER
    try:
        R.ORDER = ("ep", "nc", "dac", "ddc", "ttc", "c")
        bad = R.decompose(lab, np.array([1]))["cause"]
    finally:
        R.ORDER = keep
    assert not np.array_equal(bad, plain(lab, np.array([1])))


if __name__ == "__main__":
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try:
                f(); print("PASS", k)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", k, repr(e))
    print("ZZREGRET_TESTS_PASS" if fails == 0 else f"ZZREGRET_TESTS_FAIL {fails}")
    sys.exit(1 if fails else 0)
