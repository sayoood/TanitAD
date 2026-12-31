"""l2_probe.py -- PREREG_L2_PROBE.md (sha256 8a032a66..., frozen 2026-12-08T00:57:31Z): does h (the input of V8FMini.head_o) carry the coming
speed change beyond the own kinematic state?  CPU, sklearn ridge, episode-grouped CV, paired episode-cluster bootstrap.
usage: python -I l2_probe.py [--out RESULT_L2_PROBE.json] [--B 2000]"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
REPR = os.path.dirname(HERE) + "/repr"
SEEDS = {"T6_s0": REPR + "/REPR_T6_s0.npz", "T6_s1": REPR + "/REPR_T6_s1.npz"}
ALPHAS = np.logspace(-2, 4, 13)
PREREG = HERE + "/PREREG_L2_PROBE.md"
PREREG_SHA = "8a032a663df667817fbe4690769103071add40a48b9ea95a6147ceede8cca4a3"


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load(p):
    z = np.load(p)
    d = {k: np.asarray(z[k]) for k in ("ci", "t0", "own", "logged", "gt", "feat")}
    o = np.lexsort((d["t0"], d["ci"]))                       # windows sorted by (episode, t0): same order in both seeds
    return {k: v[o] for k, v in d.items()}


def build(d):
    lg, gt, own = d["logged"], d["gt"], d["own"]
    y6 = gt[:, 29, 0] / 6.0 - lg[:, -1, 3]
    y3 = gt[:, 14, 0] / 3.0 - lg[:, -1, 3]
    v = own[:, -1, 3]
    a = (own[:, -1, 3] - own[:, -2, 3]) / 0.2
    r = wrap(own[:, -1, 2] - own[:, -2, 2]) / 0.2
    return y6, y3, np.stack([v, a, r], 1), v


def fit_pred(Xtr, ytr, Xte, al):
    sc = StandardScaler().fit(Xtr)
    return Ridge(alpha=al).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))


def pick_alpha(X, y, g):
    best, bs = None, np.inf
    for al in ALPHAS:
        sse = 0.0
        for tr, te in GroupKFold(4).split(X, y, g):
            sse += float(((fit_pred(X[tr], y[tr], X[te], al) - y[te]) ** 2).sum())
        if sse < bs:
            bs, best = sse, float(al)
    return best


def oof(X, y, g):
    pred, als = np.empty_like(y), []
    for tr, te in GroupKFold(5).split(X, y, g):
        al = pick_alpha(X[tr], y[tr], g[tr])          # tuned inside the training fold only; the test fold never tunes
        als.append(al)
        pred[te] = fit_pred(X[tr], y[tr], X[te], al)
    return pred, als


def r2(y, p, idx=None):
    if idx is not None:
        y, p = y[idx], p[idx]
    return float(1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def block_permute(y, g, rng):
    """episode-to-target-block map permuted: blocks of y in a permuted episode order, concatenated and assigned to the windows in (episode, t0) order"""
    eps = np.unique(g)
    blocks = [y[g == e] for e in rng.permutation(eps)]
    return np.concatenate(blocks)


def name_of(dm, lo, hi, r2b_mean, per_seed):
    if lo >= 0.05 and r2b_mean >= 0.20 and all(x >= 0.05 for x in per_seed):
        return "VISION-CARRIES"
    if hi < 0.02:
        return "VISION-BLIND"
    return "UNRESOLVED"


def boot(ys, preds, g, B, seed=0):
    """paired episode-cluster bootstrap: the same episode resample for every seed and model; returns dict of arrays of stats per draw"""
    eps = np.unique(g)
    rows = {e: np.flatnonzero(g == e) for e in eps}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        idx = np.concatenate([rows[e] for e in rng.choice(eps, len(eps), replace=True)])
        out.append({k: r2(ys[k[0]], p, idx) for k, p in preds.items()})
    return out


def analyse(ys, pa, pb, g, B):
    """ys[s], pa[s], pb[s] per seed -> point stats, CI, name"""
    seeds = sorted(ys)
    d_point = {s: r2(ys[s], pb[s]) - r2(ys[s], pa[s]) for s in seeds}
    r2b = {s: r2(ys[s], pb[s]) for s in seeds}
    r2a = {s: r2(ys[s], pa[s]) for s in seeds}
    preds = {}
    for s in seeds:
        preds[(s, "a")], preds[(s, "b")] = pa[s], pb[s]
    draws = boot(ys, preds, g, B)
    dm_draws = np.array([np.mean([dr[(s, "b")] - dr[(s, "a")] for s in seeds]) for dr in draws])
    lo, hi = [float(x) for x in np.percentile(dm_draws, [2.5, 97.5])]
    dm = float(np.mean(list(d_point.values())))
    r2b_mean = float(np.mean(list(r2b.values())))
    return {"dR2_mean": dm, "ci95": [lo, hi], "dR2_per_seed": d_point, "R2_b_per_seed": r2b, "R2_a_per_seed": r2a, "R2_b_mean": r2b_mean,
            "name": name_of(dm, lo, hi, r2b_mean, list(d_point.values()))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE + "/RESULT_L2_PROBE.json")
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args(argv)
    t0 = time.time()
    sha = hashlib.sha256(open(PREREG, "rb").read()).hexdigest()
    assert sha == PREREG_SHA, f"prereg changed: {sha}"
    D = {s: load(p) for s, p in SEEDS.items()}
    # C4 integrity
    keys_equal = all(np.array_equal(D["T6_s0"][k], D["T6_s1"][k]) for k in ("ci", "t0"))
    n = {s: int(len(d["ci"])) for s, d in D.items()}
    finite = all(np.isfinite(d[k]).all() for d in D.values() for k in ("own", "logged", "gt", "feat"))
    n_ep = int(len(np.unique(D["T6_s0"]["ci"])))
    c4 = {"keys_equal": bool(keys_equal), "n": n, "finite": bool(finite), "n_episodes": n_ep,
          "pass": bool(keys_equal and finite and all(v == 1271 for v in n.values()) and n_ep == 141)}
    g = D["T6_s0"]["ci"]
    Y6, Y3, PA6, PB6, PA3, PB3, C1, C2, PB_pl, alphas = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
    for s, d in D.items():
        y6, y3, kin, v = build(d)
        h = d["feat"].astype(np.float64)
        Y6[s], Y3[s] = y6, y3
        PA6[s], al_a = oof(kin, y6, g)
        PB6[s], al_b = oof(np.hstack([h, kin]), y6, g)
        PA3[s], _ = oof(kin, y3, g)
        PB3[s], _ = oof(np.hstack([h, kin]), y3, g)
        yp = block_permute(y6, g, np.random.default_rng(1))
        pc1, _ = oof(np.hstack([h, kin]), yp, g)
        C1[s] = r2(yp, pc1)
        pc2, _ = oof(h, v, g)
        C2[s] = r2(v, pc2)
        plant = y6 + np.random.default_rng(2).normal(0.0, y6.std(), len(y6))
        PB_pl[s], _ = oof(np.hstack([h, plant[:, None], kin]), y6, g)
        alphas[s] = {"a": al_a, "b": al_b}
        print(f"{s}: fits done {time.time() - t0:.0f} s", flush=True)
    prim = analyse(Y6, PA6, PB6, g, a.B)
    beside3 = analyse(Y3, PA3, PB3, g, a.B)
    planted = analyse(Y6, PA6, PB_pl, g, a.B)
    c1 = {"R2_oof": C1, "limit": 0.02, "pass": all(x <= 0.02 for x in C1.values())}
    c2 = {"R2_oof": C2, "limit": 0.90, "pass": all(x >= 0.90 for x in C2.values())}
    c3 = {"planted_name": planted["name"], "planted": planted, "pass": planted["name"] == "VISION-CARRIES"}
    ok = c1["pass"] and c2["pass"] and c3["pass"] and c4["pass"]
    res = {"prereg": PREREG, "prereg_sha256": sha, "tier": "T1-kin aged P30 replay features (h = head_o input), T6 seeds 0,1; names nothing about driving",
           "estimator": "ridge, 5-fold GroupKFold by episode, alpha by inner 4-fold GroupKFold on the training fold; paired episode-cluster bootstrap over 141 episodes of the fixed OOF predictions, B %d, rng 0, 95 %% percentile; seeds averaged; episode question only" % a.B,
           "evidence_class": "MEASURED, l2_probe.py",
           "controls": {"C1": c1, "C2": c2, "C3": c3, "C4": c4}, "controls_all_pass": bool(ok),
           "primary_y6": prim, "name": prim["name"] if ok else "BLOCKED",
           "beside_y3_names_nothing": beside3, "alphas": alphas,
           "stated_guess_before_data": "dR2 between 0.05 and 0.25 (HYPOTHESIS, PREREG_L2_PROBE)", "wall_s": round(time.time() - t0, 1)}
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({"name": res["name"], "dR2_mean": prim["dR2_mean"], "ci95": prim["ci95"], "controls_all_pass": ok}), flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
