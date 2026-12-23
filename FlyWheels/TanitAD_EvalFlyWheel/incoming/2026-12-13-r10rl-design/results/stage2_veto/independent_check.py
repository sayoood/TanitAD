"""Independent recompute of the veto arm's stage-2 pick gains from the dumps (own loader, own bootstrap; shares no code with r10rl_read.py), and the card's report-only veto - s0 comparison."""
import glob, json, sys
import numpy as np
V = "/home/nvidia/r8ns/nt/r10rl_kit/b941030da7dc/stage2/dumps/"; S = "/home/nvidia/r8ns/nt/r10rl_kit/d3e50e9a3666/stage2/dumps/"
def load(d):
    o = {}
    for f in sorted(glob.glob(d + "/part_*.npz")):
        z = np.load(f)
        t = z["fan_terms"][np.arange(len(z["pick"])), z["pick"]].astype(np.float64)
        for tok, log, x in zip(z["token"], z["log_name"], t): o[str(tok)] = (str(log), x)
    return o
def pdms(x, order):  # NAVSIM v1.1: NC * DAC * (5 TTC + 5 EP + 2 C) / 12
    q = {k: x[:, i] for i, k in enumerate(order)}
    return 100 * q["NC"] * q["DAC"] * (5 * q["TTC"] + 5 * q["EP"] + 2 * q["C"]) / 12
def paired(a, b, order, seed=7, B=4000):
    k = sorted(a); assert k == sorted(b)
    xa, xb = np.stack([a[t][1] for t in k]), np.stack([b[t][1] for t in k])
    logs = np.array([a[t][0] for t in k]); assert all(a[t][0] == b[t][0] for t in k)
    cols = dict(PDMS=pdms(xb, order) - pdms(xa, order)); cols.update({n: 100 * (xb[:, i] - xa[:, i]) for i, n in enumerate(order)})
    u, inv = np.unique(logs, return_inverse=True); cnt = np.bincount(inv); rng = np.random.default_rng(seed); w = rng.multinomial(len(u), np.ones(len(u)) / len(u), size=B)
    out = {}
    for n, d in cols.items():
        s = np.bincount(inv, weights=d); m = (w @ s) / (w @ cnt); out[n] = (d.mean(), *np.quantile(m, [.025, .975]))
    s = np.bincount(inv, weights=cols["PDMS"]); loo = (s.sum() - s) / (cnt.sum() - cnt)
    return len(k), len(u), out, (loo.min(), loo.max()), cols["PDMS"], k
order = ["NC", "DAC", "TTC", "C", "EP"]  # checked against the dump: comfort is the column that reads 100 exactly
x = load(V + "hold_base_s0"); m = np.stack([v[1] for v in x.values()]).mean(0) * 100; print("base hold s0 term means", np.round(m, 3), "order assumed", order)
res = {}
for st in ("sample", "hold"):
    for sd in ("s0", "s1"):
        n, g, o, loo, d, k = paired(load(V + f"{st}_base_{sd}"), load(V + f"{st}_rl_{sd}"), order); res[st, sd] = d
        print(f"VETO-BASE {st} {sd} n={n} logs={g} loo[{loo[0]:.4f},{loo[1]:.4f}]", " ".join(f"{a} {v[0]:+.4f}[{v[1]:+.3f},{v[2]:+.3f}]" for a, v in o.items()))
    print("   mean of seeds %.4f" % ((res[st, "s0"].mean() + res[st, "s1"].mean()) / 2))
for st in ("sample", "hold"):
    for sd in ("s0", "s1"):
        n, g, o, loo, d, k = paired(load(S + f"{st}_rl_{sd}"), load(V + f"{st}_rl_{sd}"), order)
        print(f"VETO-S0FINAL {st} {sd} n={n}", " ".join(f"{a} {v[0]:+.4f}[{v[1]:+.3f},{v[2]:+.3f}]" for a, v in o.items()))
a = load(V + "hold_base_s0"); n, g, o, *_ = paired(a, a, order); print("CONTROL self", o["PDMS"])
