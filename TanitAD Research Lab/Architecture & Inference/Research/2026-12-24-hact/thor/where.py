"""Exploratory: does the gain of P and PL on R1 depend on how close a scene is to a training scene (same street)? And what kind of scene gains?"""
import json, os, sys, lzma, pickle, numpy as np, multiprocessing as mp
T = "/home/nvidia/hact/tree_35faff5189f7"; sys.path[:0] = [T + "/stack", T + "/stack/scripts"]
W = "/home/nvidia/hact/work"; P = {s: dict(np.load(f"{W}/pack_{s}.npz")) for s in ("r1s0", "r1s1", "train")}
L = "/home/nvidia/r8ns/navtrain/navsim_logs/trainval/"
def one(l):
    with open(L + l + ".pkl", "rb") as f: fr = pickle.load(f)
    return [(str(x["token"]), l, *np.asarray(x["ego2global_translation"], float)[:2], float(np.arctan2(*np.asarray(x["ego2global"], float)[[1, 0], [0, 0]])), str(x.get("map_location"))) for x in fr]
if __name__ == "__main__":
    import hact_read as R
    need = {s: P[s]["token"].astype(str) for s in ("r1s0", "train")}
    with mp.get_context("fork").Pool(8) as p: pos = {r[0]: r[2:] for q in p.imap_unordered(one, sorted({str(l) for k in need for l in P[k]["log"]})) for r in q}
    city = {s: np.array([pos[t][3] for t in need[s]]) for s in need}; print("cities", {s: dict(zip(*[x.tolist() for x in np.unique(c, return_counts=True)])) for s, c in city.items()})
    A, B = (np.array([pos[t][:3] for t in need[s]]) for s in ("r1s0", "train")); q = B[:, :2]; near = np.empty(len(A))
    same = np.full(len(A), np.inf)
    for i in range(len(A)):
        h = np.where(city["train"] == city["r1s0"][i], np.hypot(*(q - A[i, :2]).T), np.inf); near[i] = h.min()
        for k in np.flatnonzero(h < 60):
            if abs(np.angle(np.exp(1j * (A[i, 2] - B[k, 2])))) < 0.6: same[i] = min(same[i], np.hypot(*(A[i, :2] - q[k])))
    c1 = city["r1s0"]; log = P["r1s0"]["log"].astype(str); I = {(r, s): np.load(f"{W}/infer/{r}_{s}.npz")["res"] for r in ("P0", "P1", "PL0", "PL1", "B0", "B1") for s in ("r1s0", "r1s1")}
    sc = lambda r, s: R.scores(P[s]["terms"], R.pick(P[s]["key"], I[r, s] if r else None)); m = lambda n: np.mean([sc(f"{n}{t}" if n else None, s) for t in (0, 1) for s in ("r1s0", "r1s1")], 0); S = {n or "planner": m(n) for n in (None, "B", "P", "PL")}
    def ci(d, l, n=2000):
        g = {k: d[l == k] for k in np.unique(l)}; a = np.array([v.sum() for v in g.values()]); c = np.array([len(v) for v in g.values()]); r = np.random.default_rng(0).integers(0, len(a), (n, len(a))); x = a[r].sum(1) / c[r].sum(1); return "%+.2f [%+.2f, %+.2f]" % (d.mean(), *np.percentile(x, [2.5, 97.5]))
    np.savez(f"{W}/where.npz", near=near, same=same, pos=A, token=need["r1s0"])
    print("distance to the nearest training scene, any direction: quantiles 10/50/90 %", np.quantile(near, [.1, .5, .9]).round(1))
    for name, w in (("same street and direction within 20 m", same < 20), ("no training scene in this direction within 60 m", ~np.isfinite(same)), ("no training scene at all within 200 m", near > 200), ("no training scene at all within 1000 m", near > 1000)):
        if w.sum() < 30: print(name, "n", int(w.sum())); continue
        print(f"{name}: {int(w.sum())} scenes, {len(set(log[w]))} logs, planner {S['planner'][w, 5].mean():.2f}", {k: ci((S[k] - S["planner"])[w, 5], log[w]) for k in ("B", "P", "PL")})
    v = P["r1s0"]["v0"]; cmd = P["r1s0"]["cmd"]
    for name, w in (("speed < 2 m/s", v < 2), ("2 to 8", (v >= 2) & (v < 8)), ("over 8", v >= 8), *((c, c1 == c) for c in np.unique(c1)), ("command left", cmd == 0), ("straight", cmd == 1), ("right", cmd == 2)):
        if w.sum() > 30: print(name, int(w.sum()), f"planner {S['planner'][w, 5].mean():.2f}", {k: ci((S[k] - S["planner"])[w, 5], log[w]) for k in ("P", "PL")})
    z = lambda n: 100 * np.mean([(sc(f"{n}{t}" if n else None, s)[:, 5] < 1e-6).mean() for t in (0, 1) for s in ("r1s0", "r1s1")])
    print("scenes with score 0 (collision or off the road), %", {n or "planner": round(z(n), 2) for n in (None, "B", "P", "PL")})
    pk = lambda r, s: R.pick(P[s]["key"], I[r, s] if r else None); print("picks changed, %", {n: round(100 * np.mean([(pk(f"{n}{t}", s) != pk(None, s)).mean() for t in (0, 1) for s in ("r1s0", "r1s1")]), 1) for n in ("B", "P", "PL")})
