"""Exploratory: gain of P and PL over B and over the planner on R2 by distance to HAct's nearest training scene in the same city; and how familiar navtest's streets are."""
import glob, os, pickle, sys, numpy as np, multiprocessing as mp
T = "/home/nvidia/hact/tree_35faff5189f7"; sys.path[:0] = [T + "/stack", T + "/stack/scripts"]
W = "/home/nvidia/hact/work"; P = {s: dict(np.load(f"{W}/pack_{s}.npz")) for s in ("r2", "train")}; L = "/home/nvidia/r8ns/navtrain/navsim_logs/trainval/"
def one(f):
    with open(f, "rb") as h: fr = pickle.load(h)
    return [(str(x["token"]), *np.asarray(x["ego2global_translation"], float)[:2], str(x.get("map_location")), os.path.basename(f)[:-4]) for x in fr]
if __name__ == "__main__":
    import hact_read as R, json
    nt = [f for f in glob.glob("/home/nvidia/r8ns/navtest/navsim_logs/**/*.pkl", recursive=True)]
    with mp.get_context("fork").Pool(8) as p:
        pos = {r[0]: r[1:] for q in p.imap_unordered(one, sorted({L + str(l) + ".pkl" for k in P for l in P[k]["log"]})) for r in q}; pn = {r[0]: r[1:] for q in p.imap_unordered(one, nt) for r in q}
    nk = [t for t in json.load(open("/home/nvidia/r8ns/navtest/frame_bank/index.json"))["tokens"] if t in pn]
    get = lambda d, t: (np.array([d[k][:2] for k in t]), np.array([d[k][2] for k in t])); B, cb = get(pos, P["train"]["token"].astype(str))
    def near(A, ca): return np.array([np.hypot(*(B[cb == ca[i]] - A[i]).T).min() if (cb == ca[i]).any() else np.inf for i in range(len(A))])
    A, ca = get(pos, P["r2"]["token"].astype(str)); d = near(A, ca); N, cn = get(pn, nk); dn = near(N, cn)
    np.savez(f"{W}/where2.npz", r2=d, r2_city=ca, navtest=dn, navtest_city=cn, navtest_token=nk)
    for n, q, c in (("R2", d, ca), ("navtest", dn, cn)): print(n, len(q), "cities", dict(zip(*[x.tolist() for x in np.unique(c, return_counts=True)])), "| distance quantiles 10/50/90/95 %", np.quantile(q, [.1, .5, .9, .95]).round(1), "| share beyond 10, 30, 60, 200 m", [round(float((q > x).mean()), 3) for x in (10, 30, 60, 200)])
    log = P["r2"]["log"].astype(str); I = {r: np.load(f"{W}/infer/{r}_r2.npz")["res"] for r in ("P0", "P1", "PL0", "PL1", "B0", "B1")}; sc = lambda r: R.scores(P["r2"]["terms"], R.pick(P["r2"]["key"], I[r] if r else None))
    S = {n: (sc(n + "0") + sc(n + "1")) / 2 for n in ("B", "P", "PL")}; S["planner"] = sc(None)
    def ci(x, l, n=2000):
        g = {k: x[l == k] for k in np.unique(l)}; a = np.array([v.sum() for v in g.values()]); c = np.array([len(v) for v in g.values()]); r = np.random.default_rng(0).integers(0, len(a), (n, len(a))); y = a[r].sum(1) / c[r].sum(1); return "%+.2f [%+.2f, %+.2f]" % (x.mean(), *np.percentile(y, [2.5, 97.5]))
    cuts = [("closer than 2 m", d < 2), ("2 to 10 m", (d >= 2) & (d < 10)), ("10 to 60 m", (d >= 10) & (d < 60)), ("beyond 60 m", d >= 60), ("beyond 200 m", d >= 200), *((c, ca == c) for c in np.unique(ca))]
    for name, w in cuts:
        if w.sum() < 30: print(name, "n", int(w.sum())); continue
        q = {f"{a} - {b}": ci((S[a] - S[b])[w, 5], log[w]) for a, b in (("P", "planner"), ("PL", "planner"), ("P", "B"), ("PL", "B"), ("B", "planner"))}
        print(name, "|", int(w.sum()), "scenes", len(set(log[w])), f"logs | planner {S['planner'][w, 5].mean():.2f} |", q)
