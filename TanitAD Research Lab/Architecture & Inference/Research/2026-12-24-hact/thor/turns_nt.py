"""Exploratory, after the read: which side of the ledger moved on turn commands, time gap, driving direction and zero scores."""
import csv, json, numpy as np, sys
N = "/home/nvidia/hact/work_nt/"; T = open("/home/nvidia/hact/TREE_NT").read().strip(); sys.path[:0] = [T + "/stack", T + "/stack/scripts"]
import hact_read as R
F = json.load(open(N + "read/READ_NAVTEST.json"))["families"]; c = F["PL0_vs_planner_nts0"]
print("turn row", {k: (v if not isinstance(v, (dict, list)) else str(v)[:200]) for k, v in c["STRATEGIC"]["metrics"]["s_dec_adherent_turn_active"].items()})
print("lateral decision", {k: (v if not isinstance(v, (dict, list)) else str(v)[:300]) for k, v in c["TACTICAL"]["metrics"]["lateral_decision"].items()})
def walk(q, p=""):
    if isinstance(q, dict):
        if "delta" in q and "lo" in q: yield p, q
        else:
            for k, v in q.items(): yield from walk(v, p + "/" + str(k))
W = {k: dict(walk(v)) for k, v in F.items()}
for r in W["PL0_vs_planner_nts0"]:
    if "slice" in r or "distance" in r or "gap" in r or "ttc" in r.lower(): 
        q = [W[k][r] for k in W]
        if any(x.get("separated_worse") for x in q) or any(x.get("separated_better") for x in q): print(r[-95:], "|", " ".join("%+.3g [%+.2g,%+.2g]" % (x["delta"], x["lo"], x["hi"]) for x in q))
P = {s: dict(np.load(N + f"pack_{s}.npz")) for s in ("nts0", "nts1")}; I = {(t, s): np.load(N + f"infer/PL{t}_{s}.npz")["res"] for t in "01" for s in P}
log = P["nts0"]["log"].astype(str); cmd = P["nts0"]["cmd"]; b = np.mean([R.scores(P[s]["terms"], P[s]["pick"]) for s in P], 0); a = np.mean([R.scores(P[s]["terms"], R.pick(P[s]["key"], I[t, s])) for t in "01" for s in P], 0)
def ci(d, l, n=2000):
    u, i = np.unique(l, return_inverse=True); S = np.bincount(i, d); C = np.bincount(i); r = np.random.default_rng(0).integers(0, len(u), (n, len(u))); x = S[r].sum(1) / C[r].sum(1); return "%+.2f [%+.2f, %+.2f]" % (d.mean(), *np.percentile(x, [2.5, 97.5]))
hum = P["nts0"]["human"]; hy = hum[:, -1, 2]
for n, w in (("command left", cmd == 0), ("command straight", cmd == 1), ("command right", cmd == 2)): print(n, int(w.sum()), "planner %.2f PL %.2f" % (b[w, 5].mean(), a[w, 5].mean()), "PDMS", ci((a - b)[w, 5], log[w]), "DAC", ci((a - b)[w, 1], log[w]), "EP", ci((a - b)[w, 4], log[w]))
end = lambda p, s: P[s]["fan"][np.arange(len(p)), p]
for n, w, sg in (("left", cmd == 0, 1), ("right", cmd == 2, -1)):
    lat = lambda f: float(np.mean([np.median(sg * f(s)[w, 5, 1]) for s in P])); print("sideways reached after 4 s in commanded direction, median m:", n, "human", round(float(np.median(sg * hum[w, 7, 1])), 2), "planner", round(lat(lambda s: end(P[s]["pick"], s)), 2), "PL0", round(lat(lambda s: end(R.pick(P[s]["key"], I["0", s]), s)), 2), "best-scoring plan", round(lat(lambda s: end(np.where(np.isfinite(P[s]["key"]), R.TR_pdms(P[s]["terms"]), -1).argmax(1), s)), 2))
BR = "/home/nvidia/r8ns/nt/thor_read/r10rlv_s0/navtest/rrv/scores_navtest/"; tok = P["nts0"]["token"].tolist()
ddc = lambda f: (lambda d: np.array([d[t] for t in tok]))({q["token"]: 100 * float(q["driving_direction_compliance"]) for q in csv.DictReader(open(f))})
d0 = np.mean([ddc(BR + f"r8nt_rrv_R8_LEGAL{x}/r8nt_rrv_R8_LEGAL{x}.csv") for x in ("", "_s1")], 0); d1 = np.mean([ddc(N + f"official/PL{t}_{s}.csv") for t in "01" for s in P], 0); print("driving direction (not in the v1.1 score): planner %.2f PL %.2f" % (d0.mean(), d1.mean()), ci(d1 - d0, log))
h = lambda f: {k: round(100 * float(np.mean(v)), 2) for k, v in f.items()}; hs = b[:, 5]
print("scenes where PL lost more than 50 points on average", int(((a - b)[:, 5] < -50).sum()), "won", int(((a - b)[:, 5] > 50).sum()))
