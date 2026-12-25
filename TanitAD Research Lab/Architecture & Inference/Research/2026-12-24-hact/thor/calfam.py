"""calfam.py OUT ARM[+ARM] ... : exploratory, reading only. One- and two-value families of a more careful rule over the head's own beliefs: x = NC^n * DAC^d * (5 TTC^c + 5 EP + 2)/12 ... Values chosen on nine tenths of D's drives, measured on the tenth left out; the values chosen on all of D measured on R1."""
import sys, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
def load(s):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); return {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}
KS = ("PDMS", "TTC", "EP", "NC", "DAC", "direction", "command", "zero")
C = (1, 1.5, 2, 3, 4, 6, 8, 12)
FAM = {"TTC^c": [dict(n=1, d=1, c=c) for c in C], "all three ^g": [dict(n=g, d=g, c=g) for g in C], "TTC^c, NC and DAC ^g": [dict(n=g, d=g, c=c) for c in C for g in (1, 2, 3, 4)], "weight of TTC w": [dict(n=1, d=1, c=1, w=w) for w in (5, 7, 10, 15, 20)], "TTC multiplies": [dict(n=1, d=1, c=1, m=m) for m in (0, .5, 1, 2, 3)]}
def one(A):
    Q = {s: load(s) for s in ("d", "r1s0")}; D = {}; txt = []
    for s, P in Q.items():
        fin = np.isfinite(P["key"]); D[s] = (P, fin, np.where(fin, R1.std64(P["key"]), 0), np.mean([np.load(f"{H}/work2/infer/{x}_{s}.npz")["sub"].astype(np.float64) for x in A.split("+")], 0), {})
    def val(s, r):
        P, fin, k0, u, memo = D[s]; key = json.dumps(r, sort_keys=True)
        if key not in memo:
            w = r.get("w", 5); x = u[..., 1] ** r["n"] * u[..., 0] ** r["d"] * u[..., 2] ** r.get("m", 0) * (w * u[..., 2] ** r["c"] + 5 * u[..., 4] + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - u[..., 3]) + .05 * k0
            memo[key] = {k: np.asarray(v, np.float64) for k, v in R2.values(P, np.where(fin, x, -1e9).argmax(1)).items() if k in KS}
        return memo[key]
    log = Q["d"]["log"].astype(str); lr = Q["r1s0"]["log"].astype(str); U = np.unique(log); b0, w0 = val("d", dict(n=1, d=1, c=1)), val("r1s0", dict(n=1, d=1, c=1))
    fs = []
    for sd in range(5):
        f = dict(zip(np.random.default_rng(sd).permutation(U), np.arange(len(U)) % 10)); fs.append(np.array([f[x] for x in log]))
    txt.append("%s built-in D %.2f R1 %.2f" % (A, b0["PDMS"].mean(), w0["PDMS"].mean())); js = {}
    for nm, R in FAM.items():
        M = np.stack([val("d", r)["PDMS"] for r in R]); oof = {k: np.zeros(len(log)) for k in KS}
        for fo in fs:
            for i in range(10):
                r = R[int(M[:, fo != i].mean(1).argmax())]
                for k in KS: oof[k][fo == i] += val("d", r)[k][fo == i] / len(fs)
        r = R[int(M.mean(1).argmax())]; g = lambda a, b, l: "%+.2f [%+.2f, %+.2f]" % tuple(R2.boot(a - b, l)); v = val("r1s0", r)
        js[nm] = dict(choice=r, curve=[round(float(x), 3) for x in M.mean(1)], oof=float((oof["PDMS"] - b0["PDMS"]).mean()), r1=float((v["PDMS"] - w0["PDMS"]).mean()))
        txt.append("  %-22s left-out %s TTC %s EP %s NC %s DAC %s cmd %s | choice %s D %.2f | R1 %.2f %s TTC %s" % (nm, *(g(oof[k], b0[k], log) for k in ("PDMS", "TTC", "EP", "NC", "DAC", "command")), json.dumps(r), M.mean(1).max(), v["PDMS"].mean(), g(v["PDMS"], w0["PDMS"], lr), g(v["TTC"], w0["TTC"], lr)))
        if len(R) < 12: txt.append("      curve D " + " ".join("%.2f" % x for x in M.mean(1)) + " | R1 " + " ".join("%.2f" % val("r1s0", q)["PDMS"].mean() for q in R))
    return A, js, "\n".join(txt)
if __name__ == "__main__":
    out = {}
    with ProcessPoolExecutor(5) as ex:
        for a, j, t in ex.map(one, sys.argv[2:]): print(t, flush=True); out[a] = j
    json.dump(out, open(sys.argv[1], "w"), indent=1)
