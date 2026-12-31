"""older_read.py ARM PARENT [OUT.json] : ARM (reads two older pictures) minus PARENT on D, on the scenes that have both older pictures (as every scene of navtest has), on all of D, and on R1 (all have them); then the recipe by PREREG_HACT2H.md, bars 1 and 2. Reading only."""
import json, os, sys
import numpy as np
K = ("PDMS", "NC", "DAC", "TTC", "EP", "zero", "direction", "command", "human_m"); UP = {k: -1 if k in ("zero", "human_m") else 1 for k in K}
def decide(d):
    """d: {'both': {metric: (mean, low, high)}, 'all': ..., 'r1': ...}. -> (claim holds, recipe letter 'L' or 'M')"""
    b, r = d["both"], d["r1"]
    safe = not any(b[k][2] < 0 for k in ("NC", "DAC", "TTC")) and not r["PDMS"][2] < 0 and d["all"]["PDMS"][0] >= 0
    return b["PDMS"][0] >= 0.5 and b["PDMS"][1] > 0, "L" if b["PDMS"][0] >= 0.2 and b["PDMS"][1] > 0 and safe else "M"
if __name__ == "__main__":
    H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]; W = H + "/work2/"
    import hact_read as R1, hact2_read as R2
    a, p = sys.argv[1:3]; out, S = {}, {}
    for s in ("d", "r1s0"):
        z = np.load(W + f"pack2_{s}_o.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; log = z["log"].astype(str); both = (z["older"] >= 0).all(1)
        V = {}
        for n in (a, p):
            q = np.load(W + f"infer/{n}_{s}.npz"); assert np.array_equal(q["token"], z["token"]); V[n] = R2.values(P, R1.pick(P["key"], q["res"]))
        for t in (0, 1): q = np.load(W + f"infer/PL{t}_{s}.npz"); V[f"PL{t}"] = R2.values(P, R1.pick(P["key"], q["res"]))
        V["PL"] = {k: (V["PL0"][k] + V["PL1"][k]) / 2 for k in K}; V["planner"] = R2.values(P, z["pick"])
        cuts = {"both": both, "all": both | True, "not both": ~both, "both, under 5 m/s": both & (z["v0"] < 5), "both, over 5 m/s": both & (z["v0"] >= 5)} if s == "d" else {"r1": both | True}
        for c, m in cuts.items():
            if not m.any(): continue
            print("== %s: %d scenes, %d logs" % (c, m.sum(), len(set(log[m]))))
            for n in ("planner", "PL", p, a): print("  %-8s" % n, " ".join("%s %.2f" % (k, np.nanmean(V[n][k][m])) for k in K))
            for n in (p, "PL"):
                e = {k: tuple(R2.boot(V[a][k][m] - V[n][k][m], log[m])) for k in K}
                print("  %s - %s" % (a, n), " | ".join("%s %+.2f [%+.2f, %+.2f]%s" % (k, *e[k], "" if e[k][1] <= 0 <= e[k][2] else " WORSE" if UP[k] * e[k][0] < 0 else " better") for k in K))
                if n == p: out[c] = {k: [float(x) for x in v] for k, v in e.items()}
    ok, r = decide(out); f = "%+.2f [%+.2f, %+.2f]"
    json.dump({"arm": a, "parent": p, "claim": bool(ok), "recipe": r, "difference": out}, open(sys.argv[3] if len(sys.argv) > 3 else W + "READ_OLDER.json", "w"), indent=1)
    print("ZZOLDER_READ", r, "| both pictures: PDMS", f % tuple(out["both"]["PDMS"]), "bar 1", "MET" if ok else "NOT MET", "| TTC", f % tuple(out["both"]["TTC"]), "| all of D", f % tuple(out["all"]["PDMS"]), "| R1", f % tuple(out["r1"]["PDMS"]))
