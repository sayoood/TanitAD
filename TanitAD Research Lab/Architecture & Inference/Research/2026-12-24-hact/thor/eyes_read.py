"""eyes_read.py T B M [OUT.json] : the arm whose encoder learns, against its twin (claim, bar 1) and against the full run as planned (recipe, bar 2 of PREREG_HACT2I.md), on D and R1; levels, by speed and by city; then whether T and M decide together (bar 3). Reading only."""
import json, sys
import numpy as np
K = ("PDMS", "NC", "DAC", "TTC", "EP", "zero", "direction", "command", "human_m"); UP = {k: -1 if k in ("zero", "human_m") else 1 for k in K}
def claim(tb): return tb["PDMS"][0] >= 0.5 and tb["PDMS"][1] > 0
def recipe(tm, r1):
    """T instead of the full run as planned: better by at least 0.2, separated; collisions, road and distance not separated worse; R1 not separated worse."""
    return tm["PDMS"][0] >= 0.2 and tm["PDMS"][1] > 0 and not any(tm[k][2] < 0 for k in ("NC", "DAC", "TTC")) and not r1["PDMS"][2] < 0
def together(jt): return jt["PDMS"][0] >= 0.2 and jt["PDMS"][1] > 0
if __name__ == "__main__":
    H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]; W = H + "/work2/"
    import hact_read as R1, hact2_read as R2
    t, b, m = sys.argv[1:4]; E = {}
    for s in ("d", "r1s0"):
        z = np.load(W + f"pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; log = z["log"].astype(str); Q = {}
        for n in (t, b, m, "PL0", "PL1"):
            q = np.load(W + f"infer/{n}_{s}.npz"); assert np.array_equal(q["token"], z["token"]); Q[n] = q["res"]
        V = {n: R2.values(P, R1.pick(P["key"], r)) for n, r in Q.items()}; V["J"] = R2.values(P, R1.pick(P["key"], (Q[t] + Q[m]) / 2)); V["PL"] = {k: (V["PL0"][k] + V["PL1"][k]) / 2 for k in K}; V["planner"] = R2.values(P, z["pick"])
        cuts = {"all": np.ones(len(log), bool), "under 5 m/s": z["v0"] < 5, "over 5 m/s": z["v0"] >= 5}
        for c in sorted(set(z["city"].astype(str))) if "city" in z.files and s == "d" else (): cuts[c] = z["city"].astype(str) == c
        for c, w in cuts.items():
            print("== %s, %s: %d scenes, %d logs" % (s, c, w.sum(), len(set(log[w]))))
            for n in ("planner", "PL", m, b, t, "J"): print("  %-8s" % n, " ".join("%s %.2f" % (k, np.nanmean(V[n][k][w])) for k in K))
            for x, y in ((t, b), (t, m), (b, m), ("J", t), (t, "PL"), ("J", "PL")):
                e = {k: tuple(float(q) for q in R2.boot(V[x][k][w] - V[y][k][w], log[w])) for k in K}
                print("  %s - %s" % (x, y), " | ".join("%s %+.2f [%+.2f, %+.2f]%s" % (k, *e[k], "" if e[k][1] <= 0 <= e[k][2] else " WORSE" if UP[k] * e[k][0] < 0 else " better") for k in K))
                if c == "all": E[f"{s} {x} - {y}"] = e
    cl, re_, jt = claim(E[f"d {t} - {b}"]), recipe(E[f"d {t} - {m}"], E[f"r1s0 {t} - {m}"]), together(E[f"d J - {t}"]); f = lambda k: "%+.2f [%+.2f, %+.2f]" % E[k]["PDMS"]
    json.dump({"claim": cl, "recipe": "T" if re_ else "M", "together": jt, "difference": E}, open(sys.argv[4] if len(sys.argv) > 4 else W + "READ_EYES.json", "w"), indent=1)
    print("ZZEYES_READ", "T" if re_ else "M", "together" if jt else "alone", "| against its twin", f(f"d {t} - {b}"), "claim", "MET" if cl else "NOT MET", "| against the full run", f(f"d {t} - {m}"), "R1", f(f"r1s0 {t} - {m}"), "| J - T", f(f"d J - {t}"), "| T - PL", f(f"d {t} - PL"))
