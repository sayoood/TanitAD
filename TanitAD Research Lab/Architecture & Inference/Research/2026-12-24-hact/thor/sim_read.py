"""sim_read.py NEW TWIN FORM HELD_PACK [OUT.json] : the arm with simulated scenes against its twin (claim, bar 1) and against the form that the card before it left, "Tf0", "Tf0+Mf0" or "Mf0+Mf1" (recipe, bar 2 of PREREG_HACT2J.md), on D and R1; whether NEW and TWIN decide together (bar 3); the held-back simulated scenes (point 5). Two runs of one kind that are not joined count as their mean. Reading only.
FORM: a+b = they decide together, a|b = mean of the two alone."""
import json, sys
import numpy as np
K = ("PDMS", "NC", "DAC", "TTC", "EP", "zero", "direction", "command", "human_m"); UP = {k: -1 if k in ("zero", "human_m") else 1 for k in K}
def claim(d): return d["PDMS"][0] >= 0.3 and d["PDMS"][1] > 0
def recipe(form, twin, r1): return form["PDMS"][0] >= 0.2 and form["PDMS"][1] > 0 and not any(twin[k][2] < 0 for k in ("NC", "DAC", "TTC")) and not r1["PDMS"][2] < 0
def together(j): return j["PDMS"][0] >= 0.2 and j["PDMS"][1] > 0
if __name__ == "__main__":
    H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]; W = H + "/work2/"
    import hact_read as R1, hact2_read as R2
    new, twin, form, held = sys.argv[1:5]; E = {}; parts = form.replace("|", "+").split("+")
    for s in ("d", "r1s0", "held"):
        z = np.load(held if s == "held" else W + f"pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; log = z["log"].astype(str)
        if s == "held": log = np.array(["_".join(x.split("_")[:2]) for x in log])
        val = lambda r: R2.values(P, R1.pick(P["key"], r)); Q = {}
        for n in dict.fromkeys((new, twin, "Mf0", *(parts if s != "held" else ()), *(("PL0", "PL1") if s != "held" else ()))):
            q = np.load(W + f"infer/{n}_{s}.npz"); assert np.array_equal(q["token"], z["token"]), (n, s); Q[n] = q["res"]
        mean = lambda a: {k: np.mean([x[k] for x in a], 0) for k in K}
        V = {n: val(r) for n, r in Q.items()}; V["J"] = val((Q[new] + Q[twin]) / 2); V["planner"] = R2.values(P, z["pick"])
        if s != "held": V["PL"] = mean([V["PL0"], V["PL1"]]); V["form"] = val(np.mean([Q[p] for p in parts], 0)) if "+" in form else mean([V[p] for p in parts])
        cuts = {"all": np.ones(len(log), bool), "under 5 m/s": z["v0"] < 5, "over 5 m/s": z["v0"] >= 5}
        for c in sorted(set(z["city"].astype(str))) if "city" in z.files and s == "d" else (): cuts[c] = z["city"].astype(str) == c
        for c, w in cuts.items():
            print("== %s, %s: %d scenes, %d drives" % (s, c, w.sum(), len(set(log[w]))))
            for n in V:
                if n not in ("PL0", "PL1"): print("  %-8s" % n, " ".join("%s %.2f" % (k, np.nanmean(V[n][k][w])) for k in K))
            for x, y in ((new, twin), ("J", new), (new, "Mf0"), *(((new, "form"), (new, "PL"), ("J", "PL")) if s != "held" else ((new, "planner"),))):
                e = {k: tuple(float(q) for q in R2.boot(V[x][k][w] - V[y][k][w], log[w])) for k in K}
                print("  %s - %s" % (x, y), " | ".join("%s %+.2f [%+.2f, %+.2f]%s" % (k, *e[k], "" if e[k][1] <= 0 <= e[k][2] else " WORSE" if UP[k] * e[k][0] < 0 else " better") for k in K))
                if c == "all": E[f"{s} {x} - {y}"] = e
    a = E[f"d {new} - {twin}"]; cl, rc, jt = claim(a), recipe(E[f"d {new} - form"], a, E[f"r1s0 {new} - {twin}"]), together(E[f"d J - {new}"]); f = lambda k: "%+.2f [%+.2f, %+.2f]" % E[k]["PDMS"]
    why = "" if cl else " | point 5: " + ("not learned there either: longer training" if E[f"held {new} - Mf0"]["PDMS"][0] < 2 else "learned there, D did not move: simulated against recorded pictures")
    json.dump({"claim": cl, "recipe": rc, "together": jt, "form": form, "difference": E}, open(sys.argv[5] if len(sys.argv) > 5 else W + "READ_SIM.json", "w"), indent=1)
    print("ZZSIMREAD", "TAKEN" if rc else "LEFT", "together" if jt else "alone", "| against its twin", f(f"d {new} - {twin}"), "claim", "MET" if cl else "NOT MET", "| against the form before,", form, f(f"d {new} - form"), "| R1 against its twin", f(f"r1s0 {new} - {twin}"), "| J - new", f(f"d J - {new}"), "| new - PL", f(f"d {new} - PL"), "| held back, new - Mf0", f(f"held {new} - Mf0") + why)
