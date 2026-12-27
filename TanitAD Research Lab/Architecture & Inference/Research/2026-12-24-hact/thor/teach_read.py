"""teach_read.py teachers|student SCRIPTS : the bars of PREREG_HACT2L.md on D and R1. teachers: the mean of Of0 and Of1 (each scored alone) minus Bf0. student: If0 minus Bf0; Tf0, Mf0, PL reported. Stored picks only."""
import json, sys
import numpy as np
K = ("PDMS", "NC", "DAC", "TTC", "EP", "zero", "direction", "command", "human_m"); UP = {k: -1 if k in ("zero", "human_m") else 1 for k in K}
def bar1(d): return d["PDMS"][0] >= .5 and d["PDMS"][1] > 0
def claim(d): return d["PDMS"][0] >= .3 and d["PDMS"][1] > 0
def recipe(d, r1): return d["PDMS"][0] >= .2 and d["PDMS"][1] > 0 and not any(d[k][2] < 0 for k in ("NC", "DAC", "TTC")) and not r1["PDMS"][2] < 0
if __name__ == "__main__":
    what, S = sys.argv[1:3]; assert what in ("teachers", "student"); sys.path[:0] = [S.rsplit("/", 1)[0], S]; W = "/home/nvidia/hact/work2/"
    import hact_read as R1, hact2_read as R2
    E = {}
    for s in ("d", "r1s0"):
        z = np.load(W + f"pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; log = z["log"].astype(str); V = {}
        for n in ("Bf0", "Tf0", "Mf0", "PL0", "PL1", *(("Of0", "Of1") if what == "teachers" else ("If0",))):
            q = np.load(W + f"infer/{n}_{s}.npz"); assert np.array_equal(q["token"], z["token"]), (n, s); V[n] = R2.values(P, R1.pick(P["key"], q["res"]))
        mean = lambda a, b: {k: np.mean([V[a][k], V[b][k]], 0) for k in K}; V["PL"] = mean("PL0", "PL1"); V["planner"] = R2.values(P, z["pick"])
        if what == "teachers": V["O"] = mean("Of0", "Of1")
        new = "O" if what == "teachers" else "If0"; cuts = {"all": np.ones(len(log), bool), "under 5 m/s": z["v0"] < 5, "over 5 m/s": z["v0"] >= 5}
        for c in sorted(set(z["city"].astype(str))) if s == "d" else (): cuts[c] = z["city"].astype(str) == c
        for c, w in cuts.items():
            print("== %s, %s: %d scenes, %d drives" % (s, c, w.sum(), len(set(log[w]))))
            for n in V: print("  %-8s" % n, " ".join("%s %.2f" % (k, np.nanmean(V[n][k][w])) for k in K))
            for b in ("Bf0", "Tf0", "Mf0", "PL", "planner"):
                e = {k: tuple(float(q) for q in R2.boot(V[new][k][w] - V[b][k][w], log[w])) for k in K}; E[f"{s} {c} {b}"] = e
                print("  %s - %s" % (new, b), " | ".join("%s %+.2f [%+.2f, %+.2f]%s" % (k, *e[k], "" if e[k][1] <= 0 <= e[k][2] else " WORSE" if UP[k] * e[k][0] < 0 else " better") for k in K))
    d, r = E["d all Bf0"], E["r1s0 all Bf0"]; f = lambda e: "%+.2f [%+.2f, %+.2f]" % e["PDMS"]; m = lambda x: "MET" if x else "NOT MET"
    json.dump({"what": what, "difference": E, **({"bar1": bar1(d)} if what == "teachers" else {"claim": claim(d), "recipe": recipe(d, r)})}, open(W + f"READ_TEACH_{what}.json", "w"), indent=1)
    if what == "teachers": print("ZZTEACHREAD bar1", m(bar1(d)), "| teachers minus Bf0 on D", f(d), "| R1", f(r))
    else: print("ZZTEACHREAD claim", m(claim(d)), "| recipe", m(recipe(d, r)), "| If0 minus Bf0 on D", f(d), "| R1", f(r), "| minus Tf0", f(E["d all Tf0"]), "| minus PL", f(E["d all PL"]))
