"""PART B: progress unlocked by a trustworthy veto (T1 navtest ceilings, DESCRIPTIVE). veto = oracle tracked checker; survivors ranked by tempered scores.
Realistic checker = dac_sensitivity.py's i.i.d. per-proposal errors (e_miss, e_fa), 5 seeds (rng 1000+sd), unchanged semantics."""
import sys, json
sys.argv = [sys.argv[0]]
import numpy as np
A = "E:/Projects/TanitAD-artifacts/"; OUT = A + "selector_lab/"
src = open(A + "vetodiag/vetodiag.py", encoding="utf-8").read()
exec(compile(src[:src.index("if ok1 != N")], "vetodiag_head", "exec"))
assert ok1 == N and abs(mean_ship - 92.5548) <= 5e-5
B = Boot(logs)
p = sig(S)                                    # [N,64,6]: nc dac ep ttc c ddc
prog = (5 * p[..., 2] + 5 * p[..., 3] + 2 * p[..., 4]) / 12.0
def score_g(g): return (p[..., 0] * p[..., 1]) ** g * prog if g != 1 else a
RANK = {"agg32(g=1)": a, "g=0.5": score_g(0.5), "g=0.25": score_g(0.25), "g=0 [=(5ep+5ttc+2c)/12]": prog, "p_ep only": p[..., 2]}
assert np.array_equal(RANK["agg32(g=1)"].argmax(1), kship)
chk = {"nc": T["nc"] > 0, "dac": T["dac"] > 0}; chk["both"] = chk["nc"] & chk["dac"]
def pick_from(ok, sc):
    k = np.where(ok, sc, -np.inf).argmax(1); none = ~ok.any(1); k[none] = kship[none]; return k
def summ(k):
    d = {m: B.ci((T[m][ar, k] - T[m][ar, kship]) * 100) for m in ("pdms", "ep", "nc", "dac", "ttc", "c")}
    d["n_switched"] = int((k != kship).sum()); return d
res = {"tier": "T1 navtest harness-exact table, DESCRIPTIVE ceilings", "oracle": {}, "novet": {}, "realistic": []}
fo = json.load(open(A + "vetodiag/FILTER_ORACLE.json"))
for cn in ("both", "dac", "nc"):
    for rn, sc in RANK.items():
        r = summ(pick_from(chk[cn], sc)); res["oracle"][f"{cn}|{rn}"] = r
        print("oracle", cn, rn, round(r["pdms"]["point"], 3), [round(r["pdms"]["lo"], 3), round(r["pdms"]["hi"], 3)], "dEP", round(r["ep"]["point"], 3), "sw", r["n_switched"], flush=True)
# controls vs FILTER_ORACLE.json
ctrl = {"both_agg32": (res["oracle"]["both|agg32(g=1)"]["pdms"]["point"], fo["F_both"]["pdms"]["point"]),
        "dac_agg32": (res["oracle"]["dac|agg32(g=1)"]["pdms"]["point"], fo["F_dac"]["pdms"]["point"]),
        "nc_agg32": (res["oracle"]["nc|agg32(g=1)"]["pdms"]["point"], fo["F_nc"]["pdms"]["point"])}
res["controls_vs_FILTER_ORACLE"] = {k: {"here": v[0], "banked": v[1], "absdiff": abs(v[0] - v[1])} for k, v in ctrl.items()}
assert all(abs(v[0] - v[1]) < 1e-9 for v in ctrl.values()), ctrl
# no-veto ranking alone (realisable): checker passes everything
allok = np.ones_like(chk["both"])
for rn, sc in RANK.items():
    res["novet"][rn] = summ(pick_from(allok, sc))
# realistic errors on the oracle checker (both = nc&dac ; dac-only = tracked DAC as in dac_sensitivity.py)
for cn in ("both", "dac"):
    truth = chk[cn]
    for e_miss in (0.0, 0.1, 0.25, 0.5):
        for e_fa in (0.0, 0.01, 0.03, 0.1, 0.2):
            for rn, sc in RANK.items():
                dp, de, ns, dn, dd = [], [], [], [], []
                for sd in range(5):
                    rng = np.random.default_rng(1000 + sd); u = rng.random(truth.shape)
                    ok = np.where(truth, u >= e_fa, u < e_miss); k = pick_from(ok, sc)
                    dp.append((T["pdms"][ar, k] - pd_ship).mean() * 100); de.append((T["ep"][ar, k] - T["ep"][ar, kship]).mean() * 100)
                    ns.append((k != kship).sum()); dn.append((T["nc"][ar, k] - T["nc"][ar, kship]).mean() * 100); dd.append((T["dac"][ar, k] - T["dac"][ar, kship]).mean() * 100)
                res["realistic"].append({"checker": cn, "e_miss": e_miss, "e_fa": e_fa, "rank": rn, "dPDMS": float(np.mean(dp)), "dPDMS_sd": float(np.std(dp)), "dEP": float(np.mean(de)), "dNC": float(np.mean(dn)), "dDAC": float(np.mean(dd)), "n_switched": float(np.mean(ns))})
# reproduce dac_sensitivity.py (control): checker dac, agg32
ds = json.load(open(A + "vetodiag/DAC_SENSITIVITY.json"))["grid"]
mx = 0.0
for g in ds:
    if g["target"] != "tracked": continue
    r = [x for x in res["realistic"] if x["checker"] == "dac" and x["e_miss"] == g["e_miss"] and x["e_fa"] == g["e_fa"] and x["rank"] == "agg32(g=1)"][0]
    mx = max(mx, abs(r["dPDMS"] - g["dPDMS"]))
res["controls_vs_FILTER_ORACLE"]["max_absdiff_vs_DAC_SENSITIVITY_tracked_agg32"] = mx
assert mx < 1e-9, mx
json.dump(res, open("E:/Projects/TanitAD-artifacts/selector_lab/PART_B.json", "w"), indent=1)
print("controls ok", res["controls_vs_FILTER_ORACLE"])
for cn in ("both", "dac"):
    for rn in RANK:
        print(cn, rn, " ".join(f"m{x['e_miss']}/fa{x['e_fa']}:{x['dPDMS']:+.2f}" for x in res["realistic"] if x["checker"] == cn and x["rank"] == rn and x["e_miss"] in (0.0, 0.25) and x["e_fa"] in (0.0, 0.03, 0.1)))
