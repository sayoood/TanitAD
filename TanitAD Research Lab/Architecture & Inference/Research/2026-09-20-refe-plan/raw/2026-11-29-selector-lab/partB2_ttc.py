"""PART B2 (MM 2026-11-29): how much of the SPEED shortfall is recoverable by an AGENT-AWARE checker (one that also knows TTC)?
DESCRIPTIVE T1 navtest ceilings on the harness-exact table, same loaders / estimator / pick rule as partB.py (veto = oracle tracked checker;
all vetoed -> C1 pick). Checkers: {nc,dac} (partB control), {nc,dac,ttc}, {nc,dac,ttc,c}. Rankings fixed a priori: agg32, gamma 0 prog, p_ep only.
Plus realistic i.i.d. errors on the TTC bit only (NC&DAC oracle), e_miss in {0.1, 0.25, 0.5}, e_fa in {0, 0.1}, 5 seeds (rng 2000+sd)."""
import sys, json
sys.argv = [sys.argv[0]]
import numpy as np
A = "E:/Projects/TanitAD-artifacts/"; OUT = A + "selector_lab/"
src = open(A + "vetodiag/vetodiag.py", encoding="utf-8").read()
exec(compile(src[:src.index("if ok1 != N")], "vetodiag_head", "exec"))
assert ok1 == N and abs(mean_ship - 92.5548) <= 5e-5
B = Boot(logs); LAB = A + "selector_lab/"
p = sig(S)
prog = (5 * p[..., 2] + 5 * p[..., 3] + 2 * p[..., 4]) / 12.0
RANK = {"agg32": a, "g0prog": prog, "p_ep": p[..., 2]}
assert np.array_equal(RANK["agg32"].argmax(1), kship)
nd = (T["nc"] > 0) & (T["dac"] > 0)
CHK = {"nc_dac": nd, "nc_dac_ttc": nd & (T["ttc"] > 0), "nc_dac_ttc_c": nd & (T["ttc"] > 0) & (T["c"] > 0)}
def pick_from(ok, sc):
    k = np.where(ok, sc, -np.inf).argmax(1); none = ~ok.any(1); k[none] = kship[none]; return k
def summ(k):
    d = {m: B.ci((T[m][ar, k] - T[m][ar, kship]) * 100) for m in ("pdms", "ep", "nc", "dac", "ttc", "c")}
    d["n_switched"] = int((k != kship).sum()); return d
res = {"tier": "T1 navtest harness-exact table, DESCRIPTIVE ceilings (partB2)", "oracle": {}, "ttc_realistic": []}
for cn, ok in CHK.items():
    for rn, sc in RANK.items():
        r = summ(pick_from(ok, sc)); res["oracle"][f"{cn}|{rn}"] = r
        print("oracle", cn, rn, f"{r['pdms']['point']:+.3f} [{r['pdms']['lo']:+.3f}, {r['pdms']['hi']:+.3f}]", "dEP", round(r["ep"]["point"], 3), "dTTC", round(r["ttc"]["point"], 3), "sw", r["n_switched"], flush=True)
ctrl = json.load(open(LAB + "PART_B.json"))["oracle"]
for rn, rb in (("agg32", "agg32(g=1)"), ("g0prog", "g=0 [=(5ep+5ttc+2c)/12]"), ("p_ep", "p_ep only")):
    d = abs(res["oracle"][f"nc_dac|{rn}"]["pdms"]["point"] - ctrl[f"both|{rb}"]["pdms"]["point"])
    assert d < 1e-9, (rn, d)
res["control_vs_PART_B"] = "nc_dac rows equal PART_B both|* to < 1e-9"
ttc = T["ttc"] > 0
for e_miss in (0.1, 0.25, 0.5):
    for e_fa in (0.0, 0.1):
        for rn, sc in RANK.items():
            dp = []
            for sd in range(5):
                u = np.random.default_rng(2000 + sd).random(ttc.shape)
                ok = nd & np.where(ttc, u >= e_fa, u < e_miss); k = pick_from(ok, sc)
                dp.append((T["pdms"][ar, k] - pd_ship).mean() * 100)
            res["ttc_realistic"].append({"e_miss": e_miss, "e_fa": e_fa, "rank": rn, "dPDMS": float(np.mean(dp)), "dPDMS_sd": float(np.std(dp))})
            print("ttc-real", e_miss, e_fa, rn, round(float(np.mean(dp)), 3), flush=True)
json.dump(res, open(LAB + "PART_B2_TTC.json", "w"), indent=1)
print("written", LAB + "PART_B2_TTC.json")
