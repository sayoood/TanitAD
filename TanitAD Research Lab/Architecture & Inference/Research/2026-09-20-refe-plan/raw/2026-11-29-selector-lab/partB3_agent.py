"""PART B3 (MM 2026-11-29): agent-only checker ceilings (no DAC knowledge), T1 navtest, DESCRIPTIVE; same loaders/estimator/pick rule as partB.py."""
import sys, json
sys.argv = [sys.argv[0]]
import numpy as np
A = "E:/Projects/TanitAD-artifacts/"
src = open(A + "vetodiag/vetodiag.py", encoding="utf-8").read()
exec(compile(src[:src.index("if ok1 != N")], "vetodiag_head", "exec"))
assert ok1 == N and abs(mean_ship - 92.5548) <= 5e-5
LAB = A + "selector_lab/"; B = Boot(logs); p = sig(S)
prog = (5 * p[..., 2] + 5 * p[..., 3] + 2 * p[..., 4]) / 12.0
RANK = {"agg32": a, "g0prog": prog, "p_ep": p[..., 2], "agg32_x_pdac": a}   # last: agg32 (keeps C1's DAC prob) - identical to agg32, kept as a label
nc, dac, ttc = T["nc"] > 0, T["dac"] > 0, T["ttc"] > 0
CHK = {"ttc": ttc, "nc": nc, "nc_ttc": nc & ttc, "dac_ttc": dac & ttc}
def pick_from(ok, sc):
    k = np.where(ok, sc, -np.inf).argmax(1); none = ~ok.any(1); k[none] = kship[none]; return k
def summ(k):
    d = {m: B.ci((T[m][ar, k] - T[m][ar, kship]) * 100) for m in ("pdms", "ep", "nc", "dac", "ttc")}
    d["n_switched"] = int((k != kship).sum()); return d
# for agent-only checkers DAC is unknown: rank must keep C1's DAC probability; g0prog_pdac = p_dac * prog, p_ep_pdac = p_dac * p_ep
RANK2 = {"agg32": a, "pdac*g0prog": p[..., 1] * prog, "pdac*p_ep": p[..., 1] * p[..., 2]}
res = {"tier": "T1 navtest DESCRIPTIVE (partB3, agent-only oracle checkers)", "oracle": {}}
res["ship_fail_rates"] = {k: float((~v[ar, kship]).mean()) for k, v in (("nc", nc), ("dac", dac), ("ttc", ttc))}
print("ship pick fail rates", res["ship_fail_rates"])
for cn, ok in CHK.items():
    R = RANK if cn == "dac_ttc" else RANK2
    for rn, sc in R.items():
        if rn == "agg32_x_pdac": continue
        r = summ(pick_from(ok, sc)); res["oracle"][f"{cn}|{rn}"] = r
        print("oracle", cn, rn, f"{r['pdms']['point']:+.3f} [{r['pdms']['lo']:+.3f}, {r['pdms']['hi']:+.3f}]", "dEP", round(r["ep"]["point"], 2), "dTTC", round(r["ttc"]["point"], 2), "dDAC", round(r["dac"]["point"], 2), "sw", r["n_switched"], flush=True)
json.dump(res, open(LAB + "PART_B3_AGENT.json", "w"), indent=1); print("written")
