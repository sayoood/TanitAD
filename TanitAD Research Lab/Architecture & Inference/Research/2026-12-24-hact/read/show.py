import json, sys
R = json.load(open(sys.argv[1], encoding="utf-8"))
f = lambda d: "%+.3f [%+.3f, %+.3f]%s" % (d["delta"], d["lo"], d["hi"], " BETTER" if d.get("separated_better") else " WORSE" if d.get("separated_worse") else "") if isinstance(d, dict) and d.get("delta") is not None and "lo" in d else str(d)[:160]
print(R["outcome"], "|", R["next"]); print(R["n"])
print("columns", R["level"]["columns"])
for s in ("R1", "R2"):
    for a, v in R["level"][s].items(): print(s, a, v)
for k in ("bar1_A_minus_base_R1", "bar2_A_minus_B_R2"): print(k, {n: f(v) for n, v in R[k].items()})
for k, v in R["beside"].items():
    if isinstance(v, dict) and "delta" in v: print(k, f(v))
    elif isinstance(v, dict) and all(isinstance(x, dict) for x in v.values()): print(k, {n: f(x) for n, x in v.items()})
    else: print(k, v if not isinstance(v, dict) else {n: round(x, 3) if isinstance(x, float) else x for n, x in v.items()})
for n, v in R["hierarchy_R2"].items(): print("HIER", n, "without-full", f(v["without_it_minus_full"]), "used", v["used"], "| alone-base", f(v["alone_minus_base"]))
C = R["controls"]; print(C["pass"], "K3", round(C["K3_best_minus_base"], 3), "K4", f(C["K4_X_minus_base_R1"]), "K6", f(C["K6_foreign_future_minus_own_R2"]))
def r(o): return {k: r(v) for k, v in o.items()} if isinstance(o, dict) else round(o, 3) if isinstance(o, float) else o
for a, v in C["K5"].items(): print("K5", a, json.dumps(r(v))[:2500])
