import json, sys
R = json.load(open(sys.argv[1], encoding="utf-8"))["families_R1"]
def g(o, p):
    for k in p: o = o[k]
    return o
def walk(o, p=()):
    if isinstance(o, dict):
        if "delta" in o and "lo" in o: yield p, o; return
        for k, v in o.items(): yield from walk(v, p + (str(k),))
first = R["A0_vs_base_r1s0"]
for p, d in walk(first):
    if "slices" in p and "all_lead_tokens" not in p: continue
    if "descriptive" in p: continue
    c = [g(R[k], p) for k in R]; f = lambda x: "%.4g" % x if isinstance(x, (int, float)) else "-"
    print(p[0], p[-1], "| n", d.get("n_units"), "| base", f(d.get("base_mean_error")), "|", " ; ".join("%s %s [%s, %s]%s" % (k[:2] + k[-2:], f(x["delta"]), f(x["lo"]), f(x["hi"]), "B" if x.get("separated_better") else "W" if x.get("separated_worse") else "") for k, x in zip(R, c)))
print(json.dumps({k: v for k, v in first["TACTICAL"].items() if k != "metrics"}, default=str)[:1500]); print({k: str(v)[:300] for k, v in first["STRATEGIC"].items() if k not in ("metrics", "descriptive")})
print({k: str(v)[:200] for k, v in first["LONGITUDINAL"]["distance_keeping"].items() if k != "slices"}, list(first["LONGITUDINAL"]["distance_keeping"]["slices"]["all_lead_tokens"].keys()))
