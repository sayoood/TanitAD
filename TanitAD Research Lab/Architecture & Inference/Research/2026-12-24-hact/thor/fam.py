import json
R = json.load(open("/home/nvidia/hact/read/READ_PATH.json")); F = R["families_R1"]
def walk(q, p=""):
    if isinstance(q, dict):
        if "delta" in q and "lo" in q: yield p, q
        else:
            for k, v in q.items(): yield from walk(v, p + "/" + str(k))
rows = {k: dict(walk(v)) for k, v in F.items()}; ks = list(rows)
print(len(ks), ks, "rows", {k: len(v) for k, v in rows.items()})
for n in ("P", "PL"):
    c = [k for k in ks if k.startswith(n + "0") or k.startswith(n + "1")]; names = list(rows[c[0]])
    print("==", n)
    for r in names:
        q = [rows[k].get(r) for k in c]; w = sum(bool(x and x["separated_worse"]) for x in q); b = sum(bool(x and x["separated_better"]) for x in q)
        if w or b: print(("WORSE %d " % w if w else "        ") + ("better %d " % b if b else "         "), r, " | ".join("%+.4g [%+.3g,%+.3g]" % (x["delta"], x["lo"], x["hi"]) if x and x["delta"] is not None else "-" for x in q))
x = F[ks[0]]; print({k: (list(v) if isinstance(v, dict) else v) for k, v in x.items()})
