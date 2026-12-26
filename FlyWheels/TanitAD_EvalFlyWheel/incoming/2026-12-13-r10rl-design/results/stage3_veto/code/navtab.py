"""navtab.py -- the four navtest families of nt-r10rl-veto-s0 minus A1X-C (navfam.py output), both inference seeds, next to A1X-C's own seed-1-minus-seed-0 floor."""
import json
import sys

D = [json.load(open(f"{sys.argv[1]}/navfam_{x}.json", encoding="utf-8"))["families"] for x in ("s0", "s1")]
F = json.load(open(sys.argv[2], encoding="utf-8"))["families"]


def rows(f):
    for fam in ("LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC"):
        for m, r in f[fam].get("metrics", {}).items():
            yield (fam, m), r, True
        for m, r in f[fam].get("descriptive", {}).items():
            if isinstance(r, dict) and "delta" in r:
                yield (fam, m), r, False
    for sl, q in f["LONGITUDINAL"]["distance_keeping"].get("slices", {}).items():
        for m, r in q.get("metrics", {}).items():
            yield ("DISTANCE " + sl, m), r, False


def lv(r):
    for a, b in (("base_mean_error", "rl_mean_error"), ("base_accuracy", "rl_accuracy"), ("base_mean", "rl_mean")):
        if r.get(a) is not None:
            return r[a], r[b]
    return float("nan"), float("nan")


A, B, C = ({k: (r, s) for k, r, s in rows(x)} for x in (*D, F))
for k, (r, s) in A.items():
    q, f = B[k][0], C[k][0]
    if r.get("status") != "OK":
        print(k, "s0", r.get("status"), r.get("reason"), "| s1", q.get("status"))
        continue
    t = lambda z: ("BETTER" if z["lo"] > 0 else ("WORSE" if z["hi"] < 0 else "ns")) if s else ("higher" if z["lo"] > 0 else ("lower" if z["hi"] < 0 else "ns"))  # noqa: E731
    print("%-24s %-34s" % k, *("%9.4f -> %9.4f d %+8.4f [%+8.4f, %+8.4f] %-6s |" % (*lv(z), z["delta"], z["lo"], z["hi"], t(z)) for z in (r, q)), "floor %+.4f" % f["delta"], "" if s else "(descriptive)", ("human %.3f" % r["human_mean"]) if r.get("human_mean") is not None else "")
for n, x in zip(("s0", "s1"), D):
    print(n, "strategic", x["STRATEGIC"]["status"], x["STRATEGIC"].get("reason"), x["STRATEGIC"]["n_turn_active"], "| dk", x["LONGITUDINAL"]["distance_keeping"]["status"], {a: q.get("n") for a, q in x["LONGITUDINAL"]["distance_keeping"].get("slices", {}).items()})
