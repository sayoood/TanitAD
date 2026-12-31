"""famtab.py <famfix.json> -- old (wrong time grid) against new (0.5 s grid) family rows, all four cells; the separated-worse family rows of each."""
import json
import sys

d = json.load(open(sys.argv[1], encoding="utf-8"))
CE = ["sample_s0", "sample_s1", "hold_s0", "hold_s1"]


def rows(f):
    for fam in ("LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC"):
        for m, r in f[fam].get("metrics", {}).items():
            yield fam, m, r, True
        for m, r in f[fam].get("descriptive", {}).items():
            if isinstance(r, dict) and "delta" in r:
                yield fam, m, r, False
    dk = f["LONGITUDINAL"]["distance_keeping"]
    for m, r in dk.get("slices", {}).get("all_lead_tokens", {}).get("metrics", {}).items():
        yield "DISTANCE", m, r, False


def lv(r):
    for a, b in (("base_mean_error", "rl_mean_error"), ("base_accuracy", "rl_accuracy"), ("base_mean", "rl_mean")):
        if r.get(a) is not None:
            return r[a], r[b]
    return float("nan"), float("nan")


worse = {"old": [], "new": []}
for c in CE:
    print("==", c, "n", d["cells"][c]["n"])
    N, O = {(f, m): (r, s) for f, m, r, s in rows(d["cells"][c]["new"])}, {(f, m): (r, s) for f, m, r, s in rows(d["cells"][c]["old"])}
    for k, (r, s) in N.items():
        o = O[k][0]
        if r.get("status") != "OK":
            print("  ", k, r)
            continue
        t = lambda q: ("BETTER" if q["lo"] > 0 else ("WORSE" if q["hi"] < 0 else "-")) if s else ("HIGHER" if q["lo"] > 0 else ("LOWER" if q["hi"] < 0 else "-"))  # noqa: E731
        b, a = lv(r)
        ob, oa = lv(o)
        print("  %-12s %-36s NEW %9.4f -> %9.4f  d %+8.4f [%+8.4f, %+8.4f] %-6s | OLD %9.4f -> %9.4f d %+8.4f %s%s" % (k[0], k[1], b, a, r["delta"], r["lo"], r["hi"], t(r), ob, oa, o["delta"], t(o), "" if s else "  (descriptive)"))
        for nm, q in (("new", r), ("old", o)):
            if s and q["separated_worse"]:
                worse[nm].append((c, k[1], round(q["delta"], 5), round(q["lo"], 5), round(q["hi"], 5)))
    h = d["cells"][c]["new"]["LONGITUDINAL"]["distance_keeping"]["slices"]["all_lead_tokens"]["metrics"]
    print("   human:", {m: round(v["human_mean"], 3) for m, v in h.items()}, "ceiling", d["cells"][c]["new"]["STRATEGIC"]["human_ceiling"]["s_dec_turn_active_adherence"])
print("OLD separated worse:", *worse["old"], sep="\n  ")
print("NEW separated worse:", *worse["new"], sep="\n  ")
