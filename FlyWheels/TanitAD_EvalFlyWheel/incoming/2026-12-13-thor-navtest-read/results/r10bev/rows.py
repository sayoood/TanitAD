"""rows.py <UP name> <families dir> <strat tag>: every family row of one arm minus Thor A1X-C, both inference seeds, better / worse, beside the A1X-C run-to-run floor."""
import json, sys
R = "C:/Users/Admin/r10s3_gate/strat/out/"; up, fd, tag = sys.argv[1:4]
def walk(d, p=()):
    if isinstance(d, dict):
        if "delta" in d and "separated" in d: yield p[-1], d; return
        for k, v in d.items(): yield from walk(v, p + (k,))
L = lambda f: dict(walk({k: v for k, v in json.load(open(f, encoding="utf-8")).items() if k in ("paired", "families")}))
s0, s1 = ({**L(f"{fd}/families_{up}_minus_A1XC_{s}.json"), **L(f"{R}s3fam_{tag}_{s}.json")} for s in ("R8_LEGAL", "R8_LEGAL_s1")); fl = {**L(R + "families_floor_a1xc.json"), **L(R + "s3fam_floor_a1xc_s1_minus_s0.json")}
UPGOOD = ("correct", "adherent"); IDEAL = {"s_goal_lateral_offset_m": 0.0, "s_goal_route_progress_token_ratio": 1.0}; w = []   # signed offset / ratio: no direction is better by itself
def word(k, d): return "-" if not d["separated"] else "moved" if k in IDEAL else ("better" if (d["delta"] > 0) == any(u in k for u in UPGOOD) else "WORSE")
for k in s0:
    a, b, f = s0[k], s1[k], fl.get(k, {}); x, y = word(k, a), word(k, b); print(f"{k:36s} s0 {a['delta']:+.4f} [{a['lo']:+.4f}, {a['hi']:+.4f}] {x:6s} | s1 {b['delta']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] {y:6s} | floor {f.get('delta')}{' sep' if f.get('separated') else ''} n={a.get('n_windows')}")
    if "WORSE" in (x, y): w.append(f"{k} ({x}/{y})")
print("SEPARATED WORSE at a seed:", w or "none")
for s in ("R8_LEGAL", "R8_LEGAL_s1"):
    for nm, a in json.load(open(f"{R}s3fam_{tag}_{s}.json", encoding="utf-8"))["arms"].items(): print(f"  means {s} {nm}: " + ", ".join(f"{k} {a['strategic']['arm'][k]['mean']} (ideal {i})" for k, i in IDEAL.items()))
