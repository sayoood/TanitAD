"""decompose.py: where the D1 route-following loss sits -- fan coverage (does a compliant reachable candidate exist?), the selected
ANCHOR's compliance, and the emitted PLAN's -- D1 vs K2 at both inference seeds, read from the banked navcomp_*.json (8f0f5b81).
Read-only; prints the blocks verbatim enough to cite. MM 4a3d05, 2026-11-29."""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
H = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "..", "..", "d1read", "result", "strategic")   # the banked navcomp_*.json


def short(o, dep=0, maxdep=3):
    if isinstance(o, dict):
        return {k: (short(v, dep + 1, maxdep) if dep < maxdep else "...") for k, v in o.items()
                if k not in ("per_clip", "per_window", "boot", "samples")}
    if isinstance(o, list):
        return o if len(o) <= 6 else f"[list {len(o)}]"
    return round(o, 4) if isinstance(o, float) else o


for a in ("D1_s0", "K2_s0", "D1_s1", "K2_s1"):
    d = json.load(open(os.path.join(SRC, f"navcomp_{a}.json"), encoding="utf-8"))
    print(f"===== {a}")
    print("fan_coverage.nav_true:", json.dumps(short(d["fan_coverage"]["nav_true"]), ensure_ascii=False)[:1500])
    for r in ("plan", "anchor"):
        c = d["readouts"][r]["conditionings"]["nav_true"]["compliance_with_TRUE_command"]
        print(f"readout {r} nav_true:", json.dumps(short(c, maxdep=1), ensure_ascii=False)[:400])
    print("tolerance:", json.dumps(short(d["tolerance"]["values"]), ensure_ascii=False)[:300])
    if a == "D1_s0":
        print("strata.census:", json.dumps(short(d["strata"]["census"]), ensure_ascii=False)[:800])
