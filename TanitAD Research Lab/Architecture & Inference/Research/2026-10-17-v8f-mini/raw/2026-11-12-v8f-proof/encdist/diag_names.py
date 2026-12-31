"""diag_names.py -- why is E1_s1 WITHHELD while E1_s0 is ENCODED? Prints ADD173's control fields of both arms side by side (coordinator diagnostic, decides nothing)."""
import json
P = "D:/tanitad/encdist/run/read/%s/ARM173_MID-DEP-8x20.json"
a, b = json.load(open(P % "E1_s0")), json.load(open(P % "E1_s1"))
def flat(d, pre=""):
    out = {}
    for k, v in (d.items() if isinstance(d, dict) else []):
        if isinstance(v, dict):
            out.update(flat(v, pre + k + "."))
        elif not isinstance(v, list):
            out[pre + k] = v
    return out
fa, fb = flat(a), flat(b)
for k in sorted(set(fa) | set(fb)):
    if fa.get(k) != fb.get(k) or any(s in k.lower() for s in ("pass", "name", "ok", "fail", "withh")):
        print(f"{k:70s} s0={str(fa.get(k))[:40]:42s} s1={str(fb.get(k))[:40]}")
