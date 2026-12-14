#!/usr/bin/env python3
"""screen_twolevel.py OUT FOLDER... -- which banked pooled-seed cells could lose their separation under one clip draw shared by all seeds.
Bound used: the clip part of the variance is at most S times larger when S seeds share the clips, the seed part is unchanged, so the half-width grows by at most sqrt(S). A separated cell with |D| > sqrt(S) x half-width
(measured to the bound nearest 0) is SAFE whatever the overlap; the others are EXPOSED and need a re-read. Normal approximation; a screen, not an interval."""
import json, math, os, sys


def cells(o, path=""):
    if isinstance(o, dict):
        if all(k in o for k in ("D", "A_lo", "A_hi")) or all(k in o for k in ("D", "lo", "hi")): yield path, o
        for k, v in o.items(): yield from cells(v, path + "/" + str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from cells(v, f"{path}/{i}")


def classify(D, lo, hi, S):
    """(separated, safe)"""
    sep = lo > 0 or hi < 0
    if not sep: return False, True
    near = D - lo if D > 0 else hi - D
    return True, abs(D) > math.sqrt(S) * near


def main(out, *dirs):
    res = {}
    for d in dirs:
        for r, ds, fs in os.walk(d):
            ds[:] = [x for x in ds if not x.startswith(("dump_", "ticks", "__", "runs"))]
            for f in fs:
                p = os.path.join(r, f)
                if not f.endswith(".json") or os.path.getsize(p) > 30e6: continue
                try: J = json.load(open(p, encoding="utf-8"))
                except Exception: continue
                n = sep = 0; ex = []
                for path, c in cells(J):
                    S = c.get("n_seeds") or (len(c["d_s"]) if isinstance(c.get("d_s"), list) else 0); lo = c.get("A_lo", c.get("lo")); hi = c.get("A_hi", c.get("hi"))
                    if S < 2 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (c["D"], lo, hi)): continue
                    n += 1; a, b = classify(c["D"], lo, hi, S); sep += a
                    if a and not b: ex.append([path, S, round(c["D"], 5), round(lo, 5), round(hi, 5)])
                if n: res[p.replace("\\", "/")] = {"cells": n, "separated": sep, "exposed": len(ex), "list": ex}
    json.dump(res, open(out, "w"), indent=0)
    for p, v in res.items(): print(v["cells"], v["separated"], v["exposed"], p[-110:])


if __name__ == "__main__": main(*sys.argv[1:])
