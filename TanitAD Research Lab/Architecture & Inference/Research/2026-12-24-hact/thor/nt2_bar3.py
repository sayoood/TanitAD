"""Which full arm is the final one, and whether it may be read on navtest, from the stored picks and nothing else:
 1. PREREG_HACT2D.md: J (the two seeds decide together) or S (mean of the two alone), under the built-in rule;
 2. PREREG_HACT2E.md: that form under the careful rule, or under the built-in one;
 3. bar 3 of PREREG_HACT2.md for the outcome.
Two arms with different letters (Tf0 Mf0, PREREG_HACT2I.md, bar 3; Zf0 Tf0 or Af0 Bf0, PREREG_HACT2J.md, bar 3): S is the first one alone, and J must beat it.
nt2_bar3.py SCRIPTS F0 F1   last line: ZZNT2_BAR3 HOLDS|DOES NOT HOLD J|S careful|built-in {numbers}; ends with 0 only if bar 3 holds."""
import json, os, subprocess, sys
import numpy as np
W = "/home/nvidia/hact/work2/"; D = {}
def two(js): return js[0] >= 0.2 and js[1] > 0
def careful(d):
    """d: careful minus built-in on D, {name: (mean, low, high)}. Score not lower; distance kept better, separated; collisions, road and direction not separated worse."""
    return d["PDMS"][0] >= 0 and d["TTC"][1] > 0 and not any(d[k][2] < 0 for k in ("NC", "DAC", "direction"))
def bar3(d, r1): return d[0] >= 1.0 and d[1] > 0 and not r1[2] < 0
if __name__ == "__main__":
    S, a, b = sys.argv[1:]; sys.path[:0] = [S + "/..", S]; j = a[:-1] + "j"
    import hact2_read as R2
    for s in ("d", "r1s0"):
        subprocess.run(["bash", os.path.join(os.path.dirname(os.path.abspath(__file__)), "nt2_forms.sh"), W + "infer", s, a, b], check=True)
        f = lambda n: f"{W}infer/{n}_{s}.npz"; z = np.load(f"{W}pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}
        t = R2.table(P, {"PL": [f("PL0"), f("PL1")], "S": [f(a), f(b)] if a[0] == b[0] else [f(a)], "J": [f(j)], "Sc": [f(a + "c"), f(b + "c")] if a[0] == b[0] else [f(a + "c")], "Jc": [f(j + "c")]}, ["PL", "S", "J", "planner"]); D[s] = t["difference"]
        for n, v in t["level"].items(): print(s, n, v)
        for n, v in t["difference"].items(): print(s, n, " | ".join("%s %+.2f [%+.2f, %+.2f]%s" % (k, *q, "" if q[1] <= 0 <= q[2] else " *") for k, q in v.items()))
    js = D["d"]["J - S"]["PDMS"]; n = "J" if two(js) else "S"; c = D["d"][f"{n}c - {n}"]; use = careful(c); x = n + ("c" if use else ""); ok = bar3(D["d"][x + " - PL"]["PDMS"], D["r1s0"][x + " - PL"]["PDMS"]); full = a[1] == b[1] == "f" and (a[2] + b[2] == "01" if a[0] == b[0] else a[0] + b[0] in ("TM", "ZT", "AB"))
    print("ZZNT2_BAR3", "HOLDS" if ok and full else "DOES NOT HOLD", n, "careful" if use else "built-in", json.dumps({"seeds": [a, b], "J - S on D": js, "careful - built-in on D": {k: c[k] for k in ("PDMS", "TTC", "NC", "DAC", "direction")}, "final - PL on D": D["d"][x + " - PL"]["PDMS"], "final - PL on R1": D["r1s0"][x + " - PL"]["PDMS"], "built-in - PL on D": D["d"][n + " - PL"]["PDMS"], "full arms": full})); sys.exit(0 if ok and full else 1)
