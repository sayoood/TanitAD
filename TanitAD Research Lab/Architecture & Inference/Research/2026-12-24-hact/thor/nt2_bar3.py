"""Which full arm is the final one, and whether it may be read on navtest: PREREG_HACT2D.md (J = joint pick of the two seeds, S = mean of the two alone) and bar 3 of PREREG_HACT2.md, from the stored picks and nothing else.
nt2_bar3.py SCRIPTS F0 F1   makes the joint picks if missing; last line: ZZNT2_BAR3 HOLDS|DOES NOT HOLD J|S {numbers}; ends with 0 only if bar 3 holds."""
import json, os, subprocess, sys
import numpy as np
S, a, b = sys.argv[1:]; sys.path[:0] = [S + "/..", S]
import hact2_read as R2
W = "/home/nvidia/hact/work2/"; j = a[:-1] + "j"; D = {}
def decide(js, final_d, final_r1):
    return js[0] >= 0.2 and js[1] > 0, final_d[0] >= 1.0 and final_d[1] > 0 and not final_r1[2] < 0
if __name__ == "__main__":
    for s in ("d", "r1s0"):
        f = lambda n: f"{W}infer/{n}_{s}.npz"
        if not os.path.exists(f(j)): subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "nt2_joint.py"), f(j), f(a), f(b)], check=True)
        z = np.load(f"{W}pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}
        t = R2.table(P, {"PL": [f("PL0"), f("PL1")], "S": [f(a), f(b)], "J": [f(j)]}, ["PL", "S", "planner"]); D[s] = t["difference"]
        for n, v in t["level"].items(): print(s, n, v)
        for n, v in t["difference"].items(): print(s, n, " | ".join("%s %+.2f [%+.2f, %+.2f]%s" % (k, *q, "" if q[1] <= 0 <= q[2] else " *") for k, q in v.items()))
    js = D["d"]["J - S"]["PDMS"]; two = js[0] >= 0.2 and js[1] > 0; n = "J" if two else "S"; two, ok = decide(js, D["d"][n + " - PL"]["PDMS"], D["r1s0"][n + " - PL"]["PDMS"]); full = a[1] == b[1] == "f" and a[2] + b[2] == "01"
    print("ZZNT2_BAR3", "HOLDS" if ok and full else "DOES NOT HOLD", n, json.dumps({"seeds": [a, b], "J - S on D": js, "S - PL on D": D["d"]["S - PL"]["PDMS"], "J - PL on D": D["d"]["J - PL"]["PDMS"], "S - PL on R1": D["r1s0"]["S - PL"]["PDMS"], "J - PL on R1": D["r1s0"]["J - PL"]["PDMS"], "full arms": full})); sys.exit(0 if ok and full else 1)
