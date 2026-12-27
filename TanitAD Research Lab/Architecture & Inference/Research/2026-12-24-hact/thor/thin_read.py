"""thin_read.py: H-HACT2-14. Sa0 (25,163 scenes over 989 recordings) against Ma0 (as many over 305) and against the full run after 3 passes (82,977 over 989; about as many steps). D and R1, paired bootstrap over logs."""
import json, sys
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_96356c468156/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
A = {"Ma0": "Ma0", "Sa0": sys.argv[1] if len(sys.argv) > 1 else "Sa0", "full3": "y3"}; out = {}
for s in ("d", "r1s0"):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; log, city = P["log"].astype(str), z["city"].astype(str); V = {}
    for n, f in A.items(): q = np.load(f"{H}/work2/infer/{f}_{s}.npz"); assert np.array_equal(q["token"], z["token"]); V[n] = R2.values(P, R1.pick(P["key"], q["res"]))
    for c in ["all"] + sorted(set(city)):
        m = np.ones(len(log), bool) if c == "all" else city == c; print("==", s, c, m.sum(), "scenes |", " ".join("%s %.2f" % (n, V[n]["PDMS"][m].mean()) for n in V))
        for nm, a, b in (("RECORDINGS Sa0 - Ma0", "Sa0", "Ma0"), ("MOMENTS full3 - Sa0", "full3", "Sa0"), ("both full3 - Ma0", "full3", "Ma0")):
            r = {k: [float(x) for x in R2.boot((V[a][k] - V[b][k])[m], log[m])] for k in V[a]}; out[f"{s}|{c}|{nm}"] = r; print("  ", nm.ljust(22), " | ".join("%s %+.2f [%+.2f, %+.2f]%s" % (k, *v, " better" * (v[1] > 0 and k not in ("zero", "human_m") or v[2] < 0 and k in ("zero", "human_m")) + " WORSE" * (v[2] < 0 and k not in ("zero", "human_m") or v[1] > 0 and k in ("zero", "human_m"))) for k, v in r.items()))
m = out["d|all|MOMENTS full3 - Sa0"]["PDMS"]; r = out["d|all|RECORDINGS Sa0 - Ma0"]["PDMS"]; v = "MOMENTS COUNT" if m[0] >= .4 and m[1] > 0 else "ONLY RECORDINGS COUNT" if m[0] <= .2 else "BETWEEN"; json.dump(out, open(f"{H}/work2/READ_THIN.json", "w"), indent=1)
print("ZZTHINREAD %s | moments %+.2f [%+.2f, %+.2f] | recordings %+.2f [%+.2f, %+.2f]" % (v, *m, *r))
