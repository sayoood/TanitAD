"""Four metric families on R1. fam2.py OUT.json BASE:ARM [BASE:ARM ...]; an arm is planner, a pick file of work2/infer (NAME), or NAME/rule (own predictions, fixed prices). Reading only."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"
TL, SC = os.environ["TREE_LAUNCH"], os.environ["SC"]
sys.path[:0] = [T0, T0 + "/scripts", SC]
import hact_read as R1, r10rl_read as RR
P = dict(np.load(f"{H}/work/pack_r1s0.npz")); X = np.load(f"{H}/work2/pack2_r1s0.npz"); assert np.array_equal(P["token"], X["token"])
fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0)
def pick(n):
    if n == "planner": return R1.pick(P["key"], None)
    q = np.load(f"{H}/work2/infer/{n.split('/')[0]}_r1s0.npz"); assert np.array_equal(q["token"], P["token"])
    if not n.endswith("/rule"): return R1.pick(P["key"], q["res"])
    dac, nc, ttc, ddc, ep = np.moveaxis(q["sub"].astype(np.float64), -1, 0)
    return np.where(fin, nc * dac * (5 * ttc + 5 * ep + 2) / 12 - .05 * X["off_cmd"] - .05 * (1 - ddc) + .05 * k0, -1e9).argmax(1)
def dump(p):
    n = len(p); q = P
    return {"feat_plan": q["fan"][np.arange(n), p].reshape(n, -1), "gt_future": q["human"], "gt_future_present": np.isfinite(q["human"]).all((1, 2)), "drive_cmd": q["cmd"], "ego_speed0": q["v0"],
            "lead_grid": q["lead_grid"], "lead_len": q["lead_len"], "lead_n": q["lead_n"], "lead_truncated": q["lead_truncated"], "log_name": q["log"], "token": q["token"]}
def one(c): b, a = c.split(":"); return f"{a} against {b}", RR.families(dump(pick(b)), dump(pick(a)), P["log"].astype(str), RR.N_BOOT, TL + "/taniteval")
def walk(q, p=""):
    if isinstance(q, dict):
        if "delta" in q and "lo" in q: yield p, q
        else:
            for k, v in q.items(): yield from walk(v, p + "/" + str(k))
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: R = dict(ex.map(one, sys.argv[2:]))
    json.dump(R, open(sys.argv[1], "w", encoding="utf-8"), indent=1, default=float)
    for n, F in R.items():
        rows = dict(walk(F)); print("==", n, "|", len(rows), "rows; status", {k: v.get("status") for k, v in F.items() if isinstance(v, dict)})
        for r, x in rows.items():
            t = "WORSE " if x.get("separated_worse") else "better" if x.get("separated_better") else "      "
            if x["delta"] is not None and (t.strip() or r.count("/metrics/")): print(f"  {t} {r} {x['delta']:+.4g} [{x['lo']:+.3g}, {x['hi']:+.3g}] n {x.get('n_units')}")
            elif x["delta"] is None: print("   none ", r, str(x.get("reason"))[:120])
