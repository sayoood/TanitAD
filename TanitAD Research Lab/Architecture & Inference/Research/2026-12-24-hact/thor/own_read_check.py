"""lab_ownread.py: own_read.py on made-up picks whose verdict is known beforehand (official labels of D, no model)."""
import json, os, sys, io, contextlib
import numpy as np
H = "/home/nvidia/hact"; O = H + "/q/fake"; os.makedirs(O, exist_ok=True); os.environ["INF"] = os.environ["OUT"] = O; sys.argv = ["x", "Fk0", "Tk0"]
import own_read as R
P = np.load(H + "/work2/pack2_d.npz"); t = P["terms"]; N, K = t.shape[:2]; r = np.random.default_rng(0)
key = np.where(np.isfinite(P["key"]), P["key"], -1e9).astype(np.float32)                     # a pick that is as good as the planner's
hot = lambda i: np.eye(K, dtype=np.float32)[i]
import hact2_read as R2
Q = {k: P[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "v0", "fan", "log_xy", "log_ok")}
pd = np.stack([R2.values(Q, np.full(N, j))["PDMS"] for j in range(K)], 1); pd = np.where(np.isfinite(P["key"]), pd, -1); best, worst = pd.argmax(1), np.where(pd < 0, 999, pd).argmin(1)
some = key.argmax(1).copy(); f = r.random(N) < 0.10; some[f] = worst[f]                          # one in ten scenes goes to the worst plan
def case(name, arm, twin, offa, offt, B, want):
    for n, s, off in (("Fk0_d", arm, offa), ("Tk0_ds", twin, offt)): np.savez(f"{O}/{n}.npz", token=P["token"], one_score=s, one_offO=s, one_offT=s, one_offS=off)
    json.dump({"B_no_collapse": B, "C_upper_levels_keep_what_lasts": True}, open(f"{O}/READ_SPACE_Fk0.json", "w")); g = io.StringIO()
    with contextlib.redirect_stdout(g): R.main()
    line = g.getvalue().strip().splitlines()[-1]; print("ZZFAKE", "ok  " if all(w in line for w in want) else "MISS", name, "|", line, flush=True)
k, b, s = key, hot(best), hot(some)
case("the same picks", k, k, k, k, True, ("A:HOLDS", "D:FAIL", "ADOPT: NO"))
case("always the best plan", b, k, b, k, True, ("A:HELPS", "D:FAIL", "ADOPT: YES"))
case("one in ten to the worst plan", s, k, s, k, True, ("A:COSTS", "ADOPT: NO"))
case("same score, S counts more", k, k, s, k, True, ("A:HOLDS", "D:PASS", "ADOPT: YES"))
case("the best plan, but a level collapsed", b, k, b, k, False, ("A:HELPS", "B:FAIL", "ADOPT: NO"))
