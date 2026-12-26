# ADD195 note A1 (written after the c2 failure, before this check was run): the causal class reads the EXECUTED ego speed, so the scope check
# admits a differing window when its clip has a window with logged v0 >= 20 m/s OR the model's executed speed in the causal or cap2 run
# exceeds 27.78 m/s within the first 4 s (the rows the replans at 2 s and 4 s read).
import json, sys, numpy as np
sys.path.insert(0, sys.argv[1]); import hierrep_read as H
cap, causal, out = sys.argv[2:5]
def spd(x):
    return np.linalg.norm(np.diff(np.concatenate([np.zeros_like(x[:, :1]), x], 1), axis=1), axis=-1) / 0.2
res = {}
for a in ("DAG", "FLATDAG"):
    for s in (0, 1, 2):
        c = H.load_dump(H.dump_dir(causal, a, s), 141)
        x = H.load_dump(f"{cap}/{a}_s{s}_cap2/dump_{a}_s{s}_cap2_m10_causal_cap2_heads", 141)
        ep = c["clip_index"].astype(int); fast = np.isin(ep, np.unique(ep[c["v0"] >= 20.0]))
        dw = np.nanmax(np.abs(x["cl"] - c["cl"]).reshape(len(ep), -1), 1) > 1e-6
        ex = np.maximum(spd(c["cl"])[:, :20].max(1), spd(x["cl"])[:, :20].max(1)) > 27.78
        bad = dw & ~(fast | ex)
        res[f"{a}_s{s}"] = {"differing": int(dw.sum()), "admitted_by_fast_clip": int((dw & fast).sum()), "admitted_by_executed_speed_only": int((dw & ~fast & ex).sum()), "unexplained": int(bad.sum())}
res["PASS"] = all(v["unexplained"] == 0 and v["differing"] > 0 for k, v in res.items() if k != "PASS")
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res))
