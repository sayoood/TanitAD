# ADD194 post-hoc diagnostic (not a card result): initial speed v0 and max GT path speed per eval window, by road class.
import json, sys, numpy as np
sys.path.insert(0, sys.argv[1]); import hierrep_read as H
root, strata, names, out = sys.argv[2:6]
meta = {r["clip_id"]: r for r in json.load(open(strata))}; clips = json.load(open(names))
D = H.load_dump(H.dump_dir(root, "DAG", 0), 141)
ep = D["clip_index"].astype(int); rc = np.array([meta.get(clips[i], {}).get("road_class", "") for i in ep])
g = D["g"]; dt = 0.2  # 30 steps over 6 s
vmax = np.linalg.norm(np.diff(np.concatenate([np.zeros_like(g[:, :1]), g], 1), axis=1), axis=-1).max(1) / dt
res = {}
for c in ("urban", "highway", "intersection"):
    m = rc == c; v0 = D["v0"][m]
    res[c] = {"n_windows": int(m.sum()), "n_clips": int(len(set(ep[m]))), "v0_p50": float(np.median(v0)), "v0_p90": float(np.percentile(v0, 90)),
              "v0_max": float(v0.max()), "vmax_path_p90": float(np.percentile(vmax[m], 90))}
u90 = np.percentile(D["v0"][rc == "urban"], 99)
res["share_v0_above_urban_p99"] = {c: float((D["v0"][rc == c] > u90).mean()) for c in ("highway", "intersection")}
res["urban_v0_p99"] = float(u90)
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))
