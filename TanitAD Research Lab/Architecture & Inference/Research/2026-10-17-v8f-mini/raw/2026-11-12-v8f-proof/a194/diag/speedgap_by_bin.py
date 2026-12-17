# Post-hoc, descriptive (not a card result): per speed-limit bin, HIER-FLAT and DAG-FLATDAG speed MAE / heading, mean over 3 seeds,
# crossed clip bootstrap (one clip draw shared by seeds), B 2000, rng 0. Groups: road class x bin.
import json, sys, numpy as np
sys.path.insert(0, sys.argv[1]); import hierrep_read as H
root, strata, names, side, out = sys.argv[2:7]
meta = {r["clip_id"]: r for r in json.load(open(strata))}; clips = json.load(open(names))
sb = {json.loads(l)["clip_id"]: json.loads(l) for l in open(side)}
V = {}
for a in ("HIER", "FLAT", "DAG", "FLATDAG"):
    for s in (0, 1, 2):
        D = H.load_dump(H.dump_dir(root, a, s), 141); V[a, s] = H.comps(D["cl"], D["g"])
ep = D["clip_index"].astype(int); ids = np.unique(ep); inv = np.searchsorted(ids, ep)
rc = np.array([meta[clips[i]]["road_class"] for i in ids]); bn = np.array([sb[clips[i]]["bin"] for i in ids])
rng = np.random.default_rng(0); res = {}
for (A, B) in (("HIER", "FLAT"), ("DAG", "FLATDAG")):
    for met in ("speed_mae_mps", "heading_mae_deg", "ade6_m"):
        per = []
        for s in (0, 1, 2):
            d = V[A, s][met] - V[B, s][met]
            per.append(np.bincount(inv, d, len(ids)) / np.bincount(inv, None, len(ids)))
        per = np.array(per)  # seeds x clips
        for g, m in (("highway_bin3", (rc == "highway") & (bn == 3)), ("highway_bin2", (rc == "highway") & (bn == 2)),
                     ("urban_bin2", (rc == "urban") & (bn == 2)), ("urban_bin01", (rc == "urban") & (bn <= 1)), ("intersection", rc == "intersection")):
            idx = np.where(m)[0]; pt = per[:, idx].mean()
            bs = [per[:, rng.choice(idx, len(idx))].mean() for _ in range(2000)]
            res[f"{A}-{B}|{met}|{g}"] = {"n_clips": int(len(idx)), "D": float(pt), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}
json.dump(res, open(out, "w"), indent=1)
for k, v in res.items(): print(f"{k:45s} n={v['n_clips']:3d} {v['D']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]")
