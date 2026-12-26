"""PREREG_VDAC_TRK AMENDMENT 2 (PI 2026-11-28 "50% pool"): the deterministic list of training archives/logs.
Exactly vdt_frame_cost.py's greedy order (frames per archive byte, best first, label_store minus HC40), stopped at the first archive
where the cumulative pool share reaches 0.50 (its curve mark: 85 archives, 49,841 frames, 490.4 GB). CPU, reads manifests only.
  python pool50.py --store <label_store> --hc40 <HC40.txt> --meta <safehead_cache/meta> --out <POOL50.json>"""
import argparse, json, os, sys

sys.path.insert(0, "E:/Projects/TanitAD-artifacts/vdactrk/build/b1/refe")
import vdt_frame_cost as V  # noqa: E402  (store_counts: the same key counts the trainer's sampler uses)

ap = argparse.ArgumentParser()
ap.add_argument("--store", required=True); ap.add_argument("--hc40", required=True); ap.add_argument("--meta", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--share", type=float, default=0.5)
a = ap.parse_args()
counts = V.store_counts(a.store)
hc = {x.strip() for x in open(a.hc40, encoding="utf-8") if x.strip()}
m = json.load(open(os.path.join(a.meta, "trainval_0-199.json")))
l2a = {l: k.replace("openscene_sensor_trainval", "openscene_sensor_trainval_camera") for k, v in m.items() for l in v}
tree = json.load(open(os.path.join(a.meta, "hf_tree_openscene-v1.1_openscene_sensor_trainval_camera.json")))
size = {x["path"].rsplit("/", 1)[1][:-4]: x["size"] for x in tree}
byarch = {}
for l, n in counts.items():
    if l not in hc:
        e = byarch.setdefault(l2a[l], [0, []]); e[0] += n; e[1].append(l)
order = sorted(byarch, key=lambda x: -byarch[x][0] / size[x])
tot = sum(v[0] for v in byarch.values())
cur, sel = 0, []
for x in order:
    cur += byarch[x][0]; sel.append(x)
    if cur / tot >= a.share:
        break
logs = sorted(l for x in sel for l in byarch[x][1])
out = {"tool": "pool50/1", "share_target": a.share, "share": cur / tot, "archives": sel, "n_archives": len(sel), "n_logs": len(logs), "pool_frames": cur,
       "stream_GB": round(sum(size[x] for x in sel) / 1e9, 1), "logs": logs, "hc40_overlap": len(set(logs) & hc)}
json.dump(out, open(a.out, "w"), indent=1)
open(a.out.replace(".json", "_logs.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(logs) + "\n")
print({k: v for k, v in out.items() if k not in ("archives", "logs")})
