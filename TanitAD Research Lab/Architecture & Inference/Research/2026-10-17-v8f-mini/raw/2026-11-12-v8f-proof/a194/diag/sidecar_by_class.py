# Post-hoc: speed sidecar (v_hi_ms, bin, limit_kmh, over_ceiling) by road class, ADD194 urban training set vs the removed clips.
import json, sys, collections, numpy as np
side, strata, urban = sys.argv[1:4]
meta = {r["clip_id"]: r for r in json.load(open(strata))}
U = set(json.load(open(urban)))
rows = [json.loads(l) for l in open(side)]
out = {}
for name, sel in (("train_urban", lambda r: r["clip_id"] in U),
                  ("removed_highway", lambda r: r["clip_id"] not in U and meta.get(r["clip_id"], {}).get("road_class") == "highway"),
                  ("removed_intersection", lambda r: r["clip_id"] not in U and meta.get(r["clip_id"], {}).get("road_class") == "intersection")):
    R = [r for r in rows if sel(r)]; v = np.array([r["v_hi_ms"] for r in R])
    out[name] = {"n": len(R), "v_hi_p50": float(np.median(v)), "v_hi_p99": float(np.percentile(v, 99)), "v_hi_max": float(v.max()),
                 "limit_kmh": dict(sorted(collections.Counter(r["limit_kmh"] for r in R).items(), key=lambda kv: str(kv[0]))),
                 "bin": dict(sorted(collections.Counter(r["bin"] for r in R).items())), "over_ceiling": sum(bool(r["over_ceiling"]) for r in R),
                 "valid": sum(int(r["valid"]) for r in R)}
print(json.dumps(out, indent=1))
