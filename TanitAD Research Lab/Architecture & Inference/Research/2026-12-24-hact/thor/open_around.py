"""open_around.py list I N | join : which pictures of the cameras beside and behind (and the outer parts of front left and right) the scenes of HAct 2 need: now and 0.5 s before, for every scene we have (train, x, d, r1s0) and every
further moment of pick.json. Frame lists only, no pictures. join -> around.json: recording -> files, around_report.json."""
import glob, json, os, pickle, sys
import numpy as np
R = "/home/nvidia/hact/"; O = R + "open/"; D = "/home/nvidia/r8ns/navtrain/navsim_logs/trainval/"; CAMS = ("CAM_L0", "CAM_R0", "CAM_L1", "CAM_R1", "CAM_B0")
if sys.argv[1] == "list":
    I, N = int(sys.argv[2]), int(sys.argv[3]); T = {}
    for q in ("train", "x", "d", "r1s0"):
        z = np.load(R + f"work2/pack2_{q}.npz")
        for g, t in zip(z["log"].astype(str).tolist(), z["token"].astype(str).tolist()): T.setdefault(g, {})[t] = q
    for t, (g, _) in json.load(open(O + "pick.json")).items(): T.setdefault(g, {})[t] = "new"
    out, n, miss = {}, {}, 0
    for g in sorted(T)[I::N]:
        f = D + g + ".pkl"
        if not os.path.exists(f): miss += len(T[g]); continue
        q = pickle.load(open(f, "rb")); at = {x["token"]: k for k, x in enumerate(q)}; w = out.setdefault(g, set())
        for t, s in T[g].items():
            k = at.get(t)
            if k is None: miss += 1; continue
            e = n.setdefault(s, [0, 0]); e[0] += 1
            if k and abs(q[k]["timestamp"] - q[k - 1]["timestamp"] - 500000) < 60000: e[1] += 1; w |= {str(q[k - 1]["cams"][c]["data_path"]) for c in CAMS}
            w |= {str(q[k]["cams"][c]["data_path"]) for c in CAMS}
    json.dump({"files": {g: sorted(w) for g, w in out.items()}, "scenes": n, "not found": miss}, open(O + f"around{I}.json", "w")); print("ZZAROUND part", I, n, "not found", miss)
else:
    F, n, miss = {}, {}, 0
    for f in sorted(glob.glob(O + "around[0-9].json")):
        z = json.load(open(f)); F.update(z["files"]); miss += z["not found"]
        for s, (a, b) in z["scenes"].items(): e = n.setdefault(s, [0, 0]); e[0] += a; e[1] += b
    per = {c: sum(c + "/" in x for w in F.values() for x in w) for c in CAMS}; assert all(x.startswith(g + "/CAM_") for g, w in F.items() for x in w); json.dump(F, open(O + "around.json", "w"))
    r = {"recordings": len(F), "pictures per camera": per, "scenes [all, with the earlier picture]": n, "scenes not found": miss, "GB at 35.5 KB": round(sum(per.values()) * 35.5e3 / 1e9, 1)}; json.dump(r, open(O + "around_report.json", "w"), indent=1); print("ZZAROUND_LIST", json.dumps(r))
