"""raw.py : simulated records as published (before any step of ours): speed of road users over the 12 frames (4 past and now, 8 future) in world coordinates, and against the recorded drive at the same place in time. CPU."""
import glob, sys, zipfile, collections
import numpy as np
sys.path.insert(0, "/home/nvidia/hact/sim"); import sim_logs as L
V = collections.defaultdict(list); E = []; n = 0; src = []; GV = []
for f in sorted(glob.glob("/home/nvidia/hact/sim/meta/z/pdm0_0[0-2]*.zip"))[:12]:
    z = zipfile.ZipFile(f)
    for m in z.namelist()[:40]:
        fr = L.load(z.read(m)); n += 1
        if n == 1:
            print(m, len(fr), sorted(fr[0].keys())); print({k: (type(v).__name__, getattr(v, "shape", None) or (len(v) if hasattr(v, "__len__") else v)) for k, v in fr[0]["anns"].items()}); print([(x["token"], x["timestamp"], x["frame_idx"], x.get("log_name"), x.get("scene_name")) for x in fr[:5]])
        P = [dict(zip(x["anns"]["track_tokens"], L.world(x)[0])) for x in fr]; names = [dict(zip(x["anns"]["track_tokens"], x["anns"]["gt_names"])) for x in fr]; gv = [dict(zip(x["anns"]["track_tokens"], np.linalg.norm(np.asarray(x["anns"]["gt_velocity_3d"]).reshape(-1, 3)[:, :2], axis=1))) for x in fr] if "gt_velocity_3d" in fr[0]["anns"] else None
        for t in P[0]:
            if all(t in p for p in P) and names[0][t] == "vehicle":
                q = np.array([p[t] for p in P]); V["v"].append(np.linalg.norm(np.diff(q, axis=0), axis=1) / .5)
                if gv: GV.append([g[t] for g in gv])
        e = np.array([np.asarray(x["ego2global"], float)[:2, 3] for x in fr]); E.append(np.linalg.norm(np.diff(e, axis=0), axis=1) / .5); src.append(collections.Counter(names[3].values()))
v = np.array(V["v"]); e = np.array(E); print(n, "scenes, cars there all the time", len(v)); print("steps: -1.5 to -1, -1 to -0.5, -0.5 to 0 | 0 to 0.5 ... 3.5 to 4")
m = v[:, 3] > 1; print("moving in 0 to 0.5 s:", m.sum(), np.round(v[m].mean(0), 2)); m = v[:, 0] > 1; print("moving in -1.5 to -1 s:", m.sum(), np.round(v[m].mean(0), 2), "standing", np.round((v[m] < .1).mean(0), 2)); m = v[:, 2] > 1; print("moving in -0.5 to 0 s:", m.sum(), np.round(v[m].mean(0), 2)); print("own car", np.round(e.mean(0), 2))
if GV: g = np.array(GV); print("speed written in the record", np.round(g[v[:, 2] > 1].mean(0), 2))
print("kinds at the present moment", sum(src, collections.Counter()))
