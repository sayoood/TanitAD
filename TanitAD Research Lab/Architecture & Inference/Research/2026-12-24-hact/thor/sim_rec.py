"""rec.py : are the road users of a simulated scene, at its present moment, where the recording has them at that time? If so their recorded future can be used for the labels in place of the simulator's rule (IDM). CPU."""
import glob, os, pickle, sys, zipfile, collections
import numpy as np
sys.path.insert(0, "/home/nvidia/hact/sim"); import sim_logs as L
R = "/home/nvidia/r8ns/navtrain/navsim_logs/trainval/"; print(len(os.listdir(R)), "recorded logs", sorted(os.listdir(R))[:2])
have = {f[:-4] for f in os.listdir(R)}; c = collections.Counter(); D = [[] for _ in range(12)]; Dv = []; Ds = []; dt = []; off = []; cache = {}; fut = []; ido = collections.Counter(); ex = 0
for f in sorted(glob.glob("/home/nvidia/hact/sim/meta/z/pdm0_*.zip"))[::6]:
    z = zipfile.ZipFile(f)
    for m in z.namelist()[::37]:
        log, tok, k = m[:-4].rsplit("-", 2); c["scenes"] += 1
        if log not in have: c["log not here"] += 1; continue
        if log not in cache:
            cache.clear(); u = L.load(open(R + log + ".pkl", "rb").read()); cache[log] = u
        u = cache[log]; ts = np.array([x["timestamp"] for x in u]); fr = L.load(z.read(m)); i0 = next((i for i, x in enumerate(u) if x["token"] == tok), None); c["real moment found" if i0 is not None else "real moment not found"] += 1
        g = [int(np.argmin(abs(ts - x["timestamp"]))) for x in fr]; d = [ts[i] - x["timestamp"] for i, x in zip(g, fr)]
        if max(map(abs, d)) > 60000: c["time not in the recording"] += 1; continue
        c["used"] += 1; dt.append(d[3]);
        if i0 is not None: off.append(fr[3]["timestamp"] - u[i0]["timestamp"])
        e = [np.asarray(x["ego2global"], float)[:2, 3] for x in (fr[3], u[g[3]])]; Ds.append(np.linalg.norm(e[0] - e[1]))
        W = []
        for j, (x, i) in enumerate(zip(fr, g)):
            y = u[i]; a = dict(zip(x["anns"]["track_tokens"], L.world(x)[0])); b = dict(zip(y["anns"]["track_tokens"], L.world(y)[0])); nm = dict(zip(y["anns"]["track_tokens"], y["anns"]["gt_names"])); W.append((a, b, nm))
        a, b, nm = W[3]; same = set(a) & set(b); ido["simulated users"] += len(a); ido["also recorded then"] += len(same); ido["recorded users"] += len(b); ido.update({"recorded " + v: 1 for v in nm.values()}); an = dict(zip(fr[3]["anns"]["track_tokens"], fr[3]["anns"]["gt_names"])); ido.update({"simulated " + v: 1 for v in an.values()})
        for t in same:
            if nm[t] != "vehicle" or not all(t in w[0] and t in w[1] for w in W): continue
            q = np.array([[w[0][t], w[1][t]] for w in W]); s = np.linalg.norm(q[4, 1] - q[3, 1]) / .5
            if s > 1: Dv.append(np.linalg.norm(q[:, 0] - q[:, 1], axis=1)); fut.append(np.linalg.norm(np.diff(q, axis=0), axis=2) / .5)
print(dict(c)); print("simulated present minus real moment, s: 10/50/90", np.percentile(np.array(off) / 1e6, [10, 50, 90]) if off else None, "| clock difference ms", np.percentile(np.array(dt) / 1e3, [0, 50, 100]))
print("own car away from the recorded one at the present moment, m: 10/50/90", np.round(np.percentile(Ds, [10, 50, 90]), 2)); print(dict(ido))
Dv = np.array(Dv); print("moving cars", len(Dv), "distance simulated to recorded place, m, by frame (4th = now): median", np.round(np.median(Dv, 0), 2), "mean", np.round(Dv.mean(0), 2)); print("within 0.5 m now: %.0f %%" % (100 * (Dv[:, 3] < .5).mean()))
F = np.array(fut); print("speed simulated", np.round(F[:, :, 0].mean(0), 2)); print("speed recorded ", np.round(F[:, :, 1].mean(0), 2))
