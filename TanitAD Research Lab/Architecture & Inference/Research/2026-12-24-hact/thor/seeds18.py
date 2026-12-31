"""seeds18.py PREP|READ PART : are the reference distances of the scenes in question a matter of the order of Python's sets (PYTHONHASHSEED)?"""
import glob, json, os, sys
import numpy as np
m, G = sys.argv[1], sys.argv[2].rstrip("/") + "/"; X = "/home/nvidia/hact/x/seeds18/"; os.makedirs(X, exist_ok=True)
S = json.load(open("/home/nvidia/hact/x/ref18.json"))["tokens"]; P = np.load(G + "pack.npz"); tk = P["token"].astype(str); i = np.where(np.isin(tk, S))[0]
if m == "PREP":
    n = len(tk); cut = lambda z: {k: (z[k][i] if z[k].ndim and len(z[k]) == n else z[k]) for k in z.files}
    np.savez(X + "pack.npz", **cut(P)); np.savez(X + "plans_0.npz", **cut(np.load(G + "plans_0.npz"))); print("scenes", len(i))
else:
    ref = P["ref"][i]; print("pack    ", np.round(ref, 2).tolist())
    for d in sorted(glob.glob(X + "s_*")):
        g = [np.load(f) for f in sorted(glob.glob(d + "/part_*[0-9].npz"))]; o = np.argsort(np.concatenate([q["row"] for q in g])); r = np.concatenate([q["ref"] for q in g])[o]; print(os.path.basename(d), np.round(r, 2).tolist(), "as in the pack:", int((np.abs(r - ref) < 1e-3).sum()))
