"""thin.py: the 25,163 scenes of arm Sa0 (PREREG_HACT2N.md): as many scenes of each city as the small set has, but spread evenly over all 989 recordings of the full set. Writes pack2_thin_train.npz and pack2_thin_x.npz (rows of the two packs, nothing else changed)."""
import json, hashlib
import numpy as np
H = "/home/nvidia/hact/work2/"; A = {s: np.load(H + f"pack2_{s}.npz") for s in ("train", "x")}; row = [(s, i) for s in A for i in range(len(A[s]["token"]))]; f = lambda k: np.concatenate([A[s][k] for s in A]); log, city, t = f("log").astype(str), f("city").astype(str), f("t_us"); small = A["train"]["city"].astype(str); take = []
for c in sorted(set(small)):
    j = np.flatnonzero(city == c); j = j[np.lexsort((t[j], log[j]))]; n = int((small == c).sum()); take.append(j[(np.arange(n) * len(j) / n).astype(int)])      # recordings one after the other, each in the order of time, every k-th scene
take = np.sort(np.concatenate(take)); assert len(take) == len(np.unique(take)) == len(small); at = len(A["train"]["token"]); out = {}
for s, w in (("train", take[take < at]), ("x", take[take >= at] - at)):
    z = A[s]; n = len(z["token"]); np.savez(H + f"pack2_thin_{s}.npz", **{k: (z[k][w] if z[k].shape[:1] == (n,) else z[k]) for k in z.files}); out[s] = len(w)
lt = log[take]; print(json.dumps({"scenes": len(take), "from": out, "recordings": len(set(lt)), "of": len(set(log)), "small set's": len(set(A["train"]["log"].astype(str))), "scenes per recording, median": float(np.median(np.unique(lt, return_counts=True)[1])), "cities": {c: [int((city[take] == c).sum()), int((small == c).sum())] for c in sorted(set(small))}, "also in the small set": int((take < at).sum()), "sha256 of the tokens": hashlib.sha256("".join(f("token").astype(str)[take]).encode()).hexdigest()[:16]}))
