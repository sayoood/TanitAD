"""video3: the 334 moments of the eight recordings, with the picture numbers of Tp0's encoder out of the navtest reading (work_nt/p2_Tp0) -> video3/cells, video3/pack.npz"""
import json, os, hashlib, numpy as np
H = "/home/nvidia/hact/"; W = H + "work_nt/"; O = H + "video3/"; os.makedirs(O + "cells", exist_ok=True)
rows = np.array(sorted({r for c in json.load(open(H + "video/clips8.json")) for r in c["rows"]})); s = json.load(open(W + "p2_Tp0/state.json")); assert s["n"] == s["done"], s
for t in ("nts0",):
    z = np.load(W + f"in2_{t}.npz"); fr = z["frames"][rows]; use = np.unique(fr[fr >= 0]); assert str(z["frames_sha"]) == s["sha"]
    np.save(O + "cells/cells.npy", np.load(W + "p2_Tp0/cells.npy", mmap_mode="r")[use]); np.save(O + "cells/rig.npy", np.load(W + "p2_Tp0/rig.npy")[use]); np.savez(O + "cells/basis.npz", **np.load(W + "p2_Tp0/basis.npz"))
    sha = hashlib.sha256(use.tobytes()).hexdigest(); json.dump({**s, "n": len(use), "done": len(use), "sha": sha}, open(O + "cells/state.json", "w")); n = len(z["token"])
    q = {k: (z[k][rows] if z[k].shape[:1] == (n,) else z[k]) for k in z.files}; q["frames"], q["frames_sha"] = np.where(fr >= 0, np.searchsorted(use, fr), -1), sha; np.savez(O + "pack.npz", rows=rows, **q)
print(len(rows), "moments", len(use), "pictures", s)
