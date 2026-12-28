"""The launch check's look at the side pictures on REAL recordings (those whose archives are in), clean and with every planted fault. Reading only; small files under x/real/."""
import json, os, sys, time
import numpy as np
R = "/home/nvidia/hact/"; T = R + "x/tree_mm/stack"; sys.path[:0] = [T, T + "/scripts"]
import hact2_around as AR, hact2_gate as G
O = R + "x/real/"; os.makedirs(O, exist_ok=True); t0 = time.time()
have = set()
for f in sorted(os.listdir(R + "open/around")):
    if f.endswith(".json"): have |= set(json.load(open(R + "open/around/" + f))["recordings"])
files, packs = [], []
for q in ("train", "x", "d", "r1s0"):
    with np.load(R + f"work2/pack2_{q}.npz") as z:
        log = z["log"].astype(str); w = np.flatnonzero(np.isin(log, sorted(have))); keep = np.unique(log[w])[:8]; w = w[np.isin(log[w], keep)]
        print(q, "recordings with side pictures", len(np.unique(log[np.isin(log, sorted(have))])), "used", len(keep), "scenes", len(w))
        if not len(w): continue
        np.savez(O + f"pack_{q}.npz", token=z["token"][w], log=z["log"][w], box_t=z["box_t"][w])
    c = AR.make_list(O + f"pack_{q}.npz", R + "open/around", O + f"list_{q}.npz", partial=True, jobs=3); files.append(O + f"list_{q}.npz"); packs.append(O + f"pack_{q}.npz")
    print("  ", {k: c[k] for k in ("scenes", "recordings in no archive", "pictures wanted", "pictures found", "pictures missing", "scenes with all five of now", "complete")})
print("made in", round(time.time() - t0), "s"); t0 = time.time()
print("clean:", G.check_side(",".join(files), ",".join(packs)), round(time.time() - t0, 1), "s")
for k, f in G.SIDE_FAULTS.items(): print("FAULT", k, "->", G.check_side(",".join(files), ",".join(packs), change=f, n=6, each=6)[:4])
print("ZZSIDE_REAL_DONE")
