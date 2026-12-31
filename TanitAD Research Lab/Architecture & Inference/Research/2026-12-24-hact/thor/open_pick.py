"""open_pick.py: which further moments of the training recordings are fetched (after open_scan.py). Outside Las Vegas, in no held-back drive (D, R1), in no pack, whole (4 past, 10 future frames, route).
Kind A: the car moves and its next 4 s end at least 3 m from where keeping speed and direction leads: all. Kind B: moving, 1 to 3 m: at least 1 s from every moment already chosen or trained on. Kind C, the rest (keeping on, standing): at least 3 s.
Writes pick.json: token -> recording and its 12 pictures; want.json: recording -> the pictures to keep."""
import glob, hashlib, json, os, pickle, sys
import numpy as np
sys.path.insert(0, "/home/nvidia/hact/sim"); import sim_logs as L
O = "/home/nvidia/hact/open"; W2 = L.W2; a = np.concatenate([np.load(f) for f in sorted(glob.glob(O + "/scan*.npy"))]); a = a[np.lexsort((a["t"], a["log"]))]; H = L.held()
packs = [f for f in (W2 + f"pack2_{s}.npz" for s in ("train", "x", "d", "r1s0", "r2", "tr4k")) if os.path.exists(f)]; used = set().union(*(np.load(f)["token"].astype(str).tolist() for f in packs)); us = np.isin(a["token"], sorted(used)); hd = np.array([L.drive(x) in H for x in a["log"]])
free = a["route"] & ~hd & ~us; still = (a["v"] < .5) & (a["go"] < 2); kind = np.where(still | (a["dev"] < 1), "C", np.where(a["dev"] < 3, "B", "A")); t = a["t"] / 1e6; take = free & (kind == "A"); have = take | us
for k, gap in (("B", 1.0), ("C", 3.0)):
    for g in np.unique(a["log"]):
        j = np.flatnonzero(a["log"] == g); T = sorted(t[j][have[j]].tolist())
        for i in j[free[j] & (kind[j] == k)]:
            if not T or min(abs(t[i] - x) for x in T) >= gap - .1: take[i] = have[i] = True; T.append(t[i])
pick, want = {}, {}
for g in sorted(set(a["log"][take].tolist())):
    q = pickle.load(open(os.environ["NTR"] + f"/navsim_logs/trainval/{g}.pkl", "rb")); W = want.setdefault(g, set())
    for r in a[take & (a["log"] == g)]:
        k = int(r["k"]); assert q[k]["token"] == r["token"]; f = [str(q[k - 3 + u]["cams"][c]["data_path"]) for u in range(4) for c in L.CAMS]; assert all(x.startswith(g + "/CAM_") for x in f), f[0]; pick[str(r["token"])] = [g, f]; W |= set(f)
json.dump(pick, open(O + "/pick.json", "w")); json.dump({g: sorted(w) for g, w in want.items()}, open(O + "/want.json", "w"))
rep = {"chosen": int(take.sum()), "recordings": len(want), "pictures": sum(map(len, want.values())), "by city": {c[3:]: {k: int((take & (a["city"] == c) & (kind == k)).sum()) for k in "ABC"} | {"trained on": int((us & (a["city"] == c)).sum()), "free": int((free & (a["city"] == c)).sum())} for c in sorted(set(a["city"].tolist()))}, "held-back or used among them": int((take & (us | hd)).sum()), "sha256": hashlib.sha256("".join(sorted(pick)).encode()).hexdigest()[:16]}; json.dump(rep, open(O + "/pick_report.json", "w"), indent=1); print("ZZPICK", json.dumps(rep))
