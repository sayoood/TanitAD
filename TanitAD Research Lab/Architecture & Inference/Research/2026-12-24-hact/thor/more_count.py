"""count_more.py I N: recorded moments (2 per second) in the frame lists of the training recordings that are not in the official training list: how many, in which city, how far from the nearest scene we train on. Lists only, no pictures."""
import sys, os, pickle, glob
import numpy as np
H = "/home/nvidia/hact"; I, N = int(sys.argv[1]), int(sys.argv[2]); D = os.environ["NTR"] + "/navsim_logs/trainval"; F = sorted(glob.glob(D + "/*.pkl"))[I::N]; out = []
for f in F:
    q = pickle.load(open(f, "rb")); log = os.path.basename(f)[:-4]
    for k, x in enumerate(q):
        t = x["ego2global_translation"]; full = 3 <= k < len(q) - 8 and x.get("scene_token") is not None
        out.append((log, x["token"], str(x.get("map_location")), float(t[0]), float(t[1]), full, bool(x.get("roadblock_ids")), float(np.hypot(*x["ego_dynamic_state"][:2])) if "ego_dynamic_state" in x else -1))
a = np.array(out, dtype=[("log", "U60"), ("token", "U16"), ("city", "U30"), ("x", "f8"), ("y", "f8"), ("full", "?"), ("route", "?"), ("v", "f4")]); np.save(f"{H}/sim/phys/cm{I}.npy", a); print("DONE", I, len(F), "logs", len(a), "moments", a.dtype.names if I == 0 else "", list(q[0].keys())[:40] if I == 0 else "")
