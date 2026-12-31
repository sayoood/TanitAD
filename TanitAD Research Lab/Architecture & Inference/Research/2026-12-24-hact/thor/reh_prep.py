"""reh_prep.py : R1's four pictures, already encoded (p_r1b), put where the navtest preparation would have written them for R1 seen as navtest; first the list of pictures is worked out by the same function and compared."""
import argparse, hashlib, json, os, sys, shutil, numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_a99f0a33c00d/stack"; sys.path[:0] = [T0, T0 + "/scripts"]; import hact2_data as D2, hact_data as D
WN, B = H + "/work_ntr", H + "/work2/p_r1b"; it, site = D2.items_of(argparse.Namespace(site=WN + "/site.json", work=WN, back=4, r1=False, out=""))
kb = json.load(open(B + "/keys.json"))["keys"]; assert len(it) == 8356 and all(k[0] == "nt:" + b[0][3:] and k[1] == b[1] and v[2] == k[1] + 3 for (k, v), b in zip(it, kb)), "order"
os.makedirs(WN + "/p2"); os.link(B + "/cells.npy", WN + "/p2/cells.npy"); shutil.copy(B + "/basis.npz", WN + "/p2/basis.npz"); r = D.rig_rows(it, site); print("camera same", np.abs(r - np.load(B + "/rig.npy")).max()); np.save(WN + "/p2/rig.npy", r)
json.dump({"keys": [[*k] for k, _ in it]}, open(WN + "/p2/keys.json", "w")); s = json.load(open(B + "/state.json")); s["sha"] = hashlib.sha256(json.dumps([[*k] for k, _ in it]).encode()).hexdigest(); json.dump(s, open(WN + "/p2/state.json", "w")); print("laid out", s)
