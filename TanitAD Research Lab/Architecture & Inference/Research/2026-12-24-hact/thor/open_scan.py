"""open_scan.py I N: every whole moment (4 past, 10 future frames, 2 Hz) of the training recordings outside Las Vegas: where, how fast, how far the drive of the next 4 s is from keeping speed and direction. Frame lists only, no pictures."""
import sys, os, pickle, glob
import numpy as np
D = os.environ["NTR"] + "/navsim_logs/trainval"; O = "/home/nvidia/hact/open"; I, N = int(sys.argv[1]), int(sys.argv[2]); out = []; Q = []
def yaw(q): w, x, y, z = q; return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
for f in sorted(glob.glob(D + "/*.pkl"))[I::N]:
    q = pickle.load(open(f, "rb")); log = os.path.basename(f)[:-4]; city = str(q[0]["map_location"])
    if "las-vegas" in city: continue
    P = np.array([x["ego2global_translation"][:2] for x in q], float); h = np.array([yaw(x["ego2global_rotation"]) for x in q]); t = np.array([x["timestamp"] for x in q], np.int64)
    for k in range(3, len(q) - 10):
        if np.abs(np.diff(t[k - 3:k + 11]) - 500000).max() > 60000: continue
        c, s = np.cos(h[k]), np.sin(h[k]); F = (P[k + 1:k + 9] - P[k]) @ np.array([[c, -s], [s, c]]); v = np.hypot(*(P[k] - P[k - 1])) / .5; dy = np.angle(np.exp(1j * (h[k + 8] - h[k])))
        out.append((log, q[k]["token"], city, *P[k], int(t[k]), k, len(q[k]["roadblock_ids"]) > 0, v, np.hypot(*F[-1]), np.hypot(F[-1, 0] - 4 * v, F[-1, 1]), F[-1, 1], dy, len(q[k]["anns"]["gt_boxes"])))
np.save(f"{O}/scan{I}.npy", np.array(out, dtype=[("log", "U60"), ("token", "U16"), ("city", "U30"), ("x", "f8"), ("y", "f8"), ("t", "i8"), ("k", "i4"), ("route", "?"), ("v", "f4"), ("go", "f4"), ("dev", "f4"), ("lat", "f4"), ("turn", "f4"), ("others", "i4")])); print("DONE", I, len(out))
