"""Zero-GPU probe: the NAVSIM log frame layout (the logged ego poses the frame check can compare against), plus the cache's ego pose for the same token."""
import glob
import os
import pickle
import sys

import numpy as np
import r10rl_famext_frame as F

mc_root, logs_root = sys.argv[1], sys.argv[2]
p = sorted(glob.glob(mc_root + "/*/*/*/metric_cache.pkl"))[0]
parts = p.split(os.sep)
log_name, token = parts[-4], parts[-2]
print("cache", parts[-4:], )
lp = os.path.join(logs_root, log_name + ".pkl")
print("log file", lp, os.path.isfile(lp))
with open(lp, "rb") as fh:
    frames = pickle.load(fh)
print("type", type(frames).__name__, "n", len(frames))
f0 = frames[0]
print("keys", sorted(f0.keys()))
for k in sorted(f0.keys()):
    v = f0[k]
    if isinstance(v, (int, float, str)) or v is None:
        print(" ", k, repr(v)[:100])
    elif isinstance(v, np.ndarray):
        print(" ", k, "ndarray", v.shape, v.dtype, np.asarray(v).ravel()[:6])
    elif isinstance(v, (list, tuple)):
        print(" ", k, type(v).__name__, len(v), repr(v[:3])[:120])
    elif isinstance(v, dict):
        print(" ", k, "dict", sorted(v.keys())[:10])
    else:
        print(" ", k, type(v).__name__)
idx = [i for i, fr in enumerate(frames) if fr.get("token") == token]
print("token index in log", idx)
mc = F.load_cache(p)
c = F._sv(mc.ego_state._car_footprint._center)
r = float(mc.ego_state._dynamic_car_state._rear_axle_to_center_dist)
print("cache center", c, "rear_to_center", r, "time_us", F._sv(mc.ego_state._time_point))
if idx:
    i = idx[0]
    for j in range(i, min(i + 3, len(frames))):
        fr = frames[j]
        print(" frame", j, "ts", fr.get("timestamp"), "e2g_t", fr.get("ego2global_translation"), "e2g_r", fr.get("ego2global_rotation"))
