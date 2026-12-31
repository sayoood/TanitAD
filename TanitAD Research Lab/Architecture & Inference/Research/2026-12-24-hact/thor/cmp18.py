"""records of the 18 scenes: the large run's against the small run's, field by field"""
import json, glob, lzma, pickle, sys, os
import numpy as np
S = json.load(open("/home/nvidia/hact/x/ref18.json")); A, B = "/home/nvidia/hact/open/new/g0/mc", "/home/nvidia/hact/x/seeds18/mc_0"
def load(r, t): return pickle.load(lzma.open(glob.glob(f"{r}/{S['token_log'][t]}/*/{t}/metric_cache.pkl")[0], "rb"))
for t in S["tokens"][:18]:
    a, b = load(A, t), load(B, t); out = []
    for k in vars(a):
        x, y = getattr(a, k), getattr(b, k)
        try: same = pickle.dumps(x) == pickle.dumps(y)
        except Exception as e: same = repr(e)[:60]
        if same is not True: out.append((k, type(x).__name__, same))
    print(t, "centreline m %.1f %.1f" % (a.centerline.length, b.centerline.length), "route lanes", len(a.route_lane_ids), len(b.route_lane_ids), "shared", len(set(a.route_lane_ids) & set(b.route_lane_ids)), [o[0] for o in out])
