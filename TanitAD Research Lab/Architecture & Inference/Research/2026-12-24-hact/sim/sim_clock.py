import json, sys
import numpy as np
S = "/home/nvidia/hact/tree_dev8/stack/"; sys.path[:0] = [S, S + "scripts"]
import hact2_gate as G
P = dict(np.load(sys.argv[1])); keys = [tuple(k) for k, _ in json.load(open(sys.argv[2] + "/frames.json"))["items"]]; idx = {str(t): {"log": f"sim:{t}", "pos": 0} for t in P["token"]}
r = G.check_clock(P, G.relabeller(), keys, idx); print("ZZSIM_CLOCK", r["status"], r["reasons"], {k: r["details"][k] for k in ("rescored_scenes", "rescored_max_difference")})
Q = {**P, "terms": P["terms"][(np.arange(len(P["token"])) + 1) % len(P["token"])]}; print("planted: scores of the next scene ->", G.check_clock(Q, G.relabeller(), keys, idx)["status"])
