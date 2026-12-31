"""navsim-cpu or training python: the data root of the scorer (links only) and the copy of score_arm_thor.py with its two folders changed; in the rehearsal also the smallest two-stage groups."""
import json
from y_com import *
N = W + "nv/"; A = "/home/nvidia/r8ns/nhwu_assets/"; NS = "/home/nvidia/r8ns/navtest/nsdata/"
for dst, src in (("data/maps", NS + "maps"), ("data/openscene/navsim_logs/test", NS + "openscene/navsim_logs/test"), ("data/openscene/navhard_two_stage/synthetic_scene_pickles", A + "openscene/navhard_two_stage/synthetic_scene_pickles"), ("exp/metric_cache_navhard_two_stage", A + "exp/metric_cache_navhard_two_stage")):
    os.makedirs(os.path.dirname(N + dst), exist_ok=True)
    if not os.path.islink(N + dst):
        os.symlink(src, N + dst)
os.makedirs(N + "data/openscene/navhard_two_stage/sensor_blobs", exist_ok=True)
s = open("/home/nvidia/navsim-thor/code/thor/score_arm_thor.py", encoding="utf-8").read()
for a, b in (('NAVSIM = "/dev/shm/navsim"', 'NAVSIM = os.environ["Y_NAV"]'), ('CR = "/dev/shm/navsim"', 'CR = NAVSIM'), ('HERE = os.path.dirname(os.path.abspath(__file__))', 'HERE = "/home/nvidia/navsim-thor/code/thor"'), ('PKG = os.path.dirname(HERE)', 'PKG = os.environ["Y_NAV"]')):
    assert s.count(a) == 1, a; s = s.replace(a, b)
open(Y + "y_score_arm.py", "w", encoding="utf-8").write(s)
if REH:
    import yaml
    doc = yaml.safe_load(open(YAML)); G = sorted(([o, p] + [t for q in pr for t in q] for o, p, pr in doc["reactive_all_mapping"]), key=len)
    import pickle, glob, sys
    sys.path.insert(0, "/home/nvidia/navsim-thor/code/thor"); import thor_compat; thor_compat.install()
    want, pick = {}, []
    for g in G:
        pick.append(g); toks = [t for q in pick for t in q]
        if len(toks) - 2 * len(pick) >= 24:
            break
    for f in sorted(glob.glob(PKL + "*.pkl")):
        md = pickle.load(open(f, "rb"))["scene_metadata"]
        if md["initial_token"] in toks:
            want[md["initial_token"]] = md["scene_token"]
    json.dump(sorted(want.values()), open(W + "reh_scenes.json", "w"))
    json.dump({"stage1_tokens": [t for g in pick for t in g[:2]], "expected_tokens": toks}, open(W + "reh_subset.json", "w"))
    print("REH groups", len(pick), "tokens", len(toks), "simulated", len(want))
print("ZZY_SETUP done")
