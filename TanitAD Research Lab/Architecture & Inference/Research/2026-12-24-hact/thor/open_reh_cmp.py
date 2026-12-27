"""The rehearsal's 58 moments against the stored bank and scoring caches made from the official training pictures."""
import glob, json, lzma, os, pickle, sys
import numpy as np
R = "/home/nvidia/hact/open/reh/w/run/cam_902/"; B = "/home/nvidia/r8ns/navtrain/frame_bank/"; a, b = json.load(open(R + "bank/index.json"))["tokens"], json.load(open(B + "index.json"))["tokens"]; fa = np.load(R + "bank/frames_s00.npy", mmap_mode="r"); fb = np.load(B + "frames_s00.npy", mmap_mode="r")
print("moments", len(a), "same stored checksum", sum(a[t]["sha256"] == b[t]["sha256"] for t in a), "| pictures equal byte for byte", sum(np.array_equal(fa[a[t]["rows"]], fb[b[t]["rows"]]) for t in a), "| recording name equal", sum(a[t]["log_name"] == b[t]["log_name"] for t in a), "| camera rig equal", sum(a[t]["rig_key"] == b[t]["rig_key"] for t in a))
c = {p.split("/")[-2]: p for p in glob.glob(R + "exp/metric_cache_sim/**/metric_cache.pkl", recursive=True)}; d = {p.split("/")[-2]: p for l in {v["log_name"] for v in a.values()} for p in glob.glob(f"{os.environ['MCS']}/{l}/**/metric_cache.pkl", recursive=True)}; print("scoring caches", len(c), "stored for", len(set(c) & set(d)))
sys.path[:0] = ["/home/nvidia/navsim-thor/src/navsim-v11", "/home/nvidia/navsim-thor/code/stubs"]; ok = tr = 0
for t in sorted(set(c) & set(d)):
    x, y = (pickle.load(lzma.open(p)) for p in (c[t], d[t])); s = lambda z: np.array([[q.rear_axle.x, q.rear_axle.y, q.rear_axle.heading] for q in z.trajectory.get_sampled_trajectory()]); tr += np.array_equal(s(x), s(y)); o = lambda z: [sorted(m.tokens) for m in z.observation._occupancy_maps]; ok += o(x) == o(y)
print("reference drive equal", tr, "road users at every time equal", ok, "of", len(set(c) & set(d)))
