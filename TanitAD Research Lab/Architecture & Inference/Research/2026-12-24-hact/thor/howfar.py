"""How many bytes does one scene of D cost the camera-set reading, and so how far is it? Only looks; processor only."""
import sys, re
T = "/home/nvidia/hact/tree_1f86564b295d/stack"; sys.path[:0] = [T, T + "/scripts"]
import numpy as np, hact2_data as D2, hact2_train as TR
H = "/home/nvidia/hact/work2/"; k = dict(line.split("=") for line in [])
rc = lambda: int(re.search(r"rchar: (\d+)", open("/proc/self/io").read()).group(1))
d = TR.Scenes(H + "pack2_d.npz", H + "p1/cells.npy", "cpu", pictures="/home/nvidia/tanit-astra-research/models/dinov3_l", stored=False, cams=True, around=H + "around_d.npz", back=20)
fr = D2.frames(d.items); base = rc(); print("read before the first picture", base)
g = np.random.default_rng(1).permutation(d.n)[:96]; a = rc(); n = 0
for s in g:
    for f in (1, 0):
        if d.where[s, f] >= 0: fr[int(d.where[s, f])]; n += 1
b = rc(); TR.side_pictures(d.around, g, (1, 2, 3, 4, 5)[: d.around.where.shape[2]] if d.around.where.shape[2] > 5 else tuple(range(d.around.where.shape[2]))); c = rc()
print("front bytes a scene", (b - a) / 96, "side bytes a scene", (c - b) / 96, "whole", (c - a) / 96 * d.n / 1e9, "GB")
