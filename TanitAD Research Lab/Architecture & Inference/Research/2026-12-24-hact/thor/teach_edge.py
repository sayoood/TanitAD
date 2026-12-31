"""edge.py I N: for every plan of D, does the car stay on the road the scorer uses, if that road is seen displaced? Offsets (metres left, ahead, degrees) are drawn once per scene; [scenes, sigmas, 149] share of 12 displaced roads on which the plan stays.
Displacement of a road seen with error s: one draw e of size s is what the car sees, and around it 12 draws of size s are what it must allow for. CPU, reading only; navsim python (the caches need it)."""
import sys, os, lzma, pickle, glob
import numpy as np, shapely
H = "/home/nvidia/hact"; MC = os.environ["MC"]; I, N = int(sys.argv[1]), int(sys.argv[2]); z = np.load(f"{H}/work2/pack2_d.npz"); tok, C = z["token"].astype(str), np.load(f"{H}/sim/phys/poses_d.npy", mmap_mode="r")      # [n, 149, 20, 3] x, y, heading as driven, every 0.2 s to 4 s
idx = {}
for f in glob.glob(f"{MC}/metadata/*.csv"):
    for l in open(f).read().split("\n")[1:]:
        if l.strip(): idx[l.strip().split("/")[-2]] = os.path.join(MC, *l.strip().split("/")[-4:])
SIG = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0); K = 12; F, R, W = 4.049, -1.127, 1.1485; CORN = np.array([[F, W], [F, -W], [R, W], [R, -W]]); want = {"ROADBLOCK", "ROADBLOCK_CONNECTOR", "INTERSECTION", "CARPARK_AREA", "LANE", "LANE_CONNECTOR"}
rows = np.arange(I, len(tok), N); out = np.zeros((len(rows), len(SIG), 149), np.float32); bad = 0
for u, r in enumerate(rows):
    c = pickle.load(lzma.open(idx[tok[r]], "rb")); d = c.drivable_area_map; e = c.ego_state.rear_axle; g = [q for q, m in zip(d._geometries, d.map_types) if m.name in want]; road = shapely.union_all([shapely.buffer(q, 0.01) for q in g])
    th = e.heading; Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); road = shapely.transform(road, lambda p: (p - [e.x, e.y]) @ Q); road = shapely.clip_by_rect(road, -40, -60, 110, 60); shapely.prepare(road)
    P = C[r].astype(np.float64); hc, hs = np.cos(P[..., 2]), np.sin(P[..., 2]); X = P[..., None, 0] + hc[..., None] * CORN[:, 0] - hs[..., None] * CORN[:, 1]; Y = P[..., None, 1] + hs[..., None] * CORN[:, 0] + hc[..., None] * CORN[:, 1]          # [149, 20, 4]
    rng = np.random.default_rng(int(r)); e0, e1 = rng.standard_normal(3), rng.standard_normal((K, 3))
    for k, s in enumerate(SIG):
        o = (e0[None] + e1) * s if s else np.zeros((1, 3))
        a = np.radians(o[:, 2] * 2.0)                                          # an error of 1 m goes with 2 degrees: 0.35 m per 10 m
        x = np.cos(a)[:, None, None, None] * X - np.sin(a)[:, None, None, None] * Y + o[:, 0, None, None, None]; y = np.sin(a)[:, None, None, None] * X + np.cos(a)[:, None, None, None] * Y + o[:, 1, None, None, None]
        out[u, k] = shapely.contains_xy(road, x.ravel(), y.ravel()).reshape(len(o), 149, -1).all(-1).mean(0)
np.savez(f"{H}/sim/phys/e{I}.npz", rows=rows, out=out); t = z["terms"][rows][..., 1] >= 1; fin = np.isfinite(z["key"][rows]); print("DONE", I, len(rows), "agrees with the scorer %.4f" % (((out[:, 0] > .5) == t)[fin].mean()))
