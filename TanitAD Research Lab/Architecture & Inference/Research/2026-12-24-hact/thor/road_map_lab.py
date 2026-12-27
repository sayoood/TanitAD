"""rmap_lab.py SET COUNT I N: the road the scorer uses on a fine grid of the car's frame: 22 distances (2 .. 44 m) x 121 places across (-15 .. 15 m, every 0.25 m), 1 = road. Navsim python, CPU, reading only."""
import sys, os, lzma, pickle, glob
import numpy as np, shapely
H = "/home/nvidia/hact"; MC = os.environ["MC"]; S, C, I, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); z = np.load(f"{H}/work2/pack2_{S}.npz"); tok, fr = z["token"].astype(str), z["frames"]; idx = {}
for f in glob.glob(f"{MC}/metadata/*.csv"):
    for l in open(f).read().split("\n")[1:]:
        if l.strip(): idx[l.strip().split("/")[-2]] = os.path.join(MC, *l.strip().split("/")[-4:])
X, Y = np.arange(2, 45, 2.), np.arange(-60, 61) * .25; XX, YY = np.meshgrid(X, Y, indexing="ij"); want = {"ROADBLOCK", "ROADBLOCK_CONNECTOR", "INTERSECTION", "CARPARK_AREA", "LANE", "LANE_CONNECTOR"}
rows = np.arange(len(tok)) if C <= 0 else np.sort(np.random.default_rng(1).permutation(len(tok))[:C]); rows = rows[I::N]; rows = rows[fr[rows, 1] >= 0]; out = np.zeros((len(rows), 22, 121), bool)
for u, r in enumerate(rows):
    c = pickle.load(lzma.open(idx[tok[r]], "rb")); d = c.drivable_area_map; e = c.ego_state.rear_axle; g = [q for q, m in zip(d._geometries, d.map_types) if m.name in want]; road = shapely.union_all([shapely.buffer(q, 0.01) for q in g]); th = e.heading; Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    road = shapely.clip_by_rect(shapely.transform(road, lambda p: (p - [e.x, e.y]) @ Q), -5, -18, 48, 18); shapely.prepare(road); out[u] = shapely.contains_xy(road, XX.ravel(), YY.ravel()).reshape(22, 121)
np.savez(f"{H}/sim/phys/rm_{S}_{I}.npz", rows=rows, frame=fr[rows, 1], road=out); print("DONE", S, I, len(rows), "road %.2f" % out.mean())
