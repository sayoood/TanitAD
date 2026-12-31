"""edge_lab.py SET COUNT I N: where the road the scorer uses ends to the left and right of the car's line, at eight distances ahead (metres, car's frame; nan where the line itself is off the road, 12 = further than 12 m). Navsim python, CPU."""
import sys, os, lzma, pickle, glob
import numpy as np, shapely
H = "/home/nvidia/hact"; MC = os.environ["MC"]; S, C, I, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); z = np.load(f"{H}/work2/pack2_{S}.npz"); tok, fr = z["token"].astype(str), z["frames"]
idx = {}
for f in glob.glob(f"{MC}/metadata/*.csv"):
    for l in open(f).read().split("\n")[1:]:
        if l.strip(): idx[l.strip().split("/")[-2]] = os.path.join(MC, *l.strip().split("/")[-4:])
X = np.array([6, 9, 12, 16, 20, 25, 30, 40.]); Y = np.arange(0, 12.01, .05); want = {"ROADBLOCK", "ROADBLOCK_CONNECTOR", "INTERSECTION", "CARPARK_AREA", "LANE", "LANE_CONNECTOR"}
rows = np.sort(np.random.default_rng(1).permutation(len(tok))[:C])[I::N]; rows = rows[fr[rows, 1] >= 0]; out = np.full((len(rows), 8, 2), np.nan, np.float32)
for u, r in enumerate(rows):
    c = pickle.load(lzma.open(idx[tok[r]], "rb")); d = c.drivable_area_map; e = c.ego_state.rear_axle; g = [q for q, m in zip(d._geometries, d.map_types) if m.name in want]; road = shapely.union_all([shapely.buffer(q, 0.01) for q in g]); th = e.heading; Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    road = shapely.clip_by_rect(shapely.transform(road, lambda p: (p - [e.x, e.y]) @ Q), -5, -15, 45, 15); shapely.prepare(road)
    for s, sg in enumerate((1, -1)):
        on = shapely.contains_xy(road, np.repeat(X, len(Y)), sg * np.tile(Y, 8)).reshape(8, -1); k = np.where(on.all(1), len(Y) - 1, (~on).argmax(1)); out[u, :, s] = np.where(on[:, 0], Y[k], np.nan)
np.savez(f"{H}/sim/phys/lab_{S}_{I}.npz", rows=rows, frame=fr[rows, 1], y=out); print("DONE", S, I, len(rows), "line on the road %.2f, edge within 12 m %.2f" % (np.isfinite(out[..., 0]).mean(), np.nanmean(np.where(np.isfinite(out), out < 12, np.nan))))
