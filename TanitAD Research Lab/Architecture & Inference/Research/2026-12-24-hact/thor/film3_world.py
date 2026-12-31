"""Map and true road users around the clips, in world metres. For the viewer only: the model sees neither. world.py -> world.pkl"""
import json, os, pickle, sys
import numpy as np
from shapely.geometry import LineString, box
from shapely.ops import unary_union
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as L
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
N = "/home/nvidia/r8ns/navtest/nsdata/"; O = "/home/nvidia/hact/video/"; OUT = "/home/nvidia/hact/video3/world.pkl"; T = "/home/nvidia/r8ns/navtest/nsdata/openscene/navsim_logs/test/"; out = []
C = [c for c in json.load(open(O + "clips8.json"))]; tok = np.load("/home/nvidia/hact/work_nt/pack_nts0.npz")["token"].astype(str)
yaw = lambda q: float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))); ring = lambda g: [np.asarray(p.exterior.coords, np.float64) for p in (g.geoms if hasattr(g, "geoms") else [g]) if p.geom_type == "Polygon" and p.area > .5]
def holes(g): return [np.asarray(h.coords) for p in (g.geoms if hasattr(g, "geoms") else [g]) if p.geom_type == "Polygon" for h in p.interiors]
for c in C:
    q = pickle.load(open(T + c["log"] + ".pkl", "rb")); at = {x["token"]: i for i, x in enumerate(q)}; k = [at[tok[r]] for r in c["rows"]]; a, b = max(0, k[0] - 3), min(len(q), k[-1] + 62); F = []
    for x in q[a:b]:
        p, h = np.array(x["ego2global_translation"][:2], float), yaw(x["ego2global_rotation"]); B = np.asarray(x["anns"]["gt_boxes"], float).reshape(-1, 7); co, si = np.cos(h), np.sin(h); g = B[:, :2] @ np.array([[co, si], [-si, co]]) + p
        F.append({"token": x["token"], "t": x["timestamp"] / 1e6, "ego": [p[0], p[1], h], "v": float(np.hypot(*x["ego_dynamic_state"][:2])), "box": np.column_stack([g, B[:, 6] + h, B[:, 3], B[:, 4]]), "name": [str(n) for n in x["anns"]["gt_names"]], "track": list(x["anns"]["track_tokens"])})
    path = LineString([f["ego"][:2] for f in F]); near = path.buffer(95); m = get_maps_api(N + "maps", "nuplan-maps-v1.0", q[0]["map_location"]); mid = path.interpolate(.5, normalized=True); R = path.length / 2 + 100
    got = m.get_proximal_map_objects(Point2D(mid.x, mid.y), R, [L.ROADBLOCK, L.ROADBLOCK_CONNECTOR, L.LANE, L.LANE_CONNECTOR, L.CROSSWALK, L.CARPARK_AREA, L.INTERSECTION, L.STOP_LINE, L.WALKWAYS])
    road = unary_union([o.polygon.buffer(.05) for l in (L.ROADBLOCK, L.ROADBLOCK_CONNECTOR, L.CARPARK_AREA, L.INTERSECTION) for o in got[l] if o.polygon.intersects(near)]).intersection(near).simplify(.05); walk = unary_union([o.polygon.buffer(.05) for o in got[L.WALKWAYS] if o.polygon.intersects(near)]).intersection(near).simplify(.05)
    lines = []; seen = set()
    for o in got[L.LANE]:
        for s, e in (("L", o.left_boundary), ("R", o.right_boundary)):
            if e.id in seen: continue
            seen.add(e.id); g = e.linestring.intersection(near)
            if not g.is_empty: lines += [np.asarray(y.coords) for y in (g.geoms if hasattr(g, "geoms") else [g]) if y.geom_type == "LineString"]
    out.append({"log": c["log"], "city": q[0]["map_location"], "rows": c["rows"], "first": k[0] - a, "frames": F, "road": ring(road), "road_holes": holes(road), "walk": ring(walk), "cross": [r for o in got[L.CROSSWALK] if o.polygon.intersects(near) for r in ring(o.polygon)], "lines": lines, "stop": []})
    print(c["log"], q[0]["map_location"], len(F), "frames,", len(k), "moments, steps all one frame", set(np.diff(k).tolist()), "| road parts", len(out[-1]["road"]), "holes", len(out[-1]["road_holes"]), "lane lines", len(lines), "crossings", len(out[-1]["cross"]), "| road users per frame", round(float(np.mean([len(f["box"]) for f in F]))), sorted({n for f in F for n in f["name"]}), flush=True)
pickle.dump(out, open(OUT, "wb"))
