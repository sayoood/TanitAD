#!/usr/bin/env python3
"""cap_label -- POD-SIDE labeller: per token, the CAP-1..CAP-9 slice labels and per-path metrics for the logged human future and for each arm's plan.

CPU only (navsim-cpu venv: nuplan devkit + shapely; rasterio is stubbed, no raster layer is read).  It reads: navtest_inputs.json.gz (export: human_future_poses, ego
statuses, command), the NAVSIM metric caches (ego rear axle, drivable-area map, centerline, agent tracks), the nuPlan maps, the OpenScene log pickles
(traffic_lights) and the A1 / A0 seam npz (the plans).  It runs NO model and NO NAVSIM scoring.  Output: one JSON line per token (``cap_labels_<tag>.jsonl``).

    python cap_label.py --inputs I.json.gz --cache-dir C --maps-root M --logs-root L --seam s0=seam.npz --seam s1=seam_s1.npz --out DIR --tag navtest [--shard 0/2] [--limit N]

Env: TANITEVAL_ROOT (taniteval/ with lead_metrics.py and adapters/navsim_ci.py), FAMEXT_DIR (folder of famext.py), PYTHONPATH = navsim + nuplan-devkit trees.
Frame (MEASURED, README): the origin is metric_cache.ego_state.rear_axle; the cache ``trajectory`` is NOT the human future and is never read.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import io
import json
import lzma
import os
import pathlib
import pickle
import sys
import time
import types

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("FAMEXT_DIR", HERE))
import cap_geom as G  # noqa: E402


class _Stub(types.ModuleType):
    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return object


def _stub_rasterio():
    for m in ("rasterio", "rasterio.io", "rasterio.windows", "rasterio.transform", "rasterio.errors"):
        sys.modules[m] = _Stub(m)
    sys.modules["rasterio"].errors = sys.modules["rasterio.errors"]
    sys.modules["rasterio.errors"].NotGeoreferencedWarning = UserWarning


class _U(pickle.Unpickler):
    def find_class(self, m, n):
        if n in ("WindowsPath", "PosixPath"):
            return pathlib.PurePosixPath
        return super().find_class(m, n)


def load_mc(path):
    raw = open(path, "rb").read()
    if raw[:6] == b"\xfd7zXZ\x00":
        raw = lzma.decompress(raw)
    return _U(io.BytesIO(raw)).load()


def _poly_xy(g):
    return np.asarray(g.exterior.coords, float)


def _geoms_polys(g):
    if g.geom_type == "Polygon":
        return [_poly_xy(g)]
    return [_poly_xy(p) for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]


def build_view(mapi, mc, lights: dict, radius: float = 120.0) -> G.MapView:
    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer as L
    c = mc.ego_state.center
    p = Point2D(c.x, c.y)
    near = mapi.get_proximal_map_objects(p, radius, [L.LANE, L.LANE_CONNECTOR])
    objs = {}
    for layer, kind in ((L.LANE, "lane"), (L.LANE_CONNECTOR, "conn")):
        for o in near[layer]:
            try:
                left = right = None
                adj = o.adjacent_edges if kind == "lane" else (None, None)
                if adj is not None:
                    left = str(adj[0].id) if adj[0] is not None else None
                    right = str(adj[1].id) if adj[1] is not None else None
                base = np.array([[s.x, s.y] for s in o.baseline_path.discrete_path], float)
                objs[str(o.id)] = G.Obj(str(o.id), kind, _poly_xy(o.polygon), base, [str(e.id) for e in o.outgoing_edges], left, right)
            except Exception:                                             # noqa: BLE001 (a malformed object is dropped, counted by the caller via len(objs))
                continue
    cp = mapi.get_proximal_map_objects(p, 0.5, [L.CARPARK_AREA])[L.CARPARK_AREA]
    ctr = np.array([c.x, c.y])
    drv = []
    for g in mc.drivable_area_map._geometries:
        b = np.array(g.bounds).reshape(2, 2)
        if (b[1] < ctr - radius).any() or (b[0] > ctr + radius).any():
            continue
        drv.extend(_geoms_polys(g))
    cl = np.array([[s.x, s.y] for s in mc.centerline.discrete_path], float)
    return G.MapView(objs=objs, carparks=[_poly_xy(o.polygon) for o in cp], drivable=drv, lights={str(k): bool(v) for k, v in lights.items()}, centerline=cl,
                     route_ids={str(x) for x in mc.route_lane_ids})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--maps-root", required=True)
    ap.add_argument("--logs-root", required=True)
    ap.add_argument("--seam", action="append", default=[], help="name=path (poses [N,8,3] ego frame, token [N])")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--map-version", default="nuplan-maps-v1.0")
    a = ap.parse_args(argv)
    _stub_rasterio()
    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
    import famext as FX
    FX.load_taniteval(os.environ.get("TANITEVAL_ROOT", ""))
    exp = json.load(gzip.open(a.inputs, "rt", encoding="utf-8"))["tokens"]
    seams = {}
    for s in a.seam:
        n, p = s.split("=", 1)
        z = np.load(p, allow_pickle=True)
        seams[n] = {str(t): np.asarray(z["poses"][i], float) for i, t in enumerate(z["token"])}
    idx = {}
    for p in glob.glob(os.path.join(a.cache_dir, "*", "*", "*", "metric_cache.pkl")):
        idx[os.path.basename(os.path.dirname(p))] = p
    toks = sorted(t for t in exp if t in idx and all(t in sm for sm in seams.values()))
    si, sn = (int(x) for x in a.shard.split("/"))
    logs_sorted = sorted({exp[t]["log_name"] for t in toks})
    mine = {lg for k, lg in enumerate(logs_sorted) if k % sn == si}
    toks = [t for t in toks if exp[t]["log_name"] in mine]
    if a.limit:
        toks = toks[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    outp = os.path.join(a.out, f"cap_labels_{a.tag}.shard{si}of{sn}.jsonl")
    done = set()
    if os.path.exists(outp):
        for ln in open(outp, encoding="utf-8"):
            try:
                done.add(json.loads(ln)["token"])
            except Exception:                                              # noqa: BLE001
                pass
    print(f"[cap_label] {a.tag} shard {si}/{sn}: {len(toks)} tokens ({len(done)} done), {len(mine)} logs, seams {list(seams)}", flush=True)
    maps, logs_cache, t0, nerr = {}, {}, time.time(), 0
    with open(outp, "a", encoding="utf-8") as fo:
        for n_done, tok in enumerate(toks):
            if tok in done:
                continue
            r = exp[tok]
            try:
                mname, lg = r["map_name"], r["log_name"]
                if mname not in maps:
                    maps[mname] = get_maps_api(a.maps_root, a.map_version, mname)
                if lg not in logs_cache:
                    logs_cache.clear()
                    sc = pickle.load(open(os.path.join(a.logs_root, lg + ".pkl"), "rb"))
                    logs_cache[lg] = {f["token"]: f for f in sc}
                frame = logs_cache[lg][tok]
                mc = load_mc(idx[tok])
                lights = {int(i): bool(v) for i, v in frame["traffic_lights"]}
                view = build_view(maps[mname], mc, lights)
                ra = mc.ego_state.rear_axle
                origin = (float(ra.x), float(ra.y), float(ra.heading))
                cen = mc.ego_state.center
                center = (float(cen.x), float(cen.y))
                cmd = int(np.argmax(r["ego_statuses"][-1]["driving_command"]))
                hum = np.asarray(r["human_future_poses"], float)
                hxy_g, hh_g = G.to_global(hum[:, :2], hum[:, 2], origin)
                lab = G.label_token(view, center, origin[2], hxy_g, hh_g, cmd, origin)
                rec = {"token": tok, "log": lg, "map": mname, "cmd": cmd, "n_objs": len(view.objs), "n_drivable": len(view.drivable), "n_lights_in_frame": len(lights),
                       "lab": lab, "paths": {}}
                paths = {"human": hum}
                paths.update({n: sm[tok] for n, sm in seams.items()})
                for pn, pp in paths.items():
                    gxy, gh = G.to_global(pp[:, :2], pp[:, 2], origin)
                    rec["paths"][pn] = G.path_metrics(view, lab, gxy, gh, pp[:, :2], origin[2], origin, hxy_g, hh_g)
                # CAP-5: famext (unchanged): situation from the human path, distance keeping for the human and each plan
                tracks = FX.scene_tracks_ego(FX.load_scene(idx[tok]))
                v0 = float(np.hypot(*r["ego_statuses"][-1]["ego_velocity"]))
                first = list(seams)[0]
                rows = FX.scene_rows(seams[first][tok][:, :2], hum[:, :2], tracks, v0)
                rec["cap5"] = {"situation": rows["situation"], "human": rows["human"], first: rows["plan"]}
                for n in list(seams)[1:]:
                    rec["cap5"][n] = FX.dk_token(seams[n][tok][:, :2], tracks, v0)
                # frame-check statistic: a lead in the human corridor at t0 moves forward along the human path
                fo.write(json.dumps(rec, default=_j) + "\n")
            except Exception as e:                                         # noqa: BLE001  (counted and written; never dropped silently)
                nerr += 1
                fo.write(json.dumps({"token": tok, "error": f"{type(e).__name__}: {e}"[:300]}) + "\n")
            if (n_done + 1) % 200 == 0:
                fo.flush()
                print(f"[cap_label] {n_done + 1}/{len(toks)} {time.time() - t0:.0f}s errors {nerr}", flush=True)
    print(f"ZZCAPLABEL done {a.tag} shard {si}/{sn} n={len(toks)} errors={nerr} wall={time.time() - t0:.0f}s", flush=True)
    return 0


def _j(o):
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


if __name__ == "__main__":
    sys.exit(main())
