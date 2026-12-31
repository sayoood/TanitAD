#!/usr/bin/env python3
"""geom_spotcheck -- POD-SIDE: cap_geom's numpy pip / distance / projection against shapely on REAL nuPlan map objects (a control that the pure-numpy geometry the labeller uses
agrees with the map library).  For N tokens, random points around the ego: (1) point-in-polygon vs shapely.contains, (2) distance to a polygon vs shapely.distance, (3) distance to a
baseline polyline vs LineString.distance, (4) arc position vs LineString.project.   python geom_spotcheck.py --inputs I --cache-dir C --maps-root M --every 600 --out J"""
import argparse, glob, gzip, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cap_geom as G, cap_label as CL


def main():
    ap = argparse.ArgumentParser()
    for k in ("inputs", "cache_dir", "maps_root", "out"):
        ap.add_argument("--" + k.replace("_", "-"), required=True)
    ap.add_argument("--every", type=int, default=600)
    a = ap.parse_args()
    CL._stub_rasterio()
    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
    from shapely.geometry import Point, LineString, Polygon
    exp = json.load(gzip.open(a.inputs, "rt", encoding="utf-8"))["tokens"]
    fs = sorted(glob.glob(os.path.join(a.cache_dir, "*", "*", "*", "metric_cache.pkl")))[:: a.every]
    maps, rng = {}, np.random.default_rng(0)
    m_in = m_pd = m_ld = m_ls = 0.0; n_pts = n_bad_in = 0
    for f in fs:
        tok = f.split("/")[-2]
        r = exp[tok]
        mc = CL.load_mc(f)
        if r["map_name"] not in maps:
            maps[r["map_name"]] = get_maps_api(a.maps_root, "nuplan-maps-v1.0", r["map_name"])
        v = CL.build_view(maps[r["map_name"]], mc, {}, radius=60.0)
        c = mc.ego_state.center
        objs = list(v.objs.values())[:40]
        for o in objs:
            poly, base = Polygon(o.poly), LineString(o.base)
            pts = np.array([c.x, c.y]) + rng.normal(0, 15, (12, 2))
            ins = G.pip(o.poly, pts)
            for p, i in zip(pts, ins):
                n_pts += 1
                P = Point(p)
                n_bad_in += int(poly.contains(P) != bool(i))
                m_pd = max(m_pd, abs(poly.distance(P) - float(G.poly_dist(o.poly, p[None])[0])))
                d, s, _, _ = G.project(o.base, p)
                m_ld = max(m_ld, abs(base.distance(P) - d)); m_ls = max(m_ls, abs(base.project(P) - s))
    res = {"n_tokens": len(fs), "n_points": n_pts, "pip_disagreements": n_bad_in, "max_abs_poly_distance_diff_m": m_pd, "max_abs_baseline_distance_diff_m": m_ld, "max_abs_arc_diff_m": m_ls,
           "pass": bool(n_bad_in == 0 and m_pd < 1e-6 and m_ld < 1e-6 and m_ls < 1e-6)}
    json.dump(res, open(a.out, "w"), indent=1); print("ZZGEOMSPOT", res)


if __name__ == "__main__":
    main()
