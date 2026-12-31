"""R10-WPS `drv` (drv_def pdm_dac_cellcentre/2) vs PDM's own drivable-area test: PRE-REGISTERED run 2 (rules: PDM_PARITY_V2.md sec. 1, written BEFORE any number of this run).
CPU, single process. Differences from `pdm_parity.py` (run 1): the store is an argument; the token draw is a FRESH seeded draw disjoint from run 1's; control (b) is replaced by the
derived shift control (PDM_PARITY_V2.md sec. 1, (b1)-(b3)); everything else (PDM object, predicate, comparable region, point sets, controls (a)(c)(d)(e)) is run 1's code unchanged.

  python pdm_parity_v2.py --draw-only --token-table-out TT.json --draw-out DRAW.json     # the draw + the subset token table for the builder (no store needed)
  python pdm_parity_v2.py --store STORE.zip --out OUT.json                                 # the comparison
"""
import argparse, glob, hashlib, json, lzma, math, os, pickle, random, sys, time
import numpy as np
import shapely
import shapely.geometry
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as SML
from nuplan.common.actor_state.state_representation import TimePoint

CACHE = "/workspace/r8ns/navtrain_full/pilot_cache"        # used ONLY for control (e); it holds 0 tokens of the store (see PDM_PARITY.md sec. 2)
LOGS = "/workspace/r8ns/navtrain_full/navsim_logs/trainval"
TOKEN_TABLE = "/workspace/r8ns/navtrain_full/wps/token_table_nt.json"
N_TOKENS, PER_LOG = 2089, 14
RUN1_SEED, SEED = 20261206, 20261207          # run 1's draw (excluded), this run's draw
SHIFT_TOL = 1e-6
NX, NY, CELL, YH = 240, 128, 0.25, 16.0
PDM_RADIUS = 100.0                    # the metric cache is built with map_radius = 100 (metric_cache_processor.py:46,60 -> pdm_closed_planner.py:76 from_simulation(..., self._map_radius)), centred on ego_state.center
DRIVABLE_TYPES = {int(SML.ROADBLOCK), int(SML.INTERSECTION), int(SML.DRIVABLE_AREA), int(SML.CARPARK_AREA)}   # pdm_scorer.py:251-257
LANE_TYPES = {int(SML.LANE), int(SML.LANE_CONNECTOR)}
SLOTS_S = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
CTRL_EVERY = 10                       # rotation control + shifted-edge distances on every 10th token
BUCKETS = ("lt0.25", "0.25-0.5", "gt0.5")

XC = (np.arange(NX) + 0.5) * CELL
YC = -YH + (np.arange(NY) + 0.5) * CELL
EX = np.repeat(XC, NY)                # row-major [i, j] flatten, matches drv.reshape(-1)
EY = np.tile(YC, NX)


def to_global(ex, ey, pose):
    x, y, h = pose
    c, s = math.cos(h), math.sin(h)
    return x + ex * c - ey * s, y + ex * s + ey * c


def pdm_mask(polys, bbs, gx, gy):
    """OR over drivable polygons of shapely contains (the predicate of PDMDrivableMap.points_in_polygons), bbox-prefiltered (exact: outside the bbox => not contained)."""
    out = np.zeros(len(gx), bool)
    for p, (x0, y0, x1, y1) in zip(polys, bbs):
        m = (gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1) & ~out
        idx = np.nonzero(m)[0]
        if len(idx):
            out[idx] |= shapely.contains_xy(p, gx[idx], gy[idx])
    return out


def pdm_function_mask(dmap, gx, gy):
    """PDM's own function, verbatim usage: points_in_polygons, then OR over the drivable indices (as pdm_scorer._calculate_ego_area)."""
    idc = dmap.get_indices_of_map_type([SML.ROADBLOCK, SML.INTERSECTION, SML.DRIVABLE_AREA, SML.CARPARK_AREA])
    ins = dmap.points_in_polygons(np.stack([gx, gy], -1))
    return ins[idc].any(axis=0)


def bucket_counts(dist):
    return [int((dist < 0.25).sum()), int(((dist >= 0.25) & (dist <= 0.5)).sum()), int((dist > 0.5).sum())]


def confusion(store, pdm, comp):
    s, p = store[comp], pdm[comp]
    return [int((s & p).sum()), int((s & ~p).sum()), int((~s & p).sum()), int((~s & ~p).sum())]   # tp(both drv), store-only, pdm-only, both non


def dist_to_boundary(bnd, gx, gy):
    return shapely.distance(shapely.points(gx, gy), bnd)


def eval_token(mc, store_drv):
    """-> dict of per-token counts. mc: .ego_state, .drivable_area_map. store_drv: bool [240,128]."""
    ego = mc.ego_state
    pose = (ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading)
    cen = (ego.center.x, ego.center.y)
    dm = mc.drivable_area_map
    sel = [i for i, t in enumerate(dm.map_types) if int(t) in DRIVABLE_TYPES]
    polys = [dm._geometries[i] for i in sel]
    bbs = [p.bounds for p in polys]
    lane_polys = [dm._geometries[i] for i, t in enumerate(dm.map_types) if int(t) in LANE_TYPES]
    union = shapely.union_all(polys) if polys else None
    bnd = shapely.boundary(union) if union is not None else None
    sflat = store_drv.reshape(-1).astype(bool)
    gx, gy = to_global(EX, EY, pose)
    comp = np.hypot(gx - cen[0], gy - cen[1]) <= PDM_RADIUS
    pdm = pdm_mask(polys, bbs, gx, gy)
    r = {"n_cells": NX * NY, "n_comp": int(comp.sum()), "n_excl": int((~comp).sum()), "conf": confusion(sflat, pdm, comp),
         "store_drv_cells": int(sflat.sum()), "pdm_drv_cells_comp": int(pdm[comp].sum()), "n_polys": len(polys)}
    # disagreements: distance to the PDM drivable union boundary
    dis = comp & (sflat != pdm)
    r["dis_buckets"] = [0, 0, 0]; r["dis_buckets_store_only"] = [0, 0, 0]; r["dis_buckets_pdm_only"] = [0, 0, 0]
    r["so_gt05_in_lane_poly"] = 0; r["so_gt05_in_hole"] = 0; r["so_gt05_other"] = 0
    if dis.any() and bnd is not None:
        d = dist_to_boundary(bnd, gx[dis], gy[dis])
        so = (sflat & ~pdm)[dis]
        r["dis_buckets"] = bucket_counts(d); r["dis_buckets_store_only"] = bucket_counts(d[so]); r["dis_buckets_pdm_only"] = bucket_counts(d[~so])
        far = so & (d > 0.5)
        if far.any():
            fx, fy = gx[dis][far], gy[dis][far]
            in_lane = np.zeros(len(fx), bool)
            for p in lane_polys:
                in_lane |= shapely.contains_xy(p, fx, fy)
            in_hole = np.zeros(len(fx), bool)
            for p in polys:
                if len(p.interiors):
                    in_hole |= shapely.contains_xy(shapely.Polygon(p.exterior), fx, fy) & ~shapely.contains_xy(p, fx, fy)
            r["so_gt05_in_hole"] = int(in_hole.sum()); r["so_gt05_in_lane_poly"] = int((in_lane & ~in_hole).sum()); r["so_gt05_other"] = int((~in_lane & ~in_hole).sum())
            oth = ~in_lane & ~in_hole
            r["_other_xy"] = (fx[oth], fy[oth])
    # controls on every token that need no extra PDM pass: 1-cell shift (along x) and y mirror, against the same PDM mask
    shift = np.vstack([store_drv[1:], store_drv[-1:]]).reshape(-1).astype(bool)         # new[i] = old[i+1]
    ymir = store_drv[:, ::-1].reshape(-1).astype(bool)
    r["conf_shift"] = confusion(shift, pdm, comp); r["conf_ymirror"] = confusion(ymir, pdm, comp)
    # derived shift control (PDM_PARITY_V2.md (b1)): over cells i < NX-1, N_shift = #{store[i+1] != pdm[i]}, T_x = #{pdm[i+1] != pdm[i]} (the PDM mask's own x-transitions), D0 = baseline disagreements
    p2, s2, c2 = pdm.reshape(NX, NY), sflat.reshape(NX, NY), comp.reshape(NX, NY)
    r["ns"] = int((c2[:-1] & (s2[1:] != p2[:-1])).sum()); r["tx"] = int((c2[:-1] & (p2[1:] != p2[:-1])).sum()); r["d0"] = int((comp & (sflat != pdm)).sum())
    # diagnostics (not gated): which sub-cell offset / erosion of the store best matches PDM (edge-bias characterisation)
    pad = np.pad(store_drv, 1, mode="edge")
    diag = {}
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            diag[f"shift_dx{dx}_dy{dy}"] = confusion(pad[1 + dx:1 + dx + NX, 1 + dy:1 + dy + NY].reshape(-1).astype(bool), pdm, comp)
    er4 = store_drv & pad[0:NX, 1:1 + NY] & pad[2:2 + NX, 1:1 + NY] & pad[1:1 + NX, 0:NY] & pad[1:1 + NX, 2:2 + NY]
    diag["erode4"] = confusion(er4.reshape(-1).astype(bool), pdm, comp)
    r["diag"] = diag
    return r, (pose, cen, polys, bbs, bnd, sflat, shift, pdm, comp, gx, gy, dm)


def eval_points(sc, ctx):
    """Human future rear-axle positions: the log frames' ego_pose at t0 + 0.5 k s (k = 1,2,3,4,6,8) = the store's labelled slots; t = 0 is the t0 pose itself."""
    pose, cen, polys, bbs, bnd, sflat, shift, pdm, comp, gx, gy, dm = ctx
    sl = {}
    for t in (0.0,) + SLOTS_S:
        px, py = (np.array([pose[0]]), np.array([pose[1]])) if t == 0.0 else (np.array([sc["future"][int(round(t / 0.5)) - 1][0]]), np.array([sc["future"][int(round(t / 0.5)) - 1][1]]))
        lx = float((px[0] - pose[0]) * math.cos(pose[2]) + (py[0] - pose[1]) * math.sin(pose[2]))
        ly = float(-(px[0] - pose[0]) * math.sin(pose[2]) + (py[0] - pose[1]) * math.cos(pose[2]))
        ing = (0.0 <= lx < NX * CELL) and (-YH <= ly < YH)
        pd = bool(pdm_function_mask(dm, px, py)[0])
        incomp = math.hypot(px[0] - cen[0], py[0] - cen[1]) <= PDM_RADIUS
        sv = bool(sflat[int(lx // CELL) * NY + int((ly + YH) // CELL)]) if ing else None
        db = float(dist_to_boundary(bnd, px, py)[0]) if bnd is not None else None
        sl[str(t)] = {"in_grid": bool(ing), "comparable": bool(incomp), "pdm": pd, "store": sv, "dist_bnd": db}
    return sl


FAN_ANG = np.deg2rad(np.arange(-40, 41, 10)); FAN_R = np.arange(5.0, 46.0, 5.0)
FX = (FAN_R[None, :] * np.cos(FAN_ANG[:, None])).reshape(-1); FY = (FAN_R[None, :] * np.sin(FAN_ANG[:, None])).reshape(-1)
FIN = (FX >= 0) & (FX < NX * CELL) & (FY >= -YH) & (FY < YH)


def eval_fan(ctx):
    pose, cen, polys, bbs, bnd, sflat, shift, pdm, comp, gx, gy, dm = ctx
    fx, fy = FX[FIN], FY[FIN]
    px, py = to_global(fx, fy, pose)
    pd = pdm_function_mask(dm, px, py)
    i = (fx // CELL).astype(int); j = ((fy + YH) // CELL).astype(int)
    sv = sflat[i * NY + j]
    inc = np.hypot(px - cen[0], py - cen[1]) <= PDM_RADIUS
    return {"n": int(inc.sum()), "conf": confusion(sv, pd, inc)}


def eval_rot(ctx):
    """control (a): the store frame rotated by 90 deg (cells placed with heading + pi/2) against the PDM mask at those places."""
    pose, cen, polys, bbs, bnd, sflat, shift, pdm, comp, gx, gy, dm = ctx
    rx, ry = to_global(EX, EY, (pose[0], pose[1], pose[2] + math.pi / 2))
    rp = pdm_mask(polys, bbs, rx, ry)
    rc = np.hypot(rx - cen[0], ry - cen[1]) <= PDM_RADIUS
    out = {"conf": confusion(sflat, rp, rc)}
    dis = rc & (sflat != rp)
    out["dis_buckets"] = bucket_counts(dist_to_boundary(bnd, rx[dis], ry[dis])) if dis.any() and bnd is not None else [0, 0, 0]
    return out


def eval_shift_dist(ctx):
    """-> (buckets, number of shift disagreements farther than 0.25 m + SHIFT_TOL from the PDM union boundary)."""
    pose, cen, polys, bbs, bnd, sflat, shift, pdm, comp, gx, gy, dm = ctx
    dis = comp & (shift != pdm)
    if not (dis.any() and bnd is not None):
        return [0, 0, 0], 0
    d = dist_to_boundary(bnd, gx[dis], gy[dis])
    return bucket_counts(d), int((d > 0.25 + SHIFT_TOL).sum())


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


class MC:
    def __init__(self, ego_state, dmap):
        self.ego_state, self.drivable_area_map = ego_state, dmap


def build_ego_state(scene):
    """EgoState exactly as navsim_scenario.py:163-179 builds `initial_ego_state` (Pacifica parameters, rear-axle pose from the t0 frame)."""
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint as TP
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    fr = scene.frames[scene.scene_metadata.num_history_frames - 1]
    return EgoState.build_from_rear_axle(StateSE2(*fr.ego_status.ego_pose), tire_steering_angle=0.0, vehicle_parameters=get_pacifica_parameters(), time_point=TP(int(fr.timestamp)),
                                         rear_axle_velocity_2d=StateVector2D(*fr.ego_status.ego_velocity), rear_axle_acceleration_2d=StateVector2D(*fr.ego_status.ego_acceleration))


def build_pdm_map(scene, radius=PDM_RADIUS):
    from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMDrivableMap
    es = build_ego_state(scene)
    return es, PDMDrivableMap.from_simulation(scene.map_api, es, radius)


def _draw(by, seed, exclude):
    """run 1's procedure verbatim (logs shuffled, up to PER_LOG tokens per log, until N_TOKENS), over the table with `exclude` tokens removed."""
    rng = random.Random(seed)
    by = {lg: [x for x in ts if x not in exclude] for lg, ts in by.items()}
    logs = sorted(lg for lg in by if by[lg])
    rng.shuffle(logs)
    out = []
    for lg in logs:
        ts = sorted(by[lg]); rng.shuffle(ts)
        out.append((lg, sorted(ts[:PER_LOG])))
        if sum(len(t) for _, t in out) >= N_TOKENS:
            break
    tot = 0; res = []
    for lg, ts in out:
        take = ts[: N_TOKENS - tot]; tot += len(take); res.append((lg, take))
        if tot >= N_TOKENS:
            break
    return res


def pick_tokens():
    d = json.load(open(TOKEN_TABLE))
    by = {}
    for r in d["rows"]:
        by.setdefault(r["log_name"], []).append(r["token"])
    run1 = _draw(by, RUN1_SEED, set())                                     # == run 1's draw (its n_planned 2,089 / 157 logs is asserted below)
    run1_toks = {x for _, ts in run1 for x in ts}
    res = _draw(by, SEED, run1_toks)
    toks = {x for _, ts in res for x in ts}
    info = {"run1_n": len(run1_toks), "run1_logs": len(run1), "v2_n": len(toks), "v2_logs": len(res), "disjoint_from_run1": not (toks & run1_toks), "n_shared_logs": len({lg for lg, _ in res} & {lg for lg, _ in run1}),
            "v2_tokens_sha256": hashlib.sha256("\n".join(sorted(toks)).encode()).hexdigest(), "run1_tokens_sha256": hashlib.sha256("\n".join(sorted(run1_toks)).encode()).hexdigest(), "seed": SEED, "run1_seed": RUN1_SEED}
    return res, len(d["rows"]), len(by), info, d


def control_e(maxn=20):
    """The PDM map built here (from_simulation, radius 100, on the log + nuPlan map) must equal the map inside a REAL metric cache pkl (pilot cache), token for token, type for type, geometry for geometry;
    and radius 50 must NOT (so the radius claim is itself tested)."""
    from build_r10_bev_labels import make_loader
    files = sorted(glob.glob(f"{CACHE}/*/unknown/*/metric_cache.pkl"))
    by = {}
    for f in files:
        p = f.split("/")
        by.setdefault(p[-4], []).append((p[-2], f))
    res = {"n_compared": 0, "equal_r100": 0, "equal_r50": 0, "ego_rear_axle_equal": 0, "polys_min_dist_gt50_in_cache": 0, "failures": []}
    for lg in sorted(by)[:maxn]:
        tok, f = by[lg][0]
        try:
            sl = make_loader(LOGS, LOGS, lg, [tok])
            sc = sl.get_scene_from_token(tok)
            es, m100 = build_pdm_map(sc, 100.0)
            _, m50 = build_pdm_map(sc, 50.0)
            with open(f, "rb") as fh:
                mc = pickle.loads(lzma.decompress(fh.read()))
        except Exception as e:                      # noqa: BLE001
            res["failures"].append(f"{type(e).__name__}: {str(e)[:120]}"); continue
        def same(a, b):
            return (a.tokens == b.tokens and [int(t) for t in a.map_types] == [int(t) for t in b.map_types] and len(a._geometries) == len(b._geometries)
                    and all(shapely.equals_exact(x, y, 1e-9) for x, y in zip(a._geometries, b._geometries)))
        res["n_compared"] += 1
        res["equal_r100"] += int(same(m100, mc.drivable_area_map)); res["equal_r50"] += int(same(m50, mc.drivable_area_map))
        res["ego_rear_axle_equal"] += int(abs(es.rear_axle.x - mc.ego_state.rear_axle.x) < 1e-6 and abs(es.rear_axle.y - mc.ego_state.rear_axle.y) < 1e-6 and abs(es.rear_axle.heading - mc.ego_state.rear_axle.heading) < 1e-9)
        c = (mc.ego_state.center.x, mc.ego_state.center.y)
        res["polys_min_dist_gt50_in_cache"] += int(sum(1 for g in mc.drivable_area_map._geometries if shapely.distance(g, shapely.Point(*c)) > 50.0) > 0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--store", default=None)
    ap.add_argument("--draw-only", action="store_true")
    ap.add_argument("--token-table-out", default=None)
    ap.add_argument("--draw-out", default=None)
    ap.add_argument("--skip-e", action="store_true")
    a = ap.parse_args()
    from build_r10_bev_labels import make_loader
    t_start = time.time()
    if a.draw_only:
        plan, n_table, n_logs_table, info, d = pick_tokens()
        assert info["disjoint_from_run1"] and info["run1_n"] == N_TOKENS and info["v2_n"] == N_TOKENS, info
        keep = {x for _, ts in plan for x in ts}
        d2 = dict(d); d2["rows"] = [r for r in d["rows"] if r["token"] in keep]
        assert len(d2["rows"]) == N_TOKENS
        json.dump(d2, open(a.token_table_out, "w"))
        json.dump({"info": info, "plan": plan}, open(a.draw_out, "w"))
        print("[parity-v2] draw", json.dumps(info), flush=True)
        return
    STORE = a.store
    got = md5(STORE)
    z = np.load(STORE, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    toks = [str(t) for t in z["token"]]
    drv_packed = np.asarray(z["drv"], np.uint8)
    ix = {t: i for i, t in enumerate(toks)}
    plan, n_table, n_logs_table, draw_info, _ = pick_tokens()
    assert draw_info["disjoint_from_run1"] and draw_info["run1_n"] == N_TOKENS
    if a.limit:
        plan = [(lg, ts) for lg, ts in plan][: max(1, a.limit // PER_LOG + 1)]
    n_plan = sum(len(t) for _, t in plan)
    print(f"[parity] store tokens {len(toks)} md5 {got}; sample {n_plan} tokens in {len(plan)} logs (seed {SEED}, <= {PER_LOG}/log) of {n_table} table rows / {n_logs_table} logs", flush=True)
    per, agg = [], {k: np.zeros(4, np.int64) for k in ("conf", "conf_shift", "conf_ymirror", "conf_rot", "conf_ctrl")}
    bk = {k: np.zeros(3, np.int64) for k in ("dis", "so", "po", "shift_dis", "rot_dis", "base_ctrl")}
    extra = np.zeros(3, np.int64)
    pts = {k: np.zeros(4, np.int64) for k in [str(t) for t in (0.0,) + SLOTS_S] + ["fan"]}
    pts_dis = {k: [] for k in pts}
    pts_dropped = {k: {"out_of_grid": 0, "beyond_pdm_radius": 0} for k in pts}
    excl_total = 0; comp_total = 0; ctl_n = 0; n = 0; diag_agg = {}; rbc_agg = np.zeros(2, np.int64)
    b1 = {"ns": 0, "tx": 0, "d0": 0, "tokens_violating_per_token_bound": 0}; b2 = {"gt025": 0, "d0_ctrl": 0}; d0_tokens = 0
    ident = {"tokens_checked": 0, "all_equal": True, "n_cells_each": NX * NY}
    fails = []; t_load = t_cmp = 0.0
    log_counts = {}
    for lg, ts in plan:
        t1 = time.time()
        try:
            sl = make_loader(LOGS, LOGS, lg, ts)
        except Exception as e:                      # noqa: BLE001
            fails.append((lg, f"loader {type(e).__name__}: {str(e)[:100]}")); continue
        have = set(sl.tokens)
        t_load += time.time() - t1
        for tok in ts:
            if tok not in have or tok not in ix:
                fails.append((tok, "token missing from log or store")); continue
            t1 = time.time()
            try:
                scene = sl.get_scene_from_token(tok)
                i0 = scene.scene_metadata.num_history_frames - 1
                es, dmap = build_pdm_map(scene)
                fut = [tuple(float(v) for v in scene.frames[i0 + k].ego_status.ego_pose[:3]) for k in range(1, 9)]
            except Exception as e:                  # noqa: BLE001
                fails.append((tok, f"{type(e).__name__}: {str(e)[:100]}")); continue
            t2 = time.time(); t_load += t2 - t1
            mc = MC(es, dmap)
            sd = np.unpackbits(drv_packed[ix[tok]])[: NX * NY].reshape(NX, NY).astype(bool)
            r, ctx = eval_token(mc, sd)
            if n < 5:   # control (c)
                ident["all_equal"] &= bool(np.array_equal(ctx[7], pdm_function_mask(ctx[11], ctx[9], ctx[10])))
                r2, _ = eval_token(mc, sd)
                ident["all_equal"] &= (r2 == r)
                ident["tokens_checked"] += 1
            oxy = r.pop("_other_xy", None)
            if oxy is not None and len(oxy[0]):   # POST-HOC attribution (added after run 1): are the unexplained store-only >0.5 m cells inside a ROADBLOCK_CONNECTOR polygon (the layer PDM fetches but does not store)?
                from nuplan.common.maps.abstract_map import SemanticMapLayer as SM
                from nuplan.common.actor_state.state_representation import Point2D
                objs = scene.map_api.get_proximal_map_objects(point=Point2D(es.center.x, es.center.y), radius=PDM_RADIUS, layers=[SM.ROADBLOCK_CONNECTOR])
                inr = np.zeros(len(oxy[0]), bool)
                for mo in objs[SM.ROADBLOCK_CONNECTOR]:
                    inr |= shapely.contains_xy(mo.polygon, oxy[0], oxy[1])
                rbc_agg += [int(inr.sum()), int((~inr).sum())]
            sl_pts = eval_points({"future": fut}, ctx)
            fan = eval_fan(ctx)
            if n % CTRL_EVERY == 0:
                ctl = eval_rot(ctx); ctl["shift_dis"], sgt = eval_shift_dist(ctx); ctl_n += 1
                agg["conf_rot"] += ctl["conf"]; bk["rot_dis"] += ctl["dis_buckets"]; bk["shift_dis"] += ctl["shift_dis"]
                b2["gt025"] += sgt; b2["d0_ctrl"] += r["d0"]
                agg["conf_ctrl"] += r["conf"]; bk["base_ctrl"] += r["dis_buckets"]
            t_cmp += time.time() - t2
            for k in ("conf", "conf_shift", "conf_ymirror"):
                agg[k] += r[k]
            b1["ns"] += r["ns"]; b1["tx"] += r["tx"]; b1["d0"] += r["d0"]; b1["tokens_violating_per_token_bound"] += int(abs(r["ns"] - r["tx"]) > r["d0"]); d0_tokens += int(r["d0"] > 0)
            for dk, dv in r["diag"].items():
                diag_agg[dk] = diag_agg.get(dk, np.zeros(4, np.int64)) + dv
            bk["dis"] += r["dis_buckets"]; bk["so"] += r["dis_buckets_store_only"]; bk["po"] += r["dis_buckets_pdm_only"]
            extra += [r["so_gt05_in_lane_poly"], r["so_gt05_in_hole"], r["so_gt05_other"]]
            excl_total += r["n_excl"]; comp_total += r["n_comp"]
            c = r["conf"]; nc = sum(c)
            per.append({"token": tok, "n_comp": nc, "agree": (c[0] + c[3]) / nc if nc else None, "gt05": r["dis_buckets"][2], "store_only": c[1], "pdm_only": c[2], "n_polys": r["n_polys"]})
            log_counts[lg] = log_counts.get(lg, 0) + 1
            for k, v in sl_pts.items():
                if not v["in_grid"]:
                    pts_dropped[k]["out_of_grid"] += 1; continue
                if not v["comparable"]:
                    pts_dropped[k]["beyond_pdm_radius"] += 1; continue
                s_, p_ = bool(v["store"]), bool(v["pdm"])
                pts[k] += [s_ and p_, s_ and not p_, (not s_) and p_, (not s_) and (not p_)]
                if s_ != p_:
                    pts_dis[k].append(v["dist_bnd"])
            pts["fan"] += fan["conf"]
            n += 1
            if n % 50 == 0:
                print(f"[parity] {n}/{n_plan}  load {t_load:.1f}s  compute {t_cmp:.1f}s  wall {time.time() - t_start:.1f}s", flush=True)
    print(f"[parity] {n}/{n_plan} done  load {t_load:.1f}s  compute {t_cmp:.1f}s  wall {time.time() - t_start:.1f}s  failures {len(fails)}", flush=True)
    ctl_e = None if a.skip_e else control_e()
    if ctl_e is not None:
        print("[parity] control (e):", ctl_e, flush=True)
    ag = np.array([p["agree"] for p in per if p["agree"] is not None])
    def rate(c): c = np.asarray(c); return float((c[0] + c[3]) / max(c.sum(), 1))
    nt = len(per)
    out = {"schema": "pdm_parity/3", "store": STORE, "store_md5": got, "store_meta": {k: meta.get(k) for k in ("schema", "n_tokens", "frame", "drv_def")}, "draw": draw_info,
           "sample": {"seed": SEED, "per_log_max": PER_LOG, "n_planned": n_plan, "n_run": nt, "n_logs": len(log_counts), "table_rows": n_table, "table_logs": n_logs_table, "failures": fails[:20], "n_failures": len(fails)},
           "pdm_radius_m": PDM_RADIUS,
           "cells": {"n_total": nt * NX * NY, "n_comparable": comp_total, "n_excluded_beyond_radius": excl_total, "excluded_frac": excl_total / max(nt * NX * NY, 1)},
           "pooled": {"conf_[both,store_only,pdm_only,neither]": agg["conf"].tolist(), "agreement": rate(agg["conf"])},
           "per_token_agreement": {"min": float(ag.min()), "p5": float(np.percentile(ag, 5)), "median": float(np.median(ag)), "mean": float(ag.mean()), "n": int(len(ag))},
           "disagreement_by_boundary_distance": {"buckets": list(BUCKETS), "all": bk["dis"].tolist(), "store_only": bk["so"].tolist(), "pdm_only": bk["po"].tolist(),
                                                 "gt05_rate_of_comparable": float(bk["dis"][2] / max(comp_total, 1)), "gt05_store_only_attribution[in_lane_poly,in_hole,other]": extra.tolist(),
                                                 "posthoc_other_split[in_ROADBLOCK_CONNECTOR_polygon,in_none_of_these]": rbc_agg.tolist()},
           "diagnostic_variants_not_gated": {k: {"conf": v.tolist(), "agreement": rate(v)} for k, v in diag_agg.items()},
           "tokens_with_gt05": int(sum(1 for p in per if p["gt05"] > 0)),
           "points": {k: {"conf_[both,store_only,pdm_only,neither]": pts[k].tolist(), "n": int(pts[k].sum()), "agreement": rate(pts[k]) if pts[k].sum() else None, "dropped": pts_dropped[k],
                          "disagree_dist_to_boundary_m": pts_dis[k]} for k in pts},
           "controls": {"identity_c": ident, "map_equals_real_cache_e": ctl_e,
                        "rot90_a": {"n_tokens": ctl_n, "conf": agg["conf_rot"].tolist(), "agreement": rate(agg["conf_rot"]), "baseline_conf_same_tokens": agg["conf_ctrl"].tolist(),
                                    "baseline_agreement_same_tokens": rate(agg["conf_ctrl"]), "baseline_dis_buckets_same_tokens": bk["base_ctrl"].tolist(), "dis_buckets": bk["rot_dis"].tolist()},
                        "shift1cell_b": {"conf": agg["conf_shift"].tolist(), "agreement": rate(agg["conf_shift"]), "baseline_agreement": rate(agg["conf"]), "dis_buckets_on_ctrl_tokens": bk["shift_dis"].tolist(),
                                         "baseline_dis_buckets_on_ctrl_tokens": bk["base_ctrl"].tolist(), "n_ctrl_tokens": ctl_n,
                                         "b1_pooled_Nshift_Tx_D0": [b1["ns"], b1["tx"], b1["d0"]], "b1_pooled_abs_diff": abs(b1["ns"] - b1["tx"]), "b1_tokens_violating_per_token_bound": b1["tokens_violating_per_token_bound"],
                                         "b2_shift_dis_gt_0.25m_and_D0_on_ctrl_tokens": [b2["gt025"], b2["d0_ctrl"]], "tokens_with_any_baseline_disagreement": d0_tokens},
                        "ymirror_d": {"conf": agg["conf_ymirror"].tolist(), "agreement": rate(agg["conf_ymirror"])}},
           "timing_s": {"load": t_load, "compute": t_cmp, "wall": time.time() - t_start, "peak_rss_mb": __import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss / 1024.0},
           "worst_tokens": sorted(per, key=lambda p: (p["agree"] if p["agree"] is not None else 1))[:10]}
    json.dump(out, open(a.out, "w"), indent=1)
    print("[parity] wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
