"""PI remark (12-05, v2 reel ep60): "the extracted map is still jumping in longitudinal and also in rotation".
Two questions, each with its own control:
 A. Is the renderer's WARP right under ROTATION?  Warp the GT map of raw frame t into frame t+k (the renderer's own path:
    D.reframe with the raw poses) and compare with frame t+k's own GT map, on cells seen in both.  Variants: raw poses (what the
    renderer uses), the GT map's own T_world_rig poses, NO warp (identity), and the raw poses with the yaw change NEGATED (a mutation
    that must score worse on a turn).  If raw-pose warp ~ T_world_rig warp >> identity > negated, the warp is right.
 B. How much do CONSECUTIVE model predictions disagree?  Warp snapshot j's 1 m drivable channel into snapshot j+1's frame and find the
    rotation / longitudinal offset (about the new ego origin) that best aligns it with snapshot j+1.  Control: the same search on the GT
    maps of the same two frames (must read ~0 deg / ~0 m).
T0 open loop, E3 K2DC02 EMA 73,280 heads (work/heads_r9).  Usage: python map_warp_rot_test.py <out.json> <ci> [<ci> ...]"""
import json, math, sys
import numpy as np, torch
sys.path.insert(0, "C:/Users/Admin/e3video_work/v2/code"); sys.path.insert(0, "C:/Users/Admin/e3video_work/work/tree/stack")
import r9v_data as D9, r8v_data as D

B = D9.R9Bank(load_agents=False)


def yaw_of(T):
    return math.atan2(T[1, 0], T[0, 0])


def rel(pts, pf, pt):
    """points in ego frame of pose pf -> ego frame of pose pt (poses x, y, yaw)."""
    return D.to_ego(D.to_world(pts, pf), pt)


def sample(grid, res, ymin, pts):
    """bilinear sample of grid [X, Y] (row = x / res, col = (y - ymin) / res) at pts [N, 2]; returns (val, inside)."""
    X, Y = grid.shape
    fx, fy = pts[:, 0] / res - 0.5, (pts[:, 1] - ymin) / res - 0.5
    ok = (fx >= -0.5) & (fx <= X - 0.5) & (fy >= -0.5) & (fy <= Y - 0.5)
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    ax, ay = fx - x0, fy - y0
    g = lambda xi, yi: grid[np.clip(xi, 0, X - 1), np.clip(yi, 0, Y - 1)]
    v = g(x0, y0) * (1 - ax) * (1 - ay) + g(x0 + 1, y0) * ax * (1 - ay) + g(x0, y0 + 1) * (1 - ax) * ay + g(x0 + 1, y0 + 1) * ax * ay
    return v, ok


def centres(X, Y, res, ymin):
    r, c = np.meshgrid(np.arange(X), np.arange(Y), indexing="ij")
    return np.stack([(r.ravel() + 0.5) * res, (c.ravel() + 0.5) * res + ymin], 1)


def score(a, b, m):
    if m.sum() < 200:
        return None
    ia, ib = a[m] > 0.5, b[m] > 0.5
    u = (ia | ib).sum()
    return {"l1": float(np.abs(a[m] - b[m]).mean()), "iou": float((ia & ib).sum() / u) if u else None, "n": int(m.sum())}


out = {}
for ci in map(int, sys.argv[2:]):
    d = torch.load(B.v2ep_path(ci), map_location="cpu", weights_only=False)
    P = d["poses"].numpy().astype(np.float64)[:, :3]
    del d
    mg = B.map_gt(ci)
    if mg is None:
        out[f"ep{ci}"] = "no GT map"; continue
    cf, Twr = mg
    z = np.load(B.map_gt_path(ci), allow_pickle=True); meta = json.loads(str(z["meta_json"])); del z
    chn = meta["channels"]; idrv = next(i for i, c in enumerate(chn) if "driv" in c.lower() or "road" in c.lower())
    Pr = np.array([[T[0, 3], T[1, 3], yaw_of(T)] for T in Twr])
    gt = cf.astype(np.float32) / 255.0
    drv, seen = gt[:, idrv], gt[:, 8] < 0.5
    C05 = centres(200, 120, 0.5, -30.0)
    R = min(len(P), len(gt))
    # ---- A: GT -> GT warp
    A = {}
    for k in (1, 5, 10):
        rows = []
        for t in range(0, R - k, 3):
            u = t + k
            dyaw = math.degrees((P[u, 2] - P[t, 2] + math.pi) % (2 * math.pi) - math.pi)
            neg = P[t].copy(); neg[2] = P[u, 2] + (P[u, 2] - P[t, 2])
            res = {"t": t, "dyaw_deg": dyaw}
            for name, pf, pt in (("raw_poses", P[t], P[u]), ("rig_poses", Pr[t], Pr[u]), ("identity", P[u], P[u]), ("yaw_negated", neg, P[u])):
                src = rel(C05, pt, pf)                               # dst cell centres -> src frame
                v, ok = sample(drv[t], 0.5, -30.0, src)
                sv, _ = sample(seen[t].astype(np.float32), 0.5, -30.0, src)
                m = ok & (sv > 0.99) & seen[u].ravel()
                res[name] = score(v, drv[u].ravel(), m)
            rows.append(res)
        def agg(sel):
            o = {}
            for name in ("raw_poses", "rig_poses", "identity", "yaw_negated"):
                L = [r[name]["iou"] for r in sel if r[name] and r[name]["iou"] is not None]
                o[name] = {"iou_mean": round(float(np.mean(L)), 4) if L else None, "n_pairs": len(L)}
            return o
        turn = [r for r in rows if abs(r["dyaw_deg"]) >= 2.0]
        A[f"k{k}"] = {"all": agg(rows), "turning_|dyaw|>=2deg": agg(turn), "n_turn_pairs": len(turn),
                      "pose_source_yaw_diff_deg_max": float(np.degrees(np.abs(((P[:R, 2] - Pr[:R, 2]) - (P[0, 2] - Pr[0, 2]) + np.pi) % (2 * np.pi) - np.pi)).max())}
    # ---- B: consecutive prediction consistency (best-fit rotation / longitudinal offset), with the GT control
    H = np.load(f"C:/Users/Admin/e3video_work/work/heads_r9/ep{ci}/heads_ep{ci:03d}.npz")
    ws = H["ws"].astype(int); pm = H["perc_map_chan_1m"][:, 0].astype(np.float32)   # drv, [n, 100, 60], 1 m, y -30..+30
    C1 = centres(100, 60, 1.0, -30.0)
    angs = np.radians(np.arange(-12, 12.01, 1.0)); dxs = np.arange(-4, 14.01, 1.0)   # v2b: signed and wider (the ego moves ~7 m per 0.5 s at 50 km/h)
    def best(src_grid, src_res, src_seen, dst_grid, pf, pt, grid_centres):
        bestv, arg = 1e9, (0.0, 0.0)
        for a in angs:
            ca, sa = math.cos(a), math.sin(a)
            for dx in dxs:
                q = grid_centres @ np.array([[ca, sa], [-sa, ca]]) + np.array([dx, 0.0])   # perturb the dst sampling points
                src = rel(q, pt, pf)
                v, ok = sample(src_grid, src_res, -30.0, src)
                if src_seen is not None:
                    sv, _ = sample(src_seen, src_res, -30.0, src); ok = ok & (sv > 0.99)
                if ok.sum() < 300: continue
                l1 = float(np.abs(v[ok] - dst_grid[ok]).mean())
                if l1 < bestv: bestv, arg = l1, (math.degrees(a), float(dx))
        return arg
    Bp, Bg = [], []
    # v2c: NEAR-FIELD option. A prediction whose confidence simply fades with distance also looks ego-anchored; restricting the dst cells to
    # x in [5, 30] m (where the head is confident) separates "temporally inconsistent" from "fades with range". Env R9_ANCHOR_NEAR=1.
    NEAR = __import__("os").environ.get("R9_ANCHOR_NEAR") == "1"
    sel = (C1[:, 0] >= 5.0) & (C1[:, 0] <= 30.0) if NEAR else np.ones(len(C1), bool)
    C1s = C1[sel]
    for j in range(len(ws) - 1):
        r0, r1 = ws[j] + D.K, ws[j + 1] + D.K
        if r1 >= R: break
        Bp.append(best(pm[j], 1.0, None, pm[j + 1].ravel()[sel], P[r0], P[r1], C1s))
        g0 = drv[r0][::2, ::2] * 0.25 + drv[r0][1::2, ::2] * 0.25 + drv[r0][::2, 1::2] * 0.25 + drv[r0][1::2, 1::2] * 0.25
        g1 = drv[r1][::2, ::2] * 0.25 + drv[r1][1::2, ::2] * 0.25 + drv[r1][::2, 1::2] * 0.25 + drv[r1][1::2, 1::2] * 0.25
        s0 = (seen[r0][::2, ::2] & seen[r0][1::2, 1::2]).astype(np.float32)
        Bg.append(best(g0, 1.0, s0, g1.ravel()[sel], P[r0], P[r1], C1s))
    q = lambda L, i: [round(float(x), 2) for x in np.percentile(np.abs([l[i] for l in L]), [50, 90, 100])] if L else None
    # v2b: ANCHORING RATIO. The search perturbs the dst sampling points. A world-anchored map scores best at (0, 0). An ego-anchored one (the same
    # picture in every ego frame) scores best at (-ego yaw change, -ego forward displacement): a dst point q samples the src at rel(q) = q + motion, so
    # matching the same ego-frame picture needs q = c - motion. (v2c, MM: the v2b comment said "+"; derivation corrected.) Ratio = best offset / ego
    # motion: 0 = world-anchored, -1 = fully ego-anchored.
    mot = []
    for j in range(len(Bp)):
        r0, r1 = ws[j] + D.K, ws[j + 1] + D.K
        dpos = D.to_ego(P[r1:r1 + 1, :2], P[r0])[0]
        mot.append((math.degrees((P[r1, 2] - P[r0, 2] + math.pi) % (2 * math.pi) - math.pi), float(dpos[0])))
    def ratio(L, i, lo):
        r = [l[i] / m[i] for l, m in zip(L, mot) if abs(m[i]) >= lo]
        return {"median": round(float(np.median(r)), 3), "n": len(r)} if r else None
    anch = {"pred_rot_ratio": ratio(Bp, 0, 2.0), "pred_dx_ratio": ratio(Bp, 1, 2.0), "gt_rot_ratio": ratio(Bg, 0, 2.0), "gt_dx_ratio": ratio(Bg, 1, 2.0),
            "pred_signed_rot_deg_median": round(float(np.median([l[0] for l in Bp])), 2), "pred_signed_dx_m_median": round(float(np.median([l[1] for l in Bp])), 2),
            "ego_dyaw_deg_median": round(float(np.median([m[0] for m in mot])), 2), "ego_dx_m_median": round(float(np.median([m[1] for m in mot])), 2),
            "pairs_signed_pred_rot_dx_and_ego_dyaw_dx": [[round(a, 1), round(b, 1), round(c, 2), round(e, 2)] for (a, b), (c, e) in zip(Bp, mot)]}
    out[f"ep{ci}"] = {"A_gt_to_gt_warp": A,
                      "B_consecutive_snapshots": {"n_pairs": len(Bp), "pred_best_rot_deg_abs_p50_p90_max": q(Bp, 0), "pred_best_dx_m_abs_p50_p90_max": q(Bp, 1),
                                                  "gt_control_best_rot_deg_abs_p50_p90_max": q(Bg, 0), "gt_control_best_dx_m_abs_p50_p90_max": q(Bg, 1)},
                      "drivable_channel": chn[idrv], "B_anchoring": anch}
    print(ci, json.dumps({k: v for k, v in anch.items() if not k.startswith("pairs_")}), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
