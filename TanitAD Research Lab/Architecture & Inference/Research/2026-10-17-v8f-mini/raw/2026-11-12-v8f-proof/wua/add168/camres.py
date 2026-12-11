"""camres.py -- card ADD168: the lead's image size per distance bin on eval-141, a zero-training geometry read (no model, no state file).

  python -I camres.py --selftest            # kP on synthetic points and boxes only; reads no data file
  python -I camres.py --out C:/Users/Admin/wua_work/add168
Frame: 256 x 640 cylindrical, f_ref 305.5774907 px/rad (calib.cylindrical_rays: ray = (sin phi, y_n, cos phi), phi = (u - 319.5)/f, y_n = (v - 127.5)/f).
Camera frame +x right, +y down, +z boresight; extrinsic quaternion (qx, qy, qz, qw) maps camera to rig (+x fwd, +y left, +z up), translation (x, y, z).
"""
import argparse, glob, hashlib, json, lzma, math, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np

STACK = "E:/Projects/TanitAD/stack"
LAB = "C:/Users/Admin/wua_work/labels/WUA_LABELS.npz"
B164 = "F:/TanitAD-scratch/v8proof/wua/add164/results"
AGENTS = "E:/Projects/TanitAD-artifacts/b1-agent-join-3d-20260917/b1eval_agents_3d.jsonl.xz"
EXTR = ["C:/Users/Admin/tanitad-data/physicalai/calibration/calibration/sensor_extrinsics", "C:/Users/Admin/tanitad-data/physicalai/calibration/sensor_extrinsics"]
INTR = "C:/Users/Admin/tanitad-data/physicalai/calibration/physicalai_front_wide_intrinsics.csv"
H, W, F = 256, 640, 305.5774907364391
PATCH, CELL = 16.0, 64.0
BINS = {"EVAL-NEAR": (0.0, 30.0), "EVAL-MID": (30.0, 60.0), "EVAL-FAR": (60.0, np.inf)}
LEAD_CLS = ("automobile", "heavy_truck", "bus", "trailer", "other_vehicle", "train_or_tram_car", "rider")
FOOT = (-1.5, 4.5, 1.2)
FRONT_OFF = 3.6
CAM = "camera_front_wide_120fov"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def quat_R(qx, qy, qz, qw):
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw); x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def cyl_project(P):
    """camera-frame points [N,3] -> (col, row) in the 256 x 640 cylindrical frame."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    return (W - 1) / 2.0 + F * np.arctan2(x, z), (H - 1) / 2.0 + F * y / np.hypot(x, z)


def ftheta_project(P, poly, cx, cy):
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    rho = np.hypot(x, y); th = np.arctan2(rho, z)
    r = sum(c * th ** i for i, c in enumerate(poly))
    s = np.where(rho > 1e-9, r / np.maximum(rho, 1e-9), 0.0)
    return cx + x * s, cy + y * s


def corners(a):
    l, w, h = float(a["l"]), float(a["w"]), float(a["h"])
    c, s = math.cos(float(a["yaw"])), math.sin(float(a["yaw"]))
    out = []
    for dx in (-l / 2, l / 2):
        for dy in (-w / 2, w / 2):
            for dz in (-h / 2, h / 2):
                out.append((float(a["cx"]) + c * dx - s * dy, float(a["cy"]) + s * dx + c * dy, float(a["cz"]) + dz))
    return np.array(out)


def selftest():
    sys.path.insert(0, STACK)
    import torch
    from tanitad.data.calib import CanonicalFrame, cylindrical_rays
    fr = CanonicalFrame(height=H, width=W, f_ref=F, projection="cylindrical")
    x, y, z = cylindrical_rays(fr)
    rng = np.random.default_rng(0)
    vv, uu = rng.integers(0, H, 200), rng.integers(0, W, 200)
    P = np.stack([x.numpy()[vv, uu], y.numpy()[vv, uu], z.numpy()[vv, uu]], 1).astype(np.float64) * rng.uniform(2, 90, (200, 1))
    cu, cr = cyl_project(P)
    d_inv = float(max(np.abs(cu - uu).max(), np.abs(cr - vv).max()))
    hfov = W / F
    R = np.eye(3); t = np.zeros(3)
    box = {"cx": 60.0, "cy": 0.0, "cz": 0.0, "l": 1e-6, "w": 1.8, "h": 1.5, "yaw": 0.0}
    Rc = quat_R(-0.5, 0.5, -0.5, 0.5)                       # camera -> rig with boresight on +x (front-camera convention)
    C = (corners(box) - t) @ Rc                             # rig -> camera: R^T (p - t), row form
    _, rows = cyl_project(C)
    hpx = float(rows.max() - rows.min()); want = F * 1.5 / 60.0
    bore = Rc @ np.array([0.0, 0.0, 1.0])
    out = {"max_inverse_diff_px": d_inv, "hfov_rad": hfov, "box_height_px": hpx, "box_height_want_px": want,
           "boresight_rig": bore.tolist(),
           "PASS": bool(d_inv < 1e-3 and abs(hfov - 2.0943951) < 1e-4 and abs(hpx / want - 1) < 0.01 and bore[0] > 0.999)}
    return out


def load_extr():
    import pandas as pd
    fs = sorted(set(sum([glob.glob(f"{d}/*.parquet") for d in EXTR], [])))
    D = pd.concat([pd.read_parquet(f).reset_index() for f in fs], ignore_index=True)   # clip_id, sensor_name are the parquet index
    D = D[D["sensor_name"] == CAM].drop_duplicates("clip_id")
    return {r.clip_id: (quat_R(r.qx, r.qy, r.qz, r.qw), np.array([r.x, r.y, r.z], np.float64)) for r in D.itertuples()}, len(fs)


def load_intr():
    import pandas as pd
    D = pd.read_csv(INTR).drop_duplicates("clip_id")
    return {r.clip_id: ([r.fw_poly_0, r.fw_poly_1, r.fw_poly_2, r.fw_poly_3, r.fw_poly_4], r.cx, r.cy) for r in D.itertuples()}


def boot_median(v, cl, B=2000, seed=0):
    v = np.asarray(v, float); cl = np.asarray(cl)
    ok = np.isfinite(v); v, cl = v[ok], cl[ok]
    if len(v) == 0:
        return [float("nan")] * 2
    u = np.unique(cl); idx = {c: np.where(cl == c)[0] for c in u}
    rng = np.random.default_rng(seed); m = np.empty(B)
    for b in range(B):
        pick = rng.choice(u, len(u), replace=True)
        m[b] = np.median(v[np.concatenate([idx[c] for c in pick])])
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default="C:/Users/Admin/wua_work/add168")
    a = ap.parse_args()
    kP = selftest()
    print("kP", json.dumps(kP))
    if a.selftest:
        return 0 if kP["PASS"] else 1
    os.makedirs(a.out, exist_ok=True)
    L = np.load(LAB, allow_pickle=True)
    names = [str(n) for n in L["names"]]; g = L["Y"][:, names.index("lead_gap")]
    clips = [str(c) for c in L["clips"]]; ci = L["clip_idx"]; tt = L["t"]
    src_sha = sha(LAB)
    kL = {"src_sha256_equal": True, "counts": {}}
    frames = {}
    for arm, (lo, hi) in BINS.items():
        want = json.load(open(f"{B164}/{arm}/labels/WUA_LABELS.npz.json"))
        kL["src_sha256_equal"] &= (src_sha == want["src_sha256"])
        r = np.where(np.isfinite(g) & (g >= lo) & (g < hi))[0]
        kL["counts"][arm] = [int(len(r)), int(want["kN1"]["n_bin_frames"])]
        frames[arm] = r
    kL["PASS"] = bool(kL["src_sha256_equal"] and all(x == y for x, y in kL["counts"].values()))
    need = {}
    for arm, r in frames.items():
        for i in r:
            need[(clips[ci[i]], 2 * int(tt[i]))] = None
    with lzma.open(AGENTS, "rt", encoding="utf-8") as fh:
        for line in fh:
            j = line.find('"clip_id":'); q0 = line.index('"', j + 10); cid = line[q0 + 1:line.index('"', q0 + 1)]
            k0 = line.find('"frame":')
            fr = int(line[k0 + 8:line.index(",", k0)].strip())
            if (cid, fr) in need:
                need[(cid, fr)] = json.loads(line)["agents"]
    EX, n_extr_files = load_extr(); IN = load_intr()
    medR = np.median(np.stack([v[0] for v in EX.values()]), 0); medt = np.median(np.stack([v[1] for v in EX.values()]), 0)
    U, S, Vt = np.linalg.svd(medR); medR = U @ Vt
    kG = {"clips_without_extrinsic": [], "max_boresight_angle_deg": 0.0}
    res = {}; per_frame = {}
    for arm, r in frames.items():
        rows = []
        for i in r:
            cid = clips[ci[i]]; gap = float(g[i]); ag = need.get((cid, 2 * int(tt[i])))
            rec = {"clip": cid, "t": int(tt[i]), "gap": gap, "matched": False}
            if ag:
                best = None
                for x in ag:
                    if x.get("cls") not in LEAD_CLS:
                        continue
                    cx, cy = float(x["cx"]), float(x["cy"])
                    if cx <= 0 or (FOOT[0] < cx < FOOT[1] and abs(cy) < FOOT[2]):
                        continue
                    pred = math.hypot(cx, cy) - 0.5 * float(x["l"]) - FRONT_OFF
                    d = abs(pred - gap)
                    if best is None or d < best[0]:
                        best = (d, pred, x)
                if best is not None and best[0] <= max(2.0, 0.05 * gap):
                    if cid in EX:
                        R, t = EX[cid]
                    else:
                        R, t = medR, medt
                        if cid not in kG["clips_without_extrinsic"]:
                            kG["clips_without_extrinsic"].append(cid)
                    bore = R @ np.array([0.0, 0.0, 1.0])
                    kG["max_boresight_angle_deg"] = max(kG["max_boresight_angle_deg"], math.degrees(math.acos(max(-1.0, min(1.0, bore[0] / np.linalg.norm(bore))))))
                    C = (corners(best[2]) - t) @ R
                    cu, cr = cyl_project(C)
                    hp, wp = float(cr.max() - cr.min()), float(cu.max() - cu.min())
                    nat = None
                    if cid in IN:
                        poly, ncx, ncy = IN[cid]
                        _, nv = ftheta_project(C, poly, ncx, ncy); nat = float(nv.max() - nv.min())
                    rec.update({"matched": True, "resid": best[1] - gap, "cls": best[2].get("cls"), "h_m": float(best[2]["h"]), "h_px": hp, "w_px": wp,
                                "h_patch": hp / PATCH, "h_cell": hp / CELL, "area_frac_cell": min(1.0, hp * wp / (CELL * CELL)),
                                "inside": bool(cu.min() >= 0 and cu.max() <= W - 1 and cr.min() >= 0 and cr.max() <= H - 1), "native_h_px": nat})
            rows.append(rec)
        M = [x for x in rows if x["matched"]]
        hp = np.array([x["h_px"] for x in M]); clm = [x["clip"] for x in M]
        med = lambda k: float(np.median([x[k] for x in M if x.get(k) is not None])) if M else float("nan")
        cls_mix = {}
        for x in M:
            cls_mix[x["cls"]] = cls_mix.get(x["cls"], 0) + 1
        res[arm] = {"n_frames": len(rows), "n_clips": len(set(x["clip"] for x in rows)), "n_matched": len(M), "match_rate": len(M) / max(1, len(rows)),
                    "n_matched_clips": len(set(clm)),
                    "h_px_median": med("h_px"), "h_px_median_ci": boot_median(hp, clm), "h_px_q25_q75": [float(np.quantile(hp, 0.25)), float(np.quantile(hp, 0.75))] if M else None,
                    "frac_h_ge_16px": float(np.mean(hp >= PATCH)) if M else None, "frac_h_ge_64px": float(np.mean(hp >= CELL)) if M else None,
                    "w_px_median": med("w_px"), "h_patch_median": med("h_patch"), "h_cell_median": med("h_cell"), "area_frac_cell_median": med("area_frac_cell"),
                    "inside_frac": float(np.mean([x["inside"] for x in M])) if M else None,
                    "native_h_px_median": med("native_h_px"), "native_h_px_median_ci": boot_median([x["native_h_px"] if x["native_h_px"] is not None else np.nan for x in M], clm),
                    "native_frac_ge_16px": float(np.mean([x["native_h_px"] >= PATCH for x in M if x["native_h_px"] is not None])) if M else None,
                    "lead_h_m_median": med("h_m"), "resid_median_m": med("resid"), "class_mix": cls_mix}
        per_frame[arm] = rows
    near = res["EVAL-NEAR"]["h_px_median"]
    for arm in res:
        res[arm]["h_px_median_over_near"] = res[arm]["h_px_median"] / near
    kG["n_extrinsic_files"] = n_extr_files; kG["n_clips_with_extrinsic"] = len(EX)
    kG["PASS"] = bool(kG["max_boresight_angle_deg"] <= 10.0)
    kM = {arm: res[arm]["match_rate"] for arm in res}; kM_pass = {arm: v >= 0.80 for arm, v in kM.items()}

    def nm(arm, tag):
        h = res[arm]["h_px_median"]
        c = "SUBPATCH" if h < PATCH else ("SUBCELL" if h < CELL else "CELL")
        return f"CAM-{tag}-{c}"
    comp_p, comp_s = nm("EVAL-FAR", "FAR"), nm("EVAL-MID", "MID")
    withhold = not (kP["PASS"] and kL["PASS"] and kG["PASS"])
    prim = comp_p if kM_pass["EVAL-FAR"] else "CAM-FAR-UNMATCHED"
    sec = comp_s if kM_pass["EVAL-MID"] else "CAM-MID-UNMATCHED"
    out = {"card": "ADD168", "tier": "T0 (geometry read of the logged scene and the camera, no model)", "frame": "256x640 cylindrical, f_ref 305.5774907",
           "name_primary": None if withhold else prim, "name_secondary": None if withhold else sec, "computed_primary": comp_p, "computed_secondary": comp_s,
           "controls_withhold": withhold, "controls": {"kP": kP, "kL": kL, "kG": kG, "kM": {"rates": kM, "PASS": kM_pass}},
           "bins": res, "labels_sha256": src_sha, "agents_sha256": sha(AGENTS), "intrinsics_sha256": sha(INTR), "tool_sha256": sha(os.path.abspath(__file__))}
    json.dump(out, open(f"{a.out}/RESULT_ADD168.json", "w"), indent=1)
    json.dump(per_frame, open(f"{a.out}/PER_FRAME_ADD168.json", "w"))
    print(json.dumps({k: out[k] for k in ("name_primary", "name_secondary", "computed_primary", "computed_secondary", "controls_withhold")}, indent=1))
    for arm, v in res.items():
        print(arm, {k: v[k] for k in ("n_frames", "n_matched", "match_rate", "h_px_median", "h_px_median_ci", "frac_h_ge_16px", "area_frac_cell_median", "native_h_px_median", "resid_median_m")})
    print("kL", kL["PASS"], "kG", kG["PASS"], kG["max_boresight_angle_deg"], len(kG["clips_without_extrinsic"]), "kM", kM)
    try:
        import psutil
        print("peak_wset_MB", round(psutil.Process().memory_info().peak_wset / 2 ** 20, 1))
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
