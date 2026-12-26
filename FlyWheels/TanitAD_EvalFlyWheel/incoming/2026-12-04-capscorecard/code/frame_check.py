#!/usr/bin/env python3
"""frame_check -- POD-SIDE proof of the NAVSIM ego frame used by famext / cap_label (famext README gap 1).

For a fixed sample of navtest tokens it checks, with the REAL nuplan / navsim classes:
  F1  the cache ego_state.rear_axle equals the OpenScene log pose of the current frame (ego2global) and the export's human_future_poses are the LOG's future poses
      expressed in the cache rear-axle frame (max abs error reported; bar < 0.05 m);
  F2  the metric cache ``trajectory`` is NOT the human future (max abs error to the export reported) -- it is a different, faster path (consistent with the PDM-Closed
      reference trajectory NAVSIM uses to normalise EP; ESTIMATED, not proven here);
  F3  the cache agent centres (mean of the first 4 footprint corners) equal the log annotation box centres at t = 0 .. 2 s (error reported; bar < 0.1 m).
    python frame_check.py --inputs I --cache-dir C --logs-root L --every 400 --out frame_check.json
"""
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

import numpy as np


class U(pickle.Unpickler):
    def find_class(self, m, n):
        if n in ("WindowsPath", "PosixPath"):
            return pathlib.PurePosixPath
        return super().find_class(m, n)


def rel(o, p):
    c, s = np.cos(o[2]), np.sin(o[2])
    dx, dy = p[0] - o[0], p[1] - o[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, p[2] - o[2]])


def yaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--logs-root", required=True)
    ap.add_argument("--every", type=int, default=400)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    exp = json.load(gzip.open(a.inputs, "rt", encoding="utf-8"))["tokens"]
    fs = sorted(glob.glob(os.path.join(a.cache_dir, "*", "*", "*", "metric_cache.pkl")))[:: a.every]
    logs, f1, f2, f3, rows = {}, [], [], [], []
    for f in fs:
        tok, lg = f.split("/")[-2], f.split("/")[-4]
        if tok not in exp:
            continue
        if lg not in logs:
            logs.clear()
            logs[lg] = pickle.load(open(os.path.join(a.logs_root, lg + ".pkl"), "rb"))
        sc = logs[lg]
        i = [j for j, x in enumerate(sc) if x["token"] == tok][0]
        mc = U(io.BytesIO(lzma.decompress(open(f, "rb").read()))).load()
        ra = mc.ego_state.rear_axle
        ego = (ra.x, ra.y, ra.heading)
        hf = np.asarray(exp[tok]["human_future_poses"], float)
        cur = sc[i]
        G = [(sc[i + k]["ego2global_translation"][0], sc[i + k]["ego2global_translation"][1], yaw(sc[i + k]["ego2global_rotation"])) for k in range(1, 9) if i + k < len(sc)]
        e1 = float(np.abs(np.array([rel(ego, p) for p in G])[:, :2] - hf[: len(G), :2]).max()) if len(G) == 8 else float("nan")
        f1.append(e1)
        st = mc.trajectory.get_sampled_trajectory()
        P = [(s.rear_axle.x, s.rear_axle.y, s.rear_axle.heading) for s in st]
        tr = np.array([rel(ego, P[5 * (k + 1)]) for k in range(8)])
        e2 = float(np.abs(tr[:, :2] - hf[:, :2]).max())
        f2.append(e2)
        om, errs = mc.observation._occupancy_maps, []
        for k in range(0, 5):
            if i + k >= len(sc):
                break
            fr = sc[i + k]
            yw = yaw(fr["ego2global_rotation"])
            g = fr["ego2global_translation"]
            gt = {}
            for bx, tt in zip(fr["anns"]["gt_boxes"], fr["anns"]["track_tokens"]):
                c, s = np.cos(yw), np.sin(yw)
                gt[tt] = (g[0] + c * bx[0] - s * bx[1], g[1] + s * bx[0] + c * bx[1])
            m = om[5 * k]
            for tk, ge in zip(m._tokens, m._geometries):
                if tk in gt:
                    errs.append(float(np.hypot(*(np.array(ge.exterior.coords)[:4].mean(0) - np.array(gt[tk])))))
        f3.extend(errs)
        rows.append({"token": tok, "F1_human_future_vs_cache_frame_max_abs_m": e1, "F2_cache_trajectory_vs_human_future_max_abs_m": e2, "F3_n_agent_pairs": len(errs),
                     "F3_max_agent_centre_err_m": max(errs) if errs else None})
    # F4: famext lead agents on a straight human path move FORWARD (or stand still), never backwards (the oncoming-agent sanity of famext README gap 1)
    sys.path.insert(0, os.environ.get("FAMEXT_DIR", os.path.dirname(os.path.abspath(__file__))))
    import famext as FX
    FX.load_taniteval(os.environ.get("TANITEVAL_ROOT") or "/workspace/r8ns/code/tree/taniteval")
    fw = st_ = bk = 0
    fs4 = sorted(glob.glob(os.path.join(a.cache_dir, "*", "*", "*", "metric_cache.pkl")))[:: max(1, a.every // 10)]
    for f in fs4:
        tok = f.split("/")[-2]
        if tok not in exp:
            continue
        hum = np.asarray(exp[tok]["human_future_poses"], float)
        if abs(hum[-1, 2]) > 0.17:
            continue
        tracks = FX.scene_tracks_ego(FX.load_scene(f))
        sel = FX.select_lead(hum[:, :2], tracks)
        if sel["mode"] != "t0":
            continue
        c9 = FX._grid(tracks)[sel["idx"]]
        dx = float(c9[-1, 0] - c9[0, 0])
        if dx > 0.5:
            fw += 1
        elif dx < -0.5:
            bk += 1
        else:
            st_ += 1
    f1a, f3a = np.array([x for x in f1 if np.isfinite(x)]), np.array(f3)
    res = {"n_tokens": len(rows), "F1_max_abs_m": float(f1a.max()), "F1_pass_lt_0.05": bool(f1a.max() < 0.05),
           "F2_cache_trajectory_vs_human_future_max_abs_m_min_over_tokens": float(np.min(f2)), "F2_median": float(np.median(f2)), "F2_is_not_human_future": bool(np.median(f2) > 0.5),
           "F3_n_pairs": int(f3a.size), "F3_median_m": float(np.median(f3a)), "F3_p95_m": float(np.percentile(f3a, 95)), "F3_max_m": float(f3a.max()), "F3_pass_lt_0.1": bool(f3a.max() < 0.1),
           "F4_straight_human_lead_at_t0": {"forward_gt_0.5m": fw, "stationary_le_0.5m": st_, "backward_lt_-0.5m": bk}, "rows": rows}
    json.dump(res, open(a.out, "w"), indent=1)
    print("ZZFRAME", {k: v for k, v in res.items() if k != "rows"})


if __name__ == "__main__":
    sys.exit(main())
