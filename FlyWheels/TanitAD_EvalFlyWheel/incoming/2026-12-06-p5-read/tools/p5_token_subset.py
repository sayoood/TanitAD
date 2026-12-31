#!/usr/bin/env python3
"""P5 READ token subset: navtest tokens whose GT ego path passes within 2 m / 1 m of a STATIC object.

COPY of p5_count.py (Architecture & Inference/Research/2026-12-04-refcv10-plan/p5/p5_count.py, same
geometry, same class sets, same ego-footprint drop) extended to EMIT THE TOKEN LIST. Definition
(identical to the audit's `any_static4` x `tokens_path_t0box_2m` / `tokens_path_t0box_1m` cells):
  token t is IN the corridor set iff, for some static class in (czone_sign, barrier, traffic_cone,
  generic_object), some object at t0 (box centre not in the ego footprint x in (-1,4), |y|<1, t0 ego frame)
  has oriented-box distance <= 2.0 m (resp. 1.0 m) to the polyline origin -> GT ego poses of frames k=1..8
  (0.5 s each), sampled every 0.25 m.   [flags: see CORRIDOR_DEF below; code: the `dmin` block in scan_log]

usage: p5_token_subset.py LOGDIR TOKENSRC(navtest_inputs.json.gz) OUT.json [MAXLOGS]
Writes tokens (NAVSIM navtest tokens only; no PhysicalAI ids), per-token log_name (the cluster unit), count, sha256.
"""
import gzip, hashlib, json, math, os, pickle, sys
import numpy as np


def yaw_of(q):
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rel(p, p0):
    dx, dy = p[0] - p0[0], p[1] - p0[1]
    c, s = math.cos(p0[2]), math.sin(p0[2])
    return (c * dx + s * dy, -s * dx + c * dy, p[2] - p0[2])


def boxes_to_t0(b, pose_f, pose0):
    b = np.asarray(b, np.float64).reshape(-1, 7)
    if len(b) == 0:
        return np.zeros((0, 5))
    rx, ry, rh = rel(pose_f, pose0)
    c, s = math.cos(rh), math.sin(rh)
    return np.stack([c * b[:, 0] - s * b[:, 1] + rx, s * b[:, 0] + c * b[:, 1] + ry, b[:, 6] + rh, b[:, 3], b[:, 4]], 1)


def pt_box_dist(pts, box):
    """pts [n,2]; box (x,y,yaw,l,w) -> distance of each point to the oriented rectangle (0 inside)."""
    x, y, yaw, l, w = box
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = pts[:, 0] - x, pts[:, 1] - y
    u, v = c * dx + s * dy, -s * dx + c * dy
    return np.hypot(np.maximum(np.abs(u) - l / 2, 0.0), np.maximum(np.abs(v) - w / 2, 0.0))


def poly_samples(P, step=0.25):
    out = [P[0:1]]
    for a, b in zip(P[:-1], P[1:]):
        d = float(np.hypot(*(b - a)))
        n = max(int(math.ceil(d / step)), 1)
        t = (np.arange(1, n + 1) / n)[:, None]
        out.append(a + (b - a) * t)
    return np.concatenate(out, 0)


def is_ego_fp(cx, cy):
    return (cx > -1.0) & (cx < 4.0) & (np.abs(cy) < 1.0)



CLASSES = ("vehicle", "pedestrian", "bicycle", "czone_sign", "barrier", "traffic_cone", "generic_object")
STATIC = ("czone_sign", "barrier", "traffic_cone", "generic_object")
CORRIDOR_DEF = {"classes": list(STATIC), "polyline": "origin + GT ego poses frames k=1..8 (0.5 s), sampled 0.25 m",
                "box": "object oriented box at t0 in the t0 ego frame", "ego_footprint_dropped": "x in (-1,4), |y|<1",
                "audit_cell": "p5_count.py any_static4 / tokens_path_t0box_2m (=341) and _1m (=2)"}


def load_navtest(src):
    j = json.load(gzip.open(src))
    per = {}
    for t, d in j["tokens"].items():
        per.setdefault(d["log_name"], {})[t] = d
    return per


def sha_of(tokens):
    return hashlib.sha256(chr(10).join(sorted(tokens)).encode()).hexdigest()


def static_min_dist(an0, p0, samp):
    """min over static objects at t0 (footprint dropped) of box-to-path-polyline distance; inf if none."""
    b0 = boxes_to_t0(an0["gt_boxes"], p0, p0)
    best = float("inf")
    for j, nm in enumerate(str(s) for s in an0["gt_names"]):
        if nm not in STATIC:
            continue
        cx, cy = float(b0[j, 0]), float(b0[j, 1])
        if not np.isfinite(b0[j]).all() or is_ego_fp(cx, cy):
            continue
        best = min(best, float(pt_box_dist(samp, b0[j]).min()))
    return best


def scan_log(fr, want):
    """fr: list of frames (OpenScene pickle); want: iterable of tokens. -> (d2, d1, n_eligible, n_skipped)"""
    tokmap = {x["token"]: i for i, x in enumerate(fr)}
    poses = [(float(x["ego2global_translation"][0]), float(x["ego2global_translation"][1]), yaw_of(x["ego2global_rotation"])) for x in fr]
    d2, d1, n_el, n_sk = [], [], 0, 0
    for t in want:
        i = tokmap.get(t)
        if i is None or i + 8 >= len(fr):
            n_sk += 1
            continue
        n_el += 1
        p0 = poses[i]
        pk = np.array([rel(poses[i + k], p0)[:2] for k in range(1, 9)])
        samp = poly_samples(np.vstack([[0.0, 0.0], pk]))
        dmin = static_min_dist(fr[i]["anns"], p0, samp)
        if dmin <= 2.0:
            d2.append(t)
        if dmin <= 1.0:
            d1.append(t)
    return d2, d1, n_el, n_sk


def main():
    logdir, src, out = sys.argv[1:4]
    maxlogs = int(sys.argv[4]) if len(sys.argv) > 4 else None
    per = load_navtest(src)
    files = sorted(f for f in os.listdir(logdir) if f.endswith(".pkl"))
    if maxlogs:
        files = files[:maxlogs]
    T2, T1, log_of, n_tok, n_skip = [], [], {}, 0, 0
    for f in files:
        name = f[:-4]
        fr = pickle.load(open(os.path.join(logdir, f), "rb"))
        d2, d1, n_el, n_sk = scan_log(fr, per.get(name, {}).keys())
        n_tok += n_el; n_skip += n_sk
        T2 += d2; T1 += d1
        for t in d2:
            log_of[t] = name
        del fr
        print("done", name, n_tok, flush=True)
    T2, T1 = sorted(T2), sorted(T1)
    logs2 = sorted(set(log_of[t] for t in T2))
    res = dict(split="navtest", tokensrc=os.path.basename(src), n_logs_read=len(files), n_tokens_eligible=n_tok, n_skipped=n_skip,
               corridor_2m=dict(count=len(T2), sha256=sha_of(T2), n_logs=len(logs2), tokens=T2, log_name={t: log_of[t] for t in T2}),
               corridor_1m=dict(count=len(T1), sha256=sha_of(T1), tokens=T1),
               one_m_subset_of_two_m=set(T1) <= set(T2), definition=CORRIDOR_DEF,
               definition_code="p5_token_subset.py: static_min_dist() + scan_log() (dmin <= 2.0 / <= 1.0)")
    json.dump(res, open(out, "w"), indent=1)
    print("WROTE", out, "2m", len(T2), "1m", len(T1), "sha2m", sha_of(T2))


if __name__ == "__main__":
    main()
