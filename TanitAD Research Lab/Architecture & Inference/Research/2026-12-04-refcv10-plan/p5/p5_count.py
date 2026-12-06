#!/usr/bin/env python3
"""P5 class counts on NAVSIM OpenScene logs (CPU, single process, read-only).

usage: p5_count.py SPLIT LOGDIR TOKENSRC OUT.json [MAXLOGS]
  SPLIT navtest | navtrain ; TOKENSRC = navtest_inputs.json.gz (navtest) or navtrain.yaml (navtrain)
Per class (7 OpenScene classes): objects over ALL frames of the logs; objects at t0 of eligible tokens;
tokens with >=1 object of the class in x in [0,30], |y|<=10 at t0 (box centre, t0 ego frame, ego-footprint centres dropped);
tokens where the GT ego future path (t0 + frames k=1..8 at 0.5 s) passes within 1 m of one:
  path_timematched_1m: dist(ego centre at frame k, box at frame k) <= 1 m for some k  (same clock as PDM)
  path_t0box_1m/2m:    dist(polyline origin->p1..p8, box at t0) <= 1 m / 2 m                (route-geometry reading)
"""
import gzip, json, math, os, pickle, re, sys, time
import numpy as np

KEYS = ("tokens_ahead_30x10", "tokens_path_timematched_1m", "tokens_path_t0box_1m", "tokens_path_t0box_2m")
CLASSES = ("vehicle", "pedestrian", "bicycle", "czone_sign", "barrier", "traffic_cone", "generic_object")
THREE = ("vehicle", "pedestrian", "bicycle")
STATIC = ("czone_sign", "barrier", "traffic_cone", "generic_object")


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


def load_tokens(split, src):
    if split == "navtest":
        j = json.load(gzip.open(src))
        per = {}
        for t, d in j["tokens"].items():
            per.setdefault(d["log_name"], {})[t] = d
        return per, {t: d for t, d in j["tokens"].items()}
    txt = open(src).read()
    i = txt.index("\ntokens:")
    toks = re.findall(r"^\s*-\s*'?([0-9a-f]{16})'?\s*$", txt[i:], re.M)
    logs = re.findall(r"^\s*-\s*'(20[0-9.\-_a-z0-9]+)'\s*$", txt[:i], re.M)
    return {"__tokens__": set(toks), "__logs__": set(logs)}, None


def main():
    split, logdir, src, out = sys.argv[1:5]
    maxlogs = int(sys.argv[5]) if len(sys.argv) > 5 else None
    per, tokinfo = load_tokens(split, src)
    files = sorted(f for f in os.listdir(logdir) if f.endswith(".pkl"))
    now = time.time()
    if split == "navtrain":
        files = [f for f in files if f[:-4] in per["__logs__"]]
        # complete files only: mtime older than 300 s and size stable over 2 s
        ok = []
        for f in files:
            p = os.path.join(logdir, f)
            s1 = os.path.getsize(p)
            if now - os.path.getmtime(p) > 300:
                ok.append((f, s1))
        files = [f for f, _ in ok]
        n_complete_listed = len(files)
        if maxlogs and len(files) > maxlogs:
            idx = np.linspace(0, len(files) - 1, maxlogs).round().astype(int)
            files = [files[i] for i in sorted(set(idx.tolist()))]
    else:
        n_complete_listed = len(files)
    R = {c: dict(objects_all_frames=0, objects_t0=0, objects_ahead_30x10=0, tokens_ahead_30x10=0, tokens_path_timematched_1m=0, tokens_path_t0box_1m=0, tokens_path_t0box_2m=0) for c in CLASSES}
    U = {k: dict(tokens_ahead_30x10=0, tokens_path_timematched_1m=0, tokens_path_t0box_1m=0, tokens_path_t0box_2m=0) for k in ("any_3_current", "any_static4", "any_7", "static4_only_no3")}
    n_tok = 0
    n_skip = 0
    unknown = {}
    logs_done = []
    ctl_max = 0.0
    ctl_n = 0
    for f in files:
        name = f[:-4]
        try:
            fr = pickle.load(open(os.path.join(logdir, f), "rb"))
        except Exception as e:
            n_skip += 1
            print("SKIP unreadable", f, repr(e)[:80], flush=True)
            continue
        logs_done.append(name)
        for x in fr:
            for nm in x["anns"]["gt_names"]:
                nm = str(nm)
                if nm in R:
                    R[nm]["objects_all_frames"] += 1
                else:
                    unknown[nm] = unknown.get(nm, 0) + 1
        tokmap = {x["token"]: i for i, x in enumerate(fr)}
        want = per.get(name, {}) if split == "navtest" else [t for t in per["__tokens__"] if t in tokmap]
        poses = [(float(x["ego2global_translation"][0]), float(x["ego2global_translation"][1]), yaw_of(x["ego2global_rotation"])) for x in fr]
        for t in want:
            i = tokmap.get(t)
            if i is None or i + 8 >= len(fr):
                n_skip += 1
                continue
            n_tok += 1
            p0 = poses[i]
            pk = np.array([rel(poses[i + k], p0)[:2] for k in range(1, 9)])
            if split == "navtest":
                hf = np.array(tokinfo[t]["human_future_poses"])[:, :2]
                ctl_max = max(ctl_max, float(np.abs(hf - pk).max()))
                ctl_n += 1
            P = np.vstack([[0.0, 0.0], pk])
            samp = poly_samples(P)
            an0 = fr[i]["anns"]
            b0 = boxes_to_t0(an0["gt_boxes"], p0, p0)
            n0 = [str(s) for s in an0["gt_names"]]
            # future boxes in t0 frame
            fb = [boxes_to_t0(fr[i + k]["anns"]["gt_boxes"], poses[i + k], p0) for k in range(1, 9)]
            fn = [[str(s) for s in fr[i + k]["anns"]["gt_names"]] for k in range(1, 9)]
            fbr = [np.asarray(fr[i + k]["anns"]["gt_boxes"], np.float64).reshape(-1, 7) for k in range(1, 9)]
            hit = {c: [False, False, False, False] for c in CLASSES}
            for j, nm in enumerate(n0):
                if nm not in R:
                    continue
                cx, cy = float(b0[j, 0]), float(b0[j, 1])
                if not np.isfinite(b0[j]).all() or is_ego_fp(cx, cy):
                    continue
                R[nm]["objects_t0"] += 1
                if 0 <= cx <= 30 and abs(cy) <= 10:
                    hit[nm][0] = True
                    R[nm]["objects_ahead_30x10"] += 1
                if not hit[nm][2]:
                    dmin = float(pt_box_dist(samp, b0[j]).min())
                    if dmin <= 2.0:
                        hit[nm][3] = True
                    if dmin <= 1.0:
                        hit[nm][2] = True
            for k in range(8):
                for j, nm in enumerate(fn[k]):
                    if nm not in R or hit[nm][1]:
                        continue
                    if not np.isfinite(fb[k][j]).all() or is_ego_fp(fbr[k][j, 0], fbr[k][j, 1]):
                        continue
                    if float(pt_box_dist(pk[k:k + 1], fb[k][j])[0]) <= 1.0:
                        hit[nm][1] = True
            for c in CLASSES:
                for q, key in enumerate(KEYS):
                    R[c][key] += int(hit[c][q])
            for q, key in enumerate(KEYS):
                a3 = any(hit[c][q] for c in THREE)
                a4 = any(hit[c][q] for c in STATIC)
                U["any_3_current"][key] += int(a3)
                U["any_static4"][key] += int(a4)
                U["any_7"][key] += int(a3 or a4)
                U["static4_only_no3"][key] += int(a4 and not a3)
        del fr
        print("done", name, n_tok, flush=True)
    res = dict(split=split, logdir=logdir, tokensrc=src, n_logs_complete_listed=n_complete_listed, n_logs_used=len(logs_done),
               logs_used=logs_done, n_tokens_eligible=n_tok, n_skipped_tokens_or_logs=n_skip, per_class=R, union=U,
               unknown_class_names=unknown, control_future_pose_maxabs_vs_human_future_poses=(ctl_max if ctl_n else None), control_n=ctl_n,
               definition="see script docstring; box centre in t0 ego frame; x forward; ego footprint centres dropped (join_label_hygiene.is_ego_footprint: x in (-1,4), |y|<1)")
    json.dump(res, open(out, "w"), indent=1)
    print("WROTE", out)


main()
