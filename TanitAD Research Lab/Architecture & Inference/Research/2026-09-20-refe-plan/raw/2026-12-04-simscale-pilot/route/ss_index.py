#!/usr/bin/env python3
"""ss_index.py -- Level-2-format index of the SimScale pilot scenes.  CPU only, no torch.  Runs on the pod (nice -n 19, 1 core) or on a copy of the pkls.

INPUT   <meta_x>/<base log>-<16hex>-000.pkl      OpenScene pkls, 12 frames (index 3 = current, 4..11 = the pseudo-expert future), loaded ONLY through the restricted unpickler
        <img>/<16hex>-000/CAM_{F0,L0,R0,B0}.jpg   ORIGINAL jpg bytes of the current frame
        calib_table_564.json                      per-log rig (the table Level 2 / C1's `visual_ctx` consume)
        [--existing-index index_l2.csv]           folds of base logs already in the sealed Level-2 pool are INHERITED
        [--reserve reserve_sessions.json]         P7 session reserve -> `oos`
        [--orig-logs <dir of <base log>.pkl>]     the real OpenScene logs, only to recover the BASE (real) token by timestamp (frame 0 timestamp matches EXACTLY, MEASURED)
OUTPUT  <out>/ss_index.csv   Level-2 columns  token,log,split,file,sha256,src,fold,oos,frames  PLUS  scene_token,base_log,base_token,ts0_us,ts_cur_us,map,cmd,ego_*,calib_*,pkl
        <out>/ss_gt.npz      token[n], fut[n,8,3] = frames 4..11 ego pose (x,y,heading) in the CURRENT ego frame (the pseudo-expert), hist[n,3,3] = frames 0..2 likewise
        <out>/ss_index.json  the report (counts, exclusions by reason, calibration agreement)

HOW PER-SCENE CALIBRATION REPLACES THE PER-LOG TABLE
  Level 2 gets calib = CalibTable.get(pool.log[i]) -> [4,16] (fx fy cx cy k1 k2 p1 p2 k3 tx ty tz qw qx qy qz).  Here the same 16 numbers are rebuilt from the scene's OWN pkl: intrinsics `cam_intrinsic` (fx=K00, fy=K11, cx=K02, cy=K12),
  `distortion[:5]`, `sensor2lidar_translation` (lidar2ego is the identity, checked, so lidar == ego frame) and the quaternion of `sensor2lidar_rotation` ((w,x,y,z), the convention of model._quat_to_mat).
  MEASURED on the sample (see BUILD_ROUTE.md) the rebuilt rig EQUALS the base log's table row (intrinsics/distortion/translation bit-exact, rotation 0 deg) on every scene and every frame, so the index sets `log` = the BASE LOG
  and Level 2's per-log CalibTable (keyed by base log) already serves SimScale scenes unchanged.  `--strict-calib` makes a scene whose rig differs from the table row beyond tolerance an EXCLUSION (counted) instead of a silent
  re-use of the wrong rig; `ss_calib_scene.json` (same schema as calib_table: {"fields","logs":{<scene_token>:{cam:[16]}}}) is also written, for a CalibTable keyed by scene.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ss_common as S  # noqa: E402

TOL_INTR, TOL_TRANS, TOL_ROT_DEG = 1e-6, 1e-6, 1e-3
COLS_L2 = ["token", "log", "split", "file", "sha256", "src", "fold", "oos", "frames"]
COLS_X = ["yaw_rate_fd", "yaw_rate_canbus", "scene_token", "base_log", "base_token", "ts0_us", "ts_cur_us", "map", "cmd", "ego_x", "ego_y", "ego_yaw", "ego_vx", "ego_vy", "ego_ax", "ego_ay", "calib_intr_d", "calib_trans_d", "calib_rot_deg", "pkl"]


def to_ego_frame(frames, ref: int):
    """(x, y, heading) of `frames` in the ego frame of frame `ref` (x forward, y left).  Global poses from ego2global_translation / ego2global_rotation."""
    e0 = S.ego_status(frames[ref])
    c, s = math.cos(e0["yaw"]), math.sin(e0["yaw"])
    out = []
    for fr in frames:
        e = S.ego_status(fr)
        dx, dy = e["x"] - e0["x"], e["y"] - e0["y"]
        h = (e["yaw"] - e0["yaw"] + math.pi) % (2 * math.pi) - math.pi
        out.append((c * dx + s * dy, -s * dx + c * dy, h))
    return np.asarray(out, np.float64)


def load_orig_log(path):
    import io
    with open(path, "rb") as f:
        o = S.SafeUnpickler(io.BytesIO(f.read())).load()
    return [(int(x["timestamp"]), x["token"]) for x in o]


def base_token_of(scene_frames, orig_ts_tok):
    """The real log frame at (frame-0 timestamp) + 3 steps = the real counterpart of the synthetic current frame.  Frame 0 of a synthetic scene carries the real timestamp EXACTLY (MEASURED, dt = 0 on 14/14 HC40 scenes),
    the later frames carry it within ~1.3 ms, so the anchor is frame 0, and the current frame is the 3rd successor."""
    ts0 = int(scene_frames[0]["timestamp"])
    for j, (ts, _) in enumerate(orig_ts_tok):
        if ts == ts0:
            return orig_ts_tok[j + S.CUR][1] if j + S.CUR < len(orig_ts_tok) else None
    return None


def build(files, meta_x, img_root, table, *, existing_folds=None, reserve=(), orig_logs_dir=None, strict_calib=False, img_prefix=None, check_img=True, limit=None):
    """-> (rows, gt, scene_calib, report).  `img_prefix` rewrites the jpg root in the `frames` column (the path as the TRAINING machine sees it)."""
    rows, tok_gt, fut, hist, scene_calib = [], [], [], [], {}
    excl: dict = {}
    worst = {"calib_intr_d": 0.0, "calib_trans_d": 0.0, "calib_rot_deg": 0.0}
    orig_cache: dict = {}
    seen_tokens = set()
    for fi, fname in enumerate(sorted(files)):
        if limit and len(rows) >= limit:
            break
        base, hx = S.split_name(fname)
        why = None
        try:
            fr = S.load_scene(Path(meta_x) / fname)
        except Exception as e:  # noqa: BLE001
            excl.setdefault(f"unreadable pkl ({type(e).__name__})", []).append(fname)
            continue
        cur = fr[S.CUR]
        scene_token = cur["scene_token"]
        if scene_token != f"{hx}-000" or fr[0]["log_name"] != f"{base}-{hx}-000":
            why = "name != pkl scene/log token"
        elif base not in table:
            why = "base log not in calibration table"
        elif not S.lidar2ego_is_identity(cur):
            why = "lidar2ego is not the identity"
        elif cur["token"] in seen_tokens:
            why = "duplicate current-frame token"
        if why:
            excl.setdefault(why, []).append(fname)
            continue
        rig = S.scene_rig(cur)
        trow = np.asarray([table[base][c] for c in S.CAMS], np.float64)
        df = S.rig_diff(rig, trow)
        for k, nm in (("intr_max_abs", "calib_intr_d"), ("trans_max_abs_m", "calib_trans_d"), ("rot_max_deg", "calib_rot_deg")):
            worst[nm] = max(worst[nm], df[k])
        agree = df["intr_max_abs"] <= TOL_INTR and df["trans_max_abs_m"] <= TOL_TRANS and df["rot_max_deg"] <= TOL_ROT_DEG
        if not agree and strict_calib:
            excl.setdefault("scene rig differs from the base log's table row", []).append(fname)
            continue
        jp = []
        miss = False
        root = (img_prefix or str(img_root)).rstrip("/")
        for c in S.CAMS:
            if check_img and not (Path(img_root) / scene_token / f"{c}.jpg").is_file():
                miss = True
            jp.append(f"{root}/{scene_token}/{c}.jpg")
        if miss:
            excl.setdefault("a current-frame jpg is missing", []).append(fname)
            continue
        btok = None
        if orig_logs_dir:
            if base not in orig_cache:
                p = Path(orig_logs_dir) / f"{base}.pkl"
                orig_cache[base] = load_orig_log(p) if p.is_file() else None
            if orig_cache[base]:
                btok = base_token_of(fr, orig_cache[base])
        e = S.ego_status(cur)
        yaw_fd = S.yaw_rate_backward(fr)
        fold = (existing_folds or {}).get(base, -1)
        rows.append({"token": cur["token"], "log": base, "split": "train", "file": "", "sha256": "", "src": "simscale", "fold": fold, "oos": int(base in reserve), "frames": "|".join(jp),
                     "yaw_rate_fd": yaw_fd, "yaw_rate_canbus": float(np.asarray(cur["can_bus"], np.float64)[15]), "scene_token": scene_token, "base_log": base, "base_token": btok or "", "ts0_us": int(fr[0]["timestamp"]), "ts_cur_us": int(cur["timestamp"]), "map": cur["map_location"],
                     "cmd": "".join(str(int(v)) for v in cur["driving_command"]), "ego_x": e["x"], "ego_y": e["y"], "ego_yaw": e["yaw"], "ego_vx": e["vx"], "ego_vy": e["vy"], "ego_ax": e["ax"], "ego_ay": e["ay"],
                     "calib_intr_d": df["intr_max_abs"], "calib_trans_d": df["trans_max_abs_m"], "calib_rot_deg": df["rot_max_deg"], "pkl": fname})
        seen_tokens.add(cur["token"])
        P = to_ego_frame(fr, S.CUR)
        tok_gt.append(cur["token"])
        fut.append(P[S.CUR + 1:])
        hist.append(P[:S.CUR])
        scene_calib[scene_token] = {c: [float(v) for v in rig[i]] for i, c in enumerate(S.CAMS)}
    # folds for base logs not in the sealed pool: sorted-name index mod 5 over THOSE logs only (the sealed folds are never moved)
    new_logs = sorted({r["log"] for r in rows if r["fold"] < 0})
    nf = {lg: i % 5 for i, lg in enumerate(new_logs)}
    for r in rows:
        if r["fold"] < 0:
            r["fold"] = nf[r["log"]]
    gt = {"token": np.array(tok_gt), "fut": np.asarray(fut, np.float64), "hist": np.asarray(hist, np.float64)}
    rep = {"n_scenes": len(rows), "n_base_logs": len({r["log"] for r in rows}), "excluded": {k: len(v) for k, v in excl.items()}, "excluded_examples": {k: v[:3] for k, v in excl.items()},
           "calib_vs_table_worst": worst, "calib_tol": {"intr": TOL_INTR, "trans_m": TOL_TRANS, "rot_deg": TOL_ROT_DEG},
           "n_calib_disagree": int(sum(r["calib_intr_d"] > TOL_INTR or r["calib_trans_d"] > TOL_TRANS or r["calib_rot_deg"] > TOL_ROT_DEG for r in rows)),
           "folds_inherited_logs": len({r["log"] for r in rows if r["log"] in (existing_folds or {})}), "folds_new_logs": len(new_logs),
           "fold_tokens": {str(f): sum(r["fold"] == f for r in rows) for f in range(5)}, "oos_tokens": sum(r["oos"] for r in rows),
           "base_token_found": sum(bool(r["base_token"]) for r in rows), "cmd_counts": {c: sum(r["cmd"] == c for r in rows) for c in sorted({r["cmd"] for r in rows})}}
    return rows, gt, scene_calib, rep


def write_all(out, rows, gt, scene_calib, rep):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "ss_index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS_L2 + COLS_X, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    np.savez_compressed(out / "ss_gt.npz", **gt)
    json.dump({"fields": list(S.FIELDS), "native_wh": [1920, 1080], "source": "SimScale pkl cams (sensor2lidar, lidar2ego == identity)", "logs": scene_calib}, open(out / "ss_calib_scene.json", "w"))
    json.dump(rep, open(out / "ss_index.json", "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta-x", required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--calib-table", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--existing-index", default=None)
    ap.add_argument("--reserve", default=None)
    ap.add_argument("--orig-logs", default=None)
    ap.add_argument("--strict-calib", action="store_true")
    ap.add_argument("--img-prefix", default=None)
    ap.add_argument("--no-check-img", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    files = [p.name for p in Path(a.meta_x).glob("*.pkl")]
    table = S.load_calib_table(a.calib_table)
    folds = None
    if a.existing_index:
        folds = {}
        for r in csv.DictReader(open(a.existing_index, newline="", encoding="utf-8")):
            folds[r["log"]] = int(r["fold"])
    reserve = set()
    if a.reserve:
        reserve = {x["log"] for sess in json.load(open(a.reserve, encoding="utf-8"))["sessions"] for x in sess["logs"]}      # as build_index_l2.py:179
    rows, gt, sc, rep = build(files, a.meta_x, a.img, table, existing_folds=folds, reserve=reserve, orig_logs_dir=a.orig_logs, strict_calib=a.strict_calib,
                              img_prefix=a.img_prefix, check_img=not a.no_check_img, limit=a.limit or None)
    write_all(a.out, rows, gt, sc, rep)
    print(json.dumps({k: rep[k] for k in ("n_scenes", "n_base_logs", "excluded", "calib_vs_table_worst", "n_calib_disagree", "folds_inherited_logs", "folds_new_logs", "oos_tokens")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
