#!/usr/bin/env python3
"""ss_dump.py -- C1 forward on SimScale scenes -> Level 2's per-token arrays (token, props [n,64,20,3], props8 [n,64,8,3], logits [n,64,6], pick [n], s [n,64,256] optional, ego, cmd).  NOT RUN ON GPU BY ITS AUTHOR.

THE CERTIFIED PATH (nothing new is invented; every line below is a call into Level 2 / REFe code):
  load      l2_common.load_c1(ckpt, ckpt_sha256)                  sha256 pinned, config_for_checkpoint, load_for_inference, frozen (as vdt_train.load_trunk)
  numerics  l2_common.apply_tf32("on")  +  fp32 trunk, fp32 scorer   = CTRL-REPRO setting (b), batch 4: PASS on the dev box (GOALS_AND_CLAIMS H-REFE-LEVEL2-1, 2026-12-03 12:40Z) and on the pod
            (/workspace/refe/run/ctrl_repro_pod.json: agreement 1.0000, median max|dlogit| 1.97e-3).  bf16 autocast is NOT used (setting (a) FAILED: the autocast-poisoned pos3d cache story).
            l2_common.clear_model_caches(model) before the first forward (AMENDMENT 3).
  frames    l2_common.FrameLoader   (cv2.imread -> cv2.resize((W,H)) -> BGR->RGB -> /255), the same reader the labels' cached input went through
  calib     [4,16] per scene: l2_common.CalibTable on the BASE LOG (== the scene's own rig, bit-exact, see ss_index.py) or, with --calib-scene, the scene-keyed ss_calib_scene.json
  forward   REFe.forward(img, ego, goal, calib=calib) -> (traj [B,64,20,3], score [B,64,6])   (what planner.infer calls, model.py:722-772)
  ego       [vx, vy, ax, ay, YAW_SCALE*yaw_rate, 0, hypot(vx,vy)]  -- MEASURED identical to the banked hc40_dump `ego` for slots 0-3,5,6 (OpenScene ego_dynamic_state IS vx,vy,ax,ay); slot 4 is the yaw shim (ego_yaw.py:
            ego[4] = 10.0 * angular_rate_z).  For a SYNTHETIC scene angular_rate_z = the BACKWARD heading difference of the scene's own poses (ss_common.yaw_rate_backward; can_bus[15] does not follow synthetic poses).
  goal      NAVSIM driving_command one-hot (LEFT, STRAIGHT, RIGHT, UNKNOWN) -> nav_command.onehot(from_driving_command(.)); C1 is nav_mode='command' (refused otherwise)
  pick      D.select(logits) = argmax of agg32 (float32), the rule Pool CTRL-S re-checks on the written file
  props8    to_navsim(repair_last_heading(props[k])) for k in 0..63  (planner.executed + refe_navtest_seam.to_navsim, copied below and PROVEN against 300 banked x150 (props, props8) pairs in the unit test)
  identity  every batch: score_trajectories(props, the forward's OWN scoring context)  == the forward's logits (a tap on scene_proj, no extra trunk cost); every --cert-every-th batch ALSO the certified
            trunk_visual_ctx + score_trajectories recomputation, judged by CTRL-REPRO's bars (agreement >= 99 %, median max|dlogit| <= 0.01).  A failing check STOPS the run (rc 3).

    python ss_dump.py --index <ss_index.csv> --ckpt <model_final.pt> --ckpt-sha256 <f09949e2...> --calib-table <calib_table_564.json> --out-dir <dir> --device cuda --batch 4 --tf32 on \\
        [--shard 0/1] [--limit N] [--part-size 200] [--cert-every 25] [--threads 2] [--no-s]
Resumable per part (`part_00000.npz` = `--part-size` scenes in index order); an existing part is skipped.  Writes ONLY under --out-dir.
Needs PYTHONPATH with l2_common.py + safehead_data.py + model.py + ckpt_io.py (dev box: level2/build + level2/build/_parent/refe ; pod: /workspace/refe/code).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

YAW_SCALE = 10.0                        # ego_yaw_table.YAW_SCALE (ego_yaw_table.py:52); also in C1's checkpoint meta (`ego_yaw_scale`), checked at run time
SRC_DT, NAVSIM_DT, NAVSIM_N = 0.2, 0.5, 8       # refe_navtest_seam.py:40-41 (REFe's pose grid, NAVSIM v1 TrajectorySampling)
COMMANDS = ("LEFT", "STRAIGHT", "RIGHT", "UNKNOWN")
BAR_AGREE, BAR_MED = 0.99, 0.01         # CTRL-REPRO's bars (l2_repro.py)


# ------------------------------------------------------------------------------------------------ pure helpers (no torch)
def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def to_navsim(poses20: np.ndarray, dt: float = SRC_DT) -> np.ndarray:
    """COPY of refe_navtest_seam.to_navsim: [20,3] at t = dt..20dt -> [8,3] at 0.5..4.0 s, linear in x, y and in the WRAPPED heading difference."""
    p = np.asarray(poses20, dtype=np.float64)
    t_src = dt * np.arange(1, p.shape[0] + 1)
    out = np.zeros((NAVSIM_N, 3), dtype=np.float64)
    for k in range(NAVSIM_N):
        t = NAVSIM_DT * (k + 1)
        j = int(np.searchsorted(t_src, t - 1e-9))
        if j < p.shape[0] and abs(t_src[j] - t) < 1e-9:
            out[k] = p[j]
            continue
        if j == 0 or j >= p.shape[0]:
            raise ValueError(f"t={t} outside the source grid ({t_src[0]}..{t_src[-1]})")
        w = (t - t_src[j - 1]) / (t_src[j] - t_src[j - 1])
        out[k, :2] = (1 - w) * p[j - 1, :2] + w * p[j, :2]
        out[k, 2] = wrap(p[j - 1, 2] + w * wrap(p[j, 2] - p[j - 1, 2]))
    return out


def repair_last_heading(traj):
    """COPY of planner.repair_last_heading (SPEC_NAVTEST Amendment 7, ADOPTED): the last pose takes the previous pose's heading."""
    out = np.array(traj, copy=True)
    out[..., -1, 2] = out[..., -2, 2]
    return out


def props8_of(props20: np.ndarray) -> np.ndarray:
    """[64,20,3] -> [64,8,3] float32, exactly the x150 dump's `props8` (sh_dump.py: to_navsim(planner.executed(traj, j)) per proposal, cast float32)."""
    return np.stack([to_navsim(repair_last_heading(props20[j])) for j in range(len(props20))]).astype(np.float32)


def onehot_command(cmd4) -> np.ndarray:
    """nav_command.from_driving_command + onehot (copied; all-zero -> UNKNOWN)."""
    v = [float(x) for x in cmd4]
    idx = 3 if (len(v) != 4 or max(v) <= 0) else max(range(4), key=lambda i: v[i])
    o = np.zeros(4, np.float32)
    o[idx] = 1.0
    return o


def ego_vec(row: dict, yaw_source: str = "fd", yaw_scale: float = YAW_SCALE) -> np.ndarray:
    """[7] float32 = (vx, vy, ax, ay, yaw_scale*yaw_rate, 0, hypot(vx, vy)); `row` = one ss_index.csv row."""
    vx, vy, ax, ay = (float(row[k]) for k in ("ego_vx", "ego_vy", "ego_ax", "ego_ay"))
    yaw = float(row["yaw_rate_fd" if yaw_source == "fd" else "yaw_rate_canbus"])
    return np.asarray([vx, vy, ax, ay, yaw_scale * yaw, 0.0, math.hypot(vx, vy)], np.float32)


def cmd_of_row(row: dict) -> np.ndarray:
    return np.asarray([int(c) for c in row["cmd"]], np.float32)


# ------------------------------------------------------------------------------------------------ the dumper (torch)
def run(a) -> int:
    import l2_common as C
    import torch
    D = C.D
    torch.set_num_threads(int(a.threads))
    tf32 = C.apply_tf32(a.tf32)
    rows = list(csv.DictReader(open(a.index, newline="", encoding="utf-8")))
    rows.sort(key=lambda r: (r["log"], r["token"]))
    si, sn = (int(x) for x in a.shard.split("/"))
    rows = rows[si::sn]
    if a.limit:
        rows = rows[:a.limit]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, meta = C.load_c1(a.ckpt, a.ckpt_sha256, a.device)
    cfg = model.cfg
    if getattr(cfg, "nav_mode", "goal") != "command":
        print("REFUSED: C1 must be nav_mode='command'")
        return 2
    if not meta.get("per_sample_calib", False):
        print("REFUSED: C1 declares no per_sample_calib")
        return 2
    if meta.get("ego_yaw") and float(meta.get("ego_yaw_scale", YAW_SCALE)) != YAW_SCALE:
        print(f"REFUSED: checkpoint ego_yaw_scale {meta.get('ego_yaw_scale')} != {YAW_SCALE}")
        return 2
    dev = torch.device(a.device)
    calib = C.CalibTable(a.calib_scene if a.calib_scene else a.calib_table)
    calib_key = (lambda r: r["scene_token"]) if a.calib_scene else (lambda r: r["log"])
    fl = C.FrameLoader(cfg.img_h, cfg.img_w)
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(max_workers=max(1, int(a.io_threads)))
    cap: dict = {}
    model.scene_proj.register_forward_hook(lambda m, i, o: cap.setdefault("sp", []).append(o.detach()))      # tap only: the 2nd call is the scoring context (model.py:757-758)
    sha_trunk0 = C.state_sha256(model) if a.state_sha else None
    C.clear_model_caches(model)
    report = {"tool": "ss_dump/1", "ckpt": a.ckpt, "ckpt_sha256": a.ckpt_sha256, "tf32_applied": tf32, "device": a.device, "batch": a.batch, "shard": a.shard, "n_rows": len(rows),
              "yaw_source": a.yaw_source, "calib": "scene" if a.calib_scene else "table(base log)", "parts": [], "identity": {"fwd_vs_rescore_max": 0.0, "cert_checks": []}}
    t_start = time.time()
    n_done = 0
    for p0 in range(0, len(rows), a.part_size):
        pf = out / f"part_{p0 // a.part_size:05d}.npz"
        part = rows[p0:p0 + a.part_size]
        if pf.is_file():
            print(f"skip {pf.name} (exists)", flush=True)
            continue
        rec = {k: [] for k in ("token", "props", "props8", "logits", "pick", "s", "ego", "cmd")}
        t_part = time.time()
        for b0 in range(0, len(part), a.batch):
            br = part[b0:b0 + a.batch]
            imgs = list(ex.map(lambda r: fl.load(r["frames"].split("|")), br))
            img = torch.from_numpy(np.stack(imgs, 0)).to(dev)
            ego = torch.from_numpy(np.stack([ego_vec(r, a.yaw_source) for r in br])).to(dev)
            goal = torch.from_numpy(np.stack([onehot_command(cmd_of_row(r)) for r in br])).to(dev)
            cal = torch.from_numpy(np.stack([calib.get(calib_key(r)) for r in br], 0)).to(dev)
            cap.clear()
            with torch.no_grad():
                traj, score = model(img, ego, goal, calib=cal)                                  # fp32, no autocast: setting (b)
                sctx = cap["sp"][1]
                score2 = model.score_trajectories(traj, sctx)                                    # the scoring decoder on the forward's own context
            d = float((score.float() - score2.float()).abs().max())
            report["identity"]["fwd_vs_rescore_max"] = max(report["identity"]["fwd_vs_rescore_max"], d)
            if d > 1e-4:
                print(f"FAILED identity: forward logits != score_trajectories(props, ctx), max|d| {d}")
                return 3
            if a.cert_every and (n_done // a.batch) % a.cert_every == 0:
                C.clear_model_caches(model)                                                      # AMENDMENT 3: the certified recomputation starts from empty caches
                with torch.no_grad():
                    ctx = C.trunk_visual_ctx(model, img, cal).float()
                    z = model.score_trajectories(traj.float(), ctx).float().cpu().numpy()
                zc = score.float().cpu().numpy()
                agree = float((D.select(z) == D.select(zc)).mean())
                med = float(np.median(np.abs(z - zc).max(axis=(1, 2))))
                ok = agree >= BAR_AGREE and med <= BAR_MED
                report["identity"]["cert_checks"].append({"at": n_done, "agree": agree, "median_max_abs": med, "pass": bool(ok)})
                if not ok:
                    print(f"FAILED certified-path identity at scene {n_done}: agree {agree} median {med}")
                    return 3
            tr = traj.float().cpu().numpy().astype(np.float32)
            lg = score.float().cpu().numpy().astype(np.float32)
            if not (np.isfinite(tr).all() and np.isfinite(lg).all()):
                print("FAILED: non-finite proposals or logits")
                return 3
            for j, r in enumerate(br):
                rec["token"].append(r["token"])
                rec["props"].append(tr[j])
                rec["props8"].append(props8_of(tr[j]))
                rec["logits"].append(lg[j])
                rec["pick"].append(int(D.select(lg[j][None])[0]))
                rec["ego"].append(ego[j].float().cpu().numpy())
                rec["cmd"].append(cmd_of_row(r))
            if not a.no_s:
                # s = the post-decoder scorer features = input of score_head; recomputed from the same ctx (no hook on the head so the certified call above stays untouched)
                with torch.no_grad():
                    s = model.score_q_mlp(traj.flatten(2))
                    for blk in model.score_dec:
                        s = blk(s, sctx)
                for j in range(len(br)):
                    rec["s"].append(s[j].float().cpu().numpy().astype(np.float32))
            n_done += len(br)
            if (n_done // a.batch) % 10 == 0:
                print(f"  {n_done}/{len(rows)}  {time.time() - t_start:.0f}s  ({(time.time() - t_start) / n_done:.2f} s/scene)", flush=True)
        arrs = {k: np.stack(v) if k not in ("token", "pick") else np.array(v) for k, v in rec.items() if v}
        arrs["pick"] = arrs["pick"].astype(np.int64)
        arrs["meta"] = np.array(json.dumps({"ckpt_sha256": a.ckpt_sha256, "tf32": tf32, "precision": "trunk fp32 / scorer fp32", "batch": a.batch, "yaw_source": a.yaw_source, "tool": "ss_dump/1"}, sort_keys=True))
        tmp = pf.with_suffix(".tmp.npz")
        np.savez(tmp, **arrs)
        tmp.replace(pf)
        report["parts"].append({"part": pf.name, "n": len(part), "seconds": round(time.time() - t_part, 1)})
        print(f"ZZSSDUMP {pf.name} {len(part)} scenes {time.time() - t_part:.0f}s", flush=True)
    if a.state_sha:
        report["trunk_unchanged"] = bool(sha_trunk0 == C.state_sha256(model))
    report["seconds_total"] = round(time.time() - t_start, 1)
    report["s_per_scene"] = round((time.time() - t_start) / max(1, n_done), 3)
    (out / f"dump_report_{si}of{sn}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("ZZSSDUMP_DONE", json.dumps({k: report[k] for k in ("n_rows", "s_per_scene", "seconds_total")}), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("--index", "--ckpt", "--ckpt-sha256", "--out-dir", "--device"):
        ap.add_argument(f, required=True)
    ap.add_argument("--calib-table", default=None)
    ap.add_argument("--calib-scene", default=None)
    ap.add_argument("--tf32", default="on", choices=("on", "off"))
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--part-size", type=int, default=200)
    ap.add_argument("--cert-every", type=int, default=25)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--io-threads", type=int, default=2)
    ap.add_argument("--yaw-source", default="fd", choices=("fd", "canbus"))
    ap.add_argument("--no-s", action="store_true")
    ap.add_argument("--state-sha", action="store_true", help="hash the trunk before/after (slow on CPU)")
    a = ap.parse_args(argv)
    if not (a.calib_table or a.calib_scene):
        ap.error("one of --calib-table / --calib-scene")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
