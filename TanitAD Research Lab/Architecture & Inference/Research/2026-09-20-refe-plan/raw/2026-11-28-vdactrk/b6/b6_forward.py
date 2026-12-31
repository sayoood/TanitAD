#!/usr/bin/env python3
"""b6_forward.py -- B6 GPU stage: C1's 64 proposals on HC40 (or a navtest sample, for G-FWD) from the METADATA route (b6_lib.py), through REFePlanner's own infer().

  hc40:     b6_forward.py hc40 --out-dir F:/vdactrk_hc40_c1 [--device cuda] [--limit-logs N]           -> perlog/<log>.npz + done/DONE_<log>
  navtest:  b6_forward.py navtest20 --out-dir F:/vdactrk_hc40_c1/gfwd                                 -> gfwd/navtest20.npz (G-FWD compares it to the banked seam)
  assemble: b6_forward.py assemble --out-dir F:/vdactrk_hc40_c1                                      -> hc40_dump.npz (HC40.txt log order, sorted tokens) + hc40_dump.report.json

Driven exactly like F:/safehead_cache/code/sh_dump_nt.py (the DB route that produced the banked C1 navtest dump): REFePlanner(checkpoint, ...) -> yaw shim attached -> per token
`planner._image_for(ego)` + `planner.infer(ego, img)` -> props8 = to_navsim(planner.executed(traj, j)) for every j (refe_navtest_seam.py:296-298).  The ONLY replaced parts: the EgoState
(b6_lib.make_ego, from the metadata), planner.frames (b6_lib.MetaFrames), the per-log calibration cache (the exported DB camera table) and planner.driving_command (metadata).
GPU: the dev-box lock is taken PER LOG (stage2_sft.take_lock's protocol) and held only around that log's forwards; the model sits on the CPU between logs; commit-free >= 6 GB is required
before each log (PowerShell Win32_OperatingSystem.FreeVirtualMemory).  Resumable per log; DONE markers carry the row counts.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b6_lib as B  # noqa: E402


def free_commit_gb():
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB,2)"], capture_output=True, text=True)
    try:
        return float(r.stdout.strip().replace(",", "."))
    except ValueError:
        return 0.0


def commit_gate(tag, need=6.0, give_up_s=12 * 3600):
    t0 = time.time()
    while time.time() - t0 < give_up_s:
        c = free_commit_gb()
        if c >= need:
            return c
        print(f"commit gate {tag}: free {c} GB < {need}; waiting {time.strftime('%T')}", flush=True)
        time.sleep(60)
    print("commit gate gave up", flush=True)
    sys.exit(8)


def take_lock(me):
    while True:
        if not os.path.exists(B.MARK):
            try:
                fd = os.open(B.LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, me.encode())
                os.close(fd)
                return
            except FileExistsError:
                pass
        print(f"waiting for the GPU lock {time.strftime('%T')}", flush=True)
        time.sleep(60)


def release(me):
    try:
        if open(B.LOCK, encoding="utf-8").read() == me:                  # only OUR lock, by content
            os.remove(B.LOCK)
            print(f"GPU lock released {time.strftime('%T')}", flush=True)
    except OSError:
        pass


def build_planner(yaw_table, device="cpu"):
    commit_gate("planner build", 6.0)          # the 6 GB commit gate is applied BEFORE this process takes its own ~3 GB (a gate behind the model would count our own commit)
    B.denv()
    B.pk_paths()
    import torch  # noqa: F401
    import ego_yaw as EY
    from planner import REFePlanner
    got = B.sha256_file(B.CKPT)
    if got != B.CKPT_SHA:
        raise SystemExit(f"CTRL-SHA FAIL {got} != {B.CKPT_SHA}")
    planner = REFePlanner(checkpoint=B.CKPT, images_root="", db_dir="NO-DB-IN-THIS-ROUTE", backbone="vitl16", device="cpu", select="best")
    planner.frames = B.MetaFrames()
    shim = EY.attach_to_planner(planner, B.CKPT, yaw_table)
    if shim is None:
        raise SystemExit("REFUSING: C1 declares ego_yaw but no shim was attached")
    nav = getattr(planner.model.cfg, "nav_mode", "goal")
    if nav != "command" or not planner.per_sample_calib:
        raise SystemExit(f"REFUSING: C1 must build nav_mode=command + per_sample_calib; got {nav}, {planner.per_sample_calib}")
    meta = {"ckpt": B.CKPT, "ckpt_sha256": got, "rule": planner.rule, "repair_last_heading": bool(planner.repair_last_heading), "goal_fix": planner.goal_fix, "nav_mode": nav,
            "per_sample_calib": bool(planner.per_sample_calib), "yaw_table": yaw_table, "yaw_table_sha256": B.sha256_file(yaw_table), "tool": "b6_forward/1", "route": "metadata (no nuPlan DB)"}
    print("PLANNER " + json.dumps(meta), flush=True)
    return planner, shim, meta


def forward_log(planner, recs, paths, calib_vec, device, SEAM, tag):
    """recs {token: record}, paths {token: [4 paths]}; calib_vec [n_cam][16]. Returns the per-token arrays; raises on any failure (never a silent skip)."""
    import torch
    log = next(iter(recs.values()))["log"]
    planner.frames = B.MetaFrames()
    for t, r in recs.items():
        planner.frames.add(log, r["ts"], paths[t])
    planner._calib_cache[log] = torch.tensor([calib_vec], dtype=torch.float64)
    planner._scenario = types.SimpleNamespace(_initial_lidar_token=None, log_name=log)
    planner.initialize(types.SimpleNamespace())
    out = {k: [] for k in ("token", "props8", "logits", "pick", "ego", "cmd")}
    misses = []
    t0 = time.time()
    for t in sorted(recs):
        r = recs[t]
        planner._scenario._initial_lidar_token = t
        ego = B.make_ego(r)
        img = planner._image_for(ego)
        if img is None:
            misses.append((t, f"no frames: {planner.frames.miss_reason}"))
            continue
        planner.driving_command = r["cmd"]
        planner.goal_diag = None
        traj, score, k = planner.infer(ego, img)
        p8 = np.stack([SEAM.to_navsim(planner.executed(traj, j).float().cpu().numpy()) for j in range(traj.shape[0])]).astype(np.float32)
        if not np.isfinite(p8).all() or tuple(p8.shape) != (64, 8, 3) or tuple(score.shape) != (64, 6):
            misses.append((t, f"bad output shapes/values {p8.shape} {tuple(score.shape)}"))
            continue
        out["token"].append(t)
        out["props8"].append(p8)
        out["logits"].append(score.float().cpu().numpy().astype(np.float32))
        out["pick"].append(int(k))
        out["ego"].append(planner.last_inputs[0].reshape(-1).float().cpu().numpy())
        out["cmd"].append(np.asarray(r["cmd"], np.float32))
        if len(out["token"]) % 25 == 0:
            print(f"  {tag} {log}: {len(out['token'])}/{len(recs)} {time.time() - t0:.0f} s", flush=True)
    return out, misses


def load_seam_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("refe_navtest_seam_b6", f"{B.PK}/eval/refe_navtest_seam.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pack(out, log):
    return {"log": np.array(log), "token": np.array(out["token"]), "props8": np.stack(out["props8"]), "s_plan": np.stack(out["logits"]), "k_ship": np.array(out["pick"], np.int64),
            "ego": np.stack(out["ego"]), "cmd": np.stack(out["cmd"])}


def with_gpu(args, planner, fn, jobname):
    """run fn() with the model on the GPU under the lock (CPU between logs)"""
    import torch
    if args.device == "cpu":
        return fn()
    commit_gate(jobname, 1.5)                   # the model is already resident; moving it to the GPU adds little commit
    me = json.dumps({"job": jobname, "pid": os.getpid(), "host": socket.gethostname(), "acquired": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    take_lock(me)
    try:
        planner.model.to(args.device)
        planner.device = args.device
        return fn()
    finally:
        planner.model.to("cpu")
        planner.device = "cpu"
        torch.cuda.empty_cache()
        release(me)


def cmd_hc40(a):
    B.pk_paths()
    hc = B.read_hc40()
    idx = B.load_index()
    cal = B.load_calib()
    out_dir = a.out_dir
    for s in ("perlog", "done", "logs"):
        os.makedirs(f"{out_dir}/{s}", exist_ok=True)
    # the yaw table of the HC40 tokens, from the metadata, written once with the loader's own save() (ego_yaw_table.save); never overwritten
    yaw_path = f"{out_dir}/ego_yaw_hc40.json.gz"
    tabs, recs_all = {}, {}
    for lg in hc:
        toks = B.shard_tokens(lg)
        recs_all[lg] = B.log_records(lg, B.META_HC40, toks)
        for t, r in recs_all[lg].items():
            tabs[t] = float(r["yaw_rate"])
    if not os.path.exists(yaw_path):
        B.save_yaw_table(yaw_path, tabs, {"split": "hc40", "source": "OpenScene metadata can_bus[15] == nuPlan ego_pose.angular_rate_z (b6_gate_in G-IN)", "n_logs": len(hc)})
    planner, shim, meta = build_planner(yaw_path)
    SEAM = load_seam_module()
    rc = 0
    done_logs = 0
    logs = hc[: a.limit_logs] if a.limit_logs else hc
    for lg in logs:
        dpath = f"{out_dir}/perlog/{lg}.npz"
        mpath = f"{out_dir}/done/DONE_{lg}"
        if os.path.exists(mpath) and os.path.exists(dpath):
            print(f"skip {lg} (done)", flush=True)
            done_logs += 1
            continue
        recs = recs_all[lg]
        paths = {t: B.hc40_paths(idx, lg, t) for t in recs}
        t0 = time.time()
        try:
            out, misses = with_gpu(a, planner, lambda: forward_log(planner, recs, paths, B.vectors_of(cal, lg), a.device, SEAM, "hc40"), "refe-vdactrk-b6-hc40")
        except Exception as e:  # noqa: BLE001 -- loud, stop on rc
            print(f"FAIL {lg}: {type(e).__name__}: {e}", flush=True)
            open(f"{out_dir}/done/FAIL_{lg}", "w").write(f"{type(e).__name__}: {e}\n")
            return 1
        if not out["token"]:
            print(f"FAIL {lg}: no token produced; misses {misses[:3]}", flush=True)
            return 1
        arrs = pack(out, lg)
        arrs["meta"] = np.array(json.dumps({**meta, "log": lg}, sort_keys=True))
        np.savez(dpath + ".part.npz", **arrs)
        os.replace(dpath + ".part.npz", dpath)
        json.dump({"log": lg, "asked": len(recs), "records": len(out["token"]), "misses": misses, "seconds": round(time.time() - t0, 1)}, open(f"{out_dir}/perlog/{lg}.report.json", "w"), indent=0)
        open(mpath, "w").write(f"log={lg} n_asked={len(recs)} n_rows={len(out['token'])} n_miss={len(misses)} rc=0\n")
        done_logs += 1
        print(f"ZZLOG {lg} rows {len(out['token'])}/{len(recs)} misses {len(misses)} {time.time() - t0:.0f} s", flush=True)
    return rc


def cmd_assemble(a):
    hc = B.read_hc40()
    toks, p8, sp, kk, lgs, ego, cmd = [], [], [], [], [], [], []
    miss_logs, asked = [], 0
    for lg in hc:
        p = f"{a.out_dir}/perlog/{lg}.npz"
        asked += len(B.shard_tokens(lg))
        if not os.path.exists(p) or not os.path.exists(f"{a.out_dir}/done/DONE_{lg}"):
            miss_logs.append(lg)
            continue
        z = np.load(p, allow_pickle=False)
        n = len(z["token"])
        toks += [str(t) for t in z["token"]]
        p8.append(z["props8"])
        sp.append(z["s_plan"])
        kk.append(z["k_ship"])
        lgs += [lg] * n
        ego.append(z["ego"])
        cmd.append(z["cmd"])
    if not toks:
        print("nothing to assemble")
        return 1
    np.savez(f"{a.out_dir}/hc40_dump.npz.part.npz", token=np.array(toks), props8=np.concatenate(p8), s_plan=np.concatenate(sp), k_ship=np.concatenate(kk), log=np.array(lgs), ego=np.concatenate(ego), cmd=np.concatenate(cmd))
    os.replace(f"{a.out_dir}/hc40_dump.npz.part.npz", f"{a.out_dir}/hc40_dump.npz")
    rep = {"rows": len(toks), "asked": asked, "logs_assembled": len(hc) - len(miss_logs), "logs_missing": miss_logs, "sha256": B.sha256_file(f"{a.out_dir}/hc40_dump.npz")}
    json.dump(rep, open(f"{a.out_dir}/hc40_dump.report.json", "w"), indent=1)
    print(json.dumps(rep))
    ok = not miss_logs and len(toks) == asked
    open(f"{a.out_dir}/DONE_forward", "w").write(f"rc={0 if ok else 1} rows={len(toks)}/{asked} logs={len(hc) - len(miss_logs)}/40\n")
    return 0 if ok else 1


def navtest_sample(n=20, seed=20261129):
    """a deterministic sample of banked-seam tokens: one per log, in a seeded order, first n"""
    z = np.load(B.SEAM_PROPS, allow_pickle=False)
    tok = [str(t) for t in z["token"]]
    exp = json.load(__import__("gzip").open(B.EXPORT_NT, "rt", encoding="utf-8"))["tokens"]
    rng = np.random.RandomState(seed)
    by = {}
    for i in rng.permutation(len(tok)):
        by.setdefault(exp[tok[i]]["log_name"], []).append(tok[i])
    logs = sorted(by)
    rng.shuffle(logs)
    sel = [by[lg][0] for lg in logs[:n]]
    return sel, {t: exp[t]["log_name"] for t in sel}, tok


def nt_paths(rec_meta_cams, log):
    import zipfile  # noqa: F401
    out = []
    for c in B.CAMS:
        base = os.path.basename(rec_meta_cams[c])
        out.append(f"{B.FRAMES_NT}/{log}_{c}.zip::{base}")
    return out


def cmd_navtest20(a):
    B.pk_paths()
    os.makedirs(a.out_dir, exist_ok=True)
    sel, tlog, _ = navtest_sample(a.n)
    planner, shim, meta = build_planner(B.YAW_NT)
    SEAM = load_seam_module()
    cal = B.load_calib()
    import calib_table as CT
    outs = {}
    for lg in sorted(set(tlog.values())):
        toks = [t for t in sel if tlog[t] == lg]
        recs = B.log_records(lg, B.META_NT, toks)
        paths = {t: nt_paths(recs[t]["meta_cams"], lg) for t in toks}
        cv = B.vectors_of(cal, lg) if lg in cal else None
        src = "calib_table_564.json"
        if cv is None:
            db = B.db_path(lg)
            cams = CT.read_db(db, B.CAMS)
            cv = [cams[c] for c in B.CAMS]
            src = "DB camera table (navtest log not in calib_table_564.json)"
        out, misses = with_gpu(a, planner, lambda: forward_log(planner, recs, paths, cv, a.device, SEAM, "nt20"), "refe-vdactrk-b6-gfwd")
        print(f"ZZNT {lg} rows {len(out['token'])}/{len(toks)} misses {misses} calib {src}", flush=True)
        for i, t in enumerate(out["token"]):
            outs[t] = {k: out[k][i] for k in ("props8", "logits", "pick", "ego", "cmd")}
    toks = sorted(outs)
    np.savez(f"{a.out_dir}/navtest20.npz", token=np.array(toks), props8=np.stack([outs[t]["props8"] for t in toks]), logits=np.stack([outs[t]["logits"] for t in toks]),
             pick=np.array([outs[t]["pick"] for t in toks], np.int64), ego=np.stack([outs[t]["ego"] for t in toks]), cmd=np.stack([outs[t]["cmd"] for t in toks]),
             meta=np.array(json.dumps(meta, sort_keys=True)))
    print(f"ZZNT20 rows {len(toks)}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("hc40", "navtest20", "assemble"))
    ap.add_argument("--out-dir", default=B.OUT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-logs", type=int, default=0)
    ap.add_argument("-n", type=int, default=20)
    a = ap.parse_args()
    return {"hc40": cmd_hc40, "navtest20": cmd_navtest20, "assemble": cmd_assemble}[a.mode](a)


if __name__ == "__main__":
    sys.exit(main())
