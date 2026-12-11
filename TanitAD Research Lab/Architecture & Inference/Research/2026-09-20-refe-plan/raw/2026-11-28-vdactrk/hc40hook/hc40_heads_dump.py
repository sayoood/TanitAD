#!/usr/bin/env python3
"""hc40_heads_dump.py -- the HC40 equivalent of vdt_dump.py's DUMP step (up to three drivable heads on C1's `visual_ctx`), for logs WITHOUT a nuPlan DB.

WHY THIS FILE EXISTS (integration need): vdt_dump.py's dump loop builds a nuPlan scenario from `job["logs"][i]["db"]` (NS.build_scenarios_for_log, vdt_dump.py main) and 27 of the 40 HC40
logs have no nuPlan DB (build/b6/B6_REPORT.md, G-IN arm A: 13 logs / 1,046 of 3,482 tokens).  So `vdt_dump.py --job <hc40 job>` cannot run on HC40.  This file drives C1 EXACTLY as b6_forward.py does
(the metadata route: b6_lib records, MetaFrames, per-log calibration, REFePlanner._image_for + infer, props8 = to_navsim(planner.executed(traj, j))) and adds vdt_dump.py's tap + heads:
a forward hook on `model.scene_proj` keeps the LAST output (visual_ctx [1,7680,256]), `run_heads` runs every head on a detached copy after `planner.infer`.  The per-log output is the SAME schema as
vdt_dump.py's (`<log>.npz`: log, split, token, props, props8, logits, pick, ego, cmd, meta, sdf__<head>, logit__<head>), so `vdt_dump.py --assemble DIR --trk-glob ... --hc40` reads it unchanged.
Imports (read-only, no edits): b6_lib / b6_forward (build/b6), vdt_dump (the landed tool, by path: $VDT_DUMP).  Planner package = b6_lib.PK (F:/TanitAD_p5cread_tip, what produced hc40_dump.npz).

CTRL-PLAN for HC40 (replaces the navtest --ref-props/--ref-trk defaults, which hold NO HC40 token): the dump's logits / pick / props8 against the B6 forward F:/vdactrk_hc40_c1/hc40_dump.npz
(same code path, same box; B6's G-FWD showed the GPU forward bit-identical on 20/20 navtest tokens, max_abs 0.0).  `--require-bit-identical` => rc 4 on any difference.
GPU: the dev-box lock per log (vdt_dump.take_lock protocol, same file), commit-free >= 6 GB before the planner build and 1.5 GB per log; the model sits on the CPU between logs.  Resumable per log.
  hc40_heads_dump.py --job job_hc40.json --head s0=.. --head s1=.. --head shuf=.. --out-dir F:/vdactrk_run/dump_hc40 [--require-bit-identical] [--limit-logs N] [--device cuda|cpu]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import socket
import sys
import time
import types

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import numpy as np

B6 = "E:/Projects/TanitAD-artifacts/vdactrk/build/b6"
sys.path.insert(0, B6)
import b6_forward as BF  # noqa: E402
import b6_lib as B  # noqa: E402

VDT_DUMP = os.environ.get("VDT_DUMP", "F:/vdactrk_run/tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/raw/2026-11-28-vdactrk/vdt_dump.py")
REF = "F:/vdactrk_hc40_c1/hc40_dump.npz"
TOOL = "hc40_heads_dump/1"
S_DIM, TAP_MIN_TOKENS = 256, 1000


def load_vdt():
    spec = importlib.util.spec_from_file_location("vdt_dump_landed", VDT_DUMP)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--head", action="append", default=[])
    ap.add_argument("--head-depth", type=int, default=2)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ref-dump", default=REF)
    ap.add_argument("--require-bit-identical", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-logs", type=int, default=0)
    ap.add_argument("--jobname", default="vdactrk-hc40-dump")
    a = ap.parse_args()
    if not 1 <= len(a.head) <= 3:
        ap.error("1 to 3 --head name=path")
    hspec = []
    for h in a.head:
        n, _, p = h.partition("=")
        if not n or not p or n in [x[0] for x in hspec]:
            ap.error(f"bad/duplicate --head {h!r}")
        hspec.append((n, p))
    VD = load_vdt()
    job = json.load(open(a.job, encoding="utf-8"))
    cmds = json.load(open(job["commands"], encoding="utf-8"))
    paths_all = json.load(open(job["paths"], encoding="utf-8"))
    if job.get("route") != "metadata":
        print("REFUSING: this tool reads a metadata-route job (hc40_job.py)")
        return 2
    z = np.load(a.ref_dump, allow_pickle=False)
    ref = {"token": z["token"], "logits": z["s_plan"], "pick": z["k_ship"], "proposals": z["props8"], "s_plan": z["s_plan"], "k_ship": z["k_ship"]}
    os.makedirs(a.out_dir, exist_ok=True)
    B.pk_paths()
    B.denv()                                           # TANITAD_REFE_PKG = b6_lib.PK: vdt_dump._refe_modules then imports the head from the same package
    heads, head_sha = {}, {}
    for n, p in hspec:
        heads[n], head_sha[n] = VD.load_head(p, a.head_depth, "cpu")
    planner, shim, meta = BF.build_planner(job["yaw"])
    SEAM = BF.load_seam_module()
    cap: dict = {}
    # scene_proj runs twice per forward (scene tokens, then visual tokens): the LAST output is visual_ctx (vdt_dump.py init_planner, model.py:758-759)
    planner.model.scene_proj.register_forward_hook(lambda mod, args, out: cap.__setitem__("ctx", out.detach()))
    cal = B.load_calib()
    import torch
    rc = 0
    ents = job["logs"][: a.limit_logs] if a.limit_logs else job["logs"]
    for ent in ents:
        log, toks = ent["log"], ent["tokens"]
        outp = os.path.join(a.out_dir, f"{log}.npz")
        if os.path.exists(outp):
            print(f"skip {log} (exists)", flush=True)
            continue
        cv = B.vectors_of(cal, log)
        if cv is None:
            print(f"FAIL {log}: no camera calibration in calib_table_564.json")
            return 1
        recs = B.log_records(log, B.META_HC40, toks)
        paths = {t: paths_all[f"{log}/{t}"] for t in toks}
        BF.commit_gate(f"hc40 {log}", 1.5)
        me = json.dumps({"job": a.jobname, "pid": os.getpid(), "host": socket.gethostname(), "acquired": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        if a.device != "cpu":
            BF.take_lock(me)
        print(f"{log}: lock taken {time.strftime('%T')}, {len(toks)} tokens", flush=True)
        rec = {k: [] for k in ("token", "props", "props8", "logits", "pick", "ego", "cmd")}
        hrec = {n: {"sdf": [], "logit": []} for n in heads}
        misses, t0, tap_shape = [], time.time(), None
        try:
            planner.model.to(a.device)
            planner.device = a.device
            for h in heads.values():
                h.to(a.device)
            planner.frames = B.MetaFrames()
            for t, r in recs.items():
                planner.frames.add(log, r["ts"], paths[t])
            planner._calib_cache[log] = torch.tensor([cv], dtype=torch.float64)
            planner._scenario = types.SimpleNamespace(_initial_lidar_token=None, log_name=log)
            planner.initialize(types.SimpleNamespace())
            for t in sorted(recs):
                r = recs[t]
                planner._scenario._initial_lidar_token = t
                ego = B.make_ego(r)
                img = planner._image_for(ego)
                if img is None:
                    misses.append((t, f"no frames: {planner.frames.miss_reason}"))
                    continue
                assert [float(x) for x in cmds[f"{log}/{t}"]] == [float(x) for x in r["cmd"]], f"{t}: job command != metadata command"
                planner.driving_command = r["cmd"]
                planner.goal_diag = None
                cap.pop("ctx", None)
                traj, score, k = planner.infer(ego, img)
                ctx = cap["ctx"]
                if ctx.dim() != 3 or ctx.shape[0] != 1 or ctx.shape[2] != S_DIM or ctx.shape[1] < TAP_MIN_TOKENS:
                    raise RuntimeError(f"{t}: the tap is not visual_ctx [1, P>={TAP_MIN_TOKENS}, {S_DIM}]: {tuple(ctx.shape)}")
                tap_shape = list(ctx.shape)
                if tuple(score.shape) != (64, 6):
                    raise RuntimeError(f"unexpected logits shape {tuple(score.shape)}")
                fields = VD.run_heads(heads, ctx)
                p8 = np.stack([SEAM.to_navsim(planner.executed(traj, j).float().cpu().numpy()) for j in range(traj.shape[0])]).astype(np.float32)
                if not np.isfinite(p8).all() or not all(np.isfinite(v[1]).all() for v in fields.values()):
                    misses.append((t, "non-finite proposals or field"))
                    continue
                rec["token"].append(t)
                rec["props"].append(traj.float().cpu().numpy().astype(np.float32))
                rec["props8"].append(p8)
                rec["logits"].append(score.float().cpu().numpy().astype(np.float32))
                rec["pick"].append(int(k))
                rec["ego"].append(planner.last_inputs[0].reshape(-1).float().cpu().numpy())
                rec["cmd"].append(np.asarray(r["cmd"], np.float32).reshape(-1))
                for n, (lg_, sd_) in fields.items():
                    hrec[n]["logit"].append(lg_)
                    hrec[n]["sdf"].append(sd_)
                if len(rec["token"]) % 25 == 0:
                    print(f"  {log}: {len(rec['token'])}/{len(toks)} {time.time() - t0:.0f} s", flush=True)
        except Exception as e:                        # noqa: BLE001 -- loud, then the chain stops on rc
            print(f"FAIL {log}: {type(e).__name__}: {e}", flush=True)
            rc = 1
        finally:
            planner.model.to("cpu")
            planner.device = "cpu"
            for h in heads.values():
                h.to("cpu")
            if a.device == "cuda":
                torch.cuda.empty_cache()
            if a.device != "cpu":
                BF.release(me)
        if rc:
            return rc
        if misses or len(rec["token"]) != len(toks):
            print(f"FAIL {log}: {len(rec['token'])}/{len(toks)} records, misses {misses[:3]} (HC40 must be complete: 3,482/3,482)", flush=True)
            return 1
        cp = VD.ctrl_plan(rec["token"], np.stack(rec["logits"]), np.array(rec["pick"], np.int64), np.stack(rec["props8"]), ref, ref)
        arrs = {"log": np.array(log), "split": np.array("hc40"), "token": np.array(rec["token"]), "props": np.stack(rec["props"]), "props8": np.stack(rec["props8"]),
                "logits": np.stack(rec["logits"]), "pick": np.array(rec["pick"], np.int64), "ego": np.stack(rec["ego"]), "cmd": np.stack(rec["cmd"]),
                "meta": np.array(json.dumps({**meta, "head_sha256": head_sha, "head_depth": a.head_depth, "tap_shape": tap_shape, "log": log, "split": "hc40", "tool": TOOL}, sort_keys=True))}
        for n in heads:
            arrs[f"sdf__{n}"] = np.stack(hrec[n]["sdf"])
            arrs[f"logit__{n}"] = np.stack(hrec[n]["logit"])
        VD.save_npz_det(outp, **arrs)
        json.dump({"log": log, "asked": len(toks), "records": len(rec["token"]), "misses": misses, "seconds": round(time.time() - t0, 1), "ctrl_plan": cp},
                  open(os.path.join(a.out_dir, f"{log}.report.json"), "w"), indent=0)
        print(f"ZZDUMP {log} records {len(rec['token'])}/{len(toks)} ctrl_plan_bit_identical={cp['pass_bit_identical']} {time.time() - t0:.0f} s", flush=True)
        if a.require_bit_identical and not cp["pass_bit_identical"]:
            print(f"CTRL-PLAN FAIL on {log}: {json.dumps(cp)}", flush=True)
            return 4
    print("ZZDUMP_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
