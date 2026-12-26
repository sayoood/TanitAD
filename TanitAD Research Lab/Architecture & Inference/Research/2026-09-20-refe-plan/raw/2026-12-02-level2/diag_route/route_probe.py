#!/usr/bin/env python3
"""ROUTE_PROBE: swap ladder between the PLANNER route (sh_dump/1) and the Level 2 TRAINER route (l2_repro) on ~20 'parent' tokens.  Read-only on every input; writes only --out.
Run via cgate under C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe.  fp32 throughout, TF32 off unless a rung says otherwise."""
import argparse, json, os, socket, sys, time
import numpy as np

BUILD = "E:/Projects/TanitAD-artifacts/level2/build"
PK = "F:/l2_run/tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"   # the exact tip export the L2 chain uses (model.py/ckpt_io.py/calib_table.py == the sh_dump tip, sha-checked)
DZ = "C:/Users/Admin/dz/DriveZero/DriveRL"
for p in (BUILD, PK + "/refe", PK + "/eval", DZ + "/nuplan-devkit", DZ + "/src"):
    sys.path.insert(0, p)
os.environ.setdefault("REFE_BACKBONE_ROOT", "E:/Projects/TanitAD/data/backbones")
os.environ.update({"DZ_ROOT": DZ, "NUPLAN_MAPS_ROOT": "E:/Projects/TanitAD/data/nuplan-maps/nuplan-maps-v1.0", "NUPLAN_DATA_ROOT": "E:/Projects/TanitAD/data/nuplan"})
DBROOT = "E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits"
LOCK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock"
MARK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.chain_active"
ME = json.dumps({"job": "route-probe", "pid": os.getpid(), "host": socket.gethostname()})


def take_lock():
    while True:
        if not os.path.exists(MARK):
            try:
                fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, ME.encode()); os.close(fd); return
            except FileExistsError:
                pass
        print("waiting for the GPU lock", time.strftime("%T"), flush=True); time.sleep(30)


def release():
    try:
        if open(LOCK, encoding="utf-8").read() == ME:
            os.remove(LOCK); print("GPU lock released", flush=True)
    except OSError:
        pass


def stats(z, cached, pick, D):
    z = np.asarray(z, np.float32); per = np.abs(z - cached).max(axis=(1, 2))
    return {"n": int(len(z)), "median_max_abs": float(np.median(per)), "p95_max_abs": float(np.percentile(per, 95)), "max_max_abs": float(per.max()),
            "argmax_agg32_agreement": float((D.select(z) == pick).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--n-spread", dest="n_spread", type=int, default=24)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    import l2_common as C
    D = C.D
    take_lock()
    try:
        return run(a, torch, C, D)
    finally:
        release()


def run(a, torch, C, D):
    ckpt = "F:/safehead_cache/ckpt/C1/model_final.pt"; sha = "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4"
    pool = C.Pool(BUILD + "/index_l2/index_l2.csv", verify_sha=True, limit=300)
    parent = [i for i in range(pool.n) if pool.rows[i]["src"] == "parent"]
    sels = {"first": parent[:a.n]}
    byl = {}
    for i in parent:
        byl.setdefault(str(pool.log[i]), []).append(i)
    sp, r = [], 0
    while len(sp) < a.n_spread and any(len(v) > r for v in byl.values()):
        sp += [v[r] for v in byl.values() if len(v) > r]; r += 1
    sels["spread"] = sp[:a.n_spread]
    allsel = sorted(set(sels["first"]) | set(sels["spread"]))
    logs = sorted({pool.log[i] for i in allsel})
    dump = {}
    for lg in logs:
        z = np.load(f"F:/safehead_cache/dump/{lg}.dump.npz", allow_pickle=False)
        dump[lg] = {str(t): j for j, t in enumerate(z["token"].astype(str))}, z
    DE = {i: dump[pool.log[i]][1]["ego"][dump[pool.log[i]][0][pool.token[i]]] for i in allsel}
    DC = {i: dump[pool.log[i]][1]["cmd"][dump[pool.log[i]][0][pool.token[i]]] for i in allsel}
    DL = {i: dump[pool.log[i]][1]["logits"][dump[pool.log[i]][0][pool.token[i]]] for i in allsel}
    dev = torch.device("cuda")
    out = {"selections": {k: [str(pool.token[i]) for i in v] for k, v in sels.items()}, "logs": logs, "evidence": "MEASURED (real C1 ckpt, real frames, cuda fp32)",
           "dump_logits_equal_out_logits_max_abs": float(max(np.abs(DL[i] - pool.logits[i]).max() for i in allsel)), "cuda": torch.cuda.get_device_name(0), "torch": torch.__version__}
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    # ---- planner instance, built exactly as sh_dump.init_planner (device cpu, then .to(cuda))
    from planner import REFePlanner
    planner = REFePlanner(checkpoint=ckpt, images_root="F:/safehead_cache/frames", db_dir="E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits", backbone="vitl16", device="cpu", select="best")
    import ego_yaw as EY
    class FakeSc: _initial_lidar_token = None
    fsc = FakeSc(); planner._scenario = fsc
    shim = EY.attach_to_planner(planner, ckpt, "E:/Projects/TanitAD-artifacts/yawrate_wp/tables/ego_yaw_navtrain_devbox.json.gz")
    out["yaw_shim_attached"] = shim is not None
    out["planner_per_sample_calib"] = bool(planner.per_sample_calib)
    planner.model.to(dev); planner.device = "cuda"
    out["planner_model_requires_grad_any"] = any(p.requires_grad for p in planner.model.parameters())
    out["planner_model_training_flag"] = bool(planner.model.training)
    # ---- trainer instance, exactly as l2_repro
    tm, meta = C.load_c1(ckpt, sha, "cuda")
    out["trainer_model_requires_grad_any"] = any(p.requires_grad for p in tm.parameters()); out["trainer_model_training_flag"] = bool(tm.training)
    sdiff = max(float((planner.model.state_dict()[k].float().cpu() - tm.state_dict()[k].float().cpu()).abs().max()) for k in tm.state_dict())
    out["state_dict_max_abs_diff_planner_vs_trainer"] = sdiff
    fl = C.FrameLoader(tm.cfg.img_h, tm.cfg.img_w); ct = C.CalibTable("F:/vdactrk_meta/calib_table_564.json")

    class FakeEgo:  # planner._image_for only reads ego.time_point.time_us
        class time_point:
            time_us = 0

    def planner_img(i):
        planner._log_hint = str(pool.log[i]); paths = pool.frames[i]
        planner.frames.resolve = lambda lg, t, _p=paths: list(_p)        # same frames the dump resolved; everything after resolve is the planner's own _image_for
        return planner._image_for(FakeEgo())                              # [1,4,3,H,W] float32 cpu

    def ctx_of(model, img, cal):
        with torch.no_grad():
            return C.trunk_visual_ctx(model, img.to(dev), None if cal is None else cal.to(dev)).float()

    def score(model, ctx, i):
        with torch.no_grad():
            return model.score_trajectories(torch.from_numpy(pool.props[i:i + 1]).to(dev), ctx).float().cpu().numpy()[0]

    def planner_full(i, ip, cp):
        fsc._initial_lidar_token = str(pool.token[i])
        e = torch.from_numpy(DE[i][None]).to(dev); g = torch.from_numpy(DC[i][None]).to(dev)
        with torch.no_grad():
            return planner.model(ip.to(dev), e, g, calib=cp.to(dev))        # the shim (if attached) replaces ego[4] from the yaw table by token

    NAMES = ("R1_tf32on", "R7_l2repro_score_tokens_b4_tf32on", "R7_l2repro_score_tokens_b1_tf32off", "R0", "R0_tf32on", "R1", "R2", "R3", "R4", "R4b_planner_frozen", "R0b_planner_frozen_full_forward", "R5_trainer_full_forward_planner_inputs", "R6_planner_instance_planner_inputs_trainer_route")

    def ladder(sel):
        R = {k: [] for k in NAMES}; ex = {"dcal": [], "dimg": [], "traj_diff": [], "calvar": {}}
        data = []
        for i in sel:                                                     # pass 1: planner instance NOT frozen (as sh_dump left it)
            lg = str(pool.log[i]); ip = planner_img(i); it = torch.from_numpy(fl.load(pool.frames[i]))[None]
            dbp = next(p for p in (f"{DBROOT}/{sub}{lg}.db" for sub in ("", "trainval/", "test/", "mini/")) if os.path.exists(p) and os.path.getsize(p) > 0)
            planner.frames.db_dir = os.path.dirname(dbp)                  # exactly sh_dump: planner.frames.db_dir = dirname(job db)
            planner._calib_cache.pop(lg, None)
            cp = planner._calib_for(lg); cts = torch.from_numpy(ct.get(lg))[None]
            data.append((i, lg, ip, it, cp, cts))
            ex["dcal"].append(float((cp - cts).abs().max())); ex["dimg"].append(float((ip - it).abs().max())); ex["calvar"].setdefault(lg, set()).add(cp.numpy().tobytes())
            torch.backends.cudnn.allow_tf32 = False
            traj, sc = planner_full(i, ip, cp)
            R["R0"].append(sc[0].float().cpu().numpy()); ex["traj_diff"].append(float(np.abs(traj[0].float().cpu().numpy() - pool.props[i]).max()))
            torch.backends.cudnn.allow_tf32 = True
            R["R0_tf32on"].append(planner_full(i, ip, cp)[1][0].float().cpu().numpy())
            torch.backends.cudnn.allow_tf32 = False
            R["R1"].append(score(tm, ctx_of(tm, it, cts), i))
            torch.backends.cudnn.allow_tf32 = True
            R["R1_tf32on"].append(score(tm, ctx_of(tm, it, cts), i))
            torch.backends.cudnn.allow_tf32 = False
            R["R2"].append(score(tm, ctx_of(tm, it, cp), i))
            R["R3"].append(score(tm, ctx_of(tm, ip, cts), i))
            R["R4"].append(score(planner.model, ctx_of(planner.model, it, cts), i))
            with torch.no_grad():
                fsc._initial_lidar_token = str(pool.token[i])
                R["R5_trainer_full_forward_planner_inputs"].append(tm(ip.to(dev), torch.from_numpy(DE[i][None]).to(dev), torch.from_numpy(DC[i][None]).to(dev), calib=cp.to(dev))[1][0].float().cpu().numpy())
            R["R6_planner_instance_planner_inputs_trainer_route"].append(score(planner.model, ctx_of(planner.model, ip, cp), i))
        import l2_repro as LR, l2_train as T      # NEXT-STEP rung: l2_repro's OWN scoring path verbatim on the same tokens
        gi = T.make_get_inputs(pool, (tm.cfg.img_h, tm.cfg.img_w), ct, "table", 2)
        for key, tf, bt in (("R7_l2repro_score_tokens_b4_tf32on", "on", 4), ("R7_l2repro_score_tokens_b1_tf32off", "off", 1)):
            C.apply_tf32(tf)
            R[key] = list(LR.score_tokens(tm, pool, list(sel), gi, batch=bt, device="cuda", trunk_precision="fp32", scorer_precision="fp32"))
        C.apply_tf32("off")
        return R, ex, data

    res = {name: ladder(sel) for name, sel in sels.items()}
    # freeze the planner instance exactly as VT.load_trunk/freeze does, repeat the planner-instance rungs
    for p in planner.model.parameters():
        p.requires_grad_(False)
    planner.model.eval()
    out["rungs"] = {}
    for name, sel in sels.items():
        R, ex, data = res[name]
        R["R4b_planner_frozen"] = [score(planner.model, ctx_of(planner.model, it, cts), i) for (i, lg, ip, it, cp, cts) in data]
        R["R0b_planner_frozen_full_forward"] = [planner_full(i, ip, cp)[1][0].float().cpu().numpy() for (i, lg, ip, it, cp, cts) in data]
        cached = pool.logits[sel]; pick = pool.pick[sel]
        out["rungs"][name] = {k: stats(np.stack(v), cached, pick, D) for k, v in R.items()}
        out.setdefault("per_token_max_abs", {})[name] = {"token": [str(pool.token[i]) for i in sel], "log": [str(pool.log[i]) for i in sel],
                                                       **{k: [float(x) for x in np.abs(np.stack(R[k]) - cached).max(axis=(1, 2))] for k in ("R0", "R1", "R2", "R3", "R4")}}
        out.setdefault("R0_traj_vs_cached_props_max_abs", {})[name] = {"median": float(np.median(ex["traj_diff"])), "max": float(max(ex["traj_diff"]))}
        out.setdefault("planner_vs_table_calib_max_abs", {})[name] = {"median": float(np.median(ex["dcal"])), "max": float(max(ex["dcal"]))}
        out.setdefault("planner_vs_FrameReader_image_max_abs", {})[name] = {"median": float(np.median(ex["dimg"])), "max": float(max(ex["dimg"]))}
        out.setdefault("planner_calib_varies_within_log", {})[name] = {lg: len(v) > 1 for lg, v in ex["calvar"].items()}
    out["planner_calib_note"] = "planner._calib_for(log) reads CT.read_db(<db_dir>/<log>.db) and caches per LOG: per-log by construction"
    json.dump(out, open(a.out, "w"), indent=1)
    print("ZZ_ROUTE_PROBE_DONE", json.dumps({n: {k: (round(v["median_max_abs"], 5), v["argmax_agg32_agreement"]) for k, v in r.items()} for n, r in out["rungs"].items()}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
