"""MM 2026-12-02 ~22:50Z. Second CTRL-CTX FAIL on cuda after the route change: ctx max|diff| 0.015625 (~2 bf16 ulps at |ctx| ~1.4) vs the bound 2**-7 * max|ctx|;
yaw_vec 0.129 vs 2**-5.  Both sides now run VT.visual_ctx under the same bf16 autocast on the same image; the reference uses the TRAINER's loader (VT.load_trunk,
RealTrainerCtx), the dump uses the planner's model instance.  This separates:
  REPEAT_TR   trainer instance, same token twice         (GPU nondeterminism within one instance)
  REPEAT_PL   planner instance, same token twice
  CROSS       trainer instance vs planner instance        (instance difference)
  WEIGHTS     max |param/buffer diff| between the two instances + dtype/device mismatches
  FLAGS       cudnn.benchmark / deterministic / allow_tf32 / SDPA backends
Takes the shared GPU lock (vdt protocol). Diagnostic only: decides nothing, writes only --out.
"""
import argparse, json, os, socket, sys, time, types
sys.path.insert(0, "E:/Projects/TanitAD-artifacts/vagt/dump")
import torch
import vagt_dump as D

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=2)
ap.add_argument("--out", required=True)
a0 = ap.parse_args()
dev = "cuda"
a = types.SimpleNamespace(ckpt="F:/safehead_cache/ckpt/C1/model_final.pt",
                          c1_sha256="f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4", backbone="vitl16",
                          frame_index="F:/vdactrk_meta/frame_index_564.json",
                          frame_index_sha256="eddf32845a6136abb7628e3d65ca6fb673933f13be11c797074ddf9c9b73d674",
                          frames="F:/vdactrk_frames", calib="F:/vdactrk_meta/calib_table_564.json")
amp_f, prec = D.make_amp(dev)
VD = D.load_vdt()
me = json.dumps({"job": "vagt-ctx-diag", "pid": os.getpid(), "host": socket.gethostname(), "acquired": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
VD.memgate("vagt ctx diag")
VD.take_lock(me)
out = {"precision": prec}
try:
    tr = D.RealTrainerCtx(a, dev, amp_f)
    src = D.Hc40Source("F:/vagt_run/inputs/CTRLCTX_JOB.json", "vagt-ctx-diag", a.calib)
    src.amp = amp_f
    src.setup(dev)
    pm, tm = src.planner.model, tr.model
    out["FLAGS"] = {"cudnn.benchmark": torch.backends.cudnn.benchmark, "cudnn.deterministic": torch.backends.cudnn.deterministic,
                    "matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
                    "flash_sdp": torch.backends.cuda.flash_sdp_enabled(), "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
                    "math_sdp": torch.backends.cuda.math_sdp_enabled(), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                    "planner_model_training": pm.training, "trainer_model_training": tm.training}
    pm.to(dev)
    sp, st = pm.state_dict(), tm.state_dict()
    only_p, only_t = sorted(set(sp) - set(st))[:10], sorted(set(st) - set(sp))[:10]
    wd, mism = 0.0, []
    for k in set(sp) & set(st):
        x, y = sp[k], st[k]
        if x.dtype != y.dtype or x.shape != y.shape:
            mism.append([k, str(x.dtype), str(y.dtype), list(x.shape), list(y.shape)])
            continue
        if x.is_floating_point():
            wd = max(wd, float((x.detach().float().to("cpu") - y.detach().float().to("cpu")).abs().max()))
    out["WEIGHTS"] = {"n_planner": len(sp), "n_trainer": len(st), "only_planner": only_p, "only_trainer": only_t, "max_abs_diff_common": wd, "dtype_or_shape_mismatch": mism[:10]}
    seen = {}
    orig = src.planner.infer

    def infer(ego, img, *x, **k):
        seen["img"] = img.detach().clone()
        return orig(ego, img, *x, **k)
    src.planner.infer = infer
    pairs = [tuple(ln.split()) for ln in open("F:/vagt_run/ctrlctx_tokens.txt", encoding="utf-8") if ln.strip()]
    want = {t for _, t in pairs[:a0.n]}
    rows = []

    def st_(x, y):
        d = (x.float() - y.float()).abs()
        return {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "n_diff": int((d > 0).sum()), "numel": d.numel()}
    for lg, tk, _ in src.logs():
        tk = [t for t in tk if t in want]
        if not tk:
            continue
        for r in src.records(lg, tk, dev, []):
            t, img = r["token"], seen["img"]
            t1, t2 = tr(lg, t), tr(lg, t)
            p1 = r["ctx"]
            p2 = src._trainer_ctx(lg, img, dev)
            with torch.no_grad(), amp_f():
                cal = torch.from_numpy(tr.calib.get(lg))[None].to(dev)
                x1 = tr.VT.visual_ctx(tm, img.to(dev), cal)                 # trainer instance on the planner's image
            row = {"token": t, "dtype_t": str(t1.dtype), "dtype_p": str(p1.dtype), "REPEAT_TR": st_(t1, t2), "REPEAT_PL": st_(p1, p2),
                   "CROSS": st_(t1, p1), "TR_INSTANCE_PLANNER_IMG_vs_TR": st_(x1, t1), "TR_INSTANCE_PLANNER_IMG_vs_PL": st_(x1, p1),
                   "ref_max_abs": float(t1.float().abs().max())}
            rows.append(row)
            print(json.dumps(row), flush=True)
        src.finish_log(dev)
    out["rows"] = rows
finally:
    VD.release(me)
json.dump(out, open(a0.out, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("FLAGS", "WEIGHTS") if k in out}), flush=True)
print("ZZDIAG_DONE", flush=True)
