"""MM 2026-12-02 ~22:15Z. Diagnose the CTRL-CTX FAIL (F:/vagt_run/ctrlctx.json, 22:05:50Z: ctx max|tap - trainer| 0.1977, all 8 tokens fail, mode bf16 on cuda).

Separates the two candidate causes, on CPU where both paths are plain fp32 (no autocast anywhere):
  IMAGE   - does the planner feed the trunk the same image tensor as the trainer's FrameReader?   (compare img_p vs img_t)
  PATH    - with the SAME image, does the planner tap equal the trainer's visual_ctx?             (trainer visual_ctx on img_p vs the tap)
  TOTAL   - the CTRL-CTX quantity itself on cpu (tap vs trainer ctx on img_t); the pre-registered cpu bar is exact equality.
Then (only if --cuda) the same on cuda under the trainer's bf16 autocast to read the precision share.
Diagnostic only: it decides no claim and writes nothing under F:/vagt_run. Output: JSON on stdout + --out.
"""
import argparse, json, sys, types, contextlib
sys.path.insert(0, "E:/Projects/TanitAD-artifacts/vagt/dump")
import numpy as np
import torch
import vagt_dump as D

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3)
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", required=True)
a0 = ap.parse_args()
dev = a0.device

a = types.SimpleNamespace(ckpt="F:/safehead_cache/ckpt/C1/model_final.pt",
                          c1_sha256="f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4", backbone="vitl16",
                          frame_index="F:/vdactrk_meta/frame_index_564.json",
                          frame_index_sha256="eddf32845a6136abb7628e3d65ca6fb673933f13be11c797074ddf9c9b73d674",
                          frames="F:/vdactrk_frames", calib="F:/vdactrk_meta/calib_table_564.json")
amp = None
if dev != "cpu":
    amp_f, prec = D.make_amp(dev)
    amp = amp_f if prec["applied"] else None
tr = D.RealTrainerCtx(a, dev, amp)
src = D.Hc40Source("F:/vagt_run/inputs/CTRLCTX_JOB.json", "vagt-ctrlctx-diag")
src.setup(dev)
seen = {}
orig_infer = src.planner.infer


def infer(ego, img, *x, **k):
    seen["img"] = img.detach().clone() if torch.is_tensor(img) else img
    return orig_infer(ego, img, *x, **k)


src.planner.infer = infer
pairs = [tuple(ln.split()) for ln in open("F:/vagt_run/ctrlctx_tokens.txt", encoding="utf-8") if ln.strip()]
want = {t for _, t in pairs[:a0.n]}
rows = []


def stats(x, y):
    x, y = x.float().cpu(), y.float().cpu()
    d = (x - y).abs()
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "ref_max_abs": float(x.abs().max()),
            "rel_max": float(d.max() / max(1e-12, float(x.abs().max())))}


for lg, tk, _ in src.logs():
    tk = [t for t in tk if t in want]
    if not tk:
        continue
    for r in src.records(lg, tk, dev, []):
        t = r["token"]
        img_p = seen["img"]
        img_t = torch.from_numpy(tr.fr.load(lg, t))[None]
        row = {"log": lg, "token": t, "img_p_shape": list(img_p.shape), "img_t_shape": list(img_t.shape),
               "img_p_dtype": str(img_p.dtype), "img_t_dtype": str(img_t.dtype),
               "img_p_range": [float(img_p.float().min()), float(img_p.float().max())],
               "img_t_range": [float(img_t.float().min()), float(img_t.float().max())]}
        if tuple(img_p.shape) == tuple(img_t.shape):
            row["IMAGE"] = stats(img_t, img_p)
        ctx_tap = r["ctx"]
        ctx_tr = tr(lg, t)
        row["TOTAL"] = stats(ctx_tr, ctx_tap)
        cal = torch.from_numpy(tr.calib.get(lg))[None].to(dev) if tr.calib is not None else None
        try:
            with torch.no_grad(), (amp() if amp else contextlib.nullcontext()):
                ctx_same = tr.VT.visual_ctx(tr.model, img_p.to(dev).to(img_t.dtype) if img_p.dtype != img_t.dtype else img_p.to(dev), cal)
            row["PATH_same_image"] = stats(ctx_same, ctx_tap)
        except Exception as e:  # noqa: BLE001
            row["PATH_same_image"] = f"error: {type(e).__name__}: {e}"[:300]
        rows.append(row)
        print(json.dumps(row), flush=True)
    src.finish_log(dev)
json.dump({"device": dev, "rows": rows}, open(a0.out, "w"), indent=1)
print("ZZDIAG_DONE", flush=True)
