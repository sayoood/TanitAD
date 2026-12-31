"""HAct timing trial on Thor (PI go 2026-12-24: 30 minutes at most). Measures cost only; trains nothing that is kept, writes no checkpoint.
usage: trial.py encode|label|step|latency OUT.json [CODE_DIR]"""
import glob, gzip, io, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, "/home/nvidia/hact/stack")
NT = "/home/nvidia/r8ns/nt/"
mode, out = sys.argv[1], sys.argv[2]
rec = json.load(open(out)) if os.path.exists(out) else {}
rng = np.random.default_rng(0)


def save(k, v):
    rec[k] = v
    json.dump(rec, open(out, "w"), indent=1)
    print(k, json.dumps(v), flush=True)


def frames(n):
    from PIL import Image
    fs = sorted(glob.glob(NT + "v2ep_a1/navtrain-*.v2ep.pt"))
    fs = [fs[i] for i in rng.choice(len(fs), n, replace=False)]
    ims, t0 = [], time.time()
    for f in fs:
        d = torch.load(f, map_location="cpu", weights_only=False)
        b = d["jpeg_buf"][: int(d["jpeg_len"][0])].numpy().tobytes()
        ims.append(np.asarray(Image.open(io.BytesIO(b)).convert("RGB")))
    return np.stack(ims), (time.time() - t0) / n


if mode == "encode":
    import timm
    ims, dec = frames(64)
    m = timm.create_model("vit_large_patch16_dinov3", pretrained=False, dynamic_img_size=True, num_classes=0).eval().cuda().to(torch.bfloat16)
    x = torch.from_numpy(ims).permute(0, 3, 1, 2).cuda().to(torch.bfloat16) / 255
    r = {"image": list(ims.shape[1:]), "decode_s_per_frame_1_thread": round(dec, 4)}
    with torch.inference_mode():
        for bs in (8, 16, 32):
            m.forward_features(x[:bs])
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(4):
                y = m.forward_features(x[:bs])
            torch.cuda.synchronize()
            r[f"s_per_frame_b{bs}"] = round((time.time() - t) / 4 / bs, 5)
    r["tokens"] = list(y.shape)
    save("encode", r)

if mode == "label":
    sys.path.insert(0, NT + "launch_tree/stack")
    for q in ("taniteval", ""):
        sys.path.insert(0, NT + "launch_tree/" + q)
    import importlib.util
    sp = importlib.util.spec_from_file_location("lab", NT + "launch_tree/stack/tanitad/refs/refcv10_labeller.py")
    L = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(L)
    ix = json.load(gzip.open(NT + "TOKEN_INDEX_A1.json.gz"))["index"]
    toks = [t for t in ix if os.path.exists(NT + f"v2ep_a1/navtrain-{t}.v2ep.pt")]
    pick = [toks[i] for i in rng.choice(len(toks), 60, replace=False)]
    metas, fans = [], []
    for t in pick:
        p = glob.glob(f"/home/nvidia/r8ns/navtrain_full/metric_cache_navtrain/{ix[t]['log']}/*/{t}/metric_cache.pkl")
        if not p:
            continue
        d = torch.load(NT + f"v2ep_a1/navtrain-{t}.v2ep.pt", map_location="cpu", weights_only=False)
        po = d["poses"].numpy()
        r0 = int(d["nt"]["raw_now_row"])
        kn = np.stack([po[r0 + int(round(10 * s)), :2] for s in (0.5, 1, 1.5, 2, 3, 4, 5, 6)])
        sc = np.linspace(0.0, 1.4, 149)[:, None, None]
        fan = kn[None] * sc
        fan[..., 1] += np.linspace(-2, 2, 149)[rng.permutation(149)][:, None] * np.linspace(0.1, 1, 8)
        metas.append({"path": p[0]})
        fans.append(fan)
    lab = L.OnlineLabeller(backend="pdm", workers=10, code_dir=sys.argv[3], python="/home/nvidia/venvs/navsim-cpu/bin/python", n_cand=149, max_fail_frac=1.0)
    lab.label(metas[:10], np.stack(fans[:10]))                             # warm-up: workers import NAVSIM here
    lab.take_stats()
    t = time.time()
    y, mk, info = lab.label(metas[10:], np.stack(fans[10:]))
    w = time.time() - t
    n = len(metas) - 10
    s = lab.take_stats()
    lab.close()
    pdms = y[..., 0] * y[..., 1] * (5 * y[..., 4] + 5 * y[..., 2] + 2 * y[..., 3]) / 12
    save("label", {"scenes": n, "candidates": 149, "labelled": int(mk.sum()), "wall_s_per_scene_10_workers": round(w / n, 4), "cpu_s_per_scene": round(s["cpu_s"] / n, 3),
                   "best_of_synthetic_fan": round(float(pdms.max(1)[mk > 0].mean()), 4), "mean_of_synthetic_fan": round(float(pdms[mk > 0].mean()), 4), "reasons": info["reasons"][:3]})

if mode in ("step", "latency"):
    from tanitad.models import hact as H
    dev = "cuda"

    def data(c, b, k, nf):
        n = c.grid[0] * c.grid[1]
        t = torch.arange(1, 17, device=dev) * 0.5
        v = 3 + 10 * torch.rand(b, k + 1, 1, device=dev)
        xy = torch.stack([v * t, 0.02 * (torch.rand(b, k + 1, 1, device=dev) - 0.5) * v * t ** 2], -1)
        return dict(x=torch.randn(b, nf, n, c.d_in, device=dev), x_ok=(torch.rand(b, nf, device=dev) > 0.4).float().index_fill_(1, torch.tensor([1], device=dev), 1.0),
                    log_xy=xy[:, k], log_ok=torch.ones(b, 16, device=dev), nav=torch.eye(4, device=dev)[torch.arange(b) % 4], ego=torch.cat([v[:, k] / 10, torch.zeros(b, 2, device=dev)], -1),
                    cand=xy[:, :k, :12], base=torch.randn(b, k, device=dev), pdms=torch.rand(b, k, device=dev), sub={m: torch.rand(b, k, device=dev) for m in H.SUB}, cand_ok=torch.ones(b, k, device=dev),
                    lead=torch.randn(b, 7, 2, device=dev) * 5 + 20, lead_ok=torch.ones(b, 7, device=dev))

    if mode == "step":
        for fut, b, k in (("imagined", 32, 32), ("imagined", 32, 64), ("imagined", 16, 149), ("copy", 32, 32), ("copy", 32, 64)):
            torch.manual_seed(0)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            m = H.HAct(H.HActConfig(future=fut)).to(dev)
            opt = torch.optim.AdamW(m.parameters(), 2e-4, fused=True)
            q = data(m.cfg, b, k, 18)
            ts, lo = [], None
            try:
                for i in range(14):
                    torch.cuda.synchronize()
                    t = time.time()
                    with torch.autocast("cuda", torch.bfloat16):
                        lo = m.loss(q)
                    opt.zero_grad(set_to_none=True)
                    lo["total"].backward()
                    opt.step()
                    torch.cuda.synchronize()
                    ts.append(time.time() - t)
                save(f"step_{fut}_b{b}_k{k}", {"s_per_step_median": round(float(np.median(ts[4:])), 4), "ms_per_scene": round(1000 * float(np.median(ts[4:])) / b, 2),
                                               "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "params": m.built_levers()["params"], "loss_finite": bool(torch.isfinite(lo["total"]))})
            except torch.OutOfMemoryError as e:
                save(f"step_{fut}_b{b}_k{k}", {"oom": str(e)[:120]})
            del m, opt, q, lo
    else:
        for k in (32, 64, 149):
            m = H.HAct(H.HActConfig()).to(dev).eval()
            q = data(m.cfg, 1, k, 2)
            ts = []
            with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
                for i in range(60):
                    torch.cuda.synchronize()
                    t = time.time()
                    m.score(q["x"][:, 1], q["x"][:, 0], q["x_ok"][:, 0].bool(), q["nav"], q["ego"], q["cand"], q["base"])
                    torch.cuda.synchronize()
                    ts.append(1000 * (time.time() - t))
            ts = np.array(ts[10:])
            save(f"latency_k{k}", {"ms_median": round(float(np.median(ts)), 2), "ms_p95": round(float(np.percentile(ts, 95)), 2)})
