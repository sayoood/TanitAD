"""crop169.py -- card ADD169: frozen DINOv3 ViT-L/16 on a native-resolution centre crop of eval-141's front-wide frames, CPU, zero training.

  python -I crop169.py --smoke          # one clip, 8 frames at fixed g, crop + deployed geometry; reads no label
  python -I crop169.py --rows           # the arms' in-bin probe rows (ADD164's bins, wua_a1's EGO rows) -> ROWS.npz
  python -I crop169.py --ka             # kA: deployed-geometry re-encode of 40 frames vs the eval cache's pool4x10 (aligned and shifted by 1 s)
  python -I crop169.py --encode         # the crop for every row in ROWS.npz -> CROP_8x20.f16 / CROP_4x10.f16 memmaps (resumable per clip)
Geometry: 256 x 640 cylindrical (calib.cylindrical_rectify, per-clip f-theta intrinsics). Deployed f_ref 305.5774907 px/rad; the crop's f is 3 x f_ref
= 916.7324722 px/rad (about the native on-axis 918 to 928 px/rad), so the crop covers 40.0 x 16.0 degrees around the boresight at native scale.
Cached frame g = raw frame 2g = video frame nearest ts[0] + 0.2 g. Tokens: last_hidden_state minus the 5 special tokens = the 16 x 40 patch grid,
average-pooled over equal cells, row-major (the eval cache's rule) to 8 x 20 and 4 x 10.
"""
import argparse, hashlib, json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
import numpy as np

STACK = "E:/Projects/TanitAD/stack"
WUA = "F:/TanitAD-scratch/v8proof/wua"
WK = "C:/Users/Admin/wua_work"
OUT = f"{WK}/add169"
LAB = f"{WK}/labels/WUA_LABELS.npz"
EXT0 = f"{WK}/ext/WUA_RH_s0.npz"
B164 = f"{WUA}/add164/results"
CACHE = "E:/Projects/TanitAD-artifacts/sfresh_inputs/cache/eval/clips"
VID = "C:/Users/Admin/tanitad-data/physicalai/camera/camera_front_wide_120fov"
INTR = "C:/Users/Admin/tanitad-data/physicalai/calibration/physicalai_front_wide_intrinsics.csv"
MID = "facebook/dinov3-vitl16-pretrain-lvd1689m"
F_REF = 305.5774907364391
F_CROP = 3.0 * F_REF
BINS = {"EVAL-NEAR": (0.0, 30.0), "EVAL-MID": (30.0, 60.0), "EVAL-FAR": (60.0, np.inf)}
H_EGO = 10
THREADS = 4


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def peak_mb():
    try:
        import psutil
        return round(psutil.Process().memory_info().peak_wset / 2 ** 20, 1)
    except Exception:
        return None


def load_enc():
    import torch
    torch.set_num_threads(THREADS)
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(MID, local_files_only=True)
    m = AutoModel.from_pretrained(MID, local_files_only=True).eval()
    mean = torch.tensor(proc.image_mean).view(1, 3, 1, 1)
    std = torch.tensor(proc.image_std).view(1, 3, 1, 1)
    return m, mean, std, 1 + getattr(m.config, "num_register_tokens", 0)


def encode(frames, enc):
    """uint8 [n,3,256,640] -> (pool8x20 [n,160,1024], pool4x10 [n,40,1024]) float32."""
    import torch
    m, mean, std, ns = enc
    out8, out4 = [], []
    with torch.inference_mode():
        for j in range(0, frames.shape[0], 8):
            x = frames[j:j + 8].float() / 255.0
            h = m(pixel_values=(x - mean) / std).last_hidden_state[:, ns:, :]
            assert h.shape[1:] == (640, 1024)
            g = h.reshape(-1, 16, 40, 1024)
            out8.append(g.reshape(-1, 8, 2, 20, 2, 1024).mean((2, 4)).reshape(-1, 160, 1024))
            out4.append(g.reshape(-1, 4, 4, 10, 4, 1024).mean((2, 4)).reshape(-1, 40, 1024))
    return torch.cat(out8).numpy(), torch.cat(out4).numpy()


def intr_of():
    import pandas as pd
    D = pd.read_csv(INTR).drop_duplicates("clip_id")
    return {r.clip_id: r for r in D.itertuples()}


def frames_of(clip, gs, f, intr_row):
    """rectified uint8 [len(gs),3,256,640] for cached frames gs at focal f, plus the per-frame |video time - target| in s."""
    import av, torch
    import pandas as pd
    sys.path.insert(0, STACK)
    from tanitad.data.calib import CanonicalFrame, FThetaIntrinsics, cylindrical_rectify
    ts = pd.read_parquet(f"{VID}/{clip}.timestamps.parquet")["timestamp"].to_numpy() / 1e6
    tgt = ts[0] + 0.2 * np.asarray(gs, float)
    vi = np.abs(ts[None, :] - tgt[:, None]).argmin(1)
    dt = np.abs(ts[vi] - tgt)
    want = {int(v): k for k, v in enumerate(vi)}
    imgs = [None] * len(gs)
    with av.open(f"{VID}/{clip}.mp4") as c:
        for n, fr in enumerate(c.decode(video=0)):
            if n in want:
                a = fr.to_ndarray(format="rgb24")
                for k in [k for k, v in enumerate(vi) if v == n]:
                    imgs[k] = a
            if n > vi.max():
                break
    assert all(x is not None for x in imgs), f"{clip}: video frames missing"
    vid = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous()
    r = intr_row
    it = FThetaIntrinsics(poly=(r.fw_poly_0, r.fw_poly_1, r.fw_poly_2, r.fw_poly_3, r.fw_poly_4), cx=float(r.cx), cy=float(r.cy),
                          width=int(r.width), height=int(r.height), per_clip=True)
    out = cylindrical_rectify(vid, it, CanonicalFrame(height=256, width=640, f_ref=f, projection="cylindrical"))
    return out, dt, float(cylindrical_rectify.last_observed_frac)


def build_rows():
    """ADD164's arms on wua_a1's EGO rows: t >= 10 with a finite 33-dim ego history, lead_gap finite and inside the bin."""
    E = np.load(EXT0)
    L = np.load(LAB, allow_pickle=True)
    assert (E["clips"] == L["clips"]).all() and (E["clip_idx"] == L["clip_idx"]).all() and (E["t"] == L["t"]).all()
    names = [str(n) for n in L["names"]]; g = L["Y"][:, names.index("lead_gap")]
    ci, t = E["clip_idx"], E["t"].astype(int)
    v, acc, yr = E["v"], E["a"], E["yaw_rate"]
    N = len(ci); keep = t >= H_EGO
    egoh = np.full((N, 3 * (H_EGO + 1)), np.nan)
    for i in np.where(keep)[0]:
        sl = slice(i - H_EGO, i + 1)
        egoh[i] = np.concatenate([v[sl], acc[sl], yr[sl]])
    keep &= np.isfinite(egoh).all(1)
    out = {"clips": E["clips"], "clip_idx": ci, "t": t, "egoh": egoh, "keep": keep}
    for arm, (lo, hi) in BINS.items():
        out[arm] = np.where(keep & np.isfinite(g) & (g >= lo) & (g < hi))[0]
    return out, sha(LAB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--rows", action="store_true")
    ap.add_argument("--ka", action="store_true"); ap.add_argument("--encode", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    I = intr_of()
    if a.smoke:
        import torch
        clip = "01be5919-6e61-45ba-a193-5f447efb4b51"
        enc = load_enc(); t0 = time.time()
        res = {}
        for tag, f in (("crop", F_CROP), ("deployed", F_REF)):
            fr, dt, obs = frames_of(clip, list(range(20, 28)), f, I[clip])
            p8, p4 = encode(fr, enc)
            res[tag] = {"shape8": list(p8.shape), "shape4": list(p4.shape), "finite": bool(np.isfinite(p8).all()), "abs_mean": float(np.abs(p8).mean()),
                        "max_dt_s": float(dt.max()), "observed_frac": obs}
        C = torch.load(f"{CACHE}/{clip}.pt", weights_only=False, map_location="cpu")["pool4x10"][20:28].float().numpy()
        fr, _, _ = frames_of(clip, list(range(20, 28)), F_REF, I[clip]); _, p4 = encode(fr, enc)
        cos = [float((x.ravel() @ y.ravel()) / (np.linalg.norm(x) * np.linalg.norm(y))) for x, y in zip(p4, C)]
        res["deployed_vs_cache_cos"] = cos
        res["seconds"] = round(time.time() - t0, 1); res["peak_wset_MB"] = peak_mb()
        json.dump(res, open(f"{OUT}/SMOKE.json", "w"), indent=1); print(json.dumps(res, indent=1))
        return 0
    if a.rows:
        R, lsha = build_rows()
        np.savez(f"{OUT}/ROWS.npz", **{k: v for k, v in R.items()})
        info = {"labels_sha256": lsha, "n": {arm: int(len(R[arm])) for arm in BINS},
                "n_add164": {arm: int(json.load(open(f"{B164}/{arm}/a1/RESULT_A1_s0.json"))["cells"]["L1|lead_gap"]["n"]) for arm in BINS},
                "src_sha256_add164": {arm: json.load(open(f"{B164}/{arm}/labels/WUA_LABELS.npz.json"))["src_sha256"] for arm in BINS}}
        info["kL_PASS"] = all(info["n"][x] == info["n_add164"][x] and info["src_sha256_add164"][x] == lsha for x in BINS)
        json.dump(info, open(f"{OUT}/ROWS.json", "w"), indent=1); print(json.dumps(info, indent=1))
        return 0 if info["kL_PASS"] else 3
    R = np.load(f"{OUT}/ROWS.npz", allow_pickle=True)
    clips = [str(c) for c in R["clips"]]; ci, t = R["clip_idx"], R["t"]
    if a.ka:
        import torch
        enc = load_enc()
        far = R["EVAL-FAR"]; fc = sorted(set(clips[ci[i]] for i in far))[:20]
        pick = []
        for c in fc:
            gs = sorted(int(t[i]) for i in far if clips[ci[i]] == c)[:2]
            pick += [(c, g) for g in gs]
        al, sh, dts = [], [], []
        for c in fc:
            gs = [g for cc, g in pick if cc == c]
            fr, dt, _ = frames_of(c, gs, F_REF, I[c]); dts += dt.tolist()
            _, p4 = encode(fr, enc)
            C = torch.load(f"{CACHE}/{c}.pt", weights_only=False, map_location="cpu")["pool4x10"].float().numpy()
            for x, g in zip(p4, gs):
                cs = lambda y: float((x.ravel() @ y.ravel()) / (np.linalg.norm(x) * np.linalg.norm(y)))
                al.append(cs(C[g])); sh.append(cs(C[g + 5] if g + 5 < C.shape[0] else C[g - 5]))
        ka = {"n_frames": len(al), "median_cos_aligned": float(np.median(al)), "median_cos_shifted_1s": float(np.median(sh)),
              "min_cos_aligned": float(np.min(al)), "max_video_dt_s": float(np.max(dts)), "peak_wset_MB": peak_mb()}
        ka["PASS"] = bool(ka["median_cos_aligned"] >= 0.95 and ka["median_cos_shifted_1s"] < ka["median_cos_aligned"])
        json.dump(ka, open(f"{OUT}/KA.json", "w"), indent=1); print(json.dumps(ka, indent=1))
        return 0 if ka["PASS"] else 4
    if a.encode:
        enc = load_enc()
        allr = np.unique(np.concatenate([R[arm] for arm in BINS]))
        pos = {int(i): k for k, i in enumerate(allr)}
        np.save(f"{OUT}/CROP_ROWS.npy", allr)
        mode = "r+" if os.path.exists(f"{OUT}/CROP_8x20.f16") else "w+"
        M8 = np.lib.format.open_memmap(f"{OUT}/CROP_8x20.f16", mode=mode, dtype=np.float16, shape=(len(allr), 160, 1024))
        M4 = np.lib.format.open_memmap(f"{OUT}/CROP_4x10.f16", mode=mode, dtype=np.float16, shape=(len(allr), 40, 1024))
        done_p = f"{OUT}/CROP_DONE.json"
        done = json.load(open(done_p)) if os.path.exists(done_p) else {}
        byclip = {}
        for i in allr:
            byclip.setdefault(clips[ci[i]], []).append(int(i))
        t0 = time.time(); maxdt = 0.0; obs = []
        for n, (c, rows) in enumerate(sorted(byclip.items())):
            if c in done:
                continue
            gs = [int(t[i]) for i in rows]
            fr, dt, of = frames_of(c, gs, F_CROP, I[c]); maxdt = max(maxdt, float(dt.max())); obs.append(of)
            p8, p4 = encode(fr, enc)
            k = [pos[i] for i in rows]
            M8[k] = p8.astype(np.float16); M4[k] = p4.astype(np.float16); M8.flush(); M4.flush()
            done[c] = {"n": len(rows), "max_dt_s": float(dt.max())}
            json.dump(done, open(done_p, "w"))
            print(f"{time.strftime('%H:%M:%S', time.gmtime())}Z clip {n + 1}/{len(byclip)} {c} n={len(rows)} {time.time() - t0:.0f}s", flush=True)
        json.dump({"n_rows": int(len(allr)), "n_clips": len(byclip), "max_video_dt_s": max(v["max_dt_s"] for v in done.values()),
                   "observed_frac_crop": float(np.mean(obs)) if obs else None, "peak_wset_MB": peak_mb(),
                   "sha256_8x20": sha(f"{OUT}/CROP_8x20.f16"), "sha256_4x10": sha(f"{OUT}/CROP_4x10.f16")}, open(f"{OUT}/CROP.json", "w"), indent=1)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
