"""Simulated front pictures next to the real ones of the same scene (present moment). sim_look.py WORK OUT.png"""
import glob, json, sys
import numpy as np, torch
from PIL import Image
O = sys.argv[1]; s = json.load(open(f"{O}/data/openscene/sample.json")); ix = json.load(open(f"{O}/bank/index.json"))["tokens"]; mm = np.load(f"{O}/bank/frames_s00.npy", mmap_mode="r"); rows = []; rep = json.load(open(f"{O}/bank/BUILD_REPORT.json")); print({k: rep[k] for k in ("wall_s", "stitch_s", "n_frames")})
import os
for t in s["tokens"]:
    r = s["real_scene"][t].split("-")[0]; p = f"/home/nvidia/r8ns/nt/v2ep_a1/navtrain-{r}.v2ep.pt"
    if not os.path.exists(p): continue
    d = torch.load(p, map_location="cpu", weights_only=False)
    if not rows: print({k: (tuple(v.shape), str(v.dtype)) if hasattr(v, "shape") else str(type(v))[:40] for k, v in d.items()} if isinstance(d, dict) else type(d))
    L = d["jpeg_len"].tolist(); B = d["jpeg_buf"].numpy().tobytes(); f = [B[sum(L[:-1]):sum(L)]]
    for k, v in ():
        if isinstance(v, (list, tuple)) and v and isinstance(v[0], (bytes, bytearray)): f = v; name = k
        elif hasattr(v, "dtype") and v.ndim == 4: f = v; name = k
    rows.append((r, np.asarray(mm[ix[t]["rows"][3]]), f, ix[t]["observed_frac"], ix[t]["mean_px"])); 
    if len(rows) == 3: break
im = []
import io
for r, a, f, o, m in rows:
    b = None
    if f is not None:
        q = f[-1] if len(f) else None; b = np.asarray(Image.open(io.BytesIO(bytes(q))).convert("RGB")) if isinstance(q, (bytes, bytearray)) else np.asarray(q)
        if b.shape[0] == 3: b = b.transpose(1, 2, 0)
        b = np.asarray(Image.fromarray(b.astype(np.uint8)).resize((1024, 416)))
    print(r, "seen part", o, "mean", m, None if b is None else b.shape); im.append(np.concatenate([a, b if b is not None else np.zeros_like(a)], 1))
Image.fromarray(np.concatenate(im, 0)).resize((1536, 312 * len(im))).save(sys.argv[2])
