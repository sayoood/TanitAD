#!/usr/bin/env python3
"""ep3_dino_feats -- E-P3 (REFe venv, GPU): frozen DINOv3 ViT-L/16 patch tokens on the NOW frame of the same 416x1024 stitch, sampled at the same query pixels with the same rule.
Weights: REFe C1 container `backbone.*` (base tensors frozen in training) with every LoRA `.B` ZEROED = the frozen pretrained trunk (max|B| before zeroing is recorded)."""
import argparse, hashlib, json, os, sys, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--pix", required=True); ap.add_argument("--bank", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--c1", default="/workspace/refe/ckpt/p5c/c1/model_final.pt"); ap.add_argument("--refe-code", default="/workspace/refe/code")
ap.add_argument("--bs", type=int, default=8); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, a.refe_code)
import torch, torch.nn.functional as Fn
from model import REFeConfig, VitS16
cfg = REFeConfig.for_backbone("vitl16"); bb = VitS16(cfg)
sd = torch.load(a.c1, map_location="cpu", weights_only=False)["model"]
r = bb.load_state_dict({k[9:]: v for k, v in sd.items() if k.startswith("backbone.")}, strict=True)
mxB = max(float(p.abs().max()) for n, p in bb.named_parameters() if n.endswith(".B"))
with torch.no_grad():
    for n, p in bb.named_parameters():
        if n.endswith(".B"):
            p.zero_()
assert max(float(p.abs().max()) for n, p in bb.named_parameters() if n.endswith(".B")) == 0.0
DEV = "cuda" if torch.cuda.is_available() else "cpu"; DT = torch.bfloat16 if DEV == "cuda" else torch.float32
bb = bb.to(DEV).eval().to(DT); del sd
z = np.load(a.pix); toks = [str(t) for t in z["tokens"]]; col, row, val = z["col"], z["row"], z["valid"]
if a.limit:
    toks = toks[:a.limit]; col, row, val = col[:a.limit], row[:a.limit], val[:a.limit]
idx = json.load(open(os.path.join(a.bank, "index.json")))["tokens"]
mm = {}; out = np.zeros((len(toks), col.shape[1], 1024), np.float16); t0 = time.time()
def frame(t):
    r_ = idx[t]
    if r_["file"] not in mm:
        mm.clear(); mm[r_["file"]] = np.load(os.path.join(a.bank, r_["file"]), mmap_mode="r")
    arr = np.ascontiguousarray(mm[r_["file"]][r_["rows"]])
    assert hashlib.sha256(arr.tobytes()).hexdigest()[:16] == r_["sha256"], f"bank sha mismatch {t}"
    return arr[-1]                                                       # NOW frame [416,1024,3] uint8
order = sorted(range(len(toks)), key=lambda i: idx[toks[i]]["file"])    # file-local reads
for s in range(0, len(order), a.bs):
    ii = order[s:s + a.bs]
    x = torch.from_numpy(np.stack([frame(toks[i]) for i in ii])).to(DEV).permute(0, 3, 1, 2).float() / 255.0
    with torch.no_grad():
        tok = bb(x.to(DT))                                   # [B,1664,1024]
    fm = tok.float().transpose(1, 2).reshape(len(ii), 1024, 26, 64)
    g = torch.tensor(np.stack([np.stack([(col[i] + 0.5) / 1024 * 2 - 1, (row[i] + 0.5) / 416 * 2 - 1], -1) for i in ii]), dtype=torch.float32, device=DEV)[:, None]
    f = Fn.grid_sample(fm, g, mode="bilinear", padding_mode="border", align_corners=False)[:, :, 0, :].transpose(1, 2)   # [B,56,1024]
    f = f * torch.as_tensor(val[ii], device=DEV)[:, :, None]
    out[ii] = f.half().cpu().numpy()
    if (s // a.bs) % 50 == 0:
        print(f"  {s}/{len(order)} {time.time()-t0:.0f}s", flush=True)
np.savez(a.out, tokens=np.array(toks), feat=out, lora_B_max_before_zeroing=mxB)
print("ZZDINOFEATS", json.dumps({"n": len(toks), "wall_s": round(time.time() - t0, 1), "lora_B_max_before_zeroing": mxB}), flush=True)
