#!/usr/bin/env python3
"""add176_c1b.py -- card ADD176 control c1b (same encoder, two devices): this pod's 4 x 10 re-encode of row 253's read clips against box 2's.
Box 2's tokens are not on the pod, but their file hashes are banked (HF bank encdist/n2/tokens/E1_s0/reencode4.json: bins MID 5,625 rows / FAR 736 rows, ``f16_sha256`` of DEP4_<bin>.f16).
This tool writes the pod's DEP4_<bin>.f16 in the SAME layout (.npy float16 [N, 40, 1024], fp8 values widened, rows in S2_SEL.npz's order) and reports sha256 equality (the bar: identical, max abs 0.0),
or, when a reference token file is given, the row-wise max abs and unequal fraction (the cross-device figure to report beside c1).
  python add176_c1b.py --arm E1_s0 --lora <file> --sel S2_SEL.npz --v2ep <dir of <clip>.v2ep.pt> --out <dir> [--ref-sha MID=<hex> FAR=<hex>] [--ref-f16 MID=<file> ...] [--bins MID,FAR] [--device cuda]
GPU: run under the flock (add176_run.gpu_step) -- this file never takes it. The frames come from the pod's production-builder v2ep files (the same PNG bytes box 2's slim files carry, IF the builder is deterministic across machines: that is part of what c1b tests)."""
import argparse, hashlib, json, os, sys, time
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
for p in (_H, os.environ.get("ADD176_ENCDIST", _H + "/encdist")):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np
import torch


def encode_bin(enc, name, clips, clip_idx, t, v2ep_dir, out_dir, pool, E, RE, LenFn):
    """Rows of one bin -> <out_dir>/DEP4_<name>.f16 (float16 [N, 40, D]); returns the file's sha256."""
    mm, cur, fr = None, None, None
    for j in np.unique(clip_idx):
        ix = np.where(clip_idx == j)[0]
        c = str(clips[j]); steps = [int(x) for x in t[ix]]
        o = torch.load(f"{v2ep_dir}/{c}.v2ep.pt", map_location="cpu", weights_only=False)
        n = E.n_cache_frames(o)
        tok = RE.encode_clip_rows(enc, lambda cl, st, o=o: E.decode_cache_frames(o, st), c, steps, pool, LenFn(n))
        if mm is None:
            mm = np.lib.format.open_memmap(f"{out_dir}/DEP4_{name}.f16", mode="w+", dtype=np.float16, shape=(len(t), tok.shape[1], tok.shape[2]))
        mm[ix] = tok.float().numpy().astype(np.float16)
    mm.flush(); del mm
    h = hashlib.sha256()
    with open(f"{out_dir}/DEP4_{name}.f16", "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def compare_files(mine, ref):
    a = np.load(mine, mmap_mode="r"); b = np.load(ref, mmap_mode="r")
    mx, neq, tot = 0.0, 0, 0
    for i in range(0, a.shape[0], 256):
        x, y = a[i:i + 256].astype(np.float32), b[i:i + 256].astype(np.float32)
        mx = max(mx, float(np.abs(x - y).max())); neq += int((x != y).sum()); tot += x.size
    return {"max_abs": mx, "unequal_fraction": neq / max(tot, 1), "exact": neq == 0}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True); ap.add_argument("--lora", default=None); ap.add_argument("--sel", required=True); ap.add_argument("--v2ep", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--bins", default="MID,FAR"); ap.add_argument("--device", default="cuda")
    ap.add_argument("--ref-sha", nargs="*", default=[]); ap.add_argument("--ref-f16", nargs="*", default=[])
    a = ap.parse_args(argv)
    import encdist_core as C, encdist_reencode as RE, encdist_reencode4 as R4
    import add176_encode as EN
    enc = C.build_encoder(0, a.device, quantize=True)
    if a.lora:
        RE.load_lora(enc, a.lora)
    enc.eval()
    sel = np.load(a.sel, allow_pickle=True)
    os.makedirs(a.out, exist_ok=True)
    ref_sha = dict(x.split("=") for x in a.ref_sha); ref_f16 = dict(x.split("=") for x in a.ref_f16)
    res = {"arm": a.arm, "tool": "add176_c1b", "bins": {}, "started": time.strftime("%FT%TZ", time.gmtime())}
    for name in a.bins.split(","):
        h = encode_bin(enc, name, sel[f"{name}_clips"], np.asarray(sel[f"{name}_clip_idx"]), np.asarray(sel[f"{name}_t"]).astype(int), a.v2ep, a.out, R4.make_pool(False), C.E, RE, EN.LenFn)
        r = {"f16_sha256": h, "rows": int(len(sel[f"{name}_t"]))}
        if name in ref_sha:
            r["equals_reference_sha"] = (h == ref_sha[name])
        if name in ref_f16:
            r["vs_reference_file"] = compare_files(f"{a.out}/DEP4_{name}.f16", ref_f16[name])
        res["bins"][name] = r
    res["PASS"] = all(b.get("equals_reference_sha", b.get("vs_reference_file", {}).get("exact", False)) for b in res["bins"].values())
    json.dump(res, open(f"{a.out}/c1b.json", "w"), indent=1)
    print(json.dumps(res), flush=True)
    return 0 if res["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
