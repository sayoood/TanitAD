"""diag_i0.py -- per-clip split of ADD175's failed i0 (coordinator diagnostic, decides nothing). For every MID/FAR read clip: fraction of token values equal to
the cache and max |diff|, tagged by where the clip's frames came from (packed in place from train600-256, or newly built from shipped mp4, or eval).
Run on box 2: PY -I diag_i0.py  -> D:/tanitad/encdist/run/tokens/E0/DIAG_I0.json"""
import json, os, numpy as np, torch
R = "D:/tanitad/encdist"
sel = np.load(f"{R}/work/S2_SEL.npz", allow_pickle=True)
t600 = {f.split(".")[0] for f in os.listdir("D:/tanitad/data/train600-256")}
out = {}
for name in ("MID", "FAR"):
    tok = np.load(f"{R}/run/tokens/E0/DEP2_{name}.f16", mmap_mode="r")
    clips, ci, t = sel[f"{name}_clips"], np.asarray(sel[f"{name}_clip_idx"]), np.asarray(sel[f"{name}_t"]).astype(int)
    per = []
    for j in np.unique(ci):
        c = str(clips[j]); ix = np.where(ci == j)[0]
        p = f"D:/tanitad/cache_full/train/clips/{c}.pt"
        if not os.path.isfile(p):
            per.append({"clip": c, "src": "no-cache"}); continue
        ref = torch.load(p, map_location="cpu", weights_only=True)["pool8x20"][t[ix]].float().numpy()
        mine = np.asarray(tok[ix], dtype=np.float32)
        d = np.abs(mine - ref)
        per.append({"clip": c, "src": "train600" if c in t600 else "built", "n": int(len(ix)), "frac_equal": float((d == 0).mean()), "max_abs": float(d.max())})
    agg = {}
    for s in ("train600", "built"):
        q = [x for x in per if x.get("src") == s]
        if q:
            agg[s] = {"clips": len(q), "exact_clips": sum(x["max_abs"] == 0.0 for x in q), "mean_frac_equal": float(np.mean([x["frac_equal"] for x in q])),
                      "min_frac_equal": float(min(x["frac_equal"] for x in q))}
    out[name] = {"by_source": agg, "per_clip": per}
    print(name, json.dumps(agg), flush=True)
json.dump(out, open(f"{R}/run/tokens/E0/DIAG_I0.json", "w"), indent=1)
