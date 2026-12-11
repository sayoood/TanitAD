"""diag_i0b.py -- which ROWS of ADD175's i0 differ, and does each sit in its episode's final partial batch of 8 (the cache builder's last, short batch)? Decides nothing."""
import json, numpy as np, torch
R = "D:/tanitad/encdist"
sel = np.load(f"{R}/work/S2_SEL.npz", allow_pickle=True)
d = json.load(open(f"{R}/run/tokens/E0/DIAG_I0.json"))
res = []
for name in ("MID", "FAR"):
    tok = np.load(f"{R}/run/tokens/E0/DEP2_{name}.f16", mmap_mode="r")
    clips, ci, t = sel[f"{name}_clips"], np.asarray(sel[f"{name}_clip_idx"]), np.asarray(sel[f"{name}_t"]).astype(int)
    bad = {x["clip"] for x in d[name]["per_clip"] if x.get("max_abs", 0) > 0}
    for j in np.unique(ci):
        c = str(clips[j])
        if c not in bad:
            continue
        p = torch.load(f"D:/tanitad/cache_full/train/clips/{c}.pt", map_location="cpu", weights_only=True)["pool8x20"]
        T = int(p.shape[0]); last0 = (T // 8) * 8
        for i in np.where(ci == j)[0]:
            diff = np.abs(np.asarray(tok[i], np.float32) - p[t[i]].float().numpy())
            if diff.max() > 0:
                res.append({"bin": name, "clip": c, "t": int(t[i]), "T": T, "in_last_partial_batch": bool(t[i] >= last0 and T % 8 != 0), "frac_equal_row": float((diff == 0).mean())})
for r in res:
    print(r)
print("rows differing", len(res), "in last partial batch", sum(r["in_last_partial_batch"] for r in res))
json.dump(res, open(f"{R}/run/tokens/E0/DIAG_I0B.json", "w"), indent=1)
