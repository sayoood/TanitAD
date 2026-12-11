"""overlap173.py -- card ADD173 sizing, before the freeze, on eval-141 data ADD169 already read (deployed-frame tokens, local E: cache):
why does ADD171's real planted oracle read about half of what a clip-level feature of the same structure gives (power173 control kS)?
Hypothesis H-OVL: the planted feature s (train171.plant_signal, unedited) overlaps with EGO, so the EGO ridge on the planted label absorbs
part of the planted term and the read can only add the rest. Per bin EVAL-NEAR / EVAL-MID / EVAL-FAR:
  r2_s_on_ego : out-of-fold R^2 of s from the EGO ridge;   corr_s_y : corr(s, lead_gap)
  oracle_s    : ADD171's planted oracle (label + 0.5 sd s; EGO ridge + OOF ridge on s)
  oracle_perp : the same with s replaced by s_perp = s minus its out-of-fold EGO prediction, re-z-scored (planted and read on s_perp)
  oracle_syn  : a synthetic clip-level feature (between-clip share 0.92, rng 1000) on the same rows, the power173 reference
  python -I overlap173.py -> C:/Users/Admin/wua_work/add173/OVERLAP.json
"""
import json, os, sys, time
sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua/add173"); sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua/add171"); sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua/add169")
import train171 as T  # noqa: E402  (unedited: plant_signal, CACHE)
import crop169 as C9  # noqa: E402  (unedited: build_rows, BINS, LAB)
import power173 as PW  # noqa: E402  (oracle, synth_s)
A1 = T.A1


def main():
    t0 = time.time(); R, lsha = C9.build_rows(); clips = [str(c) for c in R["clips"]]
    L = np.load(C9.LAB, allow_pickle=True); names = [str(x) for x in L["names"]]; gap = L["Y"][:, names.index("lead_gap")]
    out = {"card": "ADD173", "step": "overlap (pre-freeze, eval-141 DEP)", "labels_sha256": lsha, "bins": {}}
    import torch
    for arm in C9.BINS:
        rows = R[arm]; ci0 = R["clip_idx"][rows]; t = R["t"][rows]; EG = R["egoh"][rows]; y = gap[rows].astype(np.float64)
        X = np.empty((len(rows), 160, 1024), np.float32); cache = {}
        for k in range(len(rows)):
            c = clips[ci0[k]]
            if c not in cache:
                cache = {c: torch.load(f"{T.CACHE}/{c}.pt", weights_only=False, map_location="cpu")["pool8x20"].float().numpy()}
            X[k] = cache[c][int(t[k])]
        del cache
        s = T.plant_signal(X); del X
        uc = np.unique(ci0); remap = {c: j for j, c in enumerate(uc)}; ci = np.array([remap[c] for c in ci0]); cl = [clips[c] for c in uc]
        fo = A1.fold_of(cl)[ci]
        ps = A1.oof_ridge(EG, s, ci, fo); r2 = 1 - ((s - ps) ** 2).sum() / ((s - s.mean()) ** 2).sum()
        sp = s - ps; sp = (sp - sp.mean()) / sp.std()
        between = float(np.var([s[ci == j].mean() for j in range(len(uc))]) / s.var())
        res = {"n_rows": int(len(rows)), "n_clips": int(len(uc)), "r2_s_on_ego": float(r2), "corr_s_y": float(np.corrcoef(s, y)[0, 1]),
               "s_between_clip_share": between}
        for key, f in (("oracle_s", s), ("oracle_perp", sp), ("oracle_syn", PW.synth_s(ci, 0))):
            dl, cint = PW.oracle(y + 0.5 * y.std() * f, f, EG, ci, cl); res[key] = {"delta": dl, "ci": cint}
        out["bins"][arm] = res
        print(arm, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}), f"{time.time() - t0:.0f}s", flush=True)
    import psutil
    out["peak_wset_MB"] = round(psutil.Process().memory_info().peak_wset / 2 ** 20, 1); out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open("C:/Users/Admin/wua_work/add173/OVERLAP.json", "w"), indent=1)


if __name__ == "__main__":
    main()
