"""pool.py -- card ADD163 arm POOL-400: TRAIN-200 followed by TRAIN-B, concatenated (states and labels), with controls kP1, kP2, kP4.

  python -I pool.py   -> C:/Users/Admin/wua_work/pool400/ext/WUA_RH_s<k>.npz, _tokgrid.npy, .json ; pool400/labels/WUA_LABELS.npz (+ .json) ; pool400/KP.json

Nothing is re-extracted or recomputed: every pooled array is the TRAIN-200 rows followed by the TRAIN-B rows; TRAIN-B's clip_idx is offset by 200.
"""
import hashlib, json, os, sys
sys.dont_write_bytecode = True
import numpy as np

sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua")
W = "C:/Users/Admin/wua_work"
SRC = (f"{W}/train", f"{W}/trainb")
OUT = f"{W}/pool400"
SEEDS = (0, 1, 2)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def cat(a, b, k):
    if k == "clip_idx":
        return np.concatenate([a[k], b[k] + len(a["clips"])]).astype(a[k].dtype)
    return np.concatenate([a[k], b[k]])


def eq(x, y):
    if x.dtype.kind == "f":
        return bool(x.shape == y.shape and ((x == y) | (np.isnan(x) & np.isnan(y))).all())
    return bool(x.shape == y.shape and (x == y).all())


def main():
    os.makedirs(OUT + "/ext", exist_ok=True)
    os.makedirs(OUT + "/labels", exist_ok=True)
    kp = {"kP1": {}, "kP2": {}, "kP4": {}}
    for s in SEEDS:
        A, B = (np.load(f"{d}/ext/WUA_RH_s{s}.npz") for d in SRC)
        assert A.files == B.files
        arrs = {k: cat(A, B, k) for k in A.files}
        p = f"{OUT}/ext/WUA_RH_s{s}.npz"
        np.savez(p, **arrs)
        ga, gb = (np.load(f"{d}/ext/WUA_RH_s{s}_tokgrid.npy", mmap_mode="r") for d in SRC)
        gp = f"{OUT}/ext/WUA_RH_s{s}_tokgrid.npy"
        G = np.lib.format.open_memmap(gp, mode="w+", dtype=ga.dtype, shape=(ga.shape[0] + gb.shape[0],) + ga.shape[1:])
        for lo in range(0, ga.shape[0], 4096):
            hi = min(lo + 4096, ga.shape[0])
            G[lo:hi] = ga[lo:hi]
        for lo in range(0, gb.shape[0], 4096):
            hi = min(lo + 4096, gb.shape[0])
            G[ga.shape[0] + lo:ga.shape[0] + hi] = gb[lo:hi]
        G.flush(); del G
        # kP1: read back and compare with the sources
        R = np.load(p)
        na = len(A["clip_idx"])
        ok = {}
        for k in A.files:
            if k == "clip_idx":
                ok[k] = eq(R[k][:na], A[k]) and eq(R[k][na:] - 200, B[k])
            elif k == "clips":
                ok[k] = eq(R[k][:200], A[k]) and eq(R[k][200:], B[k])
            else:
                ok[k] = eq(R[k][:na], A[k]) and eq(R[k][na:], B[k])
        Gr = np.load(gp, mmap_mode="r")
        gok = Gr.shape[0] == na + gb.shape[0]
        for lo in range(0, na, 4096):
            gok &= bool(np.array_equal(Gr[lo:min(lo + 4096, na)], ga[lo:lo + 4096]))
        for lo in range(0, gb.shape[0], 4096):
            gok &= bool(np.array_equal(Gr[na + lo:na + lo + 4096], gb[lo:lo + 4096]))
        ok["tokgrid"] = bool(gok)
        n_distinct = len(set(str(c) for c in R["clips"]))
        kp["kP1"][f"s{s}"] = {"arrays_equal": ok, "n_rows": int(len(R["clip_idx"])), "n_distinct_clips": n_distinct,
                              "PASS": bool(all(ok.values()) and n_distinct == 400)}
        info = {"card": "ADD163", "arm": "POOL-400", "seed": s, "sources": [f"{d}/ext/WUA_RH_s{s}.npz" for d in SRC],
                "source_npz_sha256": [json.load(open(f"{d}/ext/WUA_RH_s{s}.json"))["npz_sha256"] for d in SRC],
                "n_clips": 400, "n_frames": int(len(R["clip_idx"])), "npz_sha256": sha(p), "tool_sha256": sha(os.path.abspath(__file__))}
        json.dump(info, open(f"{OUT}/ext/WUA_RH_s{s}.json", "w"), indent=1)
        del Gr, ga, gb
    # labels
    LA, LB = (np.load(f"{d}/labels/WUA_LABELS.npz", allow_pickle=True) for d in SRC)
    assert LA.files == LB.files and list(LA["names"]) == list(LB["names"])
    L = {}
    for k in LA.files:
        L[k] = LA[k] if k == "names" else cat(LA, LB, k)
    lp = f"{OUT}/labels/WUA_LABELS.npz"
    np.savez(lp, **L)
    R = np.load(lp, allow_pickle=True)
    E = np.load(f"{OUT}/ext/WUA_RH_s0.npz")
    na = len(LA["clip_idx"])
    kp2 = {"Y_equal": eq(R["Y"][:na], LA["Y"]) and eq(R["Y"][na:], LB["Y"]),
           "names_equal": list(R["names"]) == list(LA["names"]),
           "aligned_with_ext": bool((R["clips"] == E["clips"]).all() and (R["clip_idx"] == E["clip_idx"]).all() and (R["t"] == E["t"]).all())}
    kp2["PASS"] = bool(all(kp2.values()))
    kp["kP2"] = kp2
    ig = [str(n) for n in R["names"]].index("lead_gap")
    ip = [str(n) for n in R["names"]].index("lead_present")
    json.dump({"card": "ADD163", "arm": "POOL-400", "sha256": sha(lp), "n_frames": int(len(R["clip_idx"])), "n_gap": int(np.isfinite(R["Y"][:, ig]).sum()),
               "lead_present_share": float(np.nanmean(R["Y"][:, ip])),
               "clips_with_a_lead": int(len(set(R["clip_idx"][np.isfinite(R["Y"][:, ig])].tolist()))), "tool_sha256": sha(os.path.abspath(__file__))},
              open(lp + ".json", "w"), indent=1)
    # kP4: folds by clip id hash
    import wua_a1 as A1
    fp = A1.fold_of([str(c) for c in E["clips"]])
    fa = A1.fold_of([str(c) for c in LA["clips"]])
    fb = A1.fold_of([str(c) for c in LB["clips"]])
    kp["kP4"] = {"PASS": bool((fp[:200] == fa).all() and (fp[200:] == fb).all()), "fold_counts": np.bincount(fp, minlength=5).tolist()}
    kp["PASS"] = bool(all(v["PASS"] for v in kp["kP1"].values()) and kp["kP2"]["PASS"] and kp["kP4"]["PASS"])
    json.dump(kp, open(f"{OUT}/KP.json", "w"), indent=1)
    print(json.dumps(kp, indent=1))
    return 0 if kp["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
