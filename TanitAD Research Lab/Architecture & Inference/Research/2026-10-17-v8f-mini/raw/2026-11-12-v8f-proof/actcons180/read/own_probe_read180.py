"""own_probe_read180.py -- ADD180 build, reach diagnosis (beside, decides nothing; T0): a FROZEN training probe's own reading of the A4 longitudinal counterfactual on eval-141.
Copy of anticopy/read2/frozen_probe_read_a157.py's computation (unedited), generalised to any extraction, probe file and level:
  rows lonp|<L>|<k>, lonm|<L>|<k> of the extraction (offset +-1 m/s^2), meas = g(Zp) - g(Zm), expected = -2.0 h^2 / 2 (h = 2.0 s), slope = sum(meas) / sum(expected),
  clip-cluster bootstrap with wua_a1.boot_w; plus the probe's R^2 on the arm's own encoded states (lead gap 0..60 m).
  python -I own_probe_read180.py --out <json> --item <label>=<ext.npz>=<probe.pt>=<level> [--item ...]       (level 2 reads L2 k5, level 1 reads L1 k10)"""
import argparse, hashlib, json, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np
import torch
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua")
import wua_a1 as A1  # noqa: E402

K = {1: 10, 2: 5}
STRIDE = {1: 1, 2: 2}
DT = 0.2


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def read(ext, probe, level, Lb):
    names = list(Lb["names"]); Y = Lb["Y"]
    P = torch.load(probe, weights_only=False)
    w = P["w"].double().numpy(); b0 = float(P["b"])
    E = np.load(ext)
    assert (E["clip_idx"] == Lb["clip_idx"]).all() and (E["t"] == Lb["t"]).all()
    ci_all, t_all = E["clip_idx"], E["t"].astype(int)
    nc = len(E["clips"])
    key = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(ci_all, t_all))}
    Z = E[f"L{level}"].astype(np.float64)
    g = Z @ w + b0
    y = Y[:, names.index("lead_gap")]
    ok = np.isfinite(y) & (y >= 0) & (y <= 60) & np.isfinite(g)
    r2 = float(1 - ((y[ok] - g[ok]) ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum())
    rk = list(E["roll_keys"]); R = E["roll"].astype(np.float64)
    ac, at = E["anc_clip"].astype(int), E["anc_t"].astype(int)
    i0 = np.array([key[(c, t)] for c, t in zip(ac, at)])
    k = K[level]
    h = k * STRIDE[level] * DT
    Zp, Zm = R[rk.index(f"lonp|{level}|{k}")], R[rk.index(f"lonm|{level}|{k}")]
    y0 = y[i0]
    okk = np.isfinite(Zp).all(1) & np.isfinite(Zm).all(1) & np.isfinite(y0)
    meas = (Zp[okk] @ w) - (Zm[okk] @ w)
    exp_ = np.full(okk.sum(), -(2.0) * h ** 2 / 2)
    cc = ac[okk]
    sm = np.bincount(cc, weights=meas, minlength=nc); se = np.bincount(cc, weights=exp_, minlength=nc)
    W = A1.boot_w(nc)
    sl = (W @ sm) / (W @ se)
    return {"ext": ext, "probe": probe, "probe_sha256": sha(probe), "level": level, "cell": f"L{level}|k{k}", "probe_R2_eval141_states": r2,
            "own_probe_slope": float(sm.sum() / se.sum()), "ci": [float(np.nanpercentile(sl, 2.5)), float(np.nanpercentile(sl, 97.5))],
            "n": int(okk.sum()), "n_clips": int(len(np.unique(cc)))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--item", action="append", required=True)
    a = ap.parse_args(argv)
    Lb = np.load(A1.LAB)
    out = {"item": "a frozen training probe's own A4 counterfactual reading on eval-141 (beside, decides nothing)", "tier": "T0", "tool_sha256": sha(os.path.abspath(__file__)), "arms": {}}
    for it in a.item:
        label, ext, probe, level = it.split("=")
        out["arms"][label] = read(ext, probe, int(level), Lb)
        x = out["arms"][label]
        print(f"{label} {x['cell']} own-probe slope {x['own_probe_slope']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}] R2 {x['probe_R2_eval141_states']:.3f}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
