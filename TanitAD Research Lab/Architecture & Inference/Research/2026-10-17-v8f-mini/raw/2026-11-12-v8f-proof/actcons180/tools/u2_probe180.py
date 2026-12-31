"""u2_probe180.py -- ADD180 draft arm U2_s0: the encoder-response-direction probe at level 2 (CPU, no model training).

Same pairs as actcons_rh/tools/calib179.py (states cache actcons179/diag/states_s0_every4.npz, clips with j % 5 != 0, frames (f, f+10),
lead labels at raw frames 2f and 2f+20, lead == 1, gap 0..60 m).
  u      = sum(dz * dg) / sum(dg ** 2)   (wm_dim vector, regression of the state change on the gap change through the origin)
  w_u    = u / |u|^2, b = 0              (reads slope 1 on real changes, in-sample)
Calibration (the ADD179 way): clips split in two halves by clip (seeded permutation); u fitted on half A, c_u read on half B with a clip-cluster bootstrap
(B 2,000), and the swap; the pooled held-out c_u is the sum over both halves' held-out numerators / denominators. Final u on all clips; probe file = w_u / c_u_r
(c_u_r = 3 significant figures of the pooled held-out c_u), same format as PROBE179_RH_s0.pt (act_cons_rh.save_probe, meta copied).
Also: the all-clips in-sample slope (must be 1 by construction), cos(u, w_g0) with g0 = ADD157 PROBE_RH_s0, the base's reader ceiling is a property of the base (not recomputed).
"""
import argparse, hashlib, json, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/actcons_rh/tools")
import fit_probe as FP  # noqa: E402

DIAG = "F:/TanitAD-scratch/v8proof/actcons179/diag"
BASE_PROBE = "F:/TanitAD-scratch/v8proof/actcons_rh/probe/PROBE_RH_s0.pt"
P179 = "F:/TanitAD-scratch/v8proof/actcons179/probe/PROBE179_RH_s0.pt"
H = 10
B = 2000


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def boot(num, den, cl, rng):
    u, inv = np.unique(cl, return_inverse=True)
    sn, sd = np.bincount(inv, weights=num), np.bincount(inv, weights=den)
    c = float(sn.sum() / sd.sum())
    bs = []
    for _ in range(B):
        k = rng.integers(0, len(u), len(u))
        bs.append(sn[k].sum() / sd[k].sum())
    return c, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], len(u)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    FP.EVERY = 4
    sub, _, _ = FP.subset()
    z = np.load(FP.LEAD, allow_pickle=True)
    sh, kk, ld, gp = (np.asarray(z["sha12"]).astype(str), np.asarray(z["k"], np.int64),
                      np.asarray(z["lead"], np.int64), np.asarray(z["gap"], np.float64))
    sys.path.insert(0, os.path.join(FP.TREE, "stack"))
    from tanitad.models import act_cons_rh as ACR
    C = np.load(f"{DIAG}/states_s0_every4.npz")
    Z, CI, J = C["Z"].astype(np.float64), C["CI"], C["J"]
    P = torch.load(BASE_PROBE, weights_only=False)
    w0, b0 = P["w"].double().numpy(), float(P["b"])
    dz, dgs, cl = [], [], []
    for ci in np.unique(CI):
        if int(ci) % 5 == 0:
            continue
        r = sub[int(ci)]
        sel = sh == r["sha12"]
        lab = {int(k): float(x) for k, l, x in zip(kk[sel], ld[sel], gp[sel]) if l == 1 and np.isfinite(x) and FP.GAP_LO <= x <= FP.GAP_HI}
        m = CI == ci
        zj = dict(zip(J[m].astype(int), Z[m]))
        for f in zj:
            if f + H in zj and 2 * f in lab and 2 * (f + H) in lab:
                dz.append(zj[f + H] - zj[f]); dgs.append(lab[2 * (f + H)] - lab[2 * f]); cl.append(int(ci))
    dz, dg, cl = np.array(dz), np.array(dgs), np.array(cl)
    print("pairs", len(dg), "clips", len(np.unique(cl)), "Z", Z.shape, flush=True)

    def fit_u(msk):
        return (dz[msk] * dg[msk, None]).sum(0) / (dg[msk] ** 2).sum()

    def slope(w, msk):
        pr = dz[msk] @ w
        return pr * dg[msk], dg[msk] ** 2, cl[msk]

    rng = np.random.default_rng(180)
    uc = np.unique(cl)
    perm = rng.permutation(uc)
    A_set, B_set = set(perm[: len(uc) // 2].tolist()), set(perm[len(uc) // 2:].tolist())
    mA = np.array([c in A_set for c in cl]); mB = ~mA
    halves, nums, dens, cls = {}, [], [], []
    for name, fitm, evm in (("fitA_evalB", mA, mB), ("fitB_evalA", mB, mA)):
        u_ = fit_u(fitm)
        wu_ = u_ / (u_ @ u_)
        n_, d_, c_ = slope(wu_, evm)
        c, ci95, nc = boot(n_, d_, c_, rng)
        halves[name] = {"c_u_heldout": c, "ci": ci95, "n_clips_eval": nc, "n_pairs_eval": int(evm.sum()), "norm_u_fit": float(np.linalg.norm(u_))}
        nums.append(n_); dens.append(d_); cls.append(c_)
    n_, d_, c_ = np.concatenate(nums), np.concatenate(dens), np.concatenate(cls)
    c_pool, ci_pool, nc_pool = boot(n_, d_, c_, rng)
    # all-clips final u
    allm = np.ones(len(dg), bool)
    u = fit_u(allm)
    nu = float(u @ u)
    wu = u / nu
    n_in, d_in, c_in = slope(wu, allm)
    c_in_sample = float(n_in.sum() / d_in.sum())
    cr = float(f"{c_pool:.3g}")
    cos_g0 = float(u @ w0 / (np.linalg.norm(u) * np.linalg.norm(w0)))
    # cos of the half-fit u's with each other and with the all-fit u (stability)
    uA, uB = fit_u(mA), fit_u(mB)
    cosAB = float(uA @ uB / (np.linalg.norm(uA) * np.linalg.norm(uB)))
    # the ADD157 raw probe's own held-out-free slope on the same pairs (reproduces c = 0.236 ADD179)
    n_g, d_g, c_g = slope(w0, allm)
    c_g0, ci_g0, _ = boot(n_g, d_g, c_g, rng)
    P179d = torch.load(P179, weights_only=False)
    w179 = P179d["w"].double().numpy()
    wfile = wu / cr
    meta = {**P["meta"], "card": "ADD180", "scaled_from": "u-probe from RH_s0 train-split real 2.0 s changes (u2_probe180.py)", "scale": 1.0 / cr, "target_probe_slope": cr,
            "probe_form": "u_response_direction"}
    os.makedirs(a.out, exist_ok=True)
    pth = os.path.join(a.out, "PROBE180_U2_RH_s0.pt")
    psha = ACR.save_probe(pth, torch.as_tensor(wfile, dtype=torch.float32), 0.0, meta)
    chk = torch.load(pth, weights_only=False)
    n179, nU = float(np.linalg.norm(w179)), float(np.linalg.norm(chk["w"].double().numpy()))
    W_C1P = 2.36e-05
    W_u = W_C1P * n179 / nU
    rec = {"card": "ADD180 (draft)", "tool_sha256": sha(os.path.abspath(__file__)), "h_frames": H, "bootstrap_B": B, "n_pairs": int(len(dg)), "n_clips": int(len(uc)),
           "split_seed": 180, "halves": halves, "c_u_pooled_heldout": c_pool, "c_u_pooled_ci": ci_pool, "c_u_pooled_n_clips": nc_pool, "c_u_r": cr,
           "in_sample_slope_all_clips_u_probe": c_in_sample, "norm_u": float(np.sqrt(nu)), "cos_u_w_g0": cos_g0, "cos_uA_uB": cosAB,
           "g0_probe_slope_on_same_pairs": c_g0, "g0_probe_slope_ci": ci_g0,
           "norm_w_probe179_RH_s0": n179, "norm_w_probe180_U2": nU, "W_C1P": W_C1P, "W_u": float(f"{W_u:.6g}"),
           "gradient_stiffness_check": {"W_C1P_x_norm": W_C1P * n179, "W_u_x_norm": float(f"{W_u:.6g}") * nU},
           "probe_file": pth, "probe_sha256": psha, "base_sha256": P["meta"]["base_sha256"], "states": f"{DIAG}/states_s0_every4.npz",
           "states_sha256": sha(f"{DIAG}/states_s0_every4.npz"), "base_probe_sha256": sha(BASE_PROBE), "probe179_sha256": sha(P179)}
    json.dump(rec, open(os.path.join(a.out, "U2PROBE180_s0.json"), "w"), indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
