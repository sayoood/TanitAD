"""l1_probe180.py -- card ADD180 (draft) section 2: the FROZEN LEVEL-1 lead-gap probe of one RH base and its calibration (dev box, CPU, zero training of the model).

Copies of the ADD157 / ADD179 rules (fit_probe.py e08e6adf, calib179.py 9adab6c9), applied to LEVEL-1 states:
  states   every 4th train clip in sha12 order after the 540:600 holdout (fit_probe.subset with EVERY = 4; clips with a lead label), state of frame j:
           --level 1: L1 = wm.z1(adapter tokens)[j] (what the level-1 predictor rolls); --level 2: L2 = encoders[0](L1[j]) (the ADD179 cache; used by the reproduction controls only).
           Cached in --out as states_l<level>_s<b>_every4.npz (Z, CI, J); the level-2 run reads actcons179/diag/states_s<b>_every4.npz instead (no re-encode).
  fit      fit_probe.py's rule: the probe's own clips are every-4 positions j % 5 == 0 (= fit_probe's every-20 subset), labels lead == 1, 0 <= gap <= 60 m at raw frame 2j; ridge on standardised
           features, lambda by 5-fold clip-grouped CV (fold = (j // 5) % 5 = fit_probe's ci % 5) over (0.01, 0.1, 1, 10, 100), ties to the larger lambda, refit on all.
  calib    calib179.py's rule: clips j % 5 != 0 (the probe's own fit clips OUT), pairs (f, f + 10) (2.0 s), labels at raw 2f and 2f + 20; c = sum(dg_hat dg) / sum(dg^2), clip-cluster bootstrap
           B 2,000 (seed 180); REFUSED if c <= 0 or the interval includes 0; c_r = c to 3 significant figures.
  writes   (level 1 only) PROBE180_L1_RH_s<b>.pt = g1 / c_r (act_cons_rh.save_probe, meta.level 1, meta.base_sha256 = the checkpoint's), its W = 0.0001 c_r (the ADD157 coefficient 0.0001 on
           |dg1 + c_r 0.5 d T^2|), the raw probe PROBE180_L1RAW_RH_s<b>.pt, and L1PROBE180_s<b>.json (fit, calibration, shas).
  controls (--level 2): the same code on the ADD179 L2 cache must reproduce ADD157's PROBE_RH_s<b>.pt (lambda, CV R^2, w) and ADD179's c (CALIB179.json) -> L2REPRO180_s<b>.json.
  python -I l1_probe180.py --base 0 --level 1 --out F:/TanitAD-scratch/v8proof/actcons180/probe
"""
import argparse, hashlib, json, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np
import torch

sys.path.insert(0, "F:/TanitAD-scratch/v8proof/actcons_rh/tools")
import fit_probe as FP  # noqa: E402

DIAG179 = "F:/TanitAD-scratch/v8proof/actcons179/diag"
CALIB179 = "F:/TanitAD-scratch/v8proof/actcons179/probe/CALIB179.json"
ADD157_PROBE = {0: "F:/TanitAD-scratch/v8proof/actcons_rh/probe/PROBE_RH_s0.pt", 1: "F:/TanitAD-scratch/v8proof/actcons_rh/probe/PROBE_RH_s1.pt"}
H = 10
B = 2000
COEF = 0.0001


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def labels(sub):
    z = np.load(FP.LEAD, allow_pickle=True)
    sh, kk, ld, gp = (np.asarray(z["sha12"]).astype(str), np.asarray(z["k"], np.int64), np.asarray(z["lead"], np.int64), np.asarray(z["gap"], np.float64))
    out = {}
    for ci, r in enumerate(sub):
        sel = sh == r["sha12"]
        out[ci] = {int(k): float(g) for k, l, g in zip(kk[sel], ld[sel], gp[sel]) if l == 1 and np.isfinite(g) and FP.GAP_LO <= g <= FP.GAP_HI}
    return out, sh, ld


def extract_l1(base, sub, sh, ld, path):
    m, _ = FP.load_model(base)
    wm = m.wm
    Zs, CIs, Js = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for ci, r in enumerate(sub):
            sel = sh == r["sha12"]
            if not (ld[sel] == 1).any():                        # the ADD179 cache rule (probe_design_diag.py)
                continue
            d = torch.load(f"{FP.TRAIN}/{r['file']}", map_location="cpu", weights_only=False)
            adapt = m._encode({"feats": d["pool4x10"].float()[None]})[0]
            z1 = wm.z1(adapt[None])[0].float().numpy()
            Zs.append(z1); CIs.append(np.full(len(z1), ci)); Js.append(np.arange(len(z1)))
            if (ci + 1) % 100 == 0:
                print(f"[l1 s{base}] {ci + 1}/{len(sub)} clips {time.time() - t0:.0f}s", flush=True)
    Z, CI, J = np.concatenate(Zs), np.concatenate(CIs), np.concatenate(Js)
    np.savez(path, Z=Z, CI=CI, J=J)
    return round(time.time() - t0, 1)


def fit(Z, CI, J, lab):
    X, Y, G = [], [], []
    for i in np.where(CI % 5 == 0)[0]:
        c, j = int(CI[i]), int(J[i])
        if 2 * j in lab[c]:
            X.append(Z[i]); Y.append(lab[c][2 * j]); G.append(c // 5)
    X, Y, G = np.asarray(X, np.float64), np.asarray(Y, np.float64), np.asarray(G)
    fold = G % 5
    cv = {}
    for lam in FP.LAMBDAS:
        pr = np.zeros_like(Y)
        for f in range(5):
            tr, te = fold != f, fold == f
            w, b = FP.ridge_fit(X[tr], Y[tr], lam)
            pr[te] = X[te] @ w + b
        cv[lam] = FP.r2(Y, pr)
    best = max(FP.LAMBDAS, key=lambda l_: (round(cv[l_], 12), l_))
    w, b = FP.ridge_fit(X, Y, best)
    return w, b, {"lambda": best, "cv_r2": {str(k): v for k, v in cv.items()}, "fit_r2": FP.r2(Y, X @ w + b), "n_frames": int(len(Y)), "n_clips_with_labels": int(len(np.unique(G)))}


def calib(Z, CI, J, lab, w, b0, seed):
    g = Z @ w + b0
    num, den, cl = [], [], []
    for ci in np.unique(CI):
        if int(ci) % 5 == 0:
            continue
        m = CI == ci
        gj = dict(zip(J[m].astype(int), g[m]))
        L = lab[int(ci)]
        for f in gj:
            if f + H in gj and 2 * f in L and 2 * (f + H) in L:
                dg = L[2 * (f + H)] - L[2 * f]
                num.append((gj[f + H] - gj[f]) * dg); den.append(dg * dg); cl.append(int(ci))
    num, den, cl = np.array(num), np.array(den), np.array(cl)
    u, inv = np.unique(cl, return_inverse=True)
    sn, sd = np.bincount(inv, weights=num), np.bincount(inv, weights=den)
    c = float(sn.sum() / sd.sum())
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        k = rng.integers(0, len(u), len(u))
        bs.append(sn[k].sum() / sd[k].sum())
    return c, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], int(len(num)), int(len(u))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=int, required=True)
    ap.add_argument("--level", type=int, choices=(1, 2), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    os.makedirs(a.out, exist_ok=True)
    FP.EVERY = 4
    sub, _, _ = FP.subset()
    lab, sh, ld = labels(sub)
    cksha = json.load(open(f"{FP.INPUTS}/INPUTS.json"))[f"inputs/RH_s{a.base}/ckpt_last.pt"]["sha256"]
    rec = {"card": "ADD180 (draft)", "tool_sha256": sha(os.path.abspath(__file__)), "fit_probe_sha256": sha(FP.__file__), "base": a.base, "base_sha256": cksha, "level": a.level,
           "h_frames": H, "bootstrap_B": B, "labels_sha256": sha(FP.LEAD), "train_manifest_sha256": sha(f"{FP.TRAIN}/manifest.jsonl")}
    if a.level == 2:
        cache = f"{DIAG179}/states_s{a.base}_every4.npz"
    else:
        cache = os.path.join(a.out, f"states_l1_s{a.base}_every4.npz")
        if not os.path.exists(cache):
            rec["extract_seconds"] = extract_l1(a.base, sub, sh, ld, cache)
    rec["states"], rec["states_sha256"] = cache, sha(cache)
    C = np.load(cache)
    Z, CI, J = C["Z"].astype(np.float64), C["CI"], C["J"]
    w, b, fr = fit(Z, CI, J, lab)
    rec["fit"] = fr
    if a.level == 2:
        P = torch.load(ADD157_PROBE[a.base], weights_only=False) if a.base in ADD157_PROBE else None
        if P is not None:
            wr = P["w"].double().numpy()
            rec["repro_add157_probe"] = {"file": ADD157_PROBE[a.base], "sha256": sha(ADD157_PROBE[a.base]), "lambda_equal": P["meta"]["lambda"] == fr["lambda"],
                                         "cv_r2_maxabs": max(abs(P["meta"]["cv_r2"][k] - fr["cv_r2"][k]) for k in fr["cv_r2"]), "n_frames_equal": P["meta"]["n_frames"] == fr["n_frames"],
                                         "w_maxabs_diff": float(np.abs(wr - w).max()), "w_maxabs": float(np.abs(wr).max()), "b_diff": float(P["b"]) - b}
            c, ci95, n, nc = calib(Z, CI, J, lab, wr, float(P["b"]), 179)
            want = json.load(open(CALIB179))["bases"][f"RH_s{a.base}"]
            rec["repro_add179_calib"] = {"c": c, "ci": ci95, "n_pairs": n, "n_clips": nc, "calib179_c": want["c"], "calib179_ci": want["ci"], "abs_diff": abs(c - want["c"])}
        json.dump(rec, open(os.path.join(a.out, f"L2REPRO180_s{a.base}.json"), "w"), indent=1)
        print(json.dumps({k: rec.get(k) for k in ("fit", "repro_add157_probe", "repro_add179_calib")}))
        return 0
    c, ci95, n, nc = calib(Z, CI, J, lab, w, b, 180)
    rec["calib"] = {"c": c, "ci": ci95, "n_pairs": n, "n_clips": nc, "seed": 180}
    if not (c > 0 and ci95[0] > 0):
        json.dump(rec, open(os.path.join(a.out, f"L1PROBE180_s{a.base}.json"), "w"), indent=1)
        raise SystemExit(f"REFUSED: base {a.base} level-1 probe ceiling c = {c} interval {ci95}: the probe cannot define a faithful target")
    cr = float(f"{c:.3g}")
    sys.path.insert(0, os.path.join(FP.TREE, "stack"))
    from tanitad.models import act_cons_rh as ACR
    meta = {"card": "ADD180", "base": a.base, "base_sha256": cksha, "level": 1, "lambda": fr["lambda"], "cv_r2": fr["cv_r2"], "fit_r2": fr["fit_r2"], "n_frames": fr["n_frames"],
            "n_clips_with_labels": fr["n_clips_with_labels"], "state": "L1 = wm.z1(adapter tokens), frame alone", "gap_range_m": [FP.GAP_LO, FP.GAP_HI],
            "subset_rule": "every-4 train list (sha12 order, drop 540:600), fit clips j % 5 == 0", "tool_sha256": rec["tool_sha256"]}
    raw = os.path.join(a.out, f"PROBE180_L1RAW_RH_s{a.base}.pt")
    cal = os.path.join(a.out, f"PROBE180_L1_RH_s{a.base}.pt")
    rec["files"] = {"raw": raw, "raw_sha256": ACR.save_probe(raw, torch.as_tensor(w, dtype=torch.float32), b, meta),
                    "calibrated": cal, "calibrated_sha256": ACR.save_probe(cal, torch.as_tensor(w / cr, dtype=torch.float32), b / cr,
                                                                            {**meta, "scale": 1.0 / cr, "target_probe_slope": cr, "c": c, "c_ci": ci95})}
    rec["c_r"], rec["w_act_cons"], rec["coefficient"] = cr, float(f"{COEF * cr:.6g}"), COEF
    json.dump(rec, open(os.path.join(a.out, f"L1PROBE180_s{a.base}.json"), "w"), indent=1)
    print(json.dumps({k: rec[k] for k in ("fit", "calib", "c_r", "w_act_cons", "files")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
