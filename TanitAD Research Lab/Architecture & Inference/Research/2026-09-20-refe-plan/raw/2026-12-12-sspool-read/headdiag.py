"""MM DIAGNOSTIC (2026-12-12), EXPLORATORY, T0, OOF on tracked navtrain labels, NOT navtest, not a decision.
Q1: are the re-trained scorer's heads worse PREDICTORS than C1's (per-head losses, calibration, within-token ranking)?
Q2: is the PDMS loss a CALIBRATION effect (per-head Platt fit on the other folds)?
Q3: does a logit blend C1 + w (FT - C1) gain, with w chosen on the other folds (nested), and does the permuted-label arm (red) stay at 0?
Controls: w = 0 gives gain exactly 0; w = 1 reproduces the official cv_select numbers; the red arm is the deliberate regression."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/workspace/refe/ssp/pkg_ssp/refe")
import l2_common as C
def rankdata(x):
    """average ranks (ties share the mean rank), 1-based"""
    u, inv, c = np.unique(x, return_inverse=True, return_counts=True)
    e = np.cumsum(c)
    return (e - (c - 1) / 2.0)[inv]
assert rankdata(np.array([3., 1., 3., 2.])).tolist() == [3.5, 1.0, 3.5, 2.0]

R = Path("/workspace/refe"); OUT = R / "mmpeek"
H = ("nc", "dac", "ep", "ttc", "c", "ddc")
pool = C.Pool(str(R / "ssp/index_judge_pod.csv"), verify_sha=True)
Y = pool.label_array().astype(np.float64)
pd_true = pool.lab["tr_pdms"].astype(np.float64)
N = pool.n; ar = np.arange(N); fold = pool.fold
logs, li = np.unique(pool.log, return_inverse=True); G = len(logs)
cnt = np.bincount(li, minlength=G).astype(float)
rng = np.random.default_rng(20260927); BI = rng.integers(0, G, size=(10000, G))
W = np.stack([np.bincount(b, minlength=G) for b in BI]).astype(np.float64); den = W @ cnt
def ci(d):
    s = np.bincount(li, weights=d, minlength=G); v = (W @ s) / den
    return float(d.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
sig = lambda z: 1 / (1 + np.exp(-z))
def agg(p): return p[..., 0] * p[..., 1] * (5 * p[..., 2] + 5 * p[..., 3] + 2 * p[..., 4]) / 12
def pick(L): return C.D.select(np.asarray(L, np.float32))
base = pool.logits.astype(np.float32); p0 = pd_true[ar, pool.pick]
terms = {"nc": pool.lab["tr_nc"], "dac": pool.lab["tr_dac"], "ttc": pool.lab["tr_ttc"], "ep": pool.lab["tr_ep"]}
res = {"n": N, "logs": G, "folds": sorted(set(fold.tolist())), "c1_oof_pdms": p0.mean() * 100, "oracle_pdms": pd_true.max(1).mean() * 100}
def row(nm, k, verbose=True):
    g = ci((pd_true[ar, k] - p0) * 100)
    t = {h: ci((v[ar, k].astype(np.float64) - v[ar, pool.pick]) * 100) for h, v in terms.items()}
    r = {"gain": g, "terms": t, "switch": float((k != pool.pick).mean())}
    if verbose:
        print(f"  {nm:34s} {g[0]:+.3f} [{g[1]:+.3f},{g[2]:+.3f}] sw {r['switch']:.2f} | " + " ".join(f"{h}{x[0]:+.2f}" for h, x in t.items()), flush=True)
    return r
def load(d, arm, s): return np.load(R / d / f"oof_{arm}_step{s:05d}.npy").astype(np.float32)
ARMS = {"L2P_s0": ("run_ssp/oof_l2p_s0red", "s0"), "SS_s0": ("run_ssp/oof_ss_s0red", "s0"), "L3_s0": ("run/oof", "s0"), "L2P_red": ("run_ssp/oof_l2p_s0red", "red")}
L = {}
for a, (d, arm) in ARMS.items():
    try: L[a] = load(d, arm, 2000)
    except Exception as e: print("SKIP", a, type(e).__name__, str(e)[:120])
print("pool", N, "logs", G, "C1", round(res["c1_oof_pdms"], 3), "oracle", round(res["oracle_pdms"], 3))

print("== Q1 per-head quality on all 64 proposals (qfl g2 / logloss / mean p - mean y / within-token rank corr or AUC)")
def within(z, y, binary):
    out = []
    for i in range(0, N):
        yi = y[i]
        if yi.max() - yi.min() < 1e-6: continue
        rz, ry = rankdata(z[i]), rankdata(yi)
        if binary:
            pos = yi > 0.75; n1 = pos.sum(); n0 = 64 - n1
            if n1 == 0 or n0 == 0: continue
            out.append((rz[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
        else:
            a, b = rz - rz.mean(), ry - ry.mean()
            out.append((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))
    return float(np.mean(out)), len(out)
q1 = {}
for a, z in {"C1": base, **L}.items():
    z = z.astype(np.float64); q1[a] = {}
    s = f"  {a:8s}"
    for h in range(5):
        p = sig(z[..., h]); y = Y[..., h]
        bce = np.maximum(z[..., h], 0) - z[..., h] * y + np.log1p(np.exp(-np.abs(z[..., h])))
        wt, nn = within(z[..., h], y, h != 2)
        q1[a][H[h]] = {"qfl": float(((y - p) ** 2 * bce).mean()), "logloss": float(bce.mean()), "bias": float(p.mean() - y.mean()), "rank": wt, "n_rank": nn, "p_sd_within": float(p.std(1).mean())}
        x = q1[a][H[h]]; s += f" | {H[h]} {x['qfl']:.4f} {x['logloss']:.4f} {x['bias']:+.3f} {x['rank']:.3f}"
    e = agg(sig(z)); k = e.argmax(1)
    q1[a]["pick_pred_minus_true"] = float((e[ar, k] - pd_true[ar, k]).mean() * 100); s += f" | pick pred-true {q1[a]['pick_pred_minus_true']:+.2f}"
    print(s, flush=True)
res["q1"] = q1

print("== controls")
res["ctrl"] = {"w0": row("w=0 (must be exactly 0)", pick(base)), **{f"w1_{a}": row(f"w=1 {a} (official)", pick(z)) for a, z in L.items()}}

print("== Q2 per-head Platt calibration fit on the OTHER folds (logloss, all proposals)")
def platt(z, y):
    a, b = 1.0, 0.0
    for _ in range(40):
        p = sig(a * z + b); g = p - y; w = np.maximum(p * (1 - p), 1e-6)
        g1, g0 = (g * z).mean(), g.mean(); h11, h10, h00 = (w * z * z).mean(), (w * z).mean(), w.mean()
        det = h11 * h00 - h10 * h10
        da, db = (h00 * g1 - h10 * g0) / det, (h11 * g0 - h10 * g1) / det
        a, b = a - da, b - db
        if abs(da) + abs(db) < 1e-8: break
    return a, b
CAL = {}; res["q2"] = {}
for a, z in {"C1": base, **L}.items():
    zc = z.astype(np.float64).copy(); ab = {}
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        for h in range(5):
            s_, b_ = platt(z[tr][..., h].astype(np.float64).ravel(), Y[tr][..., h].ravel()); ab[f"{H[h]}/{f}"] = (round(s_, 3), round(b_, 3))
            zc[te, :, h] = s_ * z[te][..., h] + b_
    CAL[a] = zc.astype(np.float32); res["q2"][a] = {"platt": ab, **row(f"calibrated {a}", pick(zc))}
    print("      fold0 slope/intercept:", {h: ab[f"{h}/{np.unique(fold)[0]}"] for h in H[:5]})

print("== Q3 logit blend C1 + w (FT - C1): full curve, then w chosen on the other folds")
WS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0); res["q3"] = {}
def blend_block(nm, b0, z, heads=(0, 1, 2, 3, 4)):
    K = {}; print(" ", nm)
    for w in WS:
        M = b0.copy()
        for h in heads: M[..., h] = b0[..., h] + np.float32(w) * (z[..., h] - b0[..., h])
        K[w] = pick(M)
    curve = {w: row(f"   w={w}", K[w]) for w in WS}
    kn = pool.pick.copy(); ch = {}
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        best = max(WS, key=lambda w: (round(pd_true[ar[tr], K[w][tr]].mean(), 12), -w)); ch[int(f)] = best; kn[te] = K[best][te]
    print("    nested w per fold", ch); n = row("   NESTED", kn)
    res["q3"][nm] = {"curve": curve, "nested_w": ch, "nested": n}
for a in L: blend_block(f"{a} all heads", base, L[a])
for a in L: blend_block(f"{a} safety heads only (nc dac ttc)", base, L[a], (0, 1, 3))
real = [x for x in ("L2P_s0", "L3_s0", "SS_s0") if x in L]
blend_block("mean of " + "+".join(real) + " all heads", base, np.mean([L[x] for x in real], 0).astype(np.float32))
json.dump(res, open(OUT / "headdiag.json", "w"), indent=1)
print("ZZHEADDIAG_END")
