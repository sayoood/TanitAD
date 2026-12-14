"""fit188.py -- ADD188 design: two-regressor fit dz ~ beta_g*dg + beta_v*dv at level 2, on u2_probe180's pairs (CPU, T0 diagnostic, TRAIN-split states of RH_s0).
Same pairs / clip rule / split seed as actcons180/tools/u2_probe180.py; the old u must reproduce exactly. Writes FIT188_s0.json + BETAS188_s0.npz beside this file."""
import os, sys, json, hashlib
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/actcons_rh/tools")
import fit_probe as FP
S = "F:/TanitAD-scratch/v8proof/actcons179/diag/states_s0_every4.npz"
OLD = "F:/TanitAD-scratch/v8proof/actcons180/probe/PROBE180_U2_RH_s0.pt"
H, B = 10, 2000
FP.EVERY = 4
sub, _, _ = FP.subset()
z = np.load(FP.LEAD, allow_pickle=True)
sh = np.asarray(z["sha12"]).astype(str); kk = np.asarray(z["k"], np.int64); ld = np.asarray(z["lead"], np.int64); gp = np.asarray(z["gap"], np.float64); vv = np.asarray(z["v"], np.float64)
order = np.argsort(sh, kind="stable"); shs = sh[order]
C = np.load(S); Z, CI, J = C["Z"].astype(np.float64), C["CI"], C["J"]
rec = {"tier": "T0 (train-split encoded states, no rollout)", "states": S, "states_sha256": hashlib.sha256(open(S, "rb").read()).hexdigest(), "labels": FP.LEAD}
# --- ego speed source check: label-file v against the clip file's d["v"] (what wua_extract / A3 reads)
chk = []
for ci in np.unique(CI)[[1, 100, 200, 300, 400, 500, 600, 640]]:
    r = sub[int(ci)]; rows = order[np.searchsorted(shs, r["sha12"], "left"):np.searchsorted(shs, r["sha12"], "right")]
    lv = dict(zip(kk[rows], vv[rows])); d = torch.load(f"{FP.TRAIN}/{r['file']}", map_location="cpu", weights_only=False, mmap=True)["v"].double().numpy()
    df = [abs(lv[2 * j] - d[j]) for j in range(len(d)) if 2 * j in lv]
    chk.append([int(ci), len(df), float(np.nanmax(df)) if df else None])
rec["speed_source_check_clip_n_maxabs"] = chk; print("v check", chk, flush=True)
use_clip_v = not all(c[2] is not None and c[2] < 1e-3 for c in chk)
rec["speed_source"] = "clip file d['v']" if use_clip_v else "label file v (equal to clip file d['v'] on 8 checked clips)"
dz, dg, dv, v0, cl, has, zst, vst, cst = [], [], [], [], [], [], [], [], []
dz6, dv6, cl6 = [], [], []
for ci in np.unique(CI):
    r = sub[int(ci)]; rows = order[np.searchsorted(shs, r["sha12"], "left"):np.searchsorted(shs, r["sha12"], "right")]
    lab = {int(k): float(x) for k, l, x in zip(kk[rows], ld[rows], gp[rows]) if l == 1 and np.isfinite(x) and FP.GAP_LO <= x <= FP.GAP_HI}
    m = CI == ci; zj = dict(zip(J[m].astype(int), Z[m]))
    if use_clip_v:
        d = torch.load(f"{FP.TRAIN}/{r['file']}", map_location="cpu", weights_only=False, mmap=True)["v"].double().numpy(); vj = {j: float(d[j]) for j in range(len(d))}
    else:
        vj = {int(k) // 2: float(x) for k, x in zip(kk[rows], vv[rows]) if k % 2 == 0 and np.isfinite(x)}
    for f in zj:
        if f in vj: zst.append(zj[f]); vst.append(vj[f]); cst.append(int(ci))
    if int(ci) % 5 == 0: continue
    for f in zj:
        if f + H in zj and f in vj and f + H in vj:
            h = 2 * f in lab and 2 * (f + H) in lab
            dz.append(zj[f + H] - zj[f]); dv.append(vj[f + H] - vj[f]); v0.append(vj[f]); cl.append(int(ci)); has.append(h); dg.append(lab[2 * (f + H)] - lab[2 * f] if h else np.nan)
        elif f + H in zj and 2 * f in lab and 2 * (f + H) in lab:
            print("lead pair without v", ci, f)
        if f + 6 in zj and f in vj and f + 6 in vj:
            dz6.append(zj[f + 6] - zj[f]); dv6.append(vj[f + 6] - vj[f]); cl6.append(int(ci))
dz, dg, dv, cl, has = np.array(dz), np.array(dg), np.array(dv), np.array(cl), np.array(has)
zst, vst, cst = np.array(zst), np.array(vst), np.array(cst); dz6, dv6, cl6 = np.array(dz6), np.array(dv6), np.array(cl6)
L = np.where(has)[0]
rec["n_lead_pairs"], rec["n_lead_clips"], rec["n_all_pairs"], rec["n_all_clips"] = len(L), len(np.unique(cl[L])), len(dz), len(np.unique(cl))
print(rec["n_lead_pairs"], rec["n_lead_clips"], rec["n_all_pairs"], rec["n_all_clips"], flush=True)
nrm = np.linalg.norm
cos = lambda a, b: float(a @ b / (nrm(a) * nrm(b)))
ols = lambda X, Y: np.linalg.solve(X.T @ X, X.T @ Y)      # [p, D], through the origin
Zl, G, V, CL = dz[L], dg[L], dv[L], cl[L]
X2 = np.stack([G, V], 1)
# ---- reproduce the old u
u = (Zl * G[:, None]).sum(0) / (G ** 2).sum()
P = torch.load(OLD, weights_only=False); w_old = P["w"].double().numpy(); beta_old = w_old / (w_old @ w_old)
rng = np.random.default_rng(180); uc = np.unique(CL); perm = rng.permutation(uc)
A_set = set(perm[: len(uc) // 2].tolist()); mA = np.array([c in A_set for c in CL]); mB = ~mA
n_ = d_ = 0.0
for fm, em in ((mA, mB), (mB, mA)):
    q = (Zl[fm] * G[fm, None]).sum(0) / (G[fm] ** 2).sum(); n_ += ((Zl[em] @ (q / (q @ q))) * G[em]).sum(); d_ += (G[em] ** 2).sum()
rec["reproduce"] = {"norm_u": float(nrm(u)), "want_norm_u": 0.0859153692442807, "c_u_heldout": float(n_ / d_), "want_c_u": 0.9383261479113231, "norm_beta_old": float(nrm(beta_old)),
                    "beta_old_vs_0.938u_maxabs": float(np.abs(beta_old - 0.938 * u).max())}
print(rec["reproduce"], flush=True)
assert abs(nrm(u) - 0.0859153692442807) < 1e-9 and abs(n_ / d_ - 0.9383261479113231) < 1e-9
# ---- regressors
def cond(X):
    Xn = X / np.sqrt((X ** 2).mean(0)); s = np.linalg.svd(Xn, compute_uv=False); return float(s[0] / s[-1])
r_gv = float((G * V).sum() / np.sqrt((G ** 2).sum() * (V ** 2).sum()))
rec["regressors"] = {"rms_dg_m": float(np.sqrt((G ** 2).mean())), "rms_dv_mps": float(np.sqrt((V ** 2).mean())), "mean_dg": float(G.mean()), "mean_dv": float(V.mean()),
                     "uncentred_corr_dg_dv": r_gv, "pearson_dg_dv": float(np.corrcoef(G, V)[0, 1]), "VIF": 1 / (1 - r_gv ** 2), "cond_scaled": cond(X2), "rms_dv_all_pairs": float(np.sqrt((dv ** 2).mean()))}
# ---- held-out R2 (uncentred, pooled over dims) and held-out slope matrix, clip-cluster bootstrap
W = np.random.default_rng(188).multinomial
def bootw(n, seed=188): return np.random.default_rng(seed).multinomial(n, np.ones(n) / n, size=B).astype(np.float64)
def clsum(x, inv, n): return np.stack([np.bincount(inv, weights=x[:, i], minlength=n) for i in range(x.shape[1])], 1)
def q(b): return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
def r2_of(models, Zx, Xs, c, folds, label):
    """models: {name: column list}; returns out-of-half R2 per model and the paired differences."""
    un, inv = np.unique(c, return_inverse=True); sst = (Zx ** 2).sum(1); sse = {}
    for nme, cols in models.items():
        e = np.zeros(len(Zx))
        for fm, em in folds:
            b = ols(Xs[fm][:, cols], Zx[fm]); e[em] = ((Zx[em] - Xs[em][:, cols] @ b) ** 2).sum(1)
        sse[nme] = e
    S_ = clsum(np.stack([sst] + [sse[k] for k in models], 1), inv, len(un)); bw = bootw(len(un)) @ S_
    out = {}
    for i, k in enumerate(models):
        out[k] = {"r2": float(1 - S_[:, i + 1].sum() / S_[:, 0].sum()), "ci": q(1 - bw[:, i + 1] / bw[:, 0])}
    ks = list(models)
    for i, k in enumerate(ks[1:], 1):
        out[f"{k}_minus_{ks[0]}"] = {"d": out[k]["r2"] - out[ks[0]]["r2"], "ci": q((bw[:, 1] - bw[:, i + 1]) / bw[:, 0])}
    return out
fl = ((mA, mB), (mB, mA))
rec["heldout_R2_lead_pairs"] = r2_of({"single_g": [0], "single_v": [1], "joint": [0, 1]}, Zl, X2, CL, fl, "lead")
print(json.dumps(rec["heldout_R2_lead_pairs"], indent=1), flush=True)
def slopes(Bfn, Zx, Xs, c, folds):
    """dual readout D = pinv(B): x_hat = dz @ pinv(B); the multivariate slope matrix M of x_hat on x (through the origin), identity when B transfers."""
    xh = np.zeros_like(Xs); cosAB = []
    for fm, em in folds:
        b = Bfn(fm); xh[em] = Zx[em] @ np.linalg.pinv(b)
    un, inv = np.unique(c, return_inverse=True); p = Xs.shape[1]
    XX = clsum(np.einsum("ni,nj->nij", Xs, Xs).reshape(len(Xs), -1), inv, len(un)); XY = clsum(np.einsum("ni,nj->nij", Xs, xh).reshape(len(Xs), -1), inv, len(un))
    M = np.linalg.solve(XX.sum(0).reshape(p, p), XY.sum(0).reshape(p, p)); bw = bootw(len(un))
    Mb = np.linalg.solve((bw @ XX).reshape(B, p, p), (bw @ XY).reshape(B, p, p))
    return M, np.percentile(Mb, 2.5, 0), np.percentile(Mb, 97.5, 0)
def rep(M, lo, hi, names): return {f"{names[j]}hat_on_{names[i]}": [float(M[i, j]), float(lo[i, j]), float(hi[i, j])] for i in range(len(names)) for j in range(len(names))}
rec["heldout_slopes_joint_lead"] = rep(*slopes(lambda fm: ols(X2[fm], Zl[fm]), Zl, X2, CL, fl), ["dg", "dv"])
rec["heldout_slope_single_v_lead"] = rep(*slopes(lambda fm: ols(X2[fm][:, [1]], Zl[fm]), Zl, X2[:, [1]], CL, fl), ["dv"])
bj = ols(X2, Zl); bg, bvj = bj[0], bj[1]
ba, bb = ols(X2[mA], Zl[mA]), ols(X2[mB], Zl[mB])
# ---- speed alone on every ego pair
ua = np.unique(cl); pa = np.random.default_rng(180).permutation(ua); As = set(pa[: len(ua) // 2].tolist()); hA = np.array([c in As for c in cl]); fa = ((hA, ~hA), (~hA, hA)); XV = dv[:, None]
rec["heldout_R2_all_pairs"] = r2_of({"single_v": [0]}, dz, XV, cl, fa, "all")
rec["heldout_slope_v_all"] = rep(*slopes(lambda fm: ols(XV[fm], dz[fm]), dz, XV, cl, fa), ["dv"])
bva = ols(XV, dz)[0]; bva_A, bva_B = ols(XV[hA], dz[hA])[0], ols(XV[~hA], dz[~hA])[0]
nl = ~has; bvn = ols(XV[nl], dz[nl])[0]
# the joint target with beta_v fixed from all pairs (two-stage): beta_g from residual on lead pairs
rg = Zl - V[:, None] * bva; bg2 = (rg * G[:, None]).sum(0) / (G ** 2).sum()
bv6 = ols(dv6[:, None], dz6)[0]
# transfer: does all-pairs beta_v (fit on clips not in the evaluated half) explain LEAD pairs better than lead-only beta_v? same held-out clips
un, inv = np.unique(CL, return_inverse=True); e1, e2, e3 = np.zeros(len(Zl)), np.zeros(len(Zl)), np.zeros(len(Zl))
for fm, em, fs in ((mA, mB, A_set), (mB, mA, set(uc.tolist()) - A_set)):
    bl = ols(X2[fm], Zl[fm]); ev = set(uc.tolist()) - fs; ok = np.array([c not in ev for c in cl]); ball = ols(XV[ok], dz[ok])[0]
    g2 = ((Zl[fm] - V[fm, None] * ball) * G[fm, None]).sum(0) / (G[fm] ** 2).sum()
    e1[em] = ((Zl[em] - X2[em] @ bl) ** 2).sum(1); e2[em] = ((Zl[em] - G[em, None] * g2 - V[em, None] * ball) ** 2).sum(1)
S_ = clsum(np.stack([(Zl ** 2).sum(1), e1, e2], 1), inv, len(un)); bw = bootw(len(un)) @ S_
rec["lead_pairs_joint_vs_twostage_allpairs_bv"] = {"joint_r2": float(1 - S_[:, 1].sum() / S_[:, 0].sum()), "twostage_r2": float(1 - S_[:, 2].sum() / S_[:, 0].sum()),
    "twostage_minus_joint": float((S_[:, 1].sum() - S_[:, 2].sum()) / S_[:, 0].sum()), "ci": q((bw[:, 1] - bw[:, 2]) / bw[:, 0])}
rec["vectors"] = {"norm_beta_old": float(nrm(beta_old)), "norm_u": float(nrm(u)), "norm_bg_joint": float(nrm(bg)), "norm_bv_joint": float(nrm(bvj)), "norm_bv_all": float(nrm(bva)), "norm_bg_twostage": float(nrm(bg2)),
    "cos_bg_bv_joint": cos(bg, bvj), "cos_bg_old": cos(bg, beta_old), "cos_bv_joint_old": cos(bvj, beta_old), "cos_bv_all_old": cos(bva, beta_old), "cos_bv_joint_bv_all": cos(bvj, bva), "cos_bg2_bv_all": cos(bg2, bva), "cos_bg2_old": cos(bg2, beta_old), "cos_bg_bg2": cos(bg, bg2),
    "cos_halves_bg": cos(ba[0], bb[0]), "cos_halves_bv_joint": cos(ba[1], bb[1]), "cos_halves_bv_all": cos(bva_A, bva_B), "cos_bv_all_bv_nolead": cos(bva, bvn), "cos_bv_2s_1p2s": cos(bva, bv6), "norm_bv_1p2s": float(nrm(bv6))}
# state-space size of each target part at d = 1 m/s^2, T = 2 s
for tag, g_, v_ in (("joint", bg, bvj), ("twostage", bg2, bva)):
    for T in (1.2, 2.0):
        t_ = -0.5 * T * T * g_ + T * v_; o = -0.5 * T * T * beta_old
        rec["vectors"][f"target_{tag}_T{T}"] = {"gap_part": 0.5 * T * T * float(nrm(g_)), "speed_part": T * float(nrm(v_)), "total": float(nrm(t_)), "old_target": float(nrm(o)), "cos_total_old": cos(t_, o), "par_on_old_m": float(t_ @ beta_old / (beta_old @ beta_old)), "perp_over_beta_old_m": float(nrm(t_ - (t_ @ beta_old) / (beta_old @ beta_old) * beta_old) / nrm(beta_old))}
# ---- what a state-alone level reader (ridge, the A3/A4 reader family) reads off each target; readers fitted on clips j%5==0 + half, GroupK over clips
f5 = cst % 5
def reader(zx, y): return FP.ridge_fit(zx, y, 1.0)[0]
ws = reader(zst, vst)
gap_rows = [];
zg, yg = [], []
for ci in np.unique(CI):
    r = sub[int(ci)]; rows = order[np.searchsorted(shs, r["sha12"], "left"):np.searchsorted(shs, r["sha12"], "right")]
    lab = {int(k): float(x) for k, l, x in zip(kk[rows], ld[rows], gp[rows]) if l == 1 and np.isfinite(x) and FP.GAP_LO <= x <= FP.GAP_HI}
    m = np.where(CI == ci)[0]
    for i in m:
        if 2 * int(J[i]) in lab: zg.append(Z[i]); yg.append(lab[2 * int(J[i])])
wg = reader(np.array(zg), np.array(yg))
T = 2.0; rd = {}
for nme, t_ in (("old_vector_target", -0.5 * T * T * beta_old), ("joint", -0.5 * T * T * bg + T * bvj), ("twostage", -0.5 * T * T * bg2 + T * bva), ("speed_part_only_all", T * bva)):
    rd[nme] = {"speed_reader_slope_expected1": float(ws @ t_ / T), "gap_reader_slope_expected1": float(wg @ t_ / (-0.5 * T * T))}
pr = dz @ ws; un, inv = np.unique(cl, return_inverse=True); S_ = clsum(np.stack([pr * dv, dv * dv], 1), inv, len(un)); bw = bootw(len(un)) @ S_
rd["speed_reader_ceiling_on_real_2s_dv_all_pairs"] = {"c": float(S_[:, 0].sum() / S_[:, 1].sum()), "ci": q(bw[:, 0] / bw[:, 1]), "note": "in-sample readers; level reader applied to real 2 s changes"}
pg = Zl @ wg; rd["gap_reader_ceiling_on_real_2s_dg"] = float((pg * G).sum() / (G * G).sum())
rec["train_level_readers_T2"] = rd
# ---- nulls
rn = np.random.default_rng(1880); nul = {}
sg = rn.choice([-1.0, 1.0], len(uc)); s_of = dict(zip(uc.tolist(), sg)); sgn = np.array([s_of[c] for c in CL])
Zp = np.take_along_axis(Zl, rn.permuted(np.tile(np.arange(Zl.shape[1]), (len(Zl), 1)), axis=1), 1)      # coordinates permuted WITHIN each row (row norm kept)
nul["within_row_coordinate_permutation"] = {"R2": r2_of({"single_g": [0], "single_v": [1], "joint": [0, 1]}, Zp, X2, CL, fl, ""), "slopes_real_B_on_permuted_rows": None}
def slopes_fixed(Zfit, Zev):
    xh = np.zeros_like(X2)
    for fm, em in fl: xh[em] = Zev[em] @ np.linalg.pinv(ols(X2[fm], Zfit[fm]))
    un, inv = np.unique(CL, return_inverse=True); XX = clsum(np.einsum("ni,nj->nij", X2, X2).reshape(len(X2), -1), inv, len(un)); XY = clsum(np.einsum("ni,nj->nij", X2, xh).reshape(len(X2), -1), inv, len(un)); bw = bootw(len(un))
    M = np.linalg.solve(XX.sum(0).reshape(2, 2), XY.sum(0).reshape(2, 2)); Mb = np.linalg.solve((bw @ XX).reshape(B, 2, 2), (bw @ XY).reshape(B, 2, 2)); return rep(M, np.percentile(Mb, 2.5, 0), np.percentile(Mb, 97.5, 0), ["dg", "dv"])
nul["within_row_coordinate_permutation"]["slopes_real_B_on_permuted_rows"] = slopes_fixed(Zl, Zp)
nul["clip_sign_flip"] = {"R2": r2_of({"single_g": [0], "single_v": [1], "joint": [0, 1]}, Zl * sgn[:, None], X2, CL, fl, ""), "slopes_real_B_on_flipped_rows": slopes_fixed(Zl, Zl * sgn[:, None])}
rec["nulls"] = nul
json.dump(rec, open(f"{HERE}/FIT188_s0.json", "w"), indent=1)
np.savez(f"{HERE}/BETAS188_s0.npz", beta_old=beta_old, bg_joint=bg, bv_joint=bvj, bv_all=bva, bg_twostage=bg2, w_speed_reader=ws, w_gap_reader=wg)
print(json.dumps({k: rec[k] for k in rec if k not in ("heldout_R2_lead_pairs",)}, indent=1))
