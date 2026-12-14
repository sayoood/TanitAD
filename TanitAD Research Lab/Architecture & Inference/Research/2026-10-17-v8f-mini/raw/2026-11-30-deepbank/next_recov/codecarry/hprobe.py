"""hprobe.py NAME ARM_s0 ARM_s1 | --selftest -- PREREG_HPROBE: episode-held-out probe of the speed gap in O's read h.  numpy only; writes RESULT_HPROBE_<NAME>.json."""
import hashlib, json, sys
import numpy as np
D = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/codecarry"
LAM = 10.0 ** np.arange(-2, 5); WID = (0.5, 1.0, 2.0); N_GOAL, N_LAT, N_LON = 22, 5, 7
CONS = ("lat_theta_deg", "turn_t_start_s", "turn_t_end_s", "turn_d_start_m", "turn_len_m", "turn_dyaw_deg", "turn_r_arc_m", "turn_exit_x_m", "turn_exit_y_m", "turn_exit_psi_deg", "lc_t_cross_s", "lc_d_cross_m",
        "lon_v_target_ms", "lon_t_reach_s", "lon_d_reach_m", "lon_t_start_s", "stop_x_m", "stop_y_m", "lead_gap_m", "lead_tg_s", "lead_gap_min_m", "lead_tg_min_s", "v_a_ms", "v_end_ms", "v_lo_ms", "v_hi_ms")
VC = [N_GOAL + N_LAT + N_LON + CONS.index(c) for c in ("lon_v_target_ms", "v_a_ms", "v_end_ms", "v_lo_ms", "v_hi_ms")]


def sl1(x):
    a = np.abs(x); return np.where(a < 1, 0.5 * a * a, a - 0.5)


def st(h, y):
    return np.array([float((h * y).sum() / (y * y).sum()), float(np.corrcoef(h, y)[0, 1]) if h.std() > 0 and y.std() > 0 else 0.0, 1 - float(sl1(h - y).mean()) / float(sl1(y).mean())])


def folds(ep, k, rng):
    e = rng.permutation(np.unique(ep)); return [np.isin(ep, e[i::k]) for i in range(k)]


def kernels(A, B):
    """[linear, rbf width ...] kernels of standardised rows"""
    d = A.shape[1]; G = A @ B.T / d; q = np.maximum((A * A).sum(1)[:, None] / d + (B * B).sum(1)[None] / d - 2 * G, 0.0)
    return [G] + [np.exp(-q / (2 * w * w)) for w in WID]


def decomp(K):
    w, U = np.linalg.eigh(K); return np.maximum(w, 0), U


def oof(X, Y, ep, seed=0):
    """out-of-fold predictions of every target column [n, T]; per target the form and the strength come from inner episode folds of the training part only.
    One eigendecomposition per kernel serves all targets (the folds depend on the episodes alone), so each column reads what it would read alone (--selftest checks it)."""
    one = Y.ndim == 1; Y = Y[:, None] if one else Y; P, T = np.zeros_like(Y), Y.shape[1]; rng = np.random.default_rng(seed)
    for te in folds(ep, 10, rng):
        tr = ~te; mu, sd = X[tr].mean(0), X[tr].std(0); sd = np.where(sd > 1e-8, sd, 1.0); Z, Zt, yt, et = (X[tr] - mu) / sd, (X[te] - mu) / sd, Y[tr], ep[tr]; m0 = yt.mean(0)
        Ks = kernels(Z, Z); loss = np.zeros((len(Ks), LAM.size, T))
        for iv in folds(et, 5, rng):
            it = ~iv; mi = yt[it].mean(0)
            for q, K in enumerate(Ks):
                w, U = decomp(K[np.ix_(it, it)]); c, KU = U.T @ (yt[it] - mi), K[np.ix_(iv, it)] @ U
                for l, lam in enumerate(LAM): loss[q, l] += sl1(KU @ (c / (w + lam)[:, None]) + mi - yt[iv]).sum(0)
        Kt = kernels(Zt, Z); best = [np.unravel_index(loss[:, :, t].argmin(), loss.shape[:2]) for t in range(T)]
        for q in sorted({b[0] for b in best}):
            w, U = decomp(Ks[q])
            for t in (t for t in range(T) if best[t][0] == q): P[te, t] = Kt[q] @ (U @ ((U.T @ (yt[:, t] - m0[t])) / (w + LAM[best[t][1]]))) + m0[t]
    return P[:, 0] if one else P


def permute_episodes(y, ep, rng):
    e = np.unique(ep); row = {q: np.flatnonzero(ep == q) for q in e}; o = y.copy()
    for a, b in zip(e, rng.permutation(e)): o[row[a]] = np.resize(y[row[b]], row[a].size)
    return o


def read_arm(h, code, n_perm=20):
    ep, y, v = h["ci"], -h["dv"], h["own_v"]; H = h["h_own"].astype(np.float64)
    sets = {"HOWN": H, "HGT": h["h_gt"].astype(np.float64), "SPEED": np.stack([v, v * v], 1), "OWNVA": np.concatenate([v[:, None], h["code_own"][:, VC].astype(np.float64)], 1)}
    rng = np.random.default_rng(1); perm = [permute_episodes(y, ep, rng) for _ in range(n_perm)]
    Z = (H - H.mean(0)) / np.where(H.std(0) > 1e-8, H.std(0), 1.0); t = Z @ np.random.default_rng(2).normal(size=H.shape[1]); y2 = 0.3 * v + t / t.std()
    Q = oof(H, np.stack([y, y2] + perm, 1), ep); P = {"HOWN": Q[:, 0]} | {k: oof(sets[k], y, ep) for k in ("HGT", "SPEED", "OWNVA")}
    r2 = float(np.corrcoef(Q[:, 1], y2)[0, 1]); sk = [st(Q[:, 2 + i], yp)[2] for i, yp in enumerate(perm)]
    ctl = {"P1": float(np.mean(sk)) <= 0.03, "P1_mean_skill": float(np.mean(sk)), "P2": r2 >= 0.80, "P2_pearson": r2,
           "P3": bool((h["ci"] == code["ci"]).all() and (h["t0"] == code["t0"]).all() and (h["dv"] == code["dv"]).all() and np.isfinite(H).all() and np.isfinite(sets["HGT"]).all())}
    e = np.unique(ep); row = {q: np.flatnonzero(ep == q) for q in e}; rng = np.random.default_rng(0); B = {k: [] for k in P}
    for _ in range(2000):
        ix = np.concatenate([row[q] for q in rng.choice(e, e.size)])
        for k in P: B[k].append(st(P[k][ix], y[ix]))
    B = {k: np.asarray(x) for k, x in B.items()}; pc = lambda x: np.percentile(x, [2.5, 97.5]).tolist(); pt = {k: st(P[k], y) for k in P}
    out = {"n": int(y.size), "episodes": int(e.size), "h_dim": int(H.shape[1]), "sets": {k: {m: float(pt[k][i]) for i, m in enumerate(("g", "pearson", "skill"))} | {m + "_ci95": pc(B[k][:, i]) for i, m in enumerate(("g", "pearson", "skill"))} for k in P}}
    out["E"], out["E_ci95"] = float(pt["HOWN"][2] - pt["SPEED"][2]), pc(B["HOWN"][:, 2] - B["SPEED"][:, 2]); return out, ctl


def name_of(arms, ok):
    if not ok: return "BLOCKED"
    s = [a["sets"]["HOWN"]["skill"] for a in arms]
    if all(x >= 0.20 and a["E"] >= 0.10 and a["E_ci95"][0] > 0 for x, a in zip(s, arms)): return "H-HOLDS"
    return "H-NOT-SHOWN" if max(s) < 0.05 else "H-PART"


def selftest():
    def arm(kind, seed):
        r = np.random.default_rng(seed); E, K, d = 141, 9, 64; ep = np.repeat(np.arange(E), K).astype(float); n = ep.size; v = 10 + np.repeat(r.normal(0, 3, E), K); dv = np.repeat(r.normal(0, 1.5, E), K) + r.normal(0, .5, n)
        z = r.normal(size=(E, d)).repeat(K, 0) + 0.3 * r.normal(size=(n, d)); z[:, 0] = v / 3; w = z.copy(); w[:, 1] = -dv * 2
        if kind == "holds": z = w
        return {"ci": ep, "t0": np.tile(np.arange(K), E).astype(float), "dv": dv, "own_v": v, "h_own": z, "h_gt": w, "code_own": r.normal(size=(n, 60))}
    got = {}; r = np.random.default_rng(9); e = np.repeat(np.arange(30), 4).astype(float); X, Y = r.normal(size=(120, 8)), r.normal(size=(120, 3)); same = float(np.abs(oof(X, Y, e) - np.stack([oof(X, Y[:, t], e) for t in range(3)], 1)).max())
    for kind in ("holds", "lacks"):
        a = [arm(kind, s) for s in (5, 6)]; r = [read_arm(x, x, n_perm=6) for x in a]; got[kind] = (name_of([x[0] for x in r], all(x[1][c] for x in r for c in ("P1", "P2", "P3"))), [round(x[0]["sets"]["HOWN"]["skill"], 3) for x in r], [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in x[1].items()} for x in r])
    got["one_pass_equals_single"] = same; ok = same < 1e-9 and got["holds"][0] == "H-HOLDS" and got["lacks"][0] == "H-NOT-SHOWN"; print("SELFTEST", "PASS" if ok else "FAIL", json.dumps(got)); return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv: sys.exit(selftest())
    nm, arms = sys.argv[1], sys.argv[2:4]; sha = hashlib.sha256(open(D + "/PREREG_HPROBE.md", "rb").read()).hexdigest()
    res = {"prereg_sha256": sha, "arms": {}, "controls": {"P0": sha == open(D + "/PREREG_HPROBE.sha256").read().split()[0]}}
    for a in arms: res["arms"][a], res["controls"][a] = read_arm(np.load(f"{D}/out/{a}_h.npz"), np.load(f"{D}/out/{a}_code.npz"))
    ok = res["controls"]["P0"] and all(res["controls"][a][c] for a in arms for c in ("P1", "P2", "P3")); res["controls_all_pass"] = bool(ok); res["name"] = name_of([res["arms"][a] for a in arms], ok)
    res["tier"] = "probe on T1-kin aged P30 states at the first scored call; out-of-fold by episode; a diagnostic, not driving performance; intervals: episode-cluster bootstrap, B 2000, rng 0, fits held fixed"
    res["evidence_class"] = "MEASURED, hprobe.py"; json.dump(res, open(f"{D}/RESULT_HPROBE_{nm}.json", "w", newline="\n"), indent=1); print(json.dumps(res, indent=1))
