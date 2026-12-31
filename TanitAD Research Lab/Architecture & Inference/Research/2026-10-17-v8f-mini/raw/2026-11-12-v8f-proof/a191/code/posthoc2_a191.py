#!/usr/bin/env python3
"""posthoc2_a191.py FEAT_DIR OUT -- POST HOC check beside card ADD191 (names nothing). Own code, not reader_a191.
The card's reader gives the added block the same ridge penalty as F0, which costs 0.13 to 0.16 R2 on LON even for a permuted block. Here the block has its own scale s (0 allowed), chosen with the penalty on inner clip folds,
so an uninformative block costs about nothing. Blocks: enc (L1, L2, L3; 64 PCs each), enc16 (16 PCs each), enc_nl (400 random Fourier features of enc16 and ego speed), imag16, and planted signal hidden in a clip-permuted enc16 block
(the detection limit of THIS reader in a block with the real one's spectrum)."""
import hashlib, json, sys
import numpy as np
KN = (10, 20, 30); AL = 10.0 ** np.arange(0, 7); SC = (0.0, 0.03, 0.1, 0.3, 1.0); NP = 30


def spd(P, k):
    F = np.concatenate([np.zeros((len(P), 1, 2)), P], 1); return np.linalg.norm(F[:, k] - F[:, k - 2], axis=1) / 0.4


def zs(a, b):
    m, s = a.mean(0), a.std(0) + 1e-8; return (a - m) / s, (b - m) / s


def pcs(X, tr, k):
    m = X[tr].mean(0); _, _, V = np.linalg.svd(X[tr] - m, full_matrices=False); Z = (X - m) @ V[:k].T; return Z / Z[tr].std(0)[:1]      # one scale: the real spectrum is kept


def solve(A, Y, B):
    """ridge path over AL by one eigendecomposition; returns [len(AL), n_b, n_y]"""
    mu = Y.mean(0); w, Q = np.linalg.eigh(A.T @ A); c = Q.T @ (A.T @ (Y - mu)); BQ = B @ Q
    return np.stack([mu + BQ @ (c / (w[:, None] + a)) for a in AL])


def main(d, out):
    res = {"note": __doc__, "n_perm": NP}
    for r in ("RH_s0", "RH_s1", "C0R1Bb_s0", "C0R0Bb_s0"):
        z = np.load(f"{d}/FEAT_{r}.npz", allow_pickle=True); pl, gt, ci = z["plan"], z["gt"], z["ci"].astype(int); n = len(ci); nc = ci.max() + 1
        fo = np.array([int(hashlib.sha256(str(c).encode()).hexdigest()[:8], 16) % 5 for c in z["clips"]])[ci]
        Y = np.stack([spd(pl, k) - spd(gt, k) for k in KN] + [pl[:, k - 1, 1] - gt[:, k - 1, 1] for k in KN], 1); ok = np.isfinite(Y).all(1)
        ego = np.nan_to_num(z["ego"]); pf = np.stack([spd(pl, k) for k in range(5, 31, 5)] + [pl[:, k - 1, 1] for k in range(5, 31, 5)], 1)
        raw = np.hstack([ego, pf, np.nan_to_num(z["nav"])]); tk = z["trunk"].astype(float); v = ego[:, 10]
        ix = np.where(ok)[0]; Y, ci, fo, raw, tk, v = Y[ix], ci[ix], fo[ix], raw[ix], tk[ix], v[ix]; n = len(ix)
        X0f = [np.hstack([raw, pcs(tk, fo != f, 64)]) for f in range(5)]
        L = [z[k][ix].astype(float) for k in ("L1", "L2", "L3")]; I = [z[k][ix].astype(float) for k in ("I1", "I2", "I3")]
        bl = lambda S, k: [np.hstack([pcs(a, fo != f, k) for a in S]) for f in range(5)]
        e16 = bl(L, 16); rng = np.random.default_rng(3); vz = (v - v.mean()) / v.std()

        def nl(B):
            U = np.column_stack([B / B.std(0), vz]); W = rng.normal(size=(U.shape[1], 400)) / np.sqrt(U.shape[1]); return np.sqrt(2 / 400.) * np.cos(U @ W + rng.uniform(0, 6.283, 400)) * 10
        blocks = {"enc": bl(L, 64), "enc16": e16, "enc_nl": [nl(b) for b in e16], "imag16": bl(I, 16)}
        ms = np.array([v[ci == c].mean() if (ci == c).any() else 0 for c in range(nc)]); q = np.quantile(ms, [1 / 3, 2 / 3]); band = np.digitize(ms, q); rows = [np.where(ci == c)[0] for c in range(nc)]

        def src(seed):
            g = np.random.default_rng(100 + seed); s = np.arange(n)
            for b in range(3):
                m = [c for c in g.permutation(np.where(band == b)[0]) if len(rows[c])]
                for a, c in zip(m, m[1:] + m[:1]): s[rows[a]] = rows[c][np.arange(len(rows[a])) % len(rows[c])]
            return s
        # planted: a permuted enc16 block plus the residual along one unit direction, noise set for R2 p on each family's 4 s target
        for p in (0.02, 0.05):
            for nm, t in (("LON", 1), ("LAT", 4)):
                g = np.random.default_rng(int(p * 1000) + t); y = (Y[:, t] - Y[:, t].mean()) / Y[:, t].std(); sig = np.sqrt(p) * y + np.sqrt(1 - p) * g.normal(size=n); s0 = src(77)
                blocks[f"plant{p}_{nm}"] = [np.hstack([b[s0], sig[:, None]]) for b in e16]
        # X0 differs per fold through the trunk PCs: wrap
        Wb = np.vstack([np.ones(nc), np.random.default_rng(0).multinomial(nc, np.full(nc, 1 / nc), 2000)])

        def run(b, s=None):
            P = np.full(Y.shape, np.nan); pk = []
            for f in range(5):
                m = fo == f; Pf, k = oof_one(X0f[f], None if b is None else b[f], Y, ci, fo, f, s); P[m] = Pf; pk += k
            return np.stack([np.bincount(ci, (Y[:, t] - P[:, t]) ** 2, nc) for t in range(6)], 1), pk
        sst = np.zeros((nc, 6))
        for f in range(5):
            m = fo == f; mu = Y[~m].mean(0); e = (Y - mu) ** 2
            for t in range(6): sst[:, t] += np.bincount(ci[m], e[m, t], nc)
        r2 = lambda s: 1 - (Wb @ s) / (Wb @ sst)
        base, _ = run(None); rb = r2(base); o = {"F0_LON": float(rb[0, :3].mean()), "F0_LAT": float(rb[0, 3:].mean()), "n": n}
        for nm, b in blocks.items():
            s1, pk = run(b); c = r2(s1) - rb; e = {"LON": [float(c[0, :3].mean())] + np.percentile(c[1:, :3].mean(1), [2.5, 97.5]).tolist(), "LAT": [float(c[0, 3:].mean())] + np.percentile(c[1:, 3:].mean(1), [2.5, 97.5]).tolist(), "per_target": c[0].round(4).tolist(), "scale_zero_share": float(np.mean(np.array(pk) == 0))}
            if not nm.startswith("plant") and r.startswith("RH"):
                pv = np.array([(r2(run(b, src(j))[0])[0] - rb[0]) for j in range(NP)]); e["perm_mean"] = [float(pv[:, :3].mean()), float(pv[:, 3:].mean())]; e["perm_p95"] = [float(np.quantile(pv[:, :3].mean(1), .95)), float(np.quantile(pv[:, 3:].mean(1), .95))]
            o[nm] = e; print(r, nm, json.dumps(e), flush=True)
        res[r] = o; json.dump(res, open(out, "w"), indent=1); print(r, "F0", o["F0_LON"], o["F0_LAT"], flush=True)


def oof_one(X0, B, Y, cl, fo, f, src):
    tr, te = np.where(fo != f)[0], np.where(fo == f)[0]
    if B is not None and src is not None: B = B[src]
    u = np.unique(cl[tr]); g = dict(zip(np.random.default_rng(7).permutation(u), np.arange(len(u)) % 3)); gi = np.array([g[c] for c in cl[tr]])
    scs = (0.0,) if B is None else SC; sse = np.zeros((len(scs), len(AL), Y.shape[1]))
    for k in range(3):
        a, b = tr[gi != k], tr[gi == k]; x, y = zs(X0[a], X0[b])
        for i, s in enumerate(scs):
            A, C = (x, y) if s == 0 else (np.hstack([x, s * B[a]]), np.hstack([y, s * B[b]]))
            sse[i] += ((solve(A, Y[a], C) - Y[b]) ** 2).sum(1)
    x, y = zs(X0[tr], X0[te]); P = np.zeros((len(te), Y.shape[1])); pk = []
    for t in range(Y.shape[1]):
        i, j = np.unravel_index(sse[:, :, t].argmin(), sse.shape[:2]); s = scs[i]; pk.append(s)
        A, C = (x, y) if s == 0 else (np.hstack([x, s * B[tr]]), np.hstack([y, s * B[te]]))
        P[:, t] = solve(A, Y[tr][:, [t]], C)[j, :, 0]
    return P, pk


if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
