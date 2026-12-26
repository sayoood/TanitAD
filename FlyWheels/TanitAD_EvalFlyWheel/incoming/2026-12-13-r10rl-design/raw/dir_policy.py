"""POST-HOC, exploratory, CPU: (1) what drives a 4-sample group's reward spread; (2) does A1's frozen emitting query q AT THE PICK
predict which nearby plan is better? One-step local policy over in-fan neighbours (the pick's own index stays the pick: rank key frozen)."""
import gzip, json, os, sys
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
W = "C:/Users/Admin/l7ns2_work"; RD = "C:/Users/Admin/l7ns4_work/redump"
def load(fan, scd, qf):
    f = np.load(fan); tok = f["token"].astype(str); sel = f["sel_idx"].astype(int); at = f["anchor_traj"].astype(np.float64); key = f["sel_score_v3"].astype(np.float64)
    n, c = at.shape[:2]; S = {k: np.zeros((n, c)) for k in ("nc", "dac", "ep", "ttc", "c", "pdms")}
    for i, t in enumerate(tok):
        z = np.load(os.path.join(scd, t + ".npz"))
        for k in S: S[k][i] = z[k]
    z = np.load(qf); assert (z["token"].astype(str) == tok).all(); q = z["q"]; qp = q[np.arange(n), sel].astype(np.float32); del q
    return dict(tok=tok, sel=sel, at=at, key=key, S=S, qp=qp)
def jl(p):
    return json.load(gzip.open(p) if p.endswith(".gz") else open(p))
def find_logs(tok):
    d = jl(W + "/thor_meta/TOKEN_INDEX_A1.json.gz"); e = jl(W + "/thor_meta/NAVTRAIN_SAMPLE_TOKENS.json")
    print("IDX", type(d), str(d)[:300]); print("SMP", type(e), str(e)[:300])
if len(sys.argv) > 1 and sys.argv[1] == "peek": find_logs(None); sys.exit()
bank = load(RD + "/bank/fan_R8_LEGAL.npz", W + "/scores_bank", RD + "/bank/q_R8_LEGAL.npz")
smp = load(RD + "/sample_s0/fan_R8_LEGAL.npz", W + "/scores_devsample_s0", RD + "/sample_s0/q_R8_LEGAL.npz")
idx = jl(W + "/thor_meta/TOKEN_INDEX_A1.json.gz")["index"]
def walk(o, out):
    if isinstance(o, dict):
        if "token" in o and ("log" in o or "log_name" in o): out[o["token"]] = o.get("log") or o.get("log_name")
        for k, v in o.items():
            if isinstance(v, dict) and "log" in v and len(k) == 16: out[k] = v["log"]
            elif isinstance(v, list) and v and isinstance(v[0], str) and len(v[0]) == 16 and k.startswith("20"): out.update({t: k for t in v})
            else: walk(v, out)
    elif isinstance(o, list):
        for v in o: walk(v, out)
    return out
sl = jl(W + "/thor_meta/NAVTRAIN_SAMPLE_TOKENS.json")["token_log"]
blog = np.array([idx[t]["log"] for t in bank["tok"]]); slog = np.array([sl.get(t, "") for t in smp["tok"]])
res = {"bank_logs": len(set(blog)), "sample_logs": len(set(slog)), "sample_missing_log": int((slog == "").sum())}
# ---- (1) group spread decomposition: each top-16 candidate + its 3 nearest fan members
def groups(D):
    P = D["at"][:, :, :6]; top = np.argsort(-D["key"], 1)[:, :16]; n = len(P); out = []
    for i in range(n):
        dd = np.linalg.norm(P[i][top[i]][:, None] - P[i][None], axis=-1).max(-1); nn = np.argsort(dd, 1)[:, :4]
        out.append(np.stack([D["S"][k][i][nn] for k in ("nc", "dac", "ttc", "c", "ep", "pdms")] + [P[i][nn][:, :, 5, 0]], -1))
    return np.stack(out)                                            # [n, 16, 4, 7]
G = groups(bank); r = G[..., 5]; sp = r.max(-1) - r.min(-1); nz = sp > 1e-6
safe_same = np.all([(G[..., j].max(-1) == G[..., j].min(-1)) for j in range(3)], 0)
ep_only = nz & safe_same & (G[..., 3].max(-1) == G[..., 3].min(-1))
A = (r - r.mean(-1, keepdims=True)) / (r.std(-1, ddof=1, keepdims=True) + 1e-4)       # the release's normalised advantage
Ac = r - r.mean(-1, keepdims=True)                                                     # centre-only
xc = G[..., 6] - G[..., 6].mean(-1, keepdims=True)
res["groups"] = {"zero": float((~nz).mean()), "ep_only": float(ep_only.mean()), "safety_moves": float((nz & ~safe_same).mean()),
  "median_spread_ep_only": float(np.median(sp[ep_only])), "median_spread_safety": float(np.median(sp[nz & ~safe_same])),
  "share_of_|A|_mass_in_ep_only_groups_release_norm": float(np.abs(A)[ep_only].sum() / np.abs(A).sum()),
  "share_of_|A|_mass_in_ep_only_groups_centre_only": float(np.abs(Ac)[ep_only].sum() / np.abs(Ac).sum()),
  "push_longer_release_norm": float((A.clip(0) * np.sign(xc)).sum() / A.clip(0).sum()), "push_longer_centre_only": float((Ac.clip(0) * np.sign(xc)).sum() / Ac.clip(0).sum())}
# release advantage WITH veto and the >= bar mask, vs the proposed form
def adv_stats(form, bar, veto_ttc):
    ng = (G[..., 0] < 1) | (G[..., 1] < 1); tf = G[..., 2] < 1; veto = ng | tf if veto_ttc else ng
    a = (r - r.mean(-1, keepdims=True)); a = a / (r.std(-1, ddof=1, keepdims=True) + 1e-4) if form == "std" else a
    a = np.where(veto, -1.0, a.clip(0) * (r > bar - 1e-6)); t = np.abs(a).sum(); pos = a.clip(0)
    only_ttc = tf & ~ng
    return {"frac_pos": float((a > 0).mean()), "frac_veto": float(veto.mean()), "ep_only_share_of_|A|": float(pos[ep_only].sum() / t), "ttc_fail_samples_with_negative_A": float((a[only_ttc] < 0).mean()),
            "ttc_fail_samples_with_positive_A": float((a[only_ttc] > 0).mean()), "net_push_longer": float((a * np.sign(xc)).sum() / t), "frac_groups_any_signal": float((a != 0).any(-1).mean())}
res["adv"] = {f"{f}_bar{b}_vetoTTC{v}": adv_stats(f, b, v) for f, b, v in (("std", 0.0, False), ("std", 0.95, False), ("ctr", 0.95, False), ("ctr", 0.95, True), ("std", 0.95, True))}
# ---- (2) one-step local direction policy at the pick: 8 displacement bins (dx, dy at 4 s), value = in-fan neighbour closest to the target displacement
DIRS = [(0.75, 0), (1.5, 0), (-0.75, 0), (-1.5, 0), (0, 0.4), (0, -0.4), (3.0, 0), (-3.0, 0)]
def targets(D):
    n = len(D["sel"]); ar = np.arange(n); P = D["at"][:, :, :6]; pk = P[ar, D["sel"]]; h = np.arctan2(pk[:, 5, 1] - pk[:, 4, 1], pk[:, 5, 0] - pk[:, 4, 0]); sp = np.linalg.norm(pk[:, 5] - pk[:, 4], axis=-1); h = np.where(sp < 0.2, 0, h)
    d = P[:, :, 5] - pk[:, None, 5]; al = d[..., 0] * np.cos(h)[:, None] + d[..., 1] * np.sin(h)[:, None]; la = -d[..., 0] * np.sin(h)[:, None] + d[..., 1] * np.cos(h)[:, None]
    pd = D["S"]["pdms"]; own = pd[ar, D["sel"]]; Y = np.zeros((n, len(DIRS))); ix = np.zeros((n, len(DIRS)), int); ok = np.zeros((n, len(DIRS)), bool)
    for j, (a, l) in enumerate(DIRS):
        e = np.hypot(al - a, 2 * (la - l)); e[ar, D["sel"]] = 1e9; k = e.argmin(1); ix[:, j] = k; ok[:, j] = e[ar, k] < 0.5 * max(abs(a), 2 * abs(l)); Y[:, j] = np.where(ok[:, j], pd[ar, k] - own, 0.0)
    return Y, ix, ok
def feats(D):
    n = len(D["sel"]); ar = np.arange(n); pk = D["at"][ar, D["sel"]]; ks = -np.sort(-D["key"], 1)
    return np.concatenate([D["qp"], pk.reshape(n, -1), ks[:, :5] - ks[:, :1]], 1)
Yb, ib, okb = targets(bank); Ys, is_, oks = targets(smp); Xb, Xs = feats(bank), feats(smp); mu, sd = Xb.mean(0), Xb.std(0) + 1e-6; Xb = (Xb - mu) / sd; Xs = (Xs - mu) / sd
def boot(x, lg, B=2000):
    u, inv = np.unique(lg, return_inverse=True); s = np.bincount(inv, x); c = np.bincount(inv); g = np.random.default_rng(0); k = g.integers(0, len(u), (B, len(u))); m = s[k].sum(1) / c[k].sum(1)
    return [round(float(v) * 100, 3) for v in (x.mean(), *np.quantile(m, [.025, .975]))]
res["dirs"] = {str(d): {"covered": float(okb[:, j].mean()), "const_shift_gain_x100": round(float(Yb[:, j].mean() * 100), 3)} for j, d in enumerate(DIRS)}
res["oracle_dir_gain"] = {"bank": boot(np.maximum(Yb.max(1), 0), blog), "sample": boot(np.maximum(Ys.max(1), 0), slog)}
ul = np.array(sorted(set(blog))); fold = np.array([np.searchsorted(ul, l) % 5 for l in blog])
def apply(pred, Y, ok, D, ix):
    p = np.where(ok, pred, -1); j = p.argmax(1); ar = np.arange(len(j)); mv = p[ar, j] > 0; g = np.where(mv, Y[ar, j], 0.0); n = ar
    t = {k: float(np.where(mv, D["S"][k][ar, ix[ar, j]] - D["S"][k][ar, D["sel"]], 0).mean() * 100) for k in ("nc", "dac", "ttc", "ep")}
    return g, t, float(mv.mean())
for name, mk in (("ridge1e3", lambda: Ridge(1e3)), ("ridge1e4", lambda: Ridge(1e4)), ("hgb", lambda: HGB(max_iter=80, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=100, l2_regularization=10.0))):
    cv = np.zeros_like(Yb); hs = np.zeros_like(Ys)
    for j in range(len(DIRS)):
        for k in range(5):
            m = mk().fit(Xb[fold != k], Yb[fold != k, j]); cv[fold == k, j] = m.predict(Xb[fold == k])
        hs[:, j] = mk().fit(Xb, Yb[:, j]).predict(Xs)
    g, t, mv = apply(cv, Yb, okb, bank, ib); g2, t2, mv2 = apply(hs, Ys, oks, smp, is_)
    res[name] = {"bank_cv_gain": boot(g, blog), "terms": t, "moved": mv, "sample_gain": boot(g2, slog), "sample_terms": t2, "sample_moved": mv2}
    g = np.random.default_rng(1); perm = g.permutation(len(Xb)); m0 = np.stack([mk().fit(Xb[perm], Yb[:, j]).predict(Xs) for j in range(len(DIRS))], 1); g3, _, mv3 = apply(m0, Ys, oks, smp, is_); res[name]["shuffled_label_control_sample"] = boot(g3, slog) + [mv3]
# learning curve in training LOGS, scored on the fixed held-out sample (ridge 1e3), 5 draws each
res["curve"] = {}
for nl in (25, 50, 100, 200):
    gs = []
    for rep in range(5 if nl < 200 else 1):
        kl = np.random.default_rng(10 + rep).choice(ul, nl, replace=False); mm = np.isin(blog, kl)
        hs = np.stack([Ridge(1e3).fit(Xb[mm], Yb[mm, j]).predict(Xs) for j in range(len(DIRS))], 1); g, t, _ = apply(hs, Ys, oks, smp, is_); gs.append(g.mean() * 100)
    res["curve"][nl] = {"mean": round(float(np.mean(gs)), 3), "min": round(float(np.min(gs)), 3), "max": round(float(np.max(gs)), 3)}
json.dump(res, open("C:/Users/Admin/l6design/dir_policy.json", "w"), indent=1); print(json.dumps(res, indent=1))
