"""dvkey_read.py NAME ARM_s0 ARM_s1 -- PREREG_DVKEY's statistics and controls from <ARM>_key.npz; writes RESULT_DVKEY_<NAME>.json."""
import json, os, sys, hashlib
import numpy as np
H = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"; D = H + "/dvkey"
REC = {"BS": H + "/bsr/replay/REC_{a}.npz", "BHD": H + "/bhd/replay/REC_{a}.npz", "BS4": H + "/bs4r/replay/REC_{a}.npz"}
name, arms = sys.argv[1], sys.argv[2:4]
def sl1(x):
    a = np.abs(x); return np.where(a < 1, 0.5 * a * a, a - 0.5)
def st(h, y):
    d = float(sl1(y).mean())
    return {"g": float((h * y).sum() / (y * y).sum()), "pearson": float(np.corrcoef(h, y)[0, 1]) if h.std() > 0 and y.std() > 0 else 0.0, "skill": 1 - float(sl1(h - y).mean()) / d,
            "r_key": float(np.median(np.abs(h)) / np.median(np.abs(y))), "median_abs_dv_hat": float(np.median(np.abs(h))), "median_abs_dv_tgt": float(np.median(np.abs(y))), "n": int(h.size)}
out = {"prereg_sha256": hashlib.sha256(open(D + "/PREREG_DVKEY.md", "rb").read()).hexdigest(), "arms": {}, "controls": {}}
out["controls"]["P0"] = out["prereg_sha256"] == open(D + "/PREREG_DVKEY.sha256").read().split()[0]
for a in arms:
    k = np.load(f"{D}/out/{a}_key.npz"); z = np.load(REC[name].format(a=a), allow_pickle=True)
    ci, t0, y, h = k["k_ci"], k["k_t0"], -k["k_dv"], k["k_dv_hat"]
    c = {"K0": bool(ci.size == 1271 == z["ci"].size and (ci == z["ci"]).all() and (t0 == z["t0"]).all() and np.abs(k["k_dv"] - z["dv"]).max() <= 1e-6 and int(k["n_bad"]) == 0),
         "K1": bool(np.isfinite(k["k_base_err"]).all() and k["k_base_err"].max() <= 1e-5 and (k["k_base_err_next"] > 1e-3).mean() > 0.5)}
    eps = np.unique(ci); rng = np.random.default_rng(0); row = {e: np.flatnonzero(ci == e) for e in eps}
    per = rng.permutation(eps); ps = np.concatenate([np.resize(y[row[q]], row[e].size) for e, q in zip(eps, per)]); ho = np.concatenate([h[row[e]] for e in eps])
    c["K2"] = bool(abs(np.corrcoef(ho, ps)[0, 1]) < 0.10) if h.std() > 0 else True
    c["K2_value"] = float(np.corrcoef(ho, ps)[0, 1]) if h.std() > 0 else 0.0
    o, n = st(y, y), st(0 * y, y); c["K3"] = bool(abs(o["g"] - 1) < 1e-12 and o["skill"] == 1.0 and n["g"] == 0.0 and n["skill"] == 0.0)
    s = st(h, y); B = []
    rng = np.random.default_rng(0)
    for _ in range(2000):
        ix = np.concatenate([row[e] for e in rng.choice(eps, eps.size)]); q = st(h[ix], y[ix]); B.append((q["g"], q["pearson"], q["skill"]))
    lo, hi = np.percentile(np.asarray(B), [2.5, 97.5], axis=0); s.update({f"{m}_ci95": [float(lo[i]), float(hi[i])] for i, m in enumerate(("g", "pearson", "skill"))}, mean_dv_hat=float(h.mean()), mean_dv_tgt=float(y.mean()))
    out["arms"][a], out["controls"][a] = s, c
ok = out["controls"]["P0"] and all(out["controls"][a][k] for a in arms for k in ("K0", "K1", "K2", "K3"))
g, p = [out["arms"][a]["g"] for a in arms], [out["arms"][a]["pearson"] for a in arms]
out["controls_all_pass"] = bool(ok)
out["name"] = "BLOCKED" if not ok else "HEAD-CARRIES" if min(g) >= 0.25 and min(p) >= 0.30 else "HEAD-LOST" if max(g) < 0.10 else "HEAD-PART"
out["tier"] = "T1-kin aged P30 replay, the first scored model call per window; episode-cluster bootstrap 141 episodes, B 2000, rng 0 (episode question only)"; out["evidence_class"] = "MEASURED, dvkey_read.py"
json.dump(out, open(f"{D}/RESULT_DVKEY_{name}.json", "w", newline="\n"), indent=1); print(json.dumps(out, indent=1))
