"""codecarry_read.py NAME ARM_s0 ARM_s1 [--out-dir DIR] -- PREREG_CODECARRY's statistics, controls and name from <ARM>_code.npz; writes RESULT_CODECARRY_<NAME>.json. Selftest: --selftest."""
import hashlib, json, os, sys
import numpy as np
H = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"; D = H + "/codecarry"
CONDS = ("OWN", "OWN2", "GTALL", "GTSPEED", "GTVA", "GTREST", "SHUF", "LABELS")


def sl1(x):
    a = np.abs(x); return np.where(a < 1, 0.5 * a * a, a - 0.5)


def st(h, y):
    d = float(sl1(y).mean())
    return np.array([float((h * y).sum() / (y * y).sum()), float(np.corrcoef(h, y)[0, 1]) if h.std() > 0 and y.std() > 0 else 0.0, 1 - float(sl1(h - y).mean()) / d])


def read_arm(z, key):
    """-> (stats dict, controls dict) of one arm; z = its _code.npz, key = the banked dvkey rows"""
    y_all = -z["dv"]; ctl = {}
    ctl["C0"] = bool(z["ci"].size == key["k_ci"].size and (z["ci"] == key["k_ci"]).all() and (z["t0"] == key["k_t0"]).all() and np.abs(z["dv"] - key["k_dv"]).max() <= 1e-6 and int(z["n_bad"]) == 0
                     and np.abs(z["OWN"] - key["k_dv_hat"]).max() <= 1e-3)
    ctl["C0_max_abs_own_minus_banked"] = float(np.abs(z["OWN"] - key["k_dv_hat"]).max()) if z["OWN"].size == key["k_dv_hat"].size else None
    ctl["C1_max_abs"] = float(np.abs(z["OWN2"] - z["OWN"]).max()); ctl["C1"] = ctl["C1_max_abs"] <= 1e-6
    a, b = st(y_all, y_all), st(0 * y_all, y_all); ctl["C2"] = bool(abs(a[0] - 1) < 1e-12 and a[2] == 1.0 and b[0] == 0.0 and b[2] == 0.0)
    m = (z["has"] > 0) & np.isfinite(z["SHUF"]); va = m & np.isfinite(z["v_a"])
    ctl["C3_median_abs_va_minus_logged"] = float(np.median(np.abs(z["v_a"] - z["logged_v"])[va])) if va.any() else None; ctl["C3"] = bool(va.any() and ctl["C3_median_abs_va_minus_logged"] <= 0.10)
    ci, y, h = z["ci"][m], y_all[m], {c: z[c][m] for c in CONDS}; eps = np.unique(ci); row = {e: np.flatnonzero(ci == e) for e in eps}
    pt = {c: st(h[c], y) for c in CONDS}; rng = np.random.default_rng(0); B = {c: [] for c in CONDS}
    for _ in range(2000):
        ix = np.concatenate([row[e] for e in rng.choice(eps, eps.size)])
        for c in CONDS: B[c].append(st(h[c][ix], y[ix]))
    B = {c: np.asarray(v) for c, v in B.items()}; pc = lambda v: np.percentile(v, [2.5, 97.5]).tolist()
    out = {"n_windows": int(m.sum()), "n_all": int(m.size), "episodes": int(eps.size), "share_va_finite": float(va.sum() / max(m.sum(), 1)), "conditions": {}}
    for c in CONDS:
        out["conditions"][c] = {k: float(pt[c][i]) for i, k in enumerate(("g", "pearson", "skill"))} | {k + "_ci95": pc(B[c][:, i]) for i, k in enumerate(("g", "pearson", "skill"))} | {
            "median_abs_dv_hat": float(np.median(np.abs(h[c])))}
    out["G"], out["G_ci95"] = float(pt["GTALL"][0] - pt["OWN"][0]), pc(B["GTALL"][:, 0] - B["OWN"][:, 0])
    out["pearson_GTALL_minus_SHUF"], out["pearson_GTALL_minus_SHUF_ci95"] = float(pt["GTALL"][1] - pt["SHUF"][1]), pc(B["GTALL"][:, 1] - B["SHUF"][:, 1])
    for c in ("GTSPEED", "GTVA", "GTREST", "LABELS"): out[f"share_of_G_{c}"] = float((pt[c][0] - pt["OWN"][0]) / out["G"]) if out["G"] else None
    return out, ctl


def name_of(arms, ok):
    if not ok: return "BLOCKED"
    if all(a["G"] >= 0.25 and a["G_ci95"][0] > 0.10 and a["pearson_GTALL_minus_SHUF"] >= 0.20 for a in arms): return "CODE-CARRIES"
    return "CODE-NOT" if all(a["G"] < 0.10 for a in arms) else "CODE-PART"


def selftest():
    """synthetic arms with a known answer, through the same read_arm / name_of"""
    rng = np.random.default_rng(3); E, K = 60, 9; ci = np.repeat(np.arange(E), K).astype(float); n = ci.size; v = 10 + np.repeat(rng.normal(0, 3, E), K); dv = np.repeat(rng.normal(0, 1.5, E), K) + rng.normal(0, .5, n); y = -dv
    def arm(share_code, share_own, **kw):
        z = {"ci": ci, "t0": np.tile(np.arange(K), E).astype(float), "dv": dv, "logged_v": v, "own_v": v + dv, "has": np.ones(n), "v_a": v + rng.normal(0, .01, n), "n_bad": 0}
        o = share_own * y + rng.normal(0, .2, n); g = share_code * y + rng.normal(0, .2, n)
        z |= {"OWN": o, "OWN2": o.copy(), "GTALL": g, "GTSPEED": g.copy(), "GTVA": g.copy(), "GTREST": o.copy(), "SHUF": rng.permutation(g), "LABELS": g.copy()}; z |= kw
        return z, {"k_ci": z["ci"], "k_t0": z["t0"], "k_dv": z["dv"], "k_dv_hat": o}
    def run(*p):
        r = [read_arm(*arm(*q[0], **q[1])) for q in p]; return name_of([x[0] for x in r], all(x[1][c] for x in r for c in ("C0", "C1", "C2", "C3")))
    P = lambda *a, **k: (a, k); got = {
        "carries": run(P(0.8, 0.05), P(0.7, 0.04)), "not": run(P(0.08, 0.05), P(0.06, 0.04)), "one_seed": run(P(0.8, 0.05), P(0.06, 0.04)), "no_leak_high_own": run(P(0.8, 0.8), P(0.7, 0.7)),
        "blocked_va": run(P(0.8, 0.05, v_a=v + 3.0), P(0.7, 0.04)), "blocked_bad": run(P(0.8, 0.05, n_bad=1), P(0.7, 0.04)), "blocked_own2": run(P(0.8, 0.05, OWN2=np.zeros(n)), P(0.7, 0.04)),
        "shuf_as_good": run(P(0.8, 0.05, SHUF=0.8 * y), P(0.7, 0.04, SHUF=0.7 * y))}
    want = {"carries": "CODE-CARRIES", "not": "CODE-NOT", "one_seed": "CODE-PART", "no_leak_high_own": "CODE-NOT", "blocked_va": "BLOCKED", "blocked_bad": "BLOCKED", "blocked_own2": "BLOCKED", "shuf_as_good": "CODE-PART"}
    bad = {k: (got[k], want[k]) for k in want if got[k] != want[k]}; print("SELFTEST", "PASS" if not bad else "FAIL", got if not bad else bad); return 1 if bad else 0


if __name__ == "__main__":
    if "--selftest" in sys.argv: sys.exit(selftest())
    nm, arms = sys.argv[1], sys.argv[2:4]; sha = hashlib.sha256(open(D + "/PREREG_CODECARRY.md", "rb").read()).hexdigest()
    res = {"prereg_sha256": sha, "arms": {}, "controls": {"P0": sha == open(D + "/PREREG_CODECARRY.sha256").read().split()[0]}}
    for a in arms: res["arms"][a], res["controls"][a] = read_arm(np.load(f"{D}/out/{a}_code.npz"), np.load(f"{H}/dvkey/out/{a}_key.npz"))
    ok = res["controls"]["P0"] and all(res["controls"][a][c] for a in arms for c in ("C0", "C1", "C2", "C3")); res["controls_all_pass"] = bool(ok); res["name"] = name_of([res["arms"][a] for a in arms], ok)
    res["tier"] = "T1-kin aged P30 replay, first scored call; conditions other than OWN hand the model a label and are T0 diagnostics, never driving performance; episode-cluster bootstrap, B 2000, rng 0 (episode question only)"
    res["evidence_class"] = "MEASURED, codecarry_read.py"; json.dump(res, open(f"{D}/RESULT_CODECARRY_{nm}.json", "w", newline="\n"), indent=1); print(json.dumps(res, indent=1))
