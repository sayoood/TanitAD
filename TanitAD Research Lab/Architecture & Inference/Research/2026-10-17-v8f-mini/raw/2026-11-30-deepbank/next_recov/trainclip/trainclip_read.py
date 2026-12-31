"""trainclip_read.py NAME ARM_s0 ARM_s1 [--out-dir DIR] [--prereg PATH] -- PREREG_TRAINCLIP_DRAFT's statistics, controls and name from trainclip/out/<ARM>_key.npz (the keyed replay of dvkey.py on 141 TRAINING clips).
Compared with dvkey/out/<ARM>_key.npz (the same arms on the 141 EVAL clips). Writes RESULT_TRAINCLIP_<NAME>.json. DRAFT thresholds: the MM sets them when the prereg is frozen (constants below)."""
import hashlib
import json
import os
import sys

import numpy as np

H = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
DV = H + "/dvkey"
D = H + "/trainclip"
JOIN = "C:/Users/Admin/lever3/merged/join_union.npz"
# ---- DRAFT constants (the MM freezes them)
CARRY_G, CARRY_P, CARRY_DIFF_LO, LOST_G = 0.25, 0.30, 0.10, 0.10
GATE = ("T0", "K1", "K2b", "K3")            # K2 (one shuffle, bar 0.10, as dvkey) is reported; dvkey's K2_NULL.json showed 4 to 8 % of single shuffles miss it, so the gate is K2b: |null mean| < 0.02
B, NPERM = 2000, 5000


def sl1(x):
    a = np.abs(x)
    return np.where(a < 1, 0.5 * a * a, a - 0.5)


def st(h, y):
    d = float(sl1(y).mean())
    return {"g": float((h * y).sum() / (y * y).sum()), "pearson": float(np.corrcoef(h, y)[0, 1]) if h.std() > 0 and y.std() > 0 else 0.0, "skill": 1 - float(sl1(h - y).mean()) / d,
            "r_key": float(np.median(np.abs(h)) / np.median(np.abs(y))), "median_abs_dv_hat": float(np.median(np.abs(h))), "median_abs_dv_tgt": float(np.median(np.abs(y))), "n": int(h.size)}


def rows_of(k):
    ci = k["k_ci"].astype(np.int64)
    return ci, k["k_t0"].astype(np.int64), -k["k_dv"], k["k_dv_hat"]


def read_arm(a, kdir, grid, jclip):
    k = np.load(f"{kdir}/{a}_key.npz")
    ci, t0, y, h = rows_of(k)
    c = {}
    # T0 replaces dvkey's K0 (no banked replay record exists for training clips): the keyed rows are the grid's windows, in the runner's order, n 1,271, all finite, no bad call
    ci_of = {c_: i for i, c_ in enumerate(jclip)}
    want = [(ci_of[c_], int(t)) for c_ in grid["order"] for t in grid["windows"][c_]]
    c["T0"] = bool(ci.size == len(want) == grid["n_windows"] and list(zip(ci.tolist(), t0.tolist())) == want and np.isfinite(k["k_dv"]).all() and np.isfinite(h).all() and int(k["n_bad"]) == 0)
    c["K1"] = bool(np.isfinite(k["k_base_err"]).all() and k["k_base_err"].max() <= 1e-5 and (k["k_base_err_next"] > 1e-3).mean() > 0.5)
    eps = np.unique(ci)
    row = {e: np.flatnonzero(ci == e) for e in eps}
    ho = np.concatenate([h[row[e]] for e in eps])

    def one(rng):
        per = rng.permutation(eps)
        return float(np.corrcoef(ho, np.concatenate([np.resize(y[row[q]], row[e].size) for e, q in zip(eps, per)]))[0, 1])
    if h.std() > 0:
        c["K2_value"] = one(np.random.default_rng(0))
        c["K2"] = bool(abs(c["K2_value"]) < 0.10)
        rng = np.random.default_rng(1)
        null = np.array([one(rng) for _ in range(NPERM)])
        c["K2b_null_mean"], c["K2b_null_sd"], c["K2b_share_miss_0.10"] = float(null.mean()), float(null.std()), float((np.abs(null) >= 0.10).mean())
        c["K2b"] = bool(abs(null.mean()) < 0.02)
    else:
        c.update(K2_value=0.0, K2=True, K2b=True)
    o, n = st(y, y), st(0 * y, y)
    c["K3"] = bool(abs(o["g"] - 1) < 1e-12 and o["skill"] == 1.0 and n["g"] == 0.0 and n["skill"] == 0.0)
    return {"ci": ci, "y": y, "h": h, "eps": eps, "row": row, "stats": st(h, y), "controls": c}


def boot_g(r, rng):
    ix = np.concatenate([r["row"][e] for e in rng.choice(r["eps"], r["eps"].size)])
    q = st(r["h"][ix], r["y"][ix])
    return q["g"], q["pearson"]


def main():
    args = [a for a in sys.argv[1:]]
    name, arms = args[0], args[1:3]
    kdir = os.environ.get("TRAINCLIP_OUT", D + "/out")                        # the selftest points this at synthetic rows
    grid = json.load(open(D + "/grid_trainclip.json", encoding="utf-8"))
    jclip = np.load(JOIN, allow_pickle=False)["clip"].tolist()
    ev = json.load(open(f"{DV}/RESULT_DVKEY_{name}.json", encoding="utf-8"))
    pre = D + "/PREREG_TRAINCLIP_DRAFT.md"
    out = {"prereg_draft_sha256": hashlib.sha256(open(pre, "rb").read()).hexdigest() if os.path.isfile(pre) else None, "draft_constants": {"CARRY_G": CARRY_G, "CARRY_P": CARRY_P, "CARRY_DIFF_LO": CARRY_DIFF_LO, "LOST_G": LOST_G, "GATE": GATE},
           "arms": {}, "controls": {}}
    ok_all = True
    res_arms = {}
    for a in arms:
        r = read_arm(a, kdir, grid, jclip)
        e = rows_of(np.load(f"{DV}/out/{a}_key.npz"))
        ev_r = {"ci": e[0], "y": e[2], "h": e[3], "eps": np.unique(e[0])}
        ev_r["row"] = {x: np.flatnonzero(e[0] == x) for x in ev_r["eps"]}
        rng = np.random.default_rng(0)
        Bt = np.array([[*boot_g(r, rng), *boot_g(ev_r, rng)] for _ in range(B)])                  # train and eval clips resampled independently
        s = dict(r["stats"])
        s["g_ci95"] = [float(x) for x in np.percentile(Bt[:, 0], [2.5, 97.5])]
        s["pearson_ci95"] = [float(x) for x in np.percentile(Bt[:, 1], [2.5, 97.5])]
        s["g_eval_on_eval_clips"] = ev["arms"][a]["g"]
        s["g_eval_ci95"] = ev["arms"][a]["g_ci95"]
        s["g_train_minus_g_eval"] = s["g"] - ev["arms"][a]["g"]
        s["g_train_minus_g_eval_ci95"] = [float(x) for x in np.percentile(Bt[:, 0] - Bt[:, 2], [2.5, 97.5])]
        s["mean_dv_tgt"], s["mean_dv_hat"] = float(r["y"].mean()), float(r["h"].mean())
        out["arms"][a], out["controls"][a] = s, r["controls"]
        ok_all &= all(r["controls"][g] for g in GATE)
        res_arms[a] = s
    g = [res_arms[a]["g"] for a in arms]
    p = [res_arms[a]["pearson"] for a in arms]
    dl = [res_arms[a]["g_train_minus_g_eval_ci95"][0] for a in arms]
    out["controls_all_pass"] = bool(ok_all)
    out["name"] = ("BLOCKED" if not ok_all else "CLIPS-CARRY" if min(g) >= CARRY_G and min(p) >= CARRY_P and min(dl) > CARRY_DIFF_LO else "ROWS-CARRY" if max(g) < LOST_G else "UNRESOLVED")
    out["reported_beside_names_nothing"] = "g_fit (training rows at p_gt 0.5, bs4r/HEADFIT_*.json) 0.724 BS4_s0, 0.657 BS_s0, 0.641 BS_s1 (BS4_s1 not measured): share of the g_fit - g_eval gap closed = (g_train - g_eval) / (g_fit - g_eval)"
    out["tier"] = "T1-kin aged P30 replay on 141 TRAINING clips (corpus part), the first scored model call per window; clip-bootstrap B 2000 rng 0, train and eval clips resampled independently (clip question only; one training run per seed)"
    out["evidence_class"] = "MEASURED, trainclip_read.py"
    json.dump(out, open(f"{kdir if os.environ.get('TRAINCLIP_OUT') else D}/RESULT_TRAINCLIP_{name}.json", "w", newline="\n"), indent=1)
    print(json.dumps(out, indent=1))


def selftest():
    """synthetic: a perfect head reads g 1 and the controls; a zero head reads 0; shapes of st()"""
    rng = np.random.default_rng(3)
    y = rng.normal(0, 1, 500)
    assert abs(st(y, y)["g"] - 1) < 1e-12 and st(0 * y, y)["g"] == 0.0 and st(0 * y, y)["skill"] == 0.0
    h = 0.5 * y + rng.normal(0, 0.1, 500)
    assert 0.4 < st(h, y)["g"] < 0.6 and st(h, y)["pearson"] > 0.9
    print("trainclip_read selftest PASS")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
