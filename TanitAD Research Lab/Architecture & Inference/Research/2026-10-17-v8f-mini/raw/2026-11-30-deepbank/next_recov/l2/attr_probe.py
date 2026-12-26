"""attr_probe.py -- PREREG_L2_ATTR.md (sha256 15bcdd3f..., frozen 2026-12-08T01:05:05Z): which block of O's input carries the coming speed change?
Estimator functions are imported unchanged from l2_probe.py (PREREG_L2_PROBE.md). usage: python -I attr_probe.py [--out RESULT_L2_ATTR.json] [--B 2000] [--cw DIR]"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
import l2_probe as L  # noqa: E402

NR = os.path.dirname(HERE)
PREREG = HERE + "/PREREG_L2_ATTR.md"
PREREG_SHA = "15bcdd3fd83bf84d0f6445e0baad264d616cb4e6c78e0b9f546d0b3df7f431e6"
TOK = ["ego", "nav", "lim", "ck", "code", "age"]
BANKED = {"T6_s0": NR + "/repr/REPR_T6_s0.npz", "T6_s1": NR + "/repr/REPR_T6_s1.npz"}


def load(p, keys):
    z = np.load(p)
    d = {k: np.asarray(z[k]) for k in keys}
    o = np.lexsort((d["t0"], d["ci"]))
    return {k: v[o] for k, v in d.items()}


def name_of(lo, hi, per_seed):
    if lo >= 0.05 and all(x >= 0.05 for x in per_seed):
        return "SCENE-CARRIES"
    if hi < 0.02:
        return "SCENE-BLIND"
    return "UNRESOLVED"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE + "/RESULT_L2_ATTR.json")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--cw", default="C:/Users/Admin/deepbank/l2_c")
    a = ap.parse_args(argv)
    t0 = time.time()
    sha = hashlib.sha256(open(PREREG, "rb").read()).hexdigest()
    assert sha == PREREG_SHA, f"prereg changed: {sha}"
    D, BK = {}, {}
    for s in ("T6_s0", "T6_s1"):
        D[s] = load(f"{a.cw}/ATTR_{s}.npz", ("ci", "t0", "own", "logged", "gt", "feat", "cond", "scm"))
        BK[s] = load(BANKED[s], ("ci", "t0", "feat"))
    # C4
    c4 = {"per_seed": {}}
    ok4 = True
    for s in D:
        keq = bool(np.array_equal(D[s]["ci"], BK[s]["ci"]) and np.array_equal(D[s]["t0"], BK[s]["t0"]))
        fin = bool(all(np.isfinite(D[s][k]).all() for k in ("own", "logged", "gt", "feat", "cond", "scm")))
        n = int(len(D[s]["ci"]))
        dmax = float(np.abs(D[s]["feat"] - BK[s]["feat"]).max()) if keq else None
        cos = None
        if keq:
            x, y = D[s]["feat"].astype(np.float64), BK[s]["feat"].astype(np.float64)
            cos = float(np.median((x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))))
        feat_ok = keq and (dmax <= 1e-3 or cos >= 0.9999)
        c4["per_seed"][s] = {"keys_equal_banked": keq, "finite": fin, "n": n, "n_tok": int(D[s]["cond"].shape[1]), "feat_max_abs_diff": dmax, "feat_median_cosine": cos, "feat_ok": bool(feat_ok)}
        ok4 = ok4 and keq and fin and n == 1271 and D[s]["cond"].shape[1] == 6 and feat_ok
    keys_seed = bool(np.array_equal(D["T6_s0"]["ci"], D["T6_s1"]["ci"]) and np.array_equal(D["T6_s0"]["t0"], D["T6_s1"]["t0"]))
    c4["keys_equal_across_seeds"] = keys_seed
    c4["pass"] = bool(ok4 and keys_seed)
    g = D["T6_s0"]["ci"]
    blocks_of = lambda d: dict({"scene": d["scm"].astype(np.float64)}, **{t: d["cond"][:, i].astype(np.float64) for i, t in enumerate(TOK)})
    Y, P, C1, C2 = {}, {}, {}, {}
    names = ["a", "scene", "nav", "lim", "ck", "code", "all"] + [f"loo_{b}" for b in ["scene"] + TOK] + ["planted"]
    for s, d in D.items():
        y6, _, kin, v = L.build(d)
        Y[s] = y6
        B = blocks_of(d)
        P[(s, "a")], _ = L.oof(kin, y6, g)
        for b in ("scene", "nav", "lim", "ck", "code"):
            P[(s, b)], _ = L.oof(np.hstack([B[b], kin]), y6, g)
        allx = np.hstack([B[b] for b in ["scene"] + TOK] + [kin])
        P[(s, "all")], _ = L.oof(allx, y6, g)
        for b in ["scene"] + TOK:
            P[(s, f"loo_{b}")], _ = L.oof(np.hstack([B[x] for x in ["scene"] + TOK if x != b] + [kin]), y6, g)
        plant = y6 + np.random.default_rng(2).normal(0.0, y6.std(), len(y6))
        P[(s, "planted")], _ = L.oof(np.hstack([B["scene"], plant[:, None], kin]), y6, g)
        yp = L.block_permute(y6, g, np.random.default_rng(1))
        pc1, _ = L.oof(np.hstack([B["scene"], kin]), yp, g)
        C1[s] = L.r2(yp, pc1)
        pc2, _ = L.oof(B["ego"], v, g)
        C2[s] = L.r2(v, pc2)
        print(f"{s}: fits done {time.time() - t0:.0f} s", flush=True)
    draws = L.boot(Y, P, g, a.B)
    seeds = sorted(Y)

    def stat(m, ref="a", minus=False):
        pt = {s: (L.r2(Y[s], P[(s, ref)]) - L.r2(Y[s], P[(s, m)])) if minus else (L.r2(Y[s], P[(s, m)]) - L.r2(Y[s], P[(s, ref)])) for s in seeds}
        dd = np.array([np.mean([(dr[(s, ref)] - dr[(s, m)]) if minus else (dr[(s, m)] - dr[(s, ref)]) for s in seeds]) for dr in draws])
        lo, hi = [float(x) for x in np.percentile(dd, [2.5, 97.5])]
        return {"dR2_mean": float(np.mean(list(pt.values()))), "ci95": [lo, hi], "per_seed": pt}

    prim = stat("scene")
    prim["R2_kin_per_seed"] = {s: L.r2(Y[s], P[(s, "a")]) for s in seeds}
    prim["R2_kin_scene_per_seed"] = {s: L.r2(Y[s], P[(s, "scene")]) for s in seeds}
    nm = name_of(prim["ci95"][0], prim["ci95"][1], list(prim["per_seed"].values()))
    pl = stat("planted")
    c3 = {"planted": pl, "planted_name": name_of(pl["ci95"][0], pl["ci95"][1], list(pl["per_seed"].values()))}
    c3["pass"] = c3["planted_name"] == "SCENE-CARRIES"
    c1 = {"R2_oof": C1, "limit": 0.02, "pass": all(x <= 0.02 for x in C1.values())}
    c2 = {"R2_oof": C2, "limit": 0.90, "pass": all(x >= 0.90 for x in C2.values())}
    ok = c1["pass"] and c2["pass"] and c3["pass"] and c4["pass"]
    beside = {b: stat(b) for b in ("nav", "lim", "ck", "code", "all")}
    loo = {b: stat(f"loo_{b}", ref="all", minus=True) for b in ["scene"] + TOK}
    res = {"prereg": PREREG, "prereg_sha256": sha, "tier": "T1-kin aged P30 replay features (O's conditioning tokens and scene-token mean), T6 seeds 0,1; names nothing about driving",
           "estimator": "as PREREG_L2_PROBE (ridge, 5-fold GroupKFold by episode, inner 4-fold alpha; paired episode-cluster bootstrap of fixed OOF predictions, B %d, rng 0; seeds averaged; episode question only)" % a.B,
           "evidence_class": "MEASURED, attr_probe.py", "controls": {"C1": c1, "C2": c2, "C3": c3, "C4": c4}, "controls_all_pass": bool(ok),
           "primary_scene": prim, "name": nm if ok else "BLOCKED", "beside_names_nothing": beside, "leave_one_block_out_drop_names_nothing": loo,
           "stated_guess_before_data": "nav and code carry most; dR2_scene 0.02-0.15 (HYPOTHESIS, PREREG_L2_ATTR)", "wall_s": round(time.time() - t0, 1)}
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({"name": res["name"], "dR2_scene": prim["dR2_mean"], "ci95": prim["ci95"], "controls_all_pass": ok}), flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
