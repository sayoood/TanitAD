#!/usr/bin/env python3
"""read_a197.py T1_197 BASE194 CLAMP196 CHAIN197 STRATA CLIPNAMES SIDECAR HIERREP_DIR OUT -- card ADD197 (TRAINCLAMP) reader.
T1_197/<name>/dump_<name>_m10_causal_heads for name in DAGC_s<S>, FLATDAGC_s<S>; BASE194 = ADD194 dumps (<ARM>_s<S>/dump_<ARM>_s<S>_m10_causal_heads); CLAMP196 = ADD196 dumps
(DAG_s<S>_CLAMP, FLATDAG_s<S>_CLAMP). CHAIN197 = the pulled a197 root holding CONTROLS.json and checks/. Estimator: crossed bootstrap, one clip draw shared by all seeds, B 2000, rng 0, three seeds
(two_level / point copied from read_a196.py). Prints P1 and P2 names (TC-*, HWY-*), or TRAINCLAMP-INVALID."""
import json, os, sys
import numpy as np

B = 2000
S = (0, 1, 2)


def two_level(sumE, cntE, groups, n_seed, B=B, seed=0):
    rng = np.random.default_rng(seed); ns, E = sumE.shape
    idx = rng.integers(0, ns, size=(B, n_seed)); w = np.repeat(rng.multinomial(E, np.full(E, 1.0 / E), size=B).astype(float)[:, None], n_seed, 1)
    out = []
    for g in groups:
        num = np.einsum("bse,bse->bs", w[:, :, g], sumE[idx][:, :, g]); den = np.einsum("bse,bse->bs", w[:, :, g], cntE[idx][:, :, g])
        out.append(np.nanmean(np.where(den > 0, num / np.maximum(den, 1), np.nan), 1))
    return np.stack(out, 1)


def point(sumE, cntE, g):
    return float((sumE[:, g].sum(1) / cntE[:, g].sum(1)).mean())


def name_of(good, bad, p):
    """good = name when upper bound < 0 and three of three seed means negative; bad = name when lower bound > 0; else the NULL name."""
    if p["hi"] < 0 and all(v < 0 for v in p["d_s"]):
        return good
    if p["lo"] > 0:
        return bad
    return None


def main(t197, base, c196, chain, strata, names, side, hdir, out):
    sys.path.insert(0, hdir)
    import hierrep_read as H
    meta = {r["clip_id"]: r for r in json.load(open(strata, encoding="utf-8"))}
    clips = json.load(open(names)); sb = {}
    for l in open(side):
        r = json.loads(l); sb[r["clip_id"]] = r
    D = {}
    for s in S:
        D["DAG", s] = H.load_dump(H.dump_dir(base, "DAG", s), 141)
        D["FLATDAG", s] = H.load_dump(H.dump_dir(base, "FLATDAG", s), 141)
        for a in ("DAG", "FLATDAG"):
            n = f"{a}_s{s}_CLAMP"; D[a + "_CLAMP", s] = H.load_dump(f"{c196}/{n}/dump_{n}_m10_causal_heads", 141)
        for a in ("DAGC", "FLATDAGC"):
            n = f"{a}_s{s}"; D[a, s] = H.load_dump(f"{t197}/{n}/dump_{n}_m10_causal_heads", 141)
    V = {}
    for k, x in D.items():
        c = H.comps(x["cl"], x["g"]); c["_lon"], c["_lat"] = H.classify(*H.kinematics(x["cl"])); V[k] = c
    ref = D["DAG", 0]; same = True
    for x in D.values():
        same &= all(np.array_equal(x[f], ref[f]) for f in ("g", "ws", "eid", "clip_index", "v0"))
    gl, ga = H.classify(*H.kinematics(ref["g"]))
    for c in V.values():
        c["lon_err_rate"] = (c["_lon"] != gl).astype(float); c["lat_err_rate"] = (c["_lat"] != ga).astype(float); c["joint_err_rate"] = ((c["_lon"] != gl) | (c["_lat"] != ga)).astype(float)
    ep = ref["clip_index"].astype(int); ids = np.unique(ep); inv = np.searchsorted(ids, ep); nE = len(ids); cl = [clips[i] for i in ids]
    rc = np.array([meta[c]["road_class"] for c in cl]); bn = np.array([sb[c]["bin"] for c in cl])
    G = {"highway": rc == "highway", "highway_bin3": (rc == "highway") & (bn == 3), "highway_bin2": (rc == "highway") & (bn == 2),
         "intersection": rc == "intersection", "urban": rc == "urban", "all": np.ones(nE, bool)}
    counts = {k: int(v.sum()) for k, v in G.items()}; allw = np.ones(len(ep), bool); gs = list(G)
    keys = ["ade6_m"] + [k for _, k in H.FAM_ROWS]
    zero = lambda key: [np.zeros_like(V["DAG", s][key]) for s in S]

    def table(A, Bm):
        o = {}
        for key in keys:
            sE, cE = H.seed_arrays(A(key), Bm(key), allw, inv, nE)
            d = two_level(sE, cE, [G[g] for g in gs], len(S))
            o[key] = {g: {"D": point(sE, cE, G[g]), "lo": float(np.percentile(d[:, i], 2.5)), "hi": float(np.percentile(d[:, i], 97.5)),
                          "d_s": [float(x) for x in sE[:, G[g]].sum(1) / cE[:, G[g]].sum(1)]} for i, g in enumerate(gs)}
        return o

    def diff(a, b):
        return table(lambda k: [V[a, s][k] for s in S], lambda k: [V[b, s][k] for s in S])

    T = {}
    T["DAGC-DAG"] = diff("DAGC", "DAG")
    T["FLATDAGC-FLATDAG"] = diff("FLATDAGC", "FLATDAG")
    T["DAGC-DAG_CLAMP"] = diff("DAGC", "DAG_CLAMP")
    T["FLATDAGC-FLATDAG_CLAMP"] = diff("FLATDAGC", "FLATDAG_CLAMP")
    T["DAGC-FLATDAGC"] = diff("DAGC", "FLATDAGC")
    T["gap_change_(DAGC-FLATDAGC)-(DAG-FLATDAG)"] = table(lambda k: [(V["DAGC", s][k] - V["FLATDAGC", s][k]) - (V["DAG", s][k] - V["FLATDAG", s][k]) for s in S], zero)
    T["P1_mean_of_(DAGC-DAG_CLAMP)_and_(FLATDAGC-FLATDAG_CLAMP)"] = table(
        lambda k: [0.5 * ((V["DAGC", s][k] - V["DAG_CLAMP", s][k]) + (V["FLATDAGC", s][k] - V["FLATDAG_CLAMP", s][k])) for s in S], zero)
    res = {"card": "ADD197", "tier": "T1-kin (kinematic rollout on the model's own actions, logged frames), never driving performance",
           "estimator": "crossed bootstrap (seeds and clips; one clip draw shared by all seeds), B 2000, rng 0; three seeds; each primary at its own 95 %",
           "clips": counts, "tables": T}
    # controls: c5 here, the rest from the chain's CONTROLS.json
    c5 = bool(same and len(ep) == 2399 and (counts["highway"], counts["highway_bin3"], counts["highway_bin2"], counts["intersection"], counts["urban"]) == (23, 7, 14, 26, 92))
    cj = json.load(open(f"{chain}/CONTROLS.json")) if os.path.isfile(f"{chain}/CONTROLS.json") else {}
    ctrl = {k: cj.get(k) is True for k in ("c1", "c2", "c3", "c4", "c6")}; ctrl["c5_windows_and_clips"] = c5
    res["controls"] = ctrl
    ok = all(ctrl.values())
    p1 = T["P1_mean_of_(DAGC-DAG_CLAMP)_and_(FLATDAGC-FLATDAG_CLAMP)"]["ade6_m"]["highway"]
    p2 = T["DAGC-FLATDAGC"]["heading_mae_deg"]["highway"]
    res["P1"] = {"row": "highway (23 clips), mean of (DAGC - DAG_CLAMP) and (FLATDAGC - FLATDAG_CLAMP), ade6_m", **p1}
    res["P2"] = {"row": "highway (23 clips), DAGC - FLATDAGC, heading_mae_deg", **p2}
    n1 = name_of("TC-BETTER", "TC-WORSE", p1) or "TC-NULL"
    n2 = name_of("HWY-HIER-WINS", "HWY-HIER-LOSES", p2) or "HWY-NULL"
    res["NAME"] = f"{n1} / {n2}" if ok else "TRAINCLAMP-INVALID"
    res["names_if_valid"] = f"{n1} / {n2}"
    worse = []
    for cn, tab in T.items():
        for key, row in tab.items():
            for g, c in row.items():
                if c["lo"] > 0:
                    worse.append({"contrast": cn, "metric": key, "group": g, "D": c["D"], "lo": c["lo"], "hi": c["hi"]})
    res["separated_worse_rows"] = worse
    res["non_regression_first"] = [w for w in worse if w["contrast"] == "DAGC-DAG" and w["group"] in ("urban", "intersection") and w["metric"] in ("heading_mae_deg", "ade6_m")]
    res["gaps"] = ["gap rows (headway, stop decision) not re-read (card)", "STRATEGIC: not a contrast of this card (stated, not skipped)"]
    json.dump(res, open(out, "w"), indent=1)
    print(res["NAME"], "| names if valid:", res["names_if_valid"])
    print("P1", json.dumps(res["P1"])); print("P2", json.dumps(res["P2"])); print("controls", ctrl, counts)
    print("non-regression (urban/intersection DAGC-DAG heading or ADE6, separated worse):", json.dumps(res["non_regression_first"]))
    print("separated-worse rows:", len(worse), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:10]))
