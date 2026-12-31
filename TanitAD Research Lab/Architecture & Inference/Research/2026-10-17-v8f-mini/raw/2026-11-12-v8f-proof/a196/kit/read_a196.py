#!/usr/bin/env python3
"""read_a196.py OVR_ROOT BASE_ROOT CHAIN_ROOT STRATA CLIPNAMES SIDECAR_EVAL HIERREP_DIR OUT -- card ADD196 (SPEEDOVR) reader.
OVR_ROOT/<name>/dump_<name>_m10_causal_heads/ep*.npz for name in DAG_s<S>_{V0,GT,CLAMP,V0CLAMP}, FLATDAG_s<S>_CLAMP, CTRL_DAG_s0, CTRL_FLATDAG_s0_V0;
BASE_ROOT = the ADD194 dumps (<ARM>_s<S>/dump_<ARM>_s<S>_m10_causal_heads).
Estimator: crossed bootstrap (one clip draw shared by all seeds), B 2000, rng 0, three seeds (read_a194.two_level, copied)."""
import glob, json, os, sys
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


def name_of(tag, p):
    if p["hi"] < 0 and all(v < 0 for v in p["d_s"]):
        return f"{tag}-CONFIRMS"
    if p["lo"] > 0:
        return f"{tag}-REVERSES"
    return f"{tag}-NULL"


def spd(x):
    return np.linalg.norm(np.diff(np.concatenate([np.zeros_like(x[:, :1]), x], 1), axis=1), axis=-1) / 0.2


def main(ovr, base, chain, strata, names, side, hdir, out):
    sys.path.insert(0, hdir)
    import hierrep_read as H
    meta = {r["clip_id"]: r for r in json.load(open(strata, encoding="utf-8"))}
    clips = json.load(open(names)); sb = {}
    for l in open(side):
        r = json.loads(l); sb[r["clip_id"]] = r

    def od(name):
        return H.load_dump(f"{ovr}/{name}/dump_{name}_m10_causal_heads", 141)

    D = {}
    for s in S:
        D["DAG", s, "base"] = H.load_dump(H.dump_dir(base, "DAG", s), 141)
        D["FLATDAG", s, "base"] = H.load_dump(H.dump_dir(base, "FLATDAG", s), 141)
        for c in ("V0", "GT", "CLAMP", "V0CLAMP"):
            D["DAG", s, c] = od(f"DAG_s{s}_{c}")
        D["FLATDAG", s, "CLAMP"] = od(f"FLATDAG_s{s}_CLAMP")
    V = {}
    for k, x in D.items():
        c = H.comps(x["cl"], x["g"]); c["_lon"], c["_lat"] = H.classify(*H.kinematics(x["cl"])); V[k] = c
    ref = D["DAG", 0, "base"]; same = True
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
    zero = lambda key: [np.zeros_like(V["DAG", s, "base"][key]) for s in S]

    def table(A, Bm):
        o = {}
        for key in keys:
            sE, cE = H.seed_arrays(A(key), Bm(key), allw, inv, nE)
            d = two_level(sE, cE, [G[g] for g in gs], len(S))
            o[key] = {g: {"D": point(sE, cE, G[g]), "lo": float(np.percentile(d[:, i], 2.5)), "hi": float(np.percentile(d[:, i], 97.5)),
                          "d_s": [float(x) for x in sE[:, G[g]].sum(1) / cE[:, G[g]].sum(1)]} for i, g in enumerate(gs)}
        return o

    T = {}
    T["DAG_V0-DAG"] = table(lambda k: [V["DAG", s, "V0"][k] for s in S], lambda k: [V["DAG", s, "base"][k] for s in S])
    T["DAG_V0-FLATDAG"] = table(lambda k: [V["DAG", s, "V0"][k] for s in S], lambda k: [V["FLATDAG", s, "base"][k] for s in S])
    T["DAG_CLAMP-DAG"] = table(lambda k: [V["DAG", s, "CLAMP"][k] for s in S], lambda k: [V["DAG", s, "base"][k] for s in S])
    T["FLATDAG_CLAMP-FLATDAG"] = table(lambda k: [V["FLATDAG", s, "CLAMP"][k] for s in S], lambda k: [V["FLATDAG", s, "base"][k] for s in S])
    T["P3_mean_clamp_effect"] = table(lambda k: [0.5 * ((V["DAG", s, "CLAMP"][k] - V["DAG", s, "base"][k]) + (V["FLATDAG", s, "CLAMP"][k] - V["FLATDAG", s, "base"][k])) for s in S], zero)
    T["gap_change_CLAMP"] = table(lambda k: [(V["DAG", s, "CLAMP"][k] - V["FLATDAG", s, "CLAMP"][k]) - (V["DAG", s, "base"][k] - V["FLATDAG", s, "base"][k]) for s in S], zero)
    T["DAG_V0CLAMP-FLATDAG_CLAMP"] = table(lambda k: [V["DAG", s, "V0CLAMP"][k] for s in S], lambda k: [V["FLATDAG", s, "CLAMP"][k] for s in S])
    T["DAG_GT-DAG_ORACLE"] = table(lambda k: [V["DAG", s, "GT"][k] for s in S], lambda k: [V["DAG", s, "base"][k] for s in S])
    T["DAG-FLATDAG_base"] = table(lambda k: [V["DAG", s, "base"][k] for s in S], lambda k: [V["FLATDAG", s, "base"][k] for s in S])
    res = {"card": "ADD196", "tier": "T1-kin (kinematic rollout on the model's own actions, logged frames), never driving performance",
           "estimator": "crossed bootstrap (seeds and clips; one clip draw shared by all seeds), B 2000, rng 0; three seeds; evaluation only (ADD194 checkpoints)",
           "clips": counts, "tables": T}
    # controls
    def eq(a, b):
        return all(np.array_equal(a[f], b[f]) for f in ("g", "ws", "eid", "clip_index", "v0")), float(np.nanmax(np.abs(a["cl"] - b["cl"])))
    e1, d1 = eq(od("CTRL_DAG_s0"), D["DAG", 0, "base"]); e2, d2 = eq(od("CTRL_FLATDAG_s0_V0"), D["FLATDAG", 0, "base"])
    st, reach = {}, True
    for s in S:
        for c, need in (("V0", "code_overrides"), ("GT", "code_overrides"), ("CLAMP", "clamp_rows"), ("V0CLAMP", "clamp_rows")):
            for a in (("DAG", "FLATDAG") if c == "CLAMP" else ("DAG",)):
                n = f"{a}_s{s}_{c}"; h = json.load(open(glob.glob(f"{ovr}/{n}/t1v8f_*.json")[0])).get("t1v8f", {})
                stt = (h.get("ovr") or {}).get("stats", {}); st[n] = stt
                dw = int((np.nanmax(np.abs(D[a, s, c]["cl"] - D[a, s, "base"]["cl"]).reshape(len(ep), -1), 1) > 1e-6).sum())
                reach &= stt.get(need, 0) > 0 and dw > 0 and (c != "V0CLAMP" or stt.get("code_overrides", 0) > 0)
    scope_ok, scope = True, {}
    for a in ("DAG", "FLATDAG"):
        for s in S:
            b, x = D[a, s, "base"], D[a, s, "CLAMP"]
            dw = np.nanmax(np.abs(x["cl"] - b["cl"]).reshape(len(ep), -1), 1) > 1e-6
            ok = (b["v0"] > 19.4) | (spd(b["cl"])[:, :20].max(1) > 19.4) | (spd(x["cl"])[:, :20].max(1) > 19.4)
            scope[f"{a}_s{s}"] = {"differing": int(dw.sum()), "unexplained": int((dw & ~ok).sum())}
            scope_ok &= scope[f"{a}_s{s}"]["unexplained"] == 0
    ca = json.load(open(f"{chain}/ck_sha_after.json")) if os.path.isfile(f"{chain}/ck_sha_after.json") else {}
    c5 = bool(same and len(ep) == 2399 and (counts["highway"], counts["highway_bin3"], counts["highway_bin2"], counts["intersection"], counts["urban"]) == (23, 7, 14, 26, 92))
    res["controls"] = {"c1_ctrl_dag": bool(e1 and d1 <= 1e-3), "c2_cut_ignores_v0": bool(e2 and d2 <= 1e-3), "c3_reach": bool(reach), "c4_clamp_scope": bool(scope_ok),
                       "c5_windows": c5, "c6_checkpoints": ca.get("c4_checkpoints_unchanged") is True}
    res["control_detail"] = {"c1_max_abs_cl_dev_m": d1, "c2_max_abs_cl_dev_m": d2, "ovr_stats": st, "c4_scope": scope}
    ok = all(res["controls"].values())
    p2 = T["DAG_V0-DAG"]["speed_mae_mps"]["highway"]; p3 = T["P3_mean_clamp_effect"]["ade6_m"]["highway"]
    res["P2"] = {"row": "highway (23 clips), DAG_V0 - DAG, speed_mae_mps", **p2}
    res["P3"] = {"row": "highway (23 clips), mean of (DAG_CLAMP - DAG) and (FLATDAG_CLAMP - FLATDAG), ade6_m", **p3}
    res["NAME"] = (name_of("M2", p2) + " / " + name_of("M3", p3)) if ok else "SPEEDOVR-INVALID"
    res["gaps"] = ["LONGITUDINAL headway and TACTICAL stop-goal rows not re-read (card)", "STRATEGIC: not a contrast of this card (stated, not skipped)"]
    json.dump(res, open(out, "w"), indent=1)
    print(res["NAME"], json.dumps(res["P2"]), json.dumps(res["P3"]), res["controls"], counts, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:9]))
