#!/usr/bin/env python3
"""read_a195.py CAP_ROOT CAUSAL_ROOT CHAIN_ROOT STRATA CLIPNAMES SIDECAR_EVAL HIERREP_DIR OUT -- card ADD195 (LIMITCAP) reader.
CAP_ROOT/<ARM>_s<S>_<mode>/dump_<ARM>_s<S>_<mode>_m10_<limit>_heads/ep*.npz (mode cap2 -> limit causal_cap2, off -> off) and
CAP_ROOT/CTRL_DAG_s0/dump_CTRL_DAG_s0_m10_causal_heads; CAUSAL_ROOT = the ADD194 dumps (<ARM>_s<S>/dump_<ARM>_s<S>_m10_causal_heads).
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


def name_of(ok, p):
    if not ok:
        return "LIMITCAP-INVALID"
    if p["hi"] < 0 and all(v < 0 for v in p["d_s"]):
        return "LIMITCAP-CONFIRMS"
    if p["lo"] > 0:
        return "LIMITCAP-REVERSES"
    return "LIMITCAP-NULL"


def main(cap, causal, chain, strata, names, side, hdir, out):
    sys.path.insert(0, hdir)
    import hierrep_read as H
    meta = {r["clip_id"]: r for r in json.load(open(strata, encoding="utf-8"))}
    clips = json.load(open(names)); sb = {}
    for l in open(side):
        r = json.loads(l); sb[r["clip_id"]] = r
    lim = {"cap2": "causal_cap2", "off": "off"}

    def load(root, arm, s, mode):
        if mode == "causal":
            return H.load_dump(H.dump_dir(root, arm, s), 141)
        d = f"{root}/{arm}_s{s}_{mode}/dump_{arm}_s{s}_{mode}_m10_{lim[mode]}_heads"
        return H.load_dump(d, 141)

    D, V, same = {}, {}, True
    for mode, root in (("causal", causal), ("cap2", cap), ("off", cap)):
        for a in ("DAG", "FLATDAG"):
            for s in S:
                x = load(root, a, s, mode); D[a, s, mode] = x
                c = H.comps(x["cl"], x["g"]); c["_lon"], c["_lat"] = H.classify(*H.kinematics(x["cl"])); V[a, s, mode] = c
    ref = D["DAG", 0, "causal"]
    for k, x in D.items():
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
    res = {"card": "ADD195", "tier": "T1-kin (kinematic rollout on the model's own actions, logged frames), never driving performance",
           "estimator": "crossed bootstrap (seeds and clips; one clip draw shared by all seeds), B 2000, rng 0; three seeds; evaluation only (ADD194 checkpoints)",
           "clips": counts, "tables": {}}

    def table(A, Bm):
        o = {}
        for key in keys:
            sE, cE = H.seed_arrays(A(key), Bm(key), allw, inv, nE)
            d = two_level(sE, cE, [G[g] for g in gs], len(S))
            o[key] = {g: {"D": point(sE, cE, G[g]), "lo": float(np.percentile(d[:, i], 2.5)), "hi": float(np.percentile(d[:, i], 97.5)),
                          "d_s": [float(x) for x in sE[:, G[g]].sum(1) / cE[:, G[g]].sum(1)]} for i, g in enumerate(gs)}
        return o

    zero = lambda key: [np.zeros_like(V["DAG", s, "causal"][key]) for s in S]
    for mode in ("cap2", "off"):
        # x = (DAG_m - FLATDAG_m) - (DAG_causal - FLATDAG_causal), per window, against zero
        res["tables"][f"delta_{mode}"] = table(lambda k, m=mode: [(V["DAG", s, m][k] - V["FLATDAG", s, m][k]) - (V["DAG", s, "causal"][k] - V["FLATDAG", s, "causal"][k]) for s in S], zero)
        res["tables"][f"DAG-FLATDAG_{mode}"] = table(lambda k, m=mode: [V["DAG", s, m][k] for s in S], lambda k, m=mode: [V["FLATDAG", s, m][k] for s in S])
    res["tables"]["DAG-FLATDAG_causal"] = table(lambda k: [V["DAG", s, "causal"][k] for s in S], lambda k: [V["FLATDAG", s, "causal"][k] for s in S])
    # controls
    ctrl = H.load_dump(f"{cap}/CTRL_DAG_s0/dump_CTRL_DAG_s0_m10_causal_heads", 141)
    c1_dev = float(np.nanmax(np.abs(ctrl["cl"] - ref["cl"])))
    c1 = all(np.array_equal(ctrl[f], ref[f]) for f in ("g", "ws", "eid", "clip_index", "v0")) and c1_dev <= 1e-3
    remap, fast_clip = {}, set(int(i) for i in np.unique(ep[ref["v0"] >= 20.0]))
    diff_ok = True; n_diff = {}
    for a in ("DAG", "FLATDAG"):
        for s in S:
            hdr = json.load(open(glob.glob(f"{cap}/{a}_s{s}_cap2/t1v8f_*.json")[0]))
            remap[f"{a}_s{s}"] = (hdr.get("causal_bucket") or hdr.get("header", {}).get("causal_bucket") or {}).get("stats_model_ticks", {}).get("cap2_remapped", 0)
            dw = np.nanmax(np.abs(D[a, s, "cap2"]["cl"] - D[a, s, "causal"]["cl"]).reshape(len(ep), -1), 1) > 1e-6
            n_diff[f"{a}_s{s}"] = int(dw.sum()); diff_ok &= set(int(i) for i in ep[dw]) <= fast_clip
    c2 = all(v > 0 for v in remap.values()) and diff_ok and all(v > 0 for v in n_diff.values())
    c3 = bool(same and len(ep) == 2399 and (counts["highway"], counts["intersection"], counts["urban"], counts["highway_bin3"], counts["highway_bin2"]) == (23, 26, 92, 7, 14))
    ca = json.load(open(f"{chain}/ck_sha_after.json")) if os.path.isfile(f"{chain}/ck_sha_after.json") else {}
    c4 = ca.get("c4_checkpoints_unchanged") is True
    res["controls"] = {"c1_copy": c1, "c2_scope": c2, "c3_windows": c3, "c4_checkpoints": c4}
    res["control_detail"] = {"c1_max_abs_cl_dev_m": c1_dev, "c2_ticks_remapped": remap, "c2_windows_differing": n_diff, "c2_differing_windows_on_fast_clips": diff_ok}
    p = res["tables"]["delta_cap2"]["heading_mae_deg"]["highway"]
    res["primary"] = {"row": "highway (23 clips), (DAG - FLATDAG)_cap2 - (DAG - FLATDAG)_causal, heading_mae_deg", **p}
    res["NAME"] = name_of(all(res["controls"].values()), p)
    res["gaps"] = ["LONGITUDINAL headway and TACTICAL stop-goal rows are not re-read (card)", "STRATEGIC: not a contrast of this card (stated, not skipped)"]
    json.dump(res, open(out, "w"), indent=1)
    print(res["NAME"], json.dumps(res["primary"]), res["controls"], counts, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:9]))
