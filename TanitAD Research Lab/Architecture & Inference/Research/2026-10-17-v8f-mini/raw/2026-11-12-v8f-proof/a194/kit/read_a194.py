#!/usr/bin/env python3
"""read_a194.py T1_ROOT CHAIN_ROOT STRATA_JSON CLIPNAMES OUT HIERREP_CODE_DIR [A192_RESULT] -- card ADD194 (ROADOUT) reader.
T1_ROOT/<ARM>_s<S>/dump_<ARM>_s<S>_m10_causal_heads/ep*.npz for ARM in HIER FLAT DAG FLATDAG, S in 0 1 2.
CHAIN_ROOT holds state/A, r1_result.json, r2_regression.json and runs/<ARM>_s<S>/summary.json (pulled from box 2).
Estimator: ADD192 Amendment 1's crossed bootstrap (one clip draw per replicate shared by all drawn seeds), B 2000, rng 0, three seeds.
Uses hierrep_read.py unedited (comps, classify, kinematics, seed_arrays, load_dump, dump_dir, FAM_ROWS, KEEP_STRAIGHT)."""
import json, os, sys
import numpy as np

B = 2000
S = (0, 1, 2)
DAY_SHA = "25f7e8af74e9251f1544fe14f39decd70656eb21ebc30102d80e1dd9fabae8c4"


def two_level(sumE, cntE, groups, n_seed, B=B, seed=0):
    """[B, len(groups)] means; one set of seed and clip draws for all groups (copy of read2_a192.two_level)."""
    rng = np.random.default_rng(seed); ns, E = sumE.shape
    idx = rng.integers(0, ns, size=(B, n_seed)); w = np.repeat(rng.multinomial(E, np.full(E, 1.0 / E), size=B).astype(float)[:, None], n_seed, 1)
    out = []
    for g in groups:
        num = np.einsum("bse,bse->bs", w[:, :, g], sumE[idx][:, :, g]); den = np.einsum("bse,bse->bs", w[:, :, g], cntE[idx][:, :, g])
        out.append(np.nanmean(np.where(den > 0, num / np.maximum(den, 1), np.nan), 1))
    return np.stack(out, 1)


def point(sumE, cntE, g):
    return float((sumE[:, g].sum(1) / cntE[:, g].sum(1)).mean())


def name_of(controls_ok, prim):
    if not controls_ok:
        return "ROADOUT-INVALID"
    if prim["hi"] < 0 and all(v < 0 for v in prim["d_s"]):
        return "ROADOUT-HOLDS"
    if prim["lo"] > 0:
        return "ROADOUT-REVERSES"
    return "ROADOUT-OPEN"


def main(root, chain, strata, names, out, hdir, a192=None):
    sys.path.insert(0, hdir)
    import hierrep_read as H
    m = json.load(open(strata, encoding="utf-8")); rows = m if isinstance(m, list) else next(v for v in m.values() if isinstance(v, list))
    meta = {r["clip_id"]: r for r in rows}
    clips = json.load(open(names)); V, ref, same = {}, None, True
    for a in ("HIER", "FLAT", "DAG", "FLATDAG"):
        for s in S:
            D = H.load_dump(H.dump_dir(root, a, s), 141); ref = ref or D
            same &= all(np.array_equal(D[k], ref[k]) for k in ("g", "ws", "eid", "clip_index", "v0"))
            c = H.comps(D["cl"], D["g"]); c["_lon"], c["_lat"] = H.classify(*H.kinematics(D["cl"])); V[a, s] = c
    gl, ga = H.classify(*H.kinematics(ref["g"]))
    for c in V.values():
        c["lon_err_rate"] = (c["_lon"] != gl).astype(float); c["lat_err_rate"] = (c["_lat"] != ga).astype(float); c["joint_err_rate"] = ((c["_lon"] != gl) | (c["_lat"] != ga)).astype(float)
    ep = ref["clip_index"].astype(int); ids = np.unique(ep); inv = np.searchsorted(ids, ep); nE = len(ids); cl = [clips[i] for i in ids]
    miss = [c for c in cl if c not in meta or not meta[c].get("road_class")]
    rc = np.array([meta[c]["road_class"] if c in meta else "" for c in cl])
    G = {"heldout": (rc == "highway") | (rc == "intersection"), "seen": rc == "urban", "highway": rc == "highway", "intersection": rc == "intersection",
         "all": np.ones(nE, bool)}
    counts = {k: int(v.sum()) for k, v in G.items()}; allw = np.ones(len(ep), bool)
    res = {"card": "ADD194", "tier": "T1-kin (kinematic rollout on the model's own actions, logged frames), never driving performance",
           "estimator": "crossed bootstrap (seeds and clips; one clip draw shared by all seeds), B 2000, rng 0; one training run per arm and seed, three seeds",
           "clips": counts, "missing": miss, "stages": {}}
    keys = ["ade6_m"] + [k for _, k in H.FAM_ROWS]
    for st, (h, f) in {"DAG-FLATDAG": ("DAG", "FLATDAG"), "HIER-FLAT": ("HIER", "FLAT")}.items():
        o = {}
        for key in keys:
            sE, cE = H.seed_arrays([V[h, s][key] for s in S], [V[f, s][key] for s in S], allw, inv, nE)
            gs = list(G); d = two_level(sE, cE, [G[g] for g in gs], len(S))
            o[key] = {g: {"D": point(sE, cE, G[g]), "lo": float(np.percentile(d[:, i], 2.5)), "hi": float(np.percentile(d[:, i], 97.5)),
                          "d_s": [float(x) for x in sE[:, G[g]].sum(1) / cE[:, G[g]].sum(1)]} for i, g in enumerate(gs)}
            e = d[:, gs.index("heldout")] - d[:, gs.index("seen")]
            o[key]["inter_heldout_minus_seen"] = {"D": o[key]["heldout"]["D"] - o[key]["seen"]["D"], "lo": float(np.percentile(e, 2.5)), "hi": float(np.percentile(e, 97.5))}
        res["stages"][st] = o
    # controls
    def j(p):
        return json.load(open(p)) if os.path.isfile(p) else {}
    sums = {f"{a}_s{s}": j(f"{chain}/runs/{a}_s{s}/summary.json") for a in ("HIER", "FLAT") for s in S}
    c = {"c2_train_set": all(v.get("n_clips") == 2927 and v.get("train_sha256") == DAY_SHA and v.get("done") is True for v in sums.values()),
         "c3_tree_A": os.path.isfile(f"{chain}/state/A2"),
         "c4_r1_harness": j(f"{chain}/r1_result.json").get("status") == "PASS",
         "c5_r2_regression": j(f"{chain}/r2_regression.json").get("r2_regression") == "REFUSED as required",
         "c6_windows": bool(same and not miss and len(ep) == 2399 and (counts["heldout"], counts["seen"], counts["highway"], counts["intersection"]) == (49, 92, 23, 26))}
    res["controls"] = c
    res["steps_from_scratch"] = {k: v.get("steps") for k, v in sums.items()}
    P = res["stages"]["DAG-FLATDAG"]
    res["primary"] = {"row": "heldout (highway + intersection), DAG - FLATDAG, heading_mae_deg", **P["heading_mae_deg"]["heldout"]}
    res["NAME"] = name_of(all(c.values()), P["heading_mae_deg"]["heldout"])
    if a192 and os.path.isfile(a192):
        A = json.load(open(a192)); q = A.get("stages", {}).get("DAG-FLATDAG", {})
        res["beside_ADD192_all_conditions_trained"] = {k: {g: q.get(k, {}).get(g) for g in ("rare_road", "highway", "intersection", "urban")} for k in ("heading_mae_deg", "cross_mae_m", "joint_err_rate", "lat_err_rate", "ade6_m")}
    res["gaps"] = ["LONGITUDINAL headway and time gap, TACTICAL stop-goal decision: hierrep_gaps.py on the tick dumps, read separately",
                   "STRATEGIC: the two arms differ only in what O reads; S's route read is not a contrast of this card (stated, not skipped)"]
    json.dump(res, open(out, "w"), indent=1)
    print(res["NAME"], json.dumps(res["primary"]), c, counts, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:8]))
