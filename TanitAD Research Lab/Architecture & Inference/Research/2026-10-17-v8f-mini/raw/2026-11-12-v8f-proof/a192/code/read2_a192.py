#!/usr/bin/env python3
"""read_a192.py T1_ROOT MANIFEST CLIPNAMES OUT -- card ADD192 with Amendment 1 (one clip draw per replicate, shared by all seeds). Uses hierrep_read.py unedited (comps, classify, seed_arrays, boot_two_level)."""
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[5])
import hierrep_read as H
B = 2000; S = range(6)
COND = ("urban", "intersection", "highway", "day", "night")


def name_of(controls_ok, conds, inter):
    if not controls_ok: return "CONDREAD-INVALID"
    if any(c["lo"] > 0 for c in conds.values()): return "CONDREAD-REVERSES"
    if any(i["hi"] < 0 for i in inter.values()): return "CONDREAD-GROWS"
    if any(i["lo"] > 0 for i in inter.values()): return "CONDREAD-SHRINKS"
    if all(c["D"] < 0 for c in conds.values()): return "CONDREAD-EVEN"
    return "CONDREAD-MIXED"


def two_level(sumE, cntE, groups, n_seed, B=B, seed=0):
    """[B, len(groups)] means; one set of seed and clip draws for all groups. groups: list of boolean clip masks."""
    rng = np.random.default_rng(seed); ns, E = sumE.shape
    idx = rng.integers(0, ns, size=(B, n_seed)); w = np.repeat(rng.multinomial(E, np.full(E, 1.0 / E), size=B).astype(float)[:, None], n_seed, 1)
    out = []
    for g in groups:
        num = np.einsum("bse,bse->bs", w[:, :, g], sumE[idx][:, :, g]); den = np.einsum("bse,bse->bs", w[:, :, g], cntE[idx][:, :, g])
        out.append(np.nanmean(np.where(den > 0, num / np.maximum(den, 1), np.nan), 1))
    return np.stack(out, 1)


def point(sumE, cntE, g): return float((sumE[:, g].sum(1) / cntE[:, g].sum(1)).mean())


def hold_name(a, c):
    f = lambda x: x["hi"] < 0 and all(v < 0 for v in x["d_s"])
    return "HIERREP-HOLDS" if f(a) else "HIERREP-HOLDS-CRITICAL-ONLY" if f(c) else "HIERREP-OPEN"


def main(root, man, names, out):
    m = json.load(open(man)); rows = m if isinstance(m, list) else next(v for v in m.values() if isinstance(v, list)); meta = {r["clip_id"]: r for r in rows}
    clips = json.load(open(names)); V, ref, same = {}, None, True
    for a in H.ARMS:
        for s in S:
            D = H.load_dump(f"{root}/{a}_s{s}", 141); ref = ref or D
            same &= all(np.array_equal(D[k], ref[k]) for k in ("g", "ws", "eid", "clip_index", "v0"))
            c = H.comps(D["cl"], D["g"]); c["_lon"], c["_lat"] = H.classify(*H.kinematics(D["cl"])); V[a, s] = c
    gl, ga = H.classify(*H.kinematics(ref["g"]))
    for c in V.values():
        c["lon_err_rate"] = (c["_lon"] != gl).astype(float); c["lat_err_rate"] = (c["_lat"] != ga).astype(float); c["joint_err_rate"] = ((c["_lon"] != gl) | (c["_lat"] != ga)).astype(float)
    ep = ref["clip_index"].astype(int); ids = np.unique(ep); inv = np.searchsorted(ids, ep); nE = len(ids); cl = [clips[i] for i in ids]
    miss = [c for c in cl if c not in meta or not meta[c].get("road_class") or not meta[c].get("daynight_clock")]
    road = np.array([meta[c]["road_class"] if c in meta else "" for c in cl]); dn = np.array([meta[c]["daynight_clock"] if c in meta else "" for c in cl])
    G = {"urban": road == "urban", "intersection": road == "intersection", "highway": road == "highway", "day": dn == "day", "night": dn == "night", "rare_road": road != "urban", "all": np.ones(nE, bool)}
    counts = {k: int(v.sum()) for k, v in G.items()}; allw = np.ones(len(ep), bool); res = {"card": "ADD192", "tier": "T1-kin, never driving performance", "estimator": "crossed bootstrap (seeds and clips; one clip draw shared by all seeds), B 2000, rng 0; one training run per arm and seed, six seeds", "clips": counts, "missing": miss, "stages": {}}
    ok1 = {}
    for st, (h, f) in {"DAG-FLATDAG": ("DAG", "FLATDAG"), "HIER-FLAT": ("HIER", "FLAT")}.items():
        o = {}
        for key in ["ade6_m"] + [k for _, k in H.FAM_ROWS]:
            sE, cE = H.seed_arrays([V[h, s][key] for s in S], [V[f, s][key] for s in S], allw, inv, nE)
            gs = list(G); d = two_level(sE, cE, [G[g] for g in gs], 6)
            o[key] = {g: {"D": point(sE, cE, G[g]), "lo": float(np.percentile(d[:, i], 2.5)), "hi": float(np.percentile(d[:, i], 97.5)), "d_s": [float(x) for x in sE[:, G[g]].sum(1) / cE[:, G[g]].sum(1)]} for i, g in enumerate(gs)}
            o[key]["inter"] = {}
            for nm, x, y in (("rare_road-urban", "rare_road", "urban"), ("night-day", "night", "day")):
                e = d[:, gs.index(x)] - d[:, gs.index(y)]; o[key]["inter"][nm] = {"D": o[key][x]["D"] - o[key][y]["D"], "lo": float(np.percentile(e, 2.5)), "hi": float(np.percentile(e, 97.5))}
            if key == "ade6_m":
                _, inv0 = H.episode_units(ref["eid"]); lo, hi, _ = H.boot_two_level(*H.seed_arrays([V[h, s][key] for s in S], [V[f, s][key] for s in S], allw, inv0, nE), B); o["repro"] = [point(sE, cE, G["all"]), lo, hi]
                if st == "DAG-FLATDAG":
                    o["price"] = {}
                    for n in (2, 3, 4, 6):
                        q = two_level(sE, cE, [G["night"], G["highway"], G["rare_road"]], n, seed=11); o["price"][n] = {g: float(2.8 * np.nanstd(q[:, i])) for i, g in enumerate(("night", "highway", "rare_road"))}
                    g = np.random.default_rng(5); hit = 0
                    for k in range(200):
                        r = g.permutation(G["rare_road"]); e = two_level(sE, cE, [r, ~r], 6, B=500, seed=k); e = e[:, 0] - e[:, 1]; lo, hi = np.percentile(e, [2.5, 97.5]); hit += lo > 0 or hi < 0
                    o["perm_share"] = hit / 200
        o["proof40"] = {}
        crit = (gl * 3 + ga) != H.KEEP_STRAIGHT
        for cn, mk in (("all", allw), ("critical", crit), ("bulk", ~crit)):
            for key in ["ade6_m"] + [k for _, k in H.FAM_ROWS]:
                sE, cE = H.seed_arrays([V[h, s][key] for s in S], [V[f, s][key] for s in S], mk, inv, nE); d = two_level(sE, cE, [G["all"]], 6)[:, 0]; ds = sE.sum(1) / cE.sum(1)
                o["proof40"][cn + ":" + key] = {"D": float(ds.mean()), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)), "d_s": ds.tolist()}
        res["stages"][st] = o
    P = res["stages"]["DAG-FLATDAG"]; Q = res["stages"]["HIER-FLAT"]
    c = {"1_reproduces": bool(max(abs(P["repro"][0] + 0.0923), abs(P["repro"][1] + 0.1678), abs(P["repro"][2] + 0.0246), abs(Q["repro"][0] - 0.0519)) <= 1.05e-4), "2_windows_and_fields": bool(same and not miss and len(ep) == 2399 and [counts[k] for k in COND] == [92, 26, 23, 76, 65]), "3_permuted_share_le_0.10": bool(P["perm_share"] <= 0.10)}
    res["controls"] = c; res["NAME"] = name_of(all(c.values()), {k: P["ade6_m"][k] for k in COND}, P["ade6_m"]["inter"])
    res["NAME_PROOF40"] = hold_name(P["proof40"]["all:ade6_m"], P["proof40"]["critical:ade6_m"])
    json.dump(res, open(out, "w"), indent=1); print(res["NAME"], res["NAME_PROOF40"], c, P["repro"], Q["repro"], "perm", P["perm_share"], counts, flush=True)


if __name__ == "__main__": main(*sys.argv[1:5])
