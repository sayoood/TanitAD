"""statepart3_read.py -- PREREG_STATEPART3.md (H-ST-STATEPART-3), implemented as written.  CPU only.  usage: python -I statepart3_read.py [--c1-only]
Imports statepart.py / statepart2.py (never edits them).  Per window: along_excess_w = REL_along_aged_w - F_along_fresh_w (and cross), tactical band 10:29 (statepart2.decompose).
PRIMARY  D_RL = mean_w (along_excess_w(RL) - along_excess_w(RH)), paired by (seed, window), seeds pooled; episode-cluster bootstrap over episodes (clip_index), B 2000, rng seed 0, 95 % percentile (SP.boot_mean).
Floor F = |S_along(RH_s0) - S_along(RH_s1)|.  Names: SPEEDLABEL-LOWERS / -NO-EFFECT / -RAISES / UNRESOLVED / BLOCKED, mechanically, from the card's table.
Controls: C1 (T6 reproduces RESULT_STATEPART2.json exactly), C2 (C2_BUILD.json), C3 (replay fidelity per aged run), C4 (<= 2 % excluded per arm).
Beside (names nothing): D_RK, D_RA, cross deltas, S per arm, speed-gap R2, RH CPU vs box-2 fidelity; the four families come from s3_engine.py (BESIDE_FAMILIES.json, read in if present)."""
import glob
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np

NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
HERE = NR + "/statepart3"
sys.dont_write_bytecode = True
sys.path.insert(0, NR + "/statepart")
sys.path.insert(0, NR + "/statepart2")
import statepart as SP  # noqa: E402
import statepart2 as S2  # noqa: E402

OUT_T1 = HERE + "/out/t1"
REPLAY = HERE + "/replay"
BOX2 = "F:/TanitAD-scratch/rollhist/lever3/read/rh_dumps"
KINDS = ("RH", "RL", "RK", "RA")
N_AGED = 2542
BAR = 1.0
for kd in KINDS:
    SP.DUMP_ROOT[kd] = OUT_T1
    SP.REC[kd] = [f"{REPLAY}/REC_{kd}_s{k}.npz" for k in (0, 1)]


def c1_t6():
    """C1: on T6's existing data the code reproduces H-ST-STATEPART-2's S_along (and S_cross, speed cell) EXACTLY"""
    ref = json.load(open(NR + "/statepart2/RESULT_STATEPART2.json", encoding="utf-8"))["T6_primary"]
    mine = S2.arm("T6")
    mine.pop("_S_eucl_full", None)
    chk = {}
    for fam in ("S_along", "S_cross"):
        chk[fam] = {"mine": mine[fam], "ref": ref[fam], "equal": bool(mine[fam]["S"] == ref[fam]["S"] and mine[fam]["ci95"] == ref[fam]["ci95"] and mine[fam]["per_seed"] == ref[fam]["per_seed"])}
    chk["n"] = {"mine": [mine["n_aged"], mine["n_used"], mine["n_episodes"]], "ref": [ref["n_aged"], ref["n_used"], ref["n_episodes"]]}
    chk["n"]["equal"] = chk["n"]["mine"] == chk["n"]["ref"]
    chk["R2"] = {"mine": mine["speed_cell_beside"]["R2_of_(REL_along-F_along)_on_abs_dv"], "ref": ref["speed_cell_beside"]["R2_of_(REL_along-F_along)_on_abs_dv"]}
    chk["R2"]["equal"] = chk["R2"]["mine"] == chk["R2"]["ref"]
    chk["pass"] = bool(all(chk[k]["equal"] for k in ("S_along", "S_cross", "n", "R2")))
    return chk


def blk(kind, k):
    b = S2.seed_block2(kind, k)
    A = SP.load_run(kind, "aged", k)
    b["keys"] = list(SP.keyed(A))
    b["ex_a"], b["ex_c"] = b["ra"] - b["fa"], b["rc"] - b["fc"]
    return b


def paired(bx, by, fam):
    """per-seed paired window differences X - Y of the excess (fam 'ex_a' or 'ex_c'), over windows valid in both.  -> (d pooled, groups pooled, per-seed means, n per seed)"""
    ds, gs, per, ns = [], [], [], []
    for x, y in zip(bx, by):
        iy = {key: i for i, key in enumerate(y["keys"])}
        sel = [(i, iy[key]) for i, key in enumerate(x["keys"]) if key in iy and x["valid"][i] and y["valid"][iy[key]]]
        ix, jy = np.array([s[0] for s in sel]), np.array([s[1] for s in sel])
        d = x[fam][ix] - y[fam][jy]
        assert (x["group"][ix] == y["group"][jy]).all()
        ds.append(d), gs.append(x["group"][ix]), per.append(float(d.mean())), ns.append(int(len(d)))
    return np.concatenate(ds), np.concatenate(gs), per, ns


def delta(bx, by, fam):
    d, g, per, ns = paired(bx, by, fam)
    return {"D": float(d.mean()), "ci95": SP.boot_mean(d, g), "per_seed_D": per, "n_windows_per_seed": ns, "n_episodes": int(len(np.unique(g)))}


def name_of(D, ok, F):
    if not ok:
        return "BLOCKED"
    lo, hi = D["ci95"]
    if hi < -BAR and D["D"] < -F and all(x < 0 for x in D["per_seed_D"]):
        return "SPEEDLABEL-LOWERS"
    if lo > BAR:
        return "SPEEDLABEL-RAISES"
    if lo > -BAR and hi < BAR:
        return "SPEEDLABEL-NO-EFFECT"
    return "UNRESOLVED"


def replay_fidelity(kind, k):
    key = f"I10{kind}_{SP.FORM['aged']}_s{k}"
    z = np.load(f"{REPLAY}/REC_{kind}_s{k}.npz", allow_pickle=True)
    o = np.load(f"{OUT_T1}/{key}/ticks/preroll_offsets_{key}.npz")
    m = o["kind"] == "model"
    b = {(int(c), int(t)): float(d) for c, t, d in zip(o["ci"][m], o["t0"][m], o["dpos"][m])}
    bd = np.array([b[(int(c), int(t))] for c, t in zip(z["ci"], z["t0"])])
    ad = np.abs(bd - z["dpos"])
    pr = float(np.corrcoef(bd, z["dpos"])[0, 1])
    return {"n": int(len(bd)), "n_banked_model": len(b), "pearson": pr, "median_abs_d_m": float(np.median(ad)), "max_abs_d_m": float(ad.max()),
            "pass": bool(pr >= 0.99 and np.median(ad) <= 0.01 and len(bd) == len(b))}


def box2_fidelity(k, age):
    """RH CPU dump vs RH box-2 dump: per-window tactical ADE (steps 10:30 of cl against g), paired by (clip_index, ws)"""
    key = f"I10RH_{SP.FORM[age]}_s{k}"
    def load(root):
        fs = sorted(glob.glob(f"{root}/{key}/dump_{key}_m10_causal_heads/ep*.npz"))
        acc = {n: [] for n in ("g", "cl", "ws", "clip_index")}
        for f in fs:
            with np.load(f) as z:
                for n in acc:
                    acc[n].append(np.asarray(z[n]))
        return {n: np.concatenate(v) for n, v in acc.items()}
    A, B = load(OUT_T1), load(BOX2)
    ka, kb = SP.keyed(A), SP.keyed(B)
    ks = [x for x in ka if x in kb]
    ia, ib = np.array([ka[x] for x in ks]), np.array([kb[x] for x in ks])
    a, b = SP.ade(A["cl"], A["g"])[ia], SP.ade(B["cl"], B["g"])[ib]
    return {"n_cpu": len(ka), "n_box2": len(kb), "n_paired": len(ks), "pearson_ade_tac": float(np.corrcoef(a, b)[0, 1]), "median_abs_d_m": float(np.median(np.abs(a - b))),
            "mean_cpu": float(a.mean()), "mean_box2": float(b.mean())}


def main():
    t0 = time.time()
    free = SP.wait_commit()
    print("free commit GiB", round(free, 2), flush=True)
    c1 = c1_t6()
    print("C1", c1["pass"], flush=True)
    json.dump(c1, open(HERE + "/C1_T6.json", "w", encoding="utf-8"), indent=1)
    if "--c1-only" in sys.argv:
        return 0 if c1["pass"] else 1
    ctl = {"C1": {"pass": c1["pass"], "detail": "C1_T6.json"}}
    c2 = json.load(open(HERE + "/C2_BUILD.json", encoding="utf-8"))
    ctl["C2"] = {"pass": bool(c2["all_pass"]), "detail": "C2_BUILD.json"}
    ctl["C3"] = {"per_run": {f"{kd}_s{k}": replay_fidelity(kd, k) for kd in KINDS for k in (0, 1)}}
    ctl["C3"]["pass"] = all(v["pass"] for v in ctl["C3"]["per_run"].values())
    arms, blocks = {}, {}
    for kd in KINDS:
        blocks[kd] = [blk(kd, k) for k in (0, 1)]
        a = S2.arm(kd)
        a.pop("_S_eucl_full", None)
        arms[kd] = a
    ctl["C4"] = {"per_arm": {kd: {"n_aged": arms[kd]["n_aged"], "n_excluded_no_tangent_or_no_partner": arms[kd]["n_excluded_no_tangent_or_no_partner"],
                                 "share": arms[kd]["n_excluded_no_tangent_or_no_partner"] / arms[kd]["n_aged"]} for kd in KINDS}, "limit": 0.02}
    ctl["C4"]["pass"] = all(v["n_aged"] == N_AGED and v["share"] <= 0.02 for v in ctl["C4"]["per_arm"].values())
    ok = all(ctl[c]["pass"] for c in ("C1", "C2", "C3", "C4"))
    F = abs(arms["RH"]["S_along"]["per_seed"][0] - arms["RH"]["S_along"]["per_seed"][1])
    D = {t: delta(blocks[t], blocks["RH"], "ex_a") for t in ("RL", "RK", "RA")}
    Dc = {t: delta(blocks[t], blocks["RH"], "ex_c") for t in ("RL", "RK", "RA")}
    name = name_of(D["RL"], ok, F)
    res = {"name": name, "controls_all_pass": ok, "controls": ctl, "primary": {"D_RL_along_m": D["RL"], "floor_F_m": F, "S_along_RH_per_seed": arms["RH"]["S_along"]["per_seed"], "bar_m": BAR},
           "names_table_applied": {"LOWERS": "upper CI < -1.0 AND D < -F AND both per-seed D < 0", "NO-EFFECT": "CI inside (-1,+1)", "RAISES": "lower CI > +1.0", "else": "UNRESOLVED", "BLOCKED": "a control fails"},
           "beside_names_nothing": {"D_RK_along": D["RK"], "D_RA_along": D["RA"], "D_cross": Dc, "S_per_arm": {kd: {"S_along": arms[kd]["S_along"], "S_cross": arms[kd]["S_cross"], "speed_gap_R2": arms[kd]["speed_cell_beside"]} for kd in KINDS},
                                    "arms_full": arms,
                                    "RH_cpu_vs_box2": {f"s{k}_{age}": box2_fidelity(k, age) for k in (0, 1) for age in ("aged", "fresh")},
                                    "RK_would_read": name_of(D["RK"], ok, F), "RA_would_read": name_of(D["RA"], ok, F)},
           "four_families": "BESIDE_FAMILIES.json (s3_engine.py), if present",
           "tier": "T1-kin/hb0.2, aged P30 grid_p30, readout K, CPU, logged frames; no T2 claim",
           "estimator": "episode-cluster bootstrap over episodes (clip_index), B 2000, rng seed 0, 95 % percentile, seeds pooled; paired by (seed, window); answers the EPISODE question only, not training or inference variance (H-ESTIM-SEED-1)",
           "evidence_class": "MEASURED, statepart3_read.py", "prereg": NR + "/PREREG_STATEPART3.md", "wall_s": round(time.time() - t0, 1)}
    fam = HERE + "/BESIDE_FAMILIES.json"
    if os.path.isfile(fam):
        res["beside_names_nothing"]["four_families"] = json.load(open(fam, encoding="utf-8"))
    with open(HERE + "/RESULT_STATEPART3.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"name": name, "controls": {c: ctl[c]["pass"] for c in ("C1", "C2", "C3", "C4")}, "D_RL": D["RL"], "F": F}, indent=1))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
