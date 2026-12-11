"""dose_read.py -- PREREG_DOSE.md (H-ST-DOSE-1: T9 = T8 at --dagger-p 0.5, vs the control T6), implemented as written; the route read, controls C1-C4 and the beside block are PREREG_SPEEDDB.md's (ported from speeddb_read.py).  CPU only.
usage: python -I dose_read.py [--c1-only]      (rc 0 read done, 1 error, 2 a control failed: name BLOCKED)
PRIMARY  D_T9 = mean_w (along_excess_w(T9) - along_excess_w(T6)), along_excess = REL_along_aged_w - F_along_fresh_w over knots 10-29 (statepart2.decompose), paired by (seed, window),
seeds pooled; episode-cluster bootstrap over episodes (clip_index), B 2000, rng seed 0, 95 % percentile (statepart.boot_mean).  Floor F = 0.248 m as the card fixes it; |S_along(T6_s0)-S_along(T6_s1)| is
recomputed and recorded beside.  Names (card table, mechanical): DOSE-LOWERS / -NO-EFFECT / -RAISES / UNRESOLVED / BLOCKED.
Controls: C1 (T6 reproduces H-ST-STATEPART-2 exactly), C2 (both T9 checkpoints load STRICT into the reader build), C3 (replay fidelity per aged run), C4 (<= 2 % windows excluded per arm),
C5 per PREREG_DOSE (kit9's c5_t9.json per arm, every tick 1, 2, 3 > 0 in the trainer's own selfcheck probe, AND the summary's dagger_label_replaced / dagger_rows >= 0.30: the dose reached the batches).
Fresh guard (PREREG_DOSE, reported with every name): every fresh four-family cell where T9 is separated worse than T6, with its value and interval (PI: report every failing row).
Route read: names nothing, reported with every name (see route_read).  Beside: four families (BESIDE_FAMILIES.json), REACH / FLOOR (statepart4), cross-track delta, beta per arm.
Evidence class of every number written here: MEASURED, this script (CPU, T1-kin/hb0.2 logged frames, no T2 claim); estimator answers the EPISODE question only (H-ESTIM-SEED-1)."""
import glob
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
sys.dont_write_bytecode = True
for _p in (NR + "/statepart", NR + "/statepart2", NR + "/statepart4"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import statepart as SP  # noqa: E402
import statepart2 as S2  # noqa: E402

OUT_T1 = HERE + "/out/t1"
REPLAY = HERE + "/replay"
RUNS = "C:/Users/Admin/lever3/runs"
TREE = "F:/TanitAD-scratch/rollhist/read/tree"
BAR = 1.0
F_CARD = 0.248
DT = 0.2
KB = list(range(10, 30))
N_AGED = 2542
SP.DUMP_ROOT["T9"] = OUT_T1
SP.REC["T9"] = [f"{REPLAY}/REC_T9_s{k}.npz" for k in (0, 1)]
TICKS = ("1", "2", "3")
SHARE_MIN = 0.30      # PREREG_DOSE C5: summary dagger_label_replaced / dagger_rows (T8's was 15229 / 191664 = 0.079 at dose 0.1)


# ------------------------------------------------------------------ primary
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
        ix, jy = np.array([s[0] for s in sel], dtype=np.int64), np.array([s[1] for s in sel], dtype=np.int64)
        d = x[fam][ix] - y[fam][jy]
        assert (x["group"][ix] == y["group"][jy]).all()
        ds.append(d), gs.append(x["group"][ix]), per.append(float(d.mean())), ns.append(int(len(d)))
    return np.concatenate(ds), np.concatenate(gs), per, ns


def delta(bx, by, fam):
    d, g, per, ns = paired(bx, by, fam)
    return {"D": float(d.mean()), "ci95": SP.boot_mean(d, g), "per_seed_D": per, "n_windows_per_seed": ns, "n_episodes": int(len(np.unique(g)))}


def name_of(D, ok, F=F_CARD):
    """the card's table, in its order: BLOCKED (a control fails) / LOWERS / RAISES / NO-EFFECT / UNRESOLVED"""
    if not ok:
        return "BLOCKED"
    lo, hi = D["ci95"]
    if hi < -BAR and D["D"] < -F and all(x < 0 for x in D["per_seed_D"]):
        return "DOSE-LOWERS"
    if lo > BAR:
        return "DOSE-RAISES"
    if lo > -BAR and hi < BAR:
        return "DOSE-NO-EFFECT"
    return "UNRESOLVED"


# ------------------------------------------------------------------ route read
def plan_speed(tr):
    """mean over knots 10..29 of |tr[k]-tr[k-1]|/0.2 per window; tr [n,30,2]"""
    step = np.hypot(tr[:, 1:, 0] - tr[:, :-1, 0], tr[:, 1:, 1] - tr[:, :-1, 1]) / DT      # step[:, j] = |tr[j+1]-tr[j]|
    return step[:, [k - 1 for k in KB]].mean(1)


def route_data(kind, age):
    """pooled over seeds 0,1: y = plan speed, v_own, v_cam (aged only), v_scene, group"""
    ys, vo, vc, vs, gr = [], [], [], [], []
    for k in (0, 1):
        A = SP.load_run(kind, age, k)
        y, vsc = plan_speed(A["cl"]), plan_speed(A["g"])
        if age == "aged":
            z = np.load(SP.REC[kind][k], allow_pickle=True)
            kr = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(z["ci"], z["t0"]))}
            ri = np.array([kr[key] for key in SP.keyed(A)], dtype=np.int64)
            own, lg = z["own"][ri][:, SP.P, 3], z["logged"][ri][:, SP.P, 3]
        else:
            fs = sorted(glob.glob(f"{SP.DUMP_ROOT[kind]}/I10{kind}_{SP.FORM[age]}_s{k}/dump_I10{kind}_{SP.FORM[age]}_s{k}_m10_causal_heads/ep*.npz"))
            own = lg = np.concatenate([np.load(f)["v0"] for f in fs])          # fresh: v_own = v_cam = the logged speed at the window start (dump field v0)
        ys.append(y), vo.append(own), vc.append(lg), vs.append(vsc), gr.append(np.asarray(A["clip_index"]))
    c = np.concatenate
    return {"y": c(ys), "v_own": c(vo), "v_cam": c(vc), "v_scene": c(vs), "group": c(gr)}


def design(d, names):
    return np.stack([d[n] for n in names] + [np.ones_like(d["y"])], 1)


def episode_sums(X, y, grp, eps):
    idx = np.searchsorted(eps, grp)
    assert (eps[idx] == grp).all()
    p = X.shape[1]
    xtx, xty = np.zeros((len(eps), p, p)), np.zeros((len(eps), p))
    np.add.at(xtx, idx, X[:, :, None] * X[:, None, :])
    np.add.at(xty, idx, X * y[:, None])
    return xtx, xty


def solve(xtx, xty):
    return np.einsum("...ij,...j->...i", np.linalg.pinv(xtx), xty)


def route_read(arms, names, B=2000, seed=0):
    """arms: {label: data dict}.  Least squares with intercept of y on `names`, per arm, episode-cluster bootstrap (resample episodes, refit; B 2000, rng seed 0, one set of draws shared by all arms),
    and the difference (last label - first label ... see below) under the SAME resampling.  Returns coefficients with CIs, the T9 - T6 differences with CIs, and the regressors' correlation matrix per arm."""
    eps = np.unique(np.concatenate([d["group"] for d in arms.values()]))
    k = len(eps)
    rng = np.random.default_rng(seed)
    cnt = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(B)]).astype(np.float64)
    out, boots = {}, {}
    for lab, d in arms.items():
        X, y = design(d, names), d["y"]
        xtx, xty = episode_sums(X, y, d["group"], eps)
        beta = solve(xtx.sum(0), xty.sum(0))
        bb = solve(np.einsum("be,eij->bij", cnt, xtx), cnt @ xty)
        boots[lab] = bb
        cn = names + ["intercept"]
        out[lab] = {"n_windows": int(len(y)), "n_episodes": int(len(np.unique(d["group"]))),
                    "coef": {c: {"b": float(beta[i]), "ci95": [float(np.percentile(bb[:, i], 2.5)), float(np.percentile(bb[:, i], 97.5))]} for i, c in enumerate(cn)},
                    "corr_regressors": np.corrcoef(np.stack([d[n] for n in names], 0)).tolist(), "regressors": list(names)}
    labs = list(arms)
    if len(labs) == 2:
        a, b = labs[1], labs[0]            # arms is ordered (control, lever): the difference is lever - control, T9 - T6
        cn = names + ["intercept"]
        diff = {}
        for i, c in enumerate(cn):
            pt = out[a]["coef"][c]["b"] - out[b]["coef"][c]["b"]
            bd = boots[a][:, i] - boots[b][:, i]
            diff[c] = {"b": float(pt), "ci95": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]}
        out["difference_%s_minus_%s" % (a, b)] = diff
    return out


# ------------------------------------------------------------------ controls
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
    ps = mine["S_along"]["per_seed"]
    chk["F_recomputed_abs_diff_T6_per_seed_S_along"] = abs(ps[0] - ps[1])
    chk["F_card"] = F_CARD
    chk["F_recomputed_matches_card_to_0.0005"] = bool(abs(abs(ps[0] - ps[1]) - F_CARD) < 5e-4)
    chk["pass"] = bool(all(chk[k]["equal"] for k in ("S_along", "S_cross", "n", "R2")))
    return chk


def c2_build(paths):
    """C2: each checkpoint loads STRICT into the reader build, as the executor's cmd_run does (v8f_t1_eval.py:505-511 form).  Missing / unexpected key lists are recorded from a strict=False load of the same state."""
    import hashlib
    sys.path.insert(0, TREE + "/stack")
    sys.path.insert(0, TREE + "/taniteval")
    import torch
    from tanitad.models import v8f_mini as M
    rows = {}
    for name, p in paths.items():
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = M.V8FMiniConfig(**ck["cfg"])
        model = M.V8FMini(cfg, M.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * M.K30)))
        r = model.load_state_dict(ck["model"], strict=False)
        strict_ok = True
        try:
            M.V8FMini(cfg, M.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * M.K30))).load_state_dict(ck["model"], strict=True)
        except Exception as e:  # noqa: BLE001
            strict_ok = False
            err = repr(e)[:300]
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        rows[name] = {"path": p, "bytes": os.path.getsize(p), "sha256": h, "kin_mode": cfg.kin_mode, "n_state_keys": len(ck["model"]), "n_model_keys": len(model.state_dict()),
                      "missing": list(r.missing_keys), "unexpected": list(r.unexpected_keys), "strict_load_ok": strict_ok, "pass": bool(strict_ok and not r.missing_keys and not r.unexpected_keys and cfg.kin_mode == "yaw")}
        if not strict_ok:
            rows[name]["strict_error"] = err
        del ck, model
    return {"mirrors": "v8f_t1_eval.py cmd_run strict load; lists from strict=False", "all_pass": all(v["pass"] for v in rows.values()), "arms": rows}


def replay_fidelity(kind, k, out_t1=OUT_T1, replay=REPLAY):
    key = f"I10{kind}_{SP.FORM['aged']}_s{k}"
    z = np.load(f"{replay}/REC_{kind}_s{k}.npz", allow_pickle=True)
    o = np.load(f"{out_t1}/{key}/ticks/preroll_offsets_{key}.npz")
    m = o["kind"] == "model"
    b = {(int(c), int(t)): float(d) for c, t, d in zip(o["ci"][m], o["t0"][m], o["dpos"][m])}
    bd = np.array([b[(int(c), int(t))] for c, t in zip(z["ci"], z["t0"])])
    ad = np.abs(bd - z["dpos"])
    pr = float(np.corrcoef(bd, z["dpos"])[0, 1])
    return {"n": int(len(bd)), "n_banked_model": len(b), "pearson": pr, "median_abs_d_m": float(np.median(ad)), "max_abs_d_m": float(ad.max()),
            "pass": bool(pr >= 0.99 and np.median(ad) <= 0.01 and len(bd) == len(b))}


def c4_share(blocks):
    """share of the arm's aged windows not usable (no tangent, or no fresh partner), per seed and pooled"""
    n = sum(len(b["valid"]) for b in blocks)
    ex = sum(int((~b["valid"]).sum()) for b in blocks)
    return {"n_aged": int(n), "n_excluded": int(ex), "share": ex / n, "per_seed_share": [float((~b["valid"]).mean()) for b in blocks]}


def c5_check(runs=RUNS, arms=("T9_s0", "T9_s1")):
    """C5 per PREREG_DOSE: kit9's c5_t9.json per arm (pass true, ticks 1, 2, 3 each > 0 in the trainer's own selfcheck probe), AND each arm's summary.json dagger_label_replaced / dagger_rows >= 0.30 (the dose reached the batches)"""
    rows = {}
    for a in arms:
        row = {"c5_path": f"{runs}/{a}/selfcheck/c5_t9.json", "summary_path": f"{runs}/{a}/train/summary.json", "problems": []}
        try:
            c5 = json.load(open(row["c5_path"], encoding="utf-8"))
            rep = (c5.get("probe") or {}).get("replaced_by_tick") or {}
            row["replaced_by_tick_probe"] = {t: rep.get(t) for t in TICKS}
            row["c5_pass_field"] = c5.get("pass")
            if c5.get("pass") is not True:
                row["problems"].append("c5_t9.json pass field is not true")
            for t in TICKS:
                if not (isinstance(rep.get(t), (int, float)) and rep[t] > 0):
                    row["problems"].append(f"tick {t}: probe replaced {rep.get(t)!r}, expected > 0")
        except (OSError, ValueError) as e:
            row["problems"].append(f"c5 record unreadable: {e!r}")
        try:
            s = json.load(open(row["summary_path"], encoding="utf-8"))
            row["dagger_label_replaced"], row["dagger_rows"] = s.get("dagger_label_replaced"), s.get("dagger_rows")
            r_, n_ = s.get("dagger_label_replaced"), s.get("dagger_rows")
            if not (isinstance(r_, (int, float)) and r_ > 0):
                row["problems"].append(f"summary dagger_label_replaced {r_!r}, expected > 0")
            if not (isinstance(r_, (int, float)) and isinstance(n_, (int, float)) and n_ > 0):
                row["problems"].append(f"summary dagger_rows {n_!r}: the share cannot be computed")
            else:
                row["share"] = r_ / n_
                if r_ / n_ < SHARE_MIN:
                    row["problems"].append(f"C5 share dagger_label_replaced / dagger_rows = {r_}/{n_} = {r_ / n_:.4f} < {SHARE_MIN}: the dose did not reach the batches")
        except (OSError, ValueError) as e:
            row["problems"].append(f"summary unreadable: {e!r}")
        row["pass"] = not row["problems"]
        rows[a] = row
    return {"pass": all(r["pass"] for r in rows.values()), "arms": rows}


# ------------------------------------------------------------------ fresh guard
FRESH_PAIR = "fresh:T9_minus_T6"


def fresh_guard(beside):
    """PREREG_DOSE fresh guard: every FRESH four-family cell where T9 is separated worse than T6 (verdict WORSE: interval above 0, both seeds above 0, |D| > the floor F), with value, interval, per-seed, floor;
    cells whose interval excludes 0 but |D| <= F (straddle) and whose sign is worse are listed apart. STRATEGIC fresh cells come from the engine's fresh_strategic_cells (value and interval) when present, else
    only the family is known and the guard says so. A missing or errored beside block is NOT-COMPUTABLE (stated, never a silent pass). Pure."""
    if not isinstance(beside, dict) or not isinstance(beside.get("frozen_decide"), dict) or FRESH_PAIR not in beside["frozen_decide"]:
        return {"status": "NOT-COMPUTABLE", "why": "BESIDE_FAMILIES.json has no frozen_decide for " + FRESH_PAIR + " (engine failed or not run)", "worse_cells": []}
    pr = beside["frozen_decide"][FRESH_PAIR]
    worse, straddle_worse, n = [], [], 0
    for name, c in (pr.get("cells") or {}).items():
        n += 1
        row = {"cell": name, "D": c.get("D"), "interval": c.get("interval"), "per_seed": c.get("per_seed"), "F": c.get("F"), "verdict": c.get("verdict")}
        if c.get("verdict") == "WORSE":
            worse.append(row)
        elif c.get("straddle_sign_verdict") == "WORSE":
            straddle_worse.append(row)
        elif c.get("verdict") == "NOT-COMPUTABLE":
            row["note"] = "NOT-COMPUTABLE: " + str(c.get("why"))
            straddle_worse.append(dict(row, listed_because="not computable"))
    ae = beside.get("aged_engine") or {}
    sc = (ae.get("fresh_strategic_cells") or {}).get(FRESH_PAIR)
    fam = (ae.get("fresh_strategic_families") or {}).get(FRESH_PAIR)
    strat = {"family": fam, "cells": sc}
    if isinstance(sc, list):
        for c in sc:
            n += 1
            if c.get("verdict") == "WORSE":
                worse.append({"cell": f"STRATEGIC:pos_{c.get('arc_m')}m", "D": c.get("D"), "interval": c.get("interval"), "per_seed": c.get("per_seed"), "F": c.get("F"), "verdict": "WORSE"})
    elif fam in ("WORSE", "MIXED"):
        worse.append({"cell": "STRATEGIC (family only: the engine kept no cell values)", "D": None, "interval": None, "verdict": fam})
    elif fam is None:
        strat["note"] = "fresh STRATEGIC not read (engine failed): NOT-COMPUTABLE"
    status = "WORSE-CELLS-LISTED" if worse else ("NOT-COMPUTABLE-PART" if strat.get("note") else "NONE-SEPARATED-WORSE")
    return {"status": status, "pair": FRESH_PAIR, "n_cells_read": n, "worse_cells": worse, "straddle_or_uncomputable_listed_apart": straddle_worse, "strategic_fresh": strat,
            "families_fresh": pr.get("families"), "note": "reported with every name; estimator: episode-cluster bootstrap, seeds pooled; a separated cell answers the episode question only (H-ESTIM-SEED-1)"}


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    free = SP.wait_commit()
    print("free commit GiB", round(free, 2), flush=True)
    c1 = c1_t6()
    print("C1", c1["pass"], flush=True)
    json.dump(c1, open(HERE + "/C1_T6.json", "w", encoding="utf-8"), indent=1)
    if "--c1-only" in sys.argv:
        return 0 if c1["pass"] else 1
    res = {"tier": "T1-kin/hb0.2, aged P30 grid_p30, readout K, CPU, logged frames; no T2 claim", "prereg": [NR + "/PREREG_DOSE.md", NR + "/PREREG_SPEEDDB.md", NR + "/PREREG_SPEEDDB_AM1.md"], "bar_m": BAR,
           "estimator": "episode-cluster bootstrap over episodes (clip_index), B 2000, rng seed 0, 95 % percentile, seeds pooled, same resampling of episodes for both seeds; episode question only (H-ESTIM-SEED-1)",
           "evidence_class": "MEASURED, dose_read.py"}
    ctl = {"C1": {"pass": c1["pass"], "detail": "C1_T6.json"}}
    ctl["C2"] = c2_build({f"T9_s{k}": f"{RUNS}/T9_s{k}/train/ckpt_last.pt" for k in (0, 1)})
    ctl["C2"]["pass"] = ctl["C2"]["all_pass"]
    json.dump(ctl["C2"], open(HERE + "/C2_BUILD.json", "w", encoding="utf-8"), indent=1)
    ctl["C3"] = {"per_run": {f"T9_s{k}": replay_fidelity("T9", k) for k in (0, 1)}}
    ctl["C3"]["pass"] = all(v["pass"] for v in ctl["C3"]["per_run"].values())
    b8, b6 = [blk("T9", k) for k in (0, 1)], [blk("T6", k) for k in (0, 1)]
    ctl["C4"] = {"T9": c4_share(b8), "T6": c4_share(b6), "limit": 0.02}
    ctl["C4"]["pass"] = bool(ctl["C4"]["T9"]["share"] <= 0.02 and ctl["C4"]["T6"]["share"] <= 0.02 and ctl["C4"]["T9"]["n_aged"] == N_AGED)
    ctl["C5"] = c5_check()
    ok = all(ctl[c]["pass"] for c in ("C1", "C2", "C3", "C4", "C5"))
    res["controls"], res["controls_all_pass"] = ctl, bool(ok)
    D = delta(b8, b6, "ex_a")
    res["F_card_m"], res["F_recomputed_m"] = F_CARD, c1["F_recomputed_abs_diff_T6_per_seed_S_along"]
    res["D_T9"] = D
    res["name"] = name_of(D, ok, F_CARD)
    res["name_if_F_recomputed_were_used_SENSITIVITY_ONLY"] = name_of(D, ok, c1["F_recomputed_abs_diff_T6_per_seed_S_along"])
    res["stated_guess_before_data"] = "D_T9 between -0.3 and -1.5 m, i.e. more likely UNRESOLVED or DOSE-NO-EFFECT than DOSE-LOWERS (HYPOTHESIS, PREREG_DOSE)"
    json.dump(res, open(HERE + "/RESULT_DOSE.json", "w", encoding="utf-8"), indent=1)    # primary banked before the heavy beside cells
    # route read (names nothing)
    try:
        ra = {"T6": route_data("T6", "aged"), "T9": route_data("T9", "aged")}
        rf = {"T6": route_data("T6", "fresh"), "T9": route_data("T9", "fresh")}
        res["route_read_names_nothing"] = {"aged": route_read(ra, ["v_own", "v_cam", "v_scene"]), "fresh_beside": route_read(rf, ["v_own", "v_scene"]),
                                          "reading": "a gain carried by v_cam uses the frame/odometry mismatch (T1-kin-only, option A of PI_CARD_AFTER_RECOV.md), not transferable driving; carried by v_scene = the scene route. Reported, not a name."}
    except Exception as e:  # noqa: BLE001
        res["route_read_names_nothing"] = {"error": repr(e)}
    json.dump(res, open(HERE + "/RESULT_DOSE.json", "w", encoding="utf-8"), indent=1)
    # beside (names nothing)
    bs = {"note": "names nothing"}
    try:
        bs["cross_track_delta_T9_minus_T6"] = delta(b8, b6, "ex_c")
        bs["S_along_per_arm"] = {"T6": S2.arm("T6")["S_along"], "T9": S2.arm("T9")["S_along"]}
    except Exception as e:  # noqa: BLE001
        bs["cross_or_S_error"] = repr(e)
    try:
        import statepart4 as SP4
        env = json.load(open(NR + "/statepart4/RESULT_STATEPART4.json", encoding="utf-8"))["envelope_m_s2"]
        a8, bl8 = SP4.arm("T9", env, extra=False)
        bl6 = [SP4.block("T6", k) for k in (0, 1)]
        bs["T9_REACH_primary"], bs["T9_FLOOR_primary"] = a8["REACH_primary"], a8["FLOOR_primary"]
        bs["T9_counts"] = a8["counts"]
        bs["beta_per_arm"] = {"T9": a8["speed_carry"], "T6": SP4.beta(bl6)}
        bs["envelope_m_s2_from_banked_RESULT_STATEPART4"] = env
        t6b = json.load(open(NR + "/statepart4/RESULT_STATEPART4.json", encoding="utf-8"))["T6_primary"]
        bs["T6_REACH_FLOOR_banked_H_ST_STATEPART_4"] = {"REACH": t6b["REACH_primary"], "FLOOR": t6b["FLOOR_primary"]}
    except Exception as e:  # noqa: BLE001
        bs["reach_floor_error"] = repr(e)
    try:
        bs["four_families_T9_minus_T6"] = json.load(open(HERE + "/BESIDE_FAMILIES.json", encoding="utf-8"))
    except (OSError, ValueError) as e:
        bs["four_families_T9_minus_T6"] = {"error": repr(e)}
    res["beside_names_nothing"] = bs
    res["fresh_guard"] = fresh_guard(bs["four_families_T9_minus_T6"] if isinstance(bs.get("four_families_T9_minus_T6"), dict) else None)
    res["wall_s"] = round(time.time() - t0, 1)
    json.dump(res, open(HERE + "/RESULT_DOSE.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps({"name": res["name"], "controls": {c: ctl[c]["pass"] for c in ctl}, "D_T9": D, "fresh_guard": res["fresh_guard"]["status"], "fresh_worse_cells": res["fresh_guard"]["worse_cells"]}, indent=1))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
