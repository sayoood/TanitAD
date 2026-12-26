#!/usr/bin/env python3
"""e3diag_map5_w1.py -- E3 MAP-5 root-cause evidence + W1 attribution + the unobs-sidewalk / false-decel correlation.

CPU ONLY, numpy only (no torch, no model, no GPU). Read-only on every input; writes ONE JSON (--out).

PART 1  MAP-5 decomposition over the E3 HOLD rasters (dump_R9/rast, 2357 windows): where the own sidewalk / edge flags on the
        raster's own `unobs` plane sit (range band x lateral group), the psw / pedge value histograms on unobs vs observed cells,
        their precision against GT on GT-seen unobs cells, the derived `code` plane, and refcv8's own flags on the SAME cells
        (dump_R8/rast, same window file names; refcv8 writes no unobs plane, so refcv9's is applied).
        CONTROLS (must reproduce banked numbers, else the JSON says FAIL): total sidewalk / edge / unobs-cell counts ==
        EVAL_R9.json nearfield.unobs_flags; corridor 0-5 m sidewalk precision == EVAL_R9 nf_prec_0_5 point.
PART 2  W1 attribution per inference seed: FD / MD on the registered compliant population for refcv9 (E3 S6 `os`), refcv8 RAW
        (battery `os`) and refcv8 + H2cn (DEPLOY8 npz), all judged on refcv9's GT (as r9_e3_w12 --b-gt-from-a does).
        CONTROL: r9 - r8H2cn FD/MD delta == the banked w12_s<S>.json rows (raw summary).
        Beside (S6 proxies, NOT registered rows): final-second speed error, along / cross-track final error, lon-class accuracy.
PART 3  Correlation on HOLD GT-cruise compliant windows: per-window FD vs own-sidewalk mass on unobs cells (and on observed
        cells) ahead of the ego, with a PLACEBO (refcv8 raw FD vs the same refcv9 features: refcv8 cannot read refcv9's map).
        Join (clip_index, ws) -> raster e<clip>_w<ws>; verified against the MAPSEL trace's v0_in.
        A correlation is evidence, not proof.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path("C:/Users/Admin/e3read_work/code_10f780de90ba")
PULL = Path("C:/Users/Admin/e3read_work/pull")
BATT = Path("C:/Users/Admin/w12b_tip/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-15-refcv8-milestone-battery/code")
B_ARCH = Path("C:/Users/Admin/refcv8_eval_archive/battery/step48852ema_pf")
B_NPZ = Path("C:/Users/Admin/w12b_tip/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv8-ship-r8-h2cn-factored/out/arms/h2cn/H2CN_DEPLOY8")

LEVEL = 128                                   # FIXED_LEVEL, r9_e1_eval.py:374 (EVAL_R9 used no --map-thresholds)
BANDS = (("0_5", 0, 50), ("5_10", 50, 100), ("10_20", 100, 200), ("20_40", 200, 400), ("40_100", 400, 1000))
COLG = (("corr_lt3m", ((270, 330),)), ("mid_3_10m", ((200, 270), (330, 400))), ("outer_10_30m", ((0, 200), (400, 600))))
KEYS = ("n_cells", "n_unobs", "sw_unobs", "edge_unobs", "code7_unobs", "unobs_seen", "unobs_seen_gt7", "swf_unobs_seen",
        "swf_unobs_seen_tp", "obs_seen", "obs_seen_gt7", "swf_obs_seen", "swf_obs_seen_tp", "sw_obs",
        "r8sw_unobs", "r8sw_unobs_seen", "r8sw_unobs_seen_tp", "r8sw_obs_seen", "r8sw_obs_seen_tp")


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def colmask(groups, w=600):
    m = np.zeros(w, bool)
    for a, b in groups:
        m[a:b] = True
    return m


# ---------------------------------------------------------------------------------------------------------------- PART 1
def part1(r9_dir: Path, r8_dir: Path, ev: dict, limit=None) -> tuple:
    files = sorted(r9_dir.glob("e*_w*.npz"))
    if limit:
        files = files[:limit]
    cm = {g: colmask(gs) for g, gs in COLG}
    acc = {(b, g): {k: 0 for k in KEYS} for b, *_ in BANDS for g, _ in COLG}
    h = {k: np.zeros(256, np.int64) for k in ("psw_unobs", "psw_obs", "pedge_unobs", "pedge_obs", "r8psw_unobs", "r8psw_obs")}
    tot = {"sidewalk": 0, "edge": 0, "n_unobs_cells": 0, "n_files": 0, "n_r8_missing": 0}
    ctl_p = ctl_tp = 0
    per_win = {}
    t0 = time.time()
    for i, f in enumerate(files):
        z = np.load(f)
        if "gt" not in z.files:
            continue
        tot["n_files"] += 1
        un = np.asarray(z["unobs"]) != 0
        psw, pedge, code, gt = z["psw"], z["pedge"], z["code"], z["gt"]
        f8 = r8_dir / f.name
        r8 = np.load(f8)["psw"] if f8.exists() else None
        if r8 is None:
            tot["n_r8_missing"] += 1
        swf, edf = psw >= LEVEL, pedge >= LEVEL
        seen, g7 = gt != 255, gt == 7
        tot["sidewalk"] += int((swf & un).sum())
        tot["edge"] += int((edf & un).sum())
        tot["n_unobs_cells"] += int(un.sum())
        # control: nf_prec_0_5 (corridor 270:330, rows 0:50, psw >= 128 on GT-seen cells, TP = GT class 7)
        sl = (slice(0, 50), slice(270, 330))
        p = swf[sl] & seen[sl]
        ctl_p += int(p.sum())
        ctl_tp += int((p & g7[sl]).sum())
        h["psw_unobs"] += np.bincount(psw[un], minlength=256)
        h["psw_obs"] += np.bincount(psw[~un], minlength=256)
        h["pedge_unobs"] += np.bincount(pedge[un], minlength=256)
        h["pedge_obs"] += np.bincount(pedge[~un], minlength=256)
        if r8 is not None:
            h["r8psw_unobs"] += np.bincount(r8[un], minlength=256)
            h["r8psw_obs"] += np.bincount(r8[~un], minlength=256)
            r8f = r8 >= LEVEL
        for b, r0, r1 in BANDS:
            for g, _ in COLG:
                s = (slice(r0, r1), cm[g])
                u, o = un[s], ~un[s]
                sw, ed, se, gg = swf[s], edf[s], seen[s], g7[s]
                a = acc[(b, g)]
                a["n_cells"] += u.size
                a["n_unobs"] += int(u.sum())
                a["sw_unobs"] += int((sw & u).sum())
                a["edge_unobs"] += int((ed & u).sum())
                a["code7_unobs"] += int(((code[s] == 7) & u).sum())
                a["unobs_seen"] += int((u & se).sum())
                a["unobs_seen_gt7"] += int((u & se & gg).sum())
                a["swf_unobs_seen"] += int((sw & u & se).sum())
                a["swf_unobs_seen_tp"] += int((sw & u & se & gg).sum())
                a["obs_seen"] += int((o & se).sum())
                a["obs_seen_gt7"] += int((o & se & gg).sum())
                a["swf_obs_seen"] += int((sw & o & se).sum())
                a["swf_obs_seen_tp"] += int((sw & o & se & gg).sum())
                a["sw_obs"] += int((sw & o).sum())
                if r8 is not None:
                    q = r8f[s]
                    a["r8sw_unobs"] += int((q & u).sum())
                    a["r8sw_unobs_seen"] += int((q & u & se).sum())
                    a["r8sw_unobs_seen_tp"] += int((q & u & se & gg).sum())
                    a["r8sw_obs_seen"] += int((q & o & se).sum())
                    a["r8sw_obs_seen_tp"] += int((q & o & se & gg).sum())
        # per-window features for PART 3 (ahead of the ego)
        c040 = (slice(0, 400), slice(270, 330))
        c05 = (slice(0, 50), slice(270, 330))
        n020 = (slice(0, 200), slice(200, 400))
        per_win[f.stem] = {
            "u_sw_c05": int((swf[c05] & un[c05]).sum()),
            "u_sw_n020_10m": int((swf[n020] & un[n020]).sum()),
            "u_cells_n020_10m": int(un[n020].sum()),
            "u_sw_all": int((swf & un).sum()),
            "o_sw_c040": int((swf[c040] & ~un[c040]).sum()),
            "gt_sw_c040": int((g7[c040] & seen[c040]).sum()),
            "r8_sw_c040": (int((r8[c040] >= LEVEL).sum()) if r8 is not None else None),
        }
        if i % 400 == 0:
            print(f"[part1] {i + 1}/{len(files)} {time.time() - t0:.0f}s", flush=True)
    nf = ev["nearfield"]
    want = nf["unobs_flags"]
    ctl = {
        "map5_sidewalk": {"got": tot["sidewalk"], "want": want["sidewalk"], "pass": tot["sidewalk"] == want["sidewalk"]},
        "map5_edge": {"got": tot["edge"], "want": want["edge"], "pass": tot["edge"] == want["edge"]},
        "map5_unobs_cells": {"got": tot["n_unobs_cells"], "want": want["n_unobs_cells"], "pass": tot["n_unobs_cells"] == want["n_unobs_cells"]},
        "nf_prec_0_5_pooled": {"got": (ctl_tp / ctl_p) if ctl_p else None, "want_table_precision_exact": nf["table"]["0-5"]["precision_exact"],
                               "pass": bool(ctl_p and abs(ctl_tp / ctl_p - nf["table"]["0-5"]["precision_exact"]) < 1e-9)},
    }
    if limit:
        for k in ctl:
            ctl[k]["pass"] = None
            ctl[k]["note"] = "limit set: not comparable"
    cells = {f"{b}|{g}": acc[(b, g)] for b, *_ in BANDS for g, _ in COLG}
    return {"totals": tot, "controls": ctl, "cells": cells, "hist": {k: v.tolist() for k, v in h.items()}}, per_win


# ---------------------------------------------------------------------------------------------------------------- PART 2 / 3
def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def part23(seed: int, per_win: dict, ci, W) -> dict:
    a_dir = PULL / "E3_R9_pf" / f"s6_s{seed}"
    b_dir = B_ARCH / f"s6_s{seed}"
    npz = B_NPZ / f"DEPLOY8_POS_step48852ema_pf_s{seed}.npz"
    A, B = W.load_dump(a_dir, "os"), W.load_dump(b_dir, "os")
    Bh = W.apply_plan_npz(B, npz, seed)
    ia, ib = W._align(A, Bh, adopt_a_gt=True)
    G, v0, dt = A["G"][ia], A["v0"][ia], A["dt"]
    comp = np.asarray(Bh["compliant"], bool)[ib]
    keys = [A["keys"][i] for i in ia]
    cidx = A["clip_index"][ia]
    eid = [k[0] for k in keys]
    arms = {"r9": A["P"][ia], "r8raw": B["P"][ib], "r8h2cn": Bh["P"][ib]}
    try:                                                   # the ego-only kinematic prior of the SAME a-dump (beside: what FD does a no-camera prior show?)
        F = W.load_dump(a_dir, "ha0_ext")
        if F["keys"] == A["keys"]:
            arms["floor_ha0ext"] = F["P"][ia]
    except Exception as ex:                                # noqa: BLE001 -- beside only; recorded, never silently dropped
        print("[part2] no ha0_ext floor arm:", ex, flush=True)
    ind = {k: W.window_indicators(P, G, v0, dt, mask=comp, code_dir=str(BATT)) for k, P in arms.items()}
    out = {"seed": seed, "n_windows": len(ia), "n_compliant": int(comp.sum()),
           "inputs": {"a_dir": str(a_dir), "b_dir": str(b_dir), "b_npz": str(npz), "b_npz_sha256": sha(npz)}, "rates": {}, "paired": {}}
    for k in ("FD", "MD"):
        pop = np.isfinite(ind["r9"][k])
        for arm in arms:
            out["rates"][f"{k}_{arm}"] = {"rate": float(ind[arm][k][pop].mean()), "n": int(pop.sum())}
        e = [eid[i] for i in np.flatnonzero(pop)]
        prs = [("r9", "r8h2cn"), ("r9", "r8raw"), ("r8raw", "r8h2cn")] + ([("r9", "floor_ha0ext")] if "floor_ha0ext" in arms else [])
        for x, y in prs:
            r = ci.paired_episode_cluster_bootstrap(ind[x][k][pop], ind[y][k][pop], e, n_boot=2000, seed=0)
            out["paired"][f"{k}:{x}-{y}"] = {q: r[q] for q in ("delta", "lo", "hi", "separated", "n_windows", "n_episodes")}
    # beside: S6 proxies on ALL paired windows (not registered rows)
    t = G[:, -1] - G[:, -2]
    tn = np.linalg.norm(t, axis=-1, keepdims=True)
    ok = tn[:, 0] > 0.5                                   # a defined GT heading at the final slot (moving)
    th = np.where(tn > 0, t / np.maximum(tn, 1e-9), 0.0)
    nrm = np.stack([-th[:, 1], th[:, 0]], -1)
    gcls = ind["r9"]["gt"]
    prox = {}
    for arm, P in arms.items():
        d = P[:, -1] - G[:, -1]
        prox[arm] = {"along_abs_final_m": np.abs((d * th).sum(-1)), "cross_abs_final_m": np.abs((d * nrm).sum(-1)),
                     "speed_err_last_s_mps": np.abs(np.linalg.norm(P[:, -1] - P[:, -2], axis=-1) - np.linalg.norm(G[:, -1] - G[:, -2], axis=-1)) / dt,
                     "lon_class_correct": (ind[arm]["pc"] == gcls).astype(float)}
    out["s6_proxies_beside"] = {"note": "S6 (1 s grid, 6 s) proxies; NOT the registered FAM rows (those are S2, R9 vs R8 raw); along/cross on windows with GT final speed > 0.5 m/s",
                                "rows": {}}
    for m in ("along_abs_final_m", "cross_abs_final_m", "speed_err_last_s_mps", "lon_class_correct"):
        sel = ok if m in ("along_abs_final_m", "cross_abs_final_m") else np.ones(len(ia), bool)
        e = [eid[i] for i in np.flatnonzero(sel)]
        for x, y in (("r9", "r8h2cn"), ("r9", "r8raw"), ("r8raw", "r8h2cn")):
            r = ci.paired_episode_cluster_bootstrap(prox[x][m][sel], prox[y][m][sel], e, n_boot=2000, seed=0)
            out["s6_proxies_beside"]["rows"][f"{m}:{x}-{y}"] = {q: r[q] for q in ("delta", "lo", "hi", "separated", "n_windows", "n_episodes")}
    # ---- PART 3: join to HOLD rasters
    names = [f"e{int(c):03d}_w{int(w):04d}" for c, (_, w) in zip(cidx, keys)]
    joined = np.array([n in per_win for n in names])
    tr = np.load(PULL / "ms" / "E3_R9_mapsel" / f"trace_s{seed}.npz")
    tv = {(int(e), int(w)): float(v) for e, w, v in zip(tr["e_i"], tr["ws"], tr["v0_in"])}
    dv = [abs(tv[(int(c), int(w))] - float(v)) for c, (_, w), v, j in zip(cidx, keys, v0, joined) if j and (int(c), int(w)) in tv]
    out["join"] = {"n_s6_windows": len(names), "n_joined_to_hold_raster": int(joined.sum()), "n_episodes_joined": len({eid[i] for i in np.flatnonzero(joined)}),
                   "v0_check_n": len(dv), "v0_check_max_abs_diff_mps": (max(dv) if dv else None),
                   "v0_check_frac_within_0p05": (float(np.mean(np.asarray(dv) < 0.05)) if dv else None)}
    pop = joined & np.isfinite(ind["r9"]["FD"])          # HOLD, GT-cruise, compliant
    idx = np.flatnonzero(pop)
    e = [eid[i] for i in idx]
    feats = {k: np.array([per_win[names[i]][k] for i in idx], float) for k in ("u_sw_c05", "u_sw_n020_10m", "u_sw_all", "o_sw_c040", "gt_sw_c040", "r8_sw_c040")}
    resp = {"FD_r9": ind["r9"]["FD"][idx], "FD_r8raw": ind["r8raw"]["FD"][idx], "FD_r8h2cn": ind["r8h2cn"]["FD"][idx],
            "dFD_r9_minus_r8raw": ind["r9"]["FD"][idx] - ind["r8raw"]["FD"][idx]}
    cor = {}
    items = list(range(len(idx)))
    for rk, rv in resp.items():
        for fk, fv in feats.items():
            r = ci.stat_cluster_bootstrap(items, e, lambda s, rv=rv, fv=fv: corr(fv[s], rv[s]), n_boot=2000, seed=0)
            cor[f"{rk}~{fk}"] = {k2: r.get(k2) for k2 in ("point", "lo", "hi", "n_episodes")}
    # terciles of the unobs-sidewalk mass ahead: FD rates
    terc = {}
    for fk in ("u_sw_c05", "u_sw_n020_10m"):
        q = np.quantile(feats[fk], [1 / 3, 2 / 3])
        lo, hi = feats[fk] <= q[0], feats[fk] > q[1]
        terc[fk] = {"cuts": q.tolist(), "n_low": int(lo.sum()), "n_high": int(hi.sum()),
                    **{f"{rk}_low": float(rv[lo].mean()) for rk, rv in resp.items()}, **{f"{rk}_high": float(rv[hi].mean()) for rk, rv in resp.items()}}
    out["part3"] = {"population": "HOLD windows with a refcv9 raster, GT-cruise, S6 ceiling-compliant (the FD population restricted to HOLD)",
                    "n_windows": int(len(idx)), "n_episodes": len(set(e)), "corr": cor, "terciles": terc,
                    "feature_means": {k: float(v.mean()) for k, v in feats.items()},
                    "estimator": "Pearson r; percentile CI by taniteval.ci.stat_cluster_bootstrap over EPISODES, B 2000, seed 0"}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="smoke: first N rasters only (controls then not comparable)")
    ap.add_argument("--skip-part1", action="store_true")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(CODE / "stack" / "scripts"))
    sys.path.insert(0, str(CODE / "taniteval"))
    import r9_e3_w12 as W                       # noqa: N812
    from taniteval import ci
    ev = json.loads((PULL / "read" / "EVAL_R9.json").read_text(encoding="utf-8"))
    res = {"schema": "e3diag-map5-w1-v1", "tool": str(Path(__file__).resolve()), "tool_sha256": sha(__file__),
           "tier": {"part1": "T0 (label level), HOLD", "part2_3": "T1 self-action OPEN LOOP on logged eval139 frames (not driving performance)"},
           "caveat": "H-ESTIM-SEED-1: every paired interval answers another draw of EPISODES only; ONE training run per arm; one inference seed per block",
           "inputs": {"eval_r9_sha256": sha(PULL / "read" / "EVAL_R9.json")}}
    t0 = time.time()
    p1, per_win = part1(PULL / "read" / "dump_R9" / "rast", PULL / "read" / "dump_R8" / "rast", ev, a.limit)
    res["part1"] = p1
    for s in (0, 1):
        res[f"seed{s}"] = part23(s, per_win, ci, W)
        w12 = json.loads((PULL / "read" / f"w12_s{s}.json").read_text(encoding="utf-8"))
        for k in ("FD", "MD"):
            got = res[f"seed{s}"]["paired"][f"{k}:r9-r8h2cn"]
            want = w12["rows"][k]["summary"]
            ok = abs(got["delta"] - want["delta"]) < 5e-5 and got["n_windows"] == want["n_windows"] and abs(got["lo"] - want["lo"]) < 5e-5
            res[f"seed{s}"].setdefault("controls", {})[f"{k}_reproduces_w12"] = {"got": got, "want": want, "pass": bool(ok),
                                                                                    "rule": "delta, lo (4 dp) and n_windows equal the banked w12 row"}
    res["wall_s"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("[done]", a.out, res["wall_s"], "s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
