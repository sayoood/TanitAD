"""statepart.py -- PREREG_STATEPART.md (H-ST-STATEPART-1).  CPU only, zero training.  usage: python -I statepart.py
S = mean over aged windows of (REL_w(aged) - ADE_w(fresh)); REL_w = ADE(plan_w, ref_w); plan_w = the dump array `cl` (the track the read scores for TACTICAL:ade_tac_m),
ADE = mean over steps 10..29 of the point distance (hierrep_read.comps: e[:, 10:30].mean(1)), ref_w = the human 30-knot future `g` carried to the model's own pose at t0
(offset_probe.targets / pose_only_ade, copied verbatim).  Primary band: the tactical band 10:30 (the band of ade_tac_m, so S is a difference of like quantities);
the all-30-step REL (the band of BESIDE_CELLS pose_only_ade) is reported beside as a sensitivity, never as the name.
Estimator: episode-cluster bootstrap over episodes, B 2000, rng seed 0, 95 % percentile, seeds pooled (boot_mean copied from r7_beside)."""
import ctypes
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = "F:/TanitAD-scratch/rollhist/deepbank"
NR = ROOT + "/next_recov"
OUT = NR + "/statepart"
P, B, SEED = 30, 2000, 0
BAND = slice(10, 30)
BAR = 1.0
PREREG = NR + "/PREREG_STATEPART.md"
DUMP_ROOT = {"T6": ROOT + "/read/out/t1", "T7": NR + "/read7/out/t1"}
REC = {"T6": [NR + f"/replay/REC_T6_s{k}.npz" for k in (0, 1)], "T7": [NR + f"/read7/replay/REC_T7_s{k}.npz" for k in (0, 1)]}
FORM = {"aged": "RR50E1P30", "fresh": "RR50E1"}


class MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("ml", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "ae")]


def free_gib():
    m = MS()
    m.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


def wait_commit(floor=6.0, max_wait=3600):
    t = time.time()
    while free_gib() < floor:
        if time.time() - t > max_wait:
            raise TimeoutError("free commit stayed below %.1f GiB" % floor)
        time.sleep(30)
    return free_gib()


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def targets(own, lg):
    d = own[:, P, :2] - lg[:, P, :2]
    c, s = np.cos(lg[:, P, 2]), np.sin(lg[:, P, 2])
    return {"e_x": c * d[:, 0] + s * d[:, 1], "e_y": -s * d[:, 0] + c * d[:, 1], "e_psi": np.degrees(wrap(own[:, P, 2] - lg[:, P, 2]))}


def pose_only_ade(Y, gt):
    a = np.radians(Y["e_psi"])
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    hx, hy = gt[:, :, 0], gt[:, :, 1]
    px, py = Y["e_x"][:, None] + c * hx - s * hy, Y["e_y"][:, None] + s * hx + c * hy
    return np.hypot(px - hx, py - hy).mean(1)


def ref_track(Y, gt):
    """the pose-only reference track: same arithmetic as pose_only_ade, returning the carried future [n,30,2]"""
    a = np.radians(Y["e_psi"])
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    hx, hy = gt[:, :, 0], gt[:, :, 1]
    return np.stack([Y["e_x"][:, None] + c * hx - s * hy, Y["e_y"][:, None] + s * hx + c * hy], -1)


def ade(x, y, band=BAND):
    return np.hypot(x[..., 0] - y[..., 0], x[..., 1] - y[..., 1])[:, band].mean(1)


def boot_mean(x, groups, rng_seed=SEED):
    u, inv = np.unique(groups, return_inverse=True)
    k = len(u)
    n_c, sx = np.bincount(inv, minlength=k).astype(np.float64), np.bincount(inv, weights=x, minlength=k)
    rng = np.random.default_rng(rng_seed)
    cnt = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(B)]).astype(np.float64)
    m = (cnt @ sx) / (cnt @ n_c)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def load_run(kind, age, k):
    key = f"I10{kind}_{FORM[age]}_s{k}"
    fs = sorted(glob.glob(f"{DUMP_ROOT[kind]}/{key}/dump_{key}_m10_causal_heads/ep*.npz"))
    assert len(fs) == 141, (key, len(fs))
    acc = {n: [] for n in ("g", "cl", "ws", "eid", "clip_index")}
    for f in fs:
        with np.load(f) as z:
            for n in acc:
                acc[n].append(np.asarray(z[n]))
    return {n: np.concatenate(v) for n, v in acc.items()}


def keyed(d):
    return {(int(c), int(t)): i for i, (c, t) in enumerate(zip(d["clip_index"], d["ws"]))}


def seed_block(kind, k, ctl_notes):
    """per-seed arrays on the aged windows: ade_aged, rel_aged (band, all30), ade_fresh (nan if no partner), pose-only (all30 and band), groups"""
    A = load_run(kind, "aged", k)
    F = load_run(kind, "fresh", k)
    z = np.load(REC[kind][k], allow_pickle=True)
    ka, kf, kr = keyed(A), keyed(F), {(int(c), int(t)): i for i, (c, t) in enumerate(zip(z["ci"], z["t0"]))}
    assert len(ka) == len(A["ws"]), "duplicate aged windows"
    # the record rows in the order of the aged dump
    ri = np.array([kr[key] for key in ka], dtype=np.int64)
    own, lg, gt = z["own"][ri], z["logged"][ri], z["gt"][ri]
    gdiff = float(np.abs(gt - A["g"]).max())
    Y = targets(own, lg)
    ref = ref_track(Y, A["g"])
    po_all = pose_only_ade(Y, gt)
    ade_aged = ade(A["cl"], A["g"])
    rel_b, rel_a = ade(A["cl"], ref), ade(A["cl"], ref, slice(0, 30))
    po_band = ade(ref, A["g"])
    fi = np.array([kf.get(key, -1) for key in ka], dtype=np.int64)
    ade_fresh_all = ade(F["cl"], F["g"])
    ade_fresh = np.where(fi >= 0, ade_fresh_all[np.clip(fi, 0, None)], np.nan)
    ctl_notes[f"{kind}_s{k}"] = {"n_aged": int(len(ka)), "n_fresh_rows": int(len(kf)), "n_paired": int((fi >= 0).sum()), "max_abs_g_minus_rec_gt": gdiff,
                                 "aged_level_all_windows": float(ade_aged.mean()), "fresh_level_matched": float(np.nanmean(ade_fresh)), "pose_only_all30_level": float(po_all.mean())}
    return {"ade_aged": ade_aged, "rel_band": rel_b, "rel_all30": rel_a, "ade_fresh": ade_fresh, "po_all30": po_all, "po_band": po_band, "group": np.asarray(A["clip_index"]),
            "eid": np.asarray(A["eid"]), "rec_gt": gt, "g": A["g"], "cl": A["cl"], "ref": ref}


def tr(x, y, d, a=None):
    r = {"S": float(np.mean(x - y)) if a is None else None}
    return r


def arm_read(kind, seeds=(0, 1)):
    notes = {}
    blocks = [seed_block(kind, k, notes) for k in seeds]
    cat = lambda key: np.concatenate([b[key] for b in blocks])
    grp = cat("group")
    m = np.isfinite(cat("ade_fresh"))
    out = {"n_windows_aged": int(len(grp)), "n_paired": int(m.sum()), "n_episodes": int(len(np.unique(grp[m]))), "per_seed_notes": {k: v for k, v in notes.items()}}
    for tag, rel_key in (("band_10_30_PRIMARY", "rel_band"), ("all30_sensitivity", "rel_all30")):
        d = (cat(rel_key) - cat("ade_fresh"))[m]
        g = grp[m]
        per = []
        for b in blocks:
            mm = np.isfinite(b["ade_fresh"])
            per.append(float((b[rel_key][mm] - b["ade_fresh"][mm]).mean()))
        out[tag] = {"S": float(d.mean()), "ci95": boot_mean(d, g), "per_seed_S": per,
                    "mean_REL_aged": float(cat(rel_key)[m].mean()), "mean_ADE_fresh": float(cat("ade_fresh")[m].mean()), "mean_ADE_aged": float(cat("ade_aged")[m].mean())}
    out["mean_pose_only_ade_all30"] = float(cat("po_all30")[m].mean())
    out["mean_pose_only_ade_band_10_30"] = float(cat("po_band")[m].mean())
    out["_blocks"] = blocks
    return out


def name_of(S_ci, controls_ok):
    if not controls_ok:
        return "BLOCKED"
    lo, hi = S_ci
    if hi < BAR:
        return "POSE-DOMINATED"
    if lo >= BAR:
        return "STATE-PART"
    return "UNRESOLVED"


def main():
    t0 = time.time()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    free = wait_commit()
    print("free commit GiB", round(free, 2), flush=True)
    res = {"tier": "T1-kin/hb0.2, aged P30 grid_p30, readout K, CPU", "prereg": PREREG, "bar_m": BAR,
           "estimator": "episode-cluster bootstrap over episodes (clip_index), B 2000, rng seed 0, 95 % percentile, seeds pooled, same resampling of episodes for both seeds",
           "definition": "S = mean_w(REL_w(aged) - ADE_w(fresh)); REL = ADE(cl, ref) over steps 10:30 (tactical band, as ade_tac_m = hierrep_read.comps e[:,10:30].mean); ref = human g carried by offset_probe.targets/pose_only_ade arithmetic; all-30-step REL beside",
           "evidence_class": "MEASURED, this script"}
    arms = {k: arm_read(k) for k in ("T6", "T7")}
    t6, t7 = arms["T6"], arms["T7"]
    ctl = {}
    # C1: aged ade_tac_m per seed == RESULT_AGED levels
    ra = json.load(open(NR + "/read7/RESULT_AGED.json"))
    lv = ra["aged"]["spread"]["family"]["ade_tac_m|all"]["levels"]
    mine = [t6["per_seed_notes"][f"T6_s{k}"]["aged_level_all_windows"] for k in (0, 1)]
    ctl["C1"] = {"recomputed": mine, "read": lv, "abs_diff": [abs(a - b) for a, b in zip(mine, lv)], "tol": 1e-6}
    ctl["C1"]["pass"] = bool(max(ctl["C1"]["abs_diff"]) <= 1e-6)
    # extra: fresh level and age-cost against the read (not a card control; supports the pairing)
    fl = ra["agecost"]["spread"]["family"]["ade_tac_m|all"]["levels"]
    fm = [t6["per_seed_notes"][f"T6_s{k}"]["fresh_level_matched"] for k in (0, 1)]
    ctl["C1_extra_fresh_levels_vs_read"] = {"recomputed": fm, "read": fl, "abs_diff": [abs(a - b) for a, b in zip(fm, fl)]}
    # C2: pose-only ADE (all 30 steps) vs BESIDE_CELLS, both arms
    bc = json.load(open(NR + "/read7/BESIDE_CELLS.json"))["pose_only_ade_m"]
    rows = {}
    for kind, banked in (("T6", bc["T6_banked_H_ST_OFFSETOBS_1"]["mean"]), ("T7", bc["T7"]["mean"])):
        mine = float(np.concatenate([b["po_all30"] for b in arms[kind]["_blocks"]]).mean())
        rows[kind] = {"recomputed": mine, "banked": banked, "abs_diff": abs(mine - banked)}
    ctl["C2"] = {"rows": rows, "tol": 1e-6, "pass": bool(rows["T6"]["abs_diff"] <= 1e-6), "T7_beside_pass": bool(rows["T7"]["abs_diff"] <= 1e-6)}
    # C3: REL identities on the real reference tracks
    b0 = arms["T6"]["_blocks"][0]
    ref = b0["ref"]
    z0 = float(np.abs(ade(ref, ref)).max())
    sh = ref.copy()
    sh[..., 1] += 1.0
    dev = float(np.abs(ade(ref, sh) - 1.0).max())
    ctl["C3"] = {"max_abs_REL_ref_ref": z0, "max_abs_dev_from_1m_lateral_shift": dev, "tol": 1e-9, "pass": bool(z0 == 0.0 and dev <= 1e-9)}
    # C4: pairing
    ctl["C4"] = {"n_aged": t6["n_windows_aged"], "n_paired": t6["n_paired"], "share": t6["n_paired"] / t6["n_windows_aged"], "pass": bool(t6["n_paired"] / t6["n_windows_aged"] >= 0.90)}
    ctl["extra_g_equals_record_gt"] = {k: v["max_abs_g_minus_rec_gt"] for a in arms.values() for k, v in a["per_seed_notes"].items()}
    ok = all(ctl[c]["pass"] for c in ("C1", "C2", "C3", "C4"))
    res["controls"] = ctl
    res["controls_all_pass"] = bool(ok)
    for kind, a in arms.items():
        a.pop("_blocks")
    prim = t6["band_10_30_PRIMARY"]
    res["name"] = name_of(prim["ci95"], ok)
    res["name_if_all30_band_were_used_SENSITIVITY_ONLY"] = name_of(t6["all30_sensitivity"]["ci95"], ok)
    res["T6_primary"] = t6
    res["T7_beside_names_nothing"] = t7
    res["T7_beside_would_read"] = name_of(t7["band_10_30_PRIMARY"]["ci95"], ok)
    res["wall_s"] = round(time.time() - t0, 1)
    with open(OUT + "/RESULT_STATEPART.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"name": res["name"], "controls": {c: ctl[c]["pass"] for c in ("C1", "C2", "C3", "C4")}, "T6": prim, "T7": t7["band_10_30_PRIMARY"],
                      "T6_all30": t6["all30_sensitivity"], "po": [t6["mean_pose_only_ade_all30"], t6["mean_pose_only_ade_band_10_30"]]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
