"""statepart4.py -- PREREG_STATEPART4.md (H-ST-STATEPART-4).  CPU only, zero training.  usage: python -I statepart4.py
How much of the aged along-track state part could any planner recover when it starts from the model's OWN speed and accelerates no harder
than the humans of these windows?  Imports statepart.py and statepart2.py (not edited) for loading, pairing, the reference track, the
along/cross decomposition and the bootstrap."""
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
from scipy.optimize import linprog  # noqa: E402

NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
OUT = NR + "/statepart4"
S3 = NR + "/statepart3"
sys.path.insert(0, NR + "/statepart")
sys.path.insert(0, NR + "/statepart2")
import statepart as SP  # noqa: E402
import statepart2 as S2  # noqa: E402

PREREG = NR + "/PREREG_STATEPART4.md"
DT, K, P = 0.2, 30, SP.P
BAND = SP.BAND
BAR = 1.0
KB = list(range(BAND.start, BAND.stop))  # knots 10..29
SP.DUMP_ROOT["RH"] = S3 + "/out/t1"
SP.REC["RH"] = [f"{S3}/replay/REC_RH_s{k}.npz" for k in (0, 1)]

# position of knot k (t = (k+1) DT) as a linear function of the per-step accelerations u_0..u_29: s_k = v0 (k+1) DT + M[k] @ u
M = np.zeros((K, K))
for k in range(K):
    for j in range(k + 1):
        M[k, j] = DT * DT * (k - j + 0.5)
# speed at the end of step j: v0 + DT * sum_{i<=j} u_i
V = np.tril(np.ones((K, K))) * DT


def lp_floor(v0, s_ref, a_lo, a_hi):
    """min mean_{k in KB} |s_k - s_ref_k| over u in [a_lo, a_hi]^30 with speed >= 0.  returns (s [30], u [30], status)"""
    nb = len(KB)
    c = np.concatenate([np.zeros(K), np.full(nb, 1.0 / nb)])
    base = v0 * DT * (np.arange(K) + 1)
    A, b = [], []
    for m, k in enumerate(KB):
        row = np.zeros(K + nb)
        row[:K] = M[k]
        row[K + m] = -1.0
        A.append(row.copy()); b.append(s_ref[k] - base[k])
        row[:K] = -M[k]
        A.append(row); b.append(-(s_ref[k] - base[k]))
    for j in range(K):
        row = np.zeros(K + nb)
        row[:K] = -V[j]
        A.append(row); b.append(v0)
    bounds = [(a_lo, a_hi)] * K + [(0, None)] * nb
    r = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=bounds, method="highs")
    if r.status != 0:
        return None, None, int(r.status)
    u = r.x[:K]
    return base + M @ u, u, 0


def polyline(start, ref):
    """points [31,2] = own pose at t0 followed by the 30 reference knots, and their cumulative arc length [31]"""
    pts = np.concatenate([start[None], ref], 0)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    return pts, np.concatenate([[0.0], np.cumsum(seg)])


def at_arc(pts, cum, s, psi_fallback):
    """positions on the polyline at arc lengths s [30]; beyond its end, extrapolated along its last non-zero segment"""
    d = np.diff(pts, axis=0)
    nz = np.flatnonzero(np.hypot(d[:, 0], d[:, 1]) > 1e-9)
    if len(nz):
        u_end = d[nz[-1]] / np.hypot(*d[nz[-1]])
    else:
        u_end = np.array([np.cos(psi_fallback), np.sin(psi_fallback)])
    xp = cum + 1e-12 * np.arange(len(cum))
    x, y = np.interp(s, xp, pts[:, 0]), np.interp(s, xp, pts[:, 1])
    over = s > cum[-1]
    x = np.where(over, pts[-1, 0] + (s - cum[-1]) * u_end[0], x)
    y = np.where(over, pts[-1, 1] + (s - cum[-1]) * u_end[1], y)
    return np.stack([x, y], -1)


def human_accel(g, v_log):
    """the human's longitudinal acceleration per window [n,30]: knot 0 from the logged pose at the logged speed, then second differences"""
    pts = np.concatenate([np.zeros((len(g), 1, 2)), g], 1)
    s = np.concatenate([np.zeros((len(g), 1)), np.cumsum(np.hypot(*np.diff(pts, axis=1).transpose(2, 0, 1)), 1)], 1)
    a0 = 2.0 * (s[:, 1] - v_log * DT) / DT**2
    a = (s[:, 2:] - 2 * s[:, 1:-1] + s[:, :-2]) / DT**2
    return np.concatenate([a0[:, None], a], 1)


def block(kind, k):
    b = S2.seed_block2(kind, k)
    A = SP.load_run(kind, "aged", k)
    z = np.load(SP.REC[kind][k], allow_pickle=True)
    ka = SP.keyed(A)
    kr = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(z["ci"], z["t0"]))}
    ri = np.array([kr[key] for key in ka], dtype=np.int64)
    own, lg = z["own"][ri], z["logged"][ri]
    Y = SP.targets(own, lg)
    ref = SP.ref_track(Y, A["g"])
    _, _, _, _, a_sig, _ = S2.decompose(A["cl"], ref)
    b.update({"ref": ref, "start": np.stack([Y["e_x"], Y["e_y"]], -1), "psi": np.radians(Y["e_psi"]), "v_own": own[:, P, 3], "v_log": lg[:, P, 3],
              "g": A["g"], "a_sig": a_sig, "ex_a": b["ra"] - b["fa"]})
    return b


def floors(b, a_lo, a_hi, v_key="v_own"):
    """per window: the floor plan's along error (statepart2.decompose, knots 10..29), LP status, feasibility, max |s_lp - s_closed| (C3 only)"""
    n = len(b["v_own"])
    plan = np.zeros((n, K, 2))
    ok = np.zeros(n, bool)
    feas_dev = np.zeros(n)
    for i in range(n):
        pts, cum = polyline(b["start"][i], b["ref"][i])
        v0 = float(b[v_key][i])
        s, u, st = lp_floor(v0, cum[1:], a_lo, a_hi)
        if st != 0:
            plan[i] = b["ref"][i]
            continue
        lo = -np.inf if a_lo is None else a_lo
        hi = np.inf if a_hi is None else a_hi
        dev = max(float(np.max(np.maximum(lo - u, 0))), float(np.max(np.maximum(u - hi, 0))), float(np.max(np.maximum(-(v0 + V @ u), 0))))
        feas_dev[i] = dev
        ok[i] = dev <= 1e-6
        plan[i] = at_arc(pts, cum, s, b["psi"][i])
    fa, _, _, _, _, _ = S2.decompose(plan, b["ref"])
    return fa, ok, feas_dev, plan


def pooled(bl, key_fn, use_fn):
    d = np.concatenate([key_fn(b)[use_fn(b)] for b in bl])
    g = np.concatenate([b["group"][use_fn(b)] for b in bl])
    per = [float(np.mean(key_fn(b)[use_fn(b)])) for b in bl]
    return {"mean": float(d.mean()), "ci95": SP.boot_mean(d, g), "per_seed": per, "n": int(len(d)), "n_episodes": int(len(np.unique(g)))}


def beta(bl):
    x = np.concatenate([(b["dv"][:, None] * (np.array(KB) + 1)[None] * DT)[b["valid"]].ravel() for b in bl])
    y = np.concatenate([b["a_sig"][:, BAND][b["valid"]].ravel() for b in bl])
    r2, (sl, ic) = S2.r2(x, y)
    return {"beta": sl, "intercept_m": ic, "R2": r2, "n_points": int(len(x)),
            "reading": "signed along error of the model's plan at knot k (plan minus own-pose reference) on dv * t_k, knots 10..29; 1 = keeps its own speed gap, 0 = recovers at once"}


def name_of(ci, ok):
    if not ok:
        return "BLOCKED"
    lo, hi = ci
    if lo >= BAR:
        return "ALONG-REACHABLE"
    if hi < BAR:
        return "ALONG-FORCED"
    return "UNRESOLVED"


def arm(kind, env, extra=True):
    bl = [block(kind, k) for k in (0, 1)]
    out = {}
    for b in bl:
        b["fl"], b["lp_ok"], b["fdev"], _ = floors(b, env["a_min"], env["a_max"])
    use = lambda b: b["valid"] & b["lp_ok"]
    out["FLOOR_primary"] = pooled(bl, lambda b: b["fl"], use)
    out["REACH_primary"] = pooled(bl, lambda b: b["ex_a"] - b["fl"], use)
    out["S_along_same_windows"] = pooled(bl, lambda b: b["ex_a"], use)
    n_aged = sum(len(b["v_own"]) for b in bl)
    n_tan = sum(int((~b["valid"]).sum()) for b in bl)
    n_lp = sum(int((b["valid"] & ~b["lp_ok"]).sum()) for b in bl)
    out["counts"] = {"n_aged": n_aged, "excluded_no_tangent_or_no_partner": n_tan, "excluded_lp_failed_or_infeasible_among_valid": n_lp,
                     "share_excluded_total": (n_tan + n_lp) / n_aged, "max_feasibility_dev": max(float(b["fdev"].max()) for b in bl)}
    out["speed_carry"] = beta(bl)
    out["mean_abs_dv"] = float(np.mean(np.concatenate([np.abs(b["dv"])[b["valid"]] for b in bl])))
    if extra:
        for b in bl:
            b["fl5"], b["ok5"], _, _ = floors(b, env["a_p5"], env["a_p95"])
            b["fln"], b["okn"], _, _ = floors(b, None, None)
        out["beside_FLOOR_p5_p95"] = pooled(bl, lambda b: b["fl5"], lambda b: b["valid"] & b["ok5"])
        out["beside_REACH_p5_p95"] = pooled(bl, lambda b: b["ex_a"] - b["fl5"], lambda b: b["valid"] & b["ok5"])
        out["beside_FLOOR_no_bound_own_speed"] = pooled(bl, lambda b: b["fln"], lambda b: b["valid"] & b["okn"])
    return out, bl


def bank_note():
    try:
        import torch
        ck = torch.load("F:/TanitAD-scratch/rollhist/read/ckpts/RL_s0/ckpt_last.pt", map_location="cpu", weights_only=False)
        dg, tot = ck.get("dagger", {}), ck.get("dagger_totals", {})
        keep = {k: dg.get(k) for k in ("dagger_label", "dagger_p", "bank_hmax", "dagger_bank", "dagger_bank_sha256", "dagger_bank_readout", "dagger_bank_kappa")}
        del ck
    except Exception as e:  # noqa: BLE001
        keep, tot = {"error": repr(e)}, {}
    bj = json.load(open("F:/TanitAD-scratch/rollhist/bank/BANK_ROLLHIST.json", encoding="utf-8"))
    return {"RL_s0_ckpt_dagger": keep, "RL_s0_ckpt_dagger_totals": tot, "bank_banked": bj.get("banks"),
            "own_vs_human_speed_gap_in_bank": "ABSENT here: the bank lived only on the pod (/root/rollhist/bank/s{0,1}); probed F:/TanitAD-scratch/rollhist/bank (metadata only) and the HF record BANK_ROLLHIST.json (not banked, re-creatable by the generator)",
            "coverage_fact": ("bank_hmax 16 is the history length (v8f_mini_train.py:536 checks it against the model's hmax), not the age. The ROLLHIST "
                              "banks predate the deepbank generator patch (2026-11-30), whose default --ticks 1,2 is byte-identical to the earlier generator: "
                              "own states at ticks 1 and 2 of an m = 10 rollout, 2.0 s and 4.0 s (v8f_dagger.py:42 TICKS = (1, 2)). The aged read is at "
                              "6.0 s (P30); T6's bank adds tick 3 (6.0 s) but carries the human label")}


def main():
    t0 = time.time()
    free = SP.wait_commit()
    print("free commit GiB", round(free, 2), flush=True)
    # the human acceleration envelope, from all T6 aged windows of both seeds, before any floor
    accs = []
    for k in (0, 1):
        A = SP.load_run("T6", "aged", k)
        z = np.load(SP.REC["T6"][k], allow_pickle=True)
        kr = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(z["ci"], z["t0"]))}
        ri = np.array([kr[key] for key in SP.keyed(A)], dtype=np.int64)
        accs.append(human_accel(A["g"], z["logged"][ri][:, P, 3]).ravel())
    acc = np.concatenate(accs)
    env = {"a_min": float(np.percentile(acc, 0.5)), "a_max": float(np.percentile(acc, 99.5)), "a_p5": float(np.percentile(acc, 5)), "a_p95": float(np.percentile(acc, 95)),
           "n_values": int(len(acc)), "source": "T6 aged windows, both seeds, knots 0..29 of gt; knot 0 from the logged pose at the logged speed, then second differences of arc length"}
    print("envelope", env, flush=True)
    t6, bl6 = arm("T6", env)
    ctl = {}
    # C1: S_along reproduced exactly on the statepart2 windows
    ref2 = json.load(open(NR + "/statepart2/RESULT_STATEPART2.json", encoding="utf-8"))["T6_primary"]["S_along"]
    da = np.concatenate([b["ex_a"][b["valid"]] for b in bl6])
    g = np.concatenate([b["group"][b["valid"]] for b in bl6])
    mine = {"S": float(da.mean()), "ci95": SP.boot_mean(da, g), "per_seed": [float(np.mean(b["ex_a"][b["valid"]])) for b in bl6]}
    ctl["C1"] = {"mine": mine, "ref": ref2, "abs_diff_S": abs(mine["S"] - ref2["S"]), "tol": 1e-9}
    ctl["C1"]["pass"] = bool(abs(mine["S"] - ref2["S"]) <= 1e-9 and mine["ci95"] == ref2["ci95"])
    # C2: start at the reference's initial (logged) speed, no acceleration bound -> floor ~0
    c2 = []
    for b in bl6:
        f, okk, _, _ = floors(b, None, None, v_key="v_log")
        c2.append(f[b["valid"] & okk])
    c2m = float(np.concatenate(c2).mean())
    ctl["C2"] = {"mean_floor_m": c2m, "limit_m": 0.05, "pass": bool(c2m <= 0.05)}
    # C3: a_min = a_max = 0 equals the closed-form constant-own-speed extrapolation
    devs = []
    for b in bl6:
        f0, ok0, _, _ = floors(b, 0.0, 0.0)
        plan_c = np.zeros_like(b["ref"])
        for i in range(len(b["v_own"])):
            pts, cum = polyline(b["start"][i], b["ref"][i])
            plan_c[i] = at_arc(pts, cum, b["v_own"][i] * DT * (np.arange(K) + 1), b["psi"][i])
        fc, _, _, _, _, _ = S2.decompose(plan_c, b["ref"])
        m = b["valid"] & ok0
        devs.append(np.abs(f0[m] - fc[m]))
        b["fl_const"] = fc
    dmax = float(np.concatenate(devs).max())
    ctl["C3"] = {"max_abs_diff_m": dmax, "tol": 1e-6, "pass": bool(dmax <= 1e-6),
                 "beside_mean_floor_constant_own_speed": pooled(bl6, lambda b: b["fl_const"], lambda b: b["valid"])}
    # C4: LP solved and feasible; total exclusions <= 2 %
    c = t6["counts"]
    ctl["C4"] = {"share_excluded_total": c["share_excluded_total"], "n_lp_failed_or_infeasible": c["excluded_lp_failed_or_infeasible_among_valid"],
                 "max_feasibility_dev": c["max_feasibility_dev"], "limit": 0.02, "pass": bool(c["share_excluded_total"] <= 0.02)}
    ok = all(ctl[x]["pass"] for x in ("C1", "C2", "C3", "C4"))
    name = name_of(t6["REACH_primary"]["ci95"], ok)
    rh, _ = arm("RH", env, extra=False)
    res = {"name": name, "controls_all_pass": ok, "controls": ctl, "envelope_m_s2": env, "T6_primary": t6, "RH_beside_names_nothing": rh,
           "RH_would_read": name_of(rh["REACH_primary"]["ci95"], ok), "bank_beside": bank_note(), "bar_m": BAR, "band": "knots 10-29",
           "tier": "T1-kin/hb0.2, aged P30 grid_p30, readout K, CPU, logged frames; no T2 claim",
           "estimator": "episode-cluster bootstrap over episodes (clip_index), B 2000, rng seed 0, 95 % percentile, seeds pooled; answers the episode question only (H-ESTIM-SEED-1)",
           "evidence_class": "MEASURED, statepart4.py", "prereg": PREREG, "wall_s": round(time.time() - t0, 1)}
    with open(OUT + "/RESULT_STATEPART4.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"name": name, "controls": {x: ctl[x]["pass"] for x in ctl}, "REACH": t6["REACH_primary"], "FLOOR": t6["FLOOR_primary"],
                      "RH_REACH": rh["REACH_primary"], "beta": t6["speed_carry"], "env": env}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
