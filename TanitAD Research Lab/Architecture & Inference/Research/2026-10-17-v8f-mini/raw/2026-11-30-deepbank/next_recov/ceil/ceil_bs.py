"""ceil_bs.py -- PREREG_CEIL_BS.md (H-ST-CEIL-BS-1): the post-hoc oracle ceiling of the B-s lever on the aged along excess.  CPU only, banked dumps only.
usage: python -I ceil_bs.py        (rc 0 read done, 2 a control failed: name BLOCKED)
IMPORTS bs_read.py, statepart.py, statepart2.py UNCHANGED (blk, delta, paired, S2.decompose, SP.boot_mean ...).  Tier: T1-kin aged P30 dumps, post-hoc per-window plan edit, pre-roll held fixed: NOT a rollout."""
import hashlib
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
for _p in (NR + "/bsr", NR + "/statepart", NR + "/statepart2", HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np  # noqa: E402
import bs_read as R  # noqa: E402  (imported, never edited)
import statepart as SP  # noqa: E402
import statepart2 as S2  # noqa: E402

DT = 0.2
KB = list(range(10, 30))
BAR = 1.0
GS = (0.25, 0.5, 1.0)
READ_RESULT = NR + "/bsr/RESULT_BS.json"
PREREG = HERE + "/PREREG_CEIL_BS.md"
PREREG_SHA = "6af6a370f42a11fefedf2d619e3268ed381a4424b39f3542032c78a0aee3b37f"
TOL4 = 5e-5
N_WIN = 1254


def sha256_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---------------------------------------------------------------- pure oracle
def tk():
    """t_k = 0.2 (k+1) s for the knots 10..29"""
    return (np.array(KB) + 1) * DT


def oracle_ra(a_sig, dv, g, drop_t=False):
    """per-window mean over knots 10..29 of |a_k + g * dv_tgt * t_k|, dv_tgt = -dv.  a_sig [n,30] (the signed along coordinate of statepart2.decompose), dv [n] = own - logged speed at NOW.
    drop_t (a control's mutant) replaces t_k by 1: a shift that is constant in k."""
    t = np.ones(len(KB)) if drop_t else tk()
    shift = g * (-np.asarray(dv, dtype=np.float64))[:, None] * t[None]
    return np.abs(np.asarray(a_sig)[:, 10:30] + shift).mean(1)


def signed_a(kind, k):
    """the signed along coordinate of the aged plan, statepart4.block's lines (SP.load_run -> targets -> ref_track -> S2.decompose[4]) verbatim, plus the record dv; same window order as bs_read.blk"""
    A = SP.load_run(kind, "aged", k)
    z = np.load(SP.REC[kind][k], allow_pickle=True)
    ka = SP.keyed(A)
    kr = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(z["ci"], z["t0"]))}
    ri = np.array([kr[key] for key in ka], dtype=np.int64)
    own, lg = z["own"][ri], z["logged"][ri]
    ref = SP.ref_track(SP.targets(own, lg), A["g"])
    a_sig = S2.decompose(A["cl"], ref)[4]
    return a_sig, own[:, SP.P, 3] - lg[:, SP.P, 3]


def edited(b, a_sig, dv, g, drop_t=False):
    """a copy of the read's block b with ex_a = oracle ra' - fa (fresh side unchanged).  For g = 0 it carries the read's own ra."""
    out = dict(b)
    assert np.allclose(dv, b["dv"], atol=0, rtol=0), "record dv differs from the block's dv"
    ra2 = oracle_ra(a_sig, dv, g, drop_t)
    out["ra"] = ra2
    out["ex_a"] = ra2 - b["fa"]
    return out


def excess_mean(bl):
    return [float(b["ex_a"][b["valid"]].mean()) for b in bl]


def read_json(p):
    return json.load(open(p, encoding="utf-8"))


def regress(bl, sig, dvs):
    """signed along error (after the oracle) on dv * t_k, as statepart4.beta (knots 10..29, valid windows)"""
    x = np.concatenate([(dv[:, None] * tk()[None])[b["valid"]].ravel() for b, dv in zip(bl, dvs)])
    y = np.concatenate([s[:, 10:30][b["valid"]].ravel() for b, s in zip(bl, sig)])
    r2, (sl, ic) = S2.r2(x, y)
    return {"beta": float(sl), "intercept_m": float(ic), "R2": float(r2), "n_points": int(len(x))}


def shifted_sig(a_sig, dv, g):
    return a_sig + g * (-dv)[:, None] * (np.arange(30)[None] + 1) * DT


def main():
    t0 = time.time()
    SP.wait_commit(6.0)
    prereg_ok = sha256_file(PREREG) == PREREG_SHA
    ref = read_json(READ_RESULT)
    bT = [R.blk("T9r", k) for k in (0, 1)]
    bB = [R.blk("BS", k) for k in (0, 1)]
    bT6 = [R.blk("T6", k) for k in (0, 1)]
    sT = [signed_a("T9r", k) for k in (0, 1)]
    sB = [signed_a("BS", k) for k in (0, 1)]

    def oracle_blocks(bl, ss, g, drop_t=False):
        return [edited(b, s[0], s[1], g, drop_t) for b, s in zip(bl, ss)]

    def D_vs(bx, by):
        return R.delta(bx, by, "ex_a")

    # ---- controls
    e0 = oracle_blocks(bT, sT, 0.0)
    ident = max(float(np.abs(x["ex_a"][x["valid"]] - b["ex_a"][b["valid"]]).max()) for x, b in zip(e0, bT))
    per_seed_mean = excess_mean(e0)
    ref_mean = ref["beside_names_nothing"]["T9r_seed_spread"]["per_seed_mean_along_excess_m"]
    d_t9r_t6 = R.delta(e0, bT6, "ex_a")
    ref_d = ref["controls"]["C1"]["ref_per_seed_D_T9r"]
    c0 = {"identity_max_abs_diff_m": ident, "per_seed_mean_excess_m": per_seed_mean, "read_per_seed_mean_excess_m": ref_mean,
          "per_seed_D_T9r_minus_T6_m": d_t9r_t6["per_seed_D"], "read_per_seed_D_T9r_m": ref_d,
          "target_4dp": {"mean_excess": [5.4774, 5.2405], "D_T9r_minus_T6": [-0.5472, -0.5363]}}
    c0["pass"] = bool(ident < 1e-9 and all(abs(round(a, 4) - b) < 1e-9 for a, b in zip(per_seed_mean, (5.4774, 5.2405)))
                      and all(abs(round(a, 4) - b) < 1e-9 for a, b in zip(d_t9r_t6["per_seed_D"], (-0.5472, -0.5363))))
    flip = D_vs(oracle_blocks(bT, sT, -1.0), bT)
    c1 = {"D_g_minus1": flip["D"], "ci95": flip["ci95"], "pass": bool(flip["D"] > 0 and flip["ci95"][0] > 0)}

    prim = D_vs(oracle_blocks(bT, sT, 1.0), bT)
    mut = D_vs(oracle_blocks(bT, sT, 1.0, drop_t=True), bT)
    c2 = {"D_ceil": prim["D"], "D_mutant_drop_tk": mut["D"], "abs_move_m": abs(prim["D"] - mut["D"]), "pass": bool(abs(prim["D"] - mut["D"]) > 0.05)}
    keys_ok = all(x["keys"] == b["keys"] and (x["valid"] == b["valid"]).all() for x, b in zip(oracle_blocks(bT, sT, 1.0), bT))
    n_ok = prim["n_windows_per_seed"] == [N_WIN, N_WIN] == ref["D_S"]["n_windows_per_seed"] and prim["n_episodes"] == 141 == ref["D_S"]["n_episodes"]
    c3 = {"n_windows_per_seed": prim["n_windows_per_seed"], "read_n_windows_per_seed": ref["D_S"]["n_windows_per_seed"], "n_episodes": prim["n_episodes"], "keys_and_valid_equal_T9r": bool(keys_ok), "pass": bool(keys_ok and n_ok)}
    ctl = {"C0": c0, "C1": c1, "C2": c2, "C3": c3, "P0": {"prereg_sha256_ok": prereg_ok, "pass": prereg_ok}}
    ok = all(v["pass"] for v in ctl.values())

    # ---- primary + beside
    lo, hi = prim["ci95"]
    name = "BLOCKED" if not ok else ("CEIL-CLEARS" if hi < -BAR else ("CEIL-SHORT" if lo > -BAR else "CEIL-STRADDLES"))
    curve = {}
    for g in GS:
        eg = oracle_blocks(bT, sT, g)
        curve[str(g)] = D_vs(eg, bT)
    mean_t9r = float(np.mean([b["ex_a"][b["valid"]].mean() for b in bT]))
    after = oracle_blocks(bT, sT, 1.0)
    mean_after = float(np.mean(excess_mean(after)))
    reg_before = regress(bT, [s[0] for s in sT], [s[1] for s in sT])
    reg_after = regress(bT, [shifted_sig(s[0], s[1], 1.0) for s in sT], [s[1] for s in sT])
    # information only: g where D crosses -1.0 m by linear interpolation of (0, 0) and the three points
    pts = [(0.0, 0.0)] + [(g, curve[str(g)]["D"]) for g in GS]
    g_cross = None
    for (g1, d1), (g2, d2) in zip(pts[:-1], pts[1:]):
        if d1 > -BAR >= d2:
            g_cross = g1 + (-BAR - d1) * (g2 - g1) / (d2 - d1)
            break
    bs_curve = {}
    for g in GS:
        eg = oracle_blocks(bB, sB, g)
        bs_curve[str(g)] = {"D_vs_BS": D_vs(eg, bB), "D_vs_T9r_total": D_vs(eg, bT)}
    res = {
        "name": name, "controls": ctl, "controls_all_pass": ok,
        "meaning": {"CEIL-CLEARS": "a perfect head could clear the 1.0 m bar; head quality (r 0.143 / 0.036) is the gap",
                    "CEIL-SHORT": "even a perfect head cannot clear the bar; a larger W cannot",
                    "CEIL-STRADDLES": "the ceiling is not separated from the bar"}.get(name, "blocked"),
        "bar_m": BAR, "D_ceil": prim, "g_curve_T9r_plus_oracle": curve,
        "T9r_mean_excess_m": mean_t9r, "T9r_plus_oracle_mean_excess_m": mean_after,
        "share_of_T9r_excess_removed": float(-prim["D"] / mean_t9r),
        "regression_signed_along_on_dv_tk_T9r": {"before": reg_before, "after_oracle_g1": reg_after},
        "g_where_D_crosses_minus_1m_linear_interp_info_only": g_cross,
        "BS_plans_plus_oracle_dv_hat_NOT_removed_UNVERIFIED": {"curve": bs_curve, "note": "BS's own dv_hat stays in these plans (per-window dv_hat is not in the dumps; removal UNVERIFIED); the error is bounded by BS's head size, median |dv_hat| 0.193 / 0.049 m/s"},
        "read_for_reference": {"D_S": ref["D_S"]["D"], "ci95": ref["D_S"]["ci95"], "name": ref["name"], "head_r": ref["secondary"]["r"]},
        "stated_guess_before_data": "HYPOTHESIS: D_ceil(g 1) in [-3.5, -1.5] m -> CEIL-CLEARS; 35-60 % of the T9r excess removed; remainder >= 2 m; g 0.5 near -1.2 m, g 0.25 near -0.6 m",
        "tier": "T1-kin aged P30 dumps, post-hoc per-window plan edit, pre-roll held fixed: NOT a rollout; an upper bound for a head that is perfect at the window, with no effect of the head on the pre-roll.",
        "estimator": "paired episode-cluster bootstrap (statepart.boot_mean via bs_read.delta), 141 episodes, B 2000, rng 0, 95 % percentile, seeds pooled; answers the EPISODE question only (H-ESTIM-SEED-1)",
        "evidence_class": "MEASURED, ceil_bs.py (CPU), banked dumps; imports bs_read.py sha256 " + sha256_file(R.__file__),
        "imports_sha256": {"bs_read.py": sha256_file(R.__file__), "statepart.py": sha256_file(SP.__file__), "statepart2.py": sha256_file(S2.__file__)},
        "prereg_sha256": PREREG_SHA, "wall_s": round(time.time() - t0, 1)}
    json.dump(res, open(HERE + "/RESULT_CEIL_BS.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps({"name": name, "D_ceil": prim["D"], "ci": prim["ci95"], "per_seed": prim["per_seed_D"], "curve": {g: (c["D"], c["ci95"]) for g, c in curve.items()},
                      "controls": {k: v["pass"] for k, v in ctl.items()}, "share": res["share_of_T9r_excess_removed"]}, indent=1))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
