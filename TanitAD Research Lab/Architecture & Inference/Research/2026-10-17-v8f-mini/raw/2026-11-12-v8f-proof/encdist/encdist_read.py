"""encdist_read.py -- card ADD175 sections 4, 5 (f1) and 6/7: ADD173's stage-2 read per arm, the paired arm contrast, the forgetting guard f1, names and the verdict.

The read itself is wua/add173/train173.py + train171.py (sha 4caec513), imported UNEDITED; this file re-points ONLY paths (the box-2 pattern of s2_box2.py): T.SRC = the work
dir holding ROWS2_{MID,FAR}.npz and LAB2_{MID,FAR}.npz (built by encdist_rows.py = s2_box2.build()), and the arm's tokens are `../tokens/<arm>/DEP2_<bin>.f16` relative to it.

  python -I encdist_read.py read     --arm E1_s0 --run RUN_DIR --work WORK --refs REFS [--code DIR ...]   -> RUN/read/<arm>/ARM173_*.json, RUN/preds/<arm>.npz (OOF reads + f1 ridges)
  python -I encdist_read.py assemble --run RUN_DIR --s2-result RESULT_ADD173_S2.json                     -> RUN/RESULT_ADD175.json (names, contrasts, controls, verdict)
RUN_DIR layout: tokens/<arm>/{DEP2_MID.f16, DEP2_FAR.f16, reencode.json}; controls/{i1.json, selfcheck_r1r2.json, TRAIN_CLIPS.json}. Arms: E0, E1_s0, E1_s1, EP_s0.
"""
import argparse, json, os, sys, time
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if _H not in sys.path:
    sys.path.insert(0, _H)
import numpy as np

ARMS = ("E0", "E1_s0", "E1_s1", "EP_s0")
SEEDS = (0, 1)
F1_BAR = -0.05
KX_E0_TOL = 0.01
EGO_V_IDX, EGO_YR_IDX = 10, 32          # egoh = [v(t-10..t), a(t-10..t), yaw_rate(t-10..t)]


def setup(work, refs, arm, code=(), out=None):
    """Re-point ADD173's tools at this arm's tokens (a path switch only). Returns (T, M)."""
    for p in list(code)[::-1]:
        if p not in sys.path:
            sys.path.insert(0, p)
    import train171 as T  # noqa: E402  (unedited)
    import train173 as M  # noqa: E402  (unedited)
    assert M.T is T
    T.SRC = work
    T.ROWSF = dict(T.ROWSF); T.ROWSF["POOL-MID"] = "ROWS2_MID.npz"; T.ROWSF["EVAL-FAR"] = "ROWS2_FAR.npz"
    T.LAB = {"POOL-MID": f"{work}/LAB2_MID.npz", "EVAL-FAR": f"{work}/LAB2_FAR.npz"}
    T.ARMS = dict(T.ARMS)
    T.ARMS["MID-DEP-8x20"] = ("POOL-MID", f"../tokens/{arm}/DEP2_MID.f16", 160)
    T.ARMS["FAR-DEP-8x20"] = ("EVAL-FAR", f"../tokens/{arm}/DEP2_FAR.f16", 160)
    T.B164 = f"{refs}/add164"
    T.LIN_REF = dict(T.LIN_REF)
    T.LIN_REF["MID-DEP-8x20"] = (f"{refs}/RESULT_ADD170.json", "POOL-MID|DEP-8x20")
    T.LIN_REF["FAR-DEP-8x20"] = (f"{refs}/RESULT_ADD169.json", "EVAL-FAR|DEP-8x20")
    M.REF171 = f"{refs}/add171"
    if out:
        M.OUT173 = out; os.makedirs(out, exist_ok=True)
    return T, M


# ------------------------------------------------------------------------------------------------ predictions, contrast, f1
def oof_predictions(T, D, seeds=SEEDS):
    """The token read's out-of-fold predictions per read seed (ADD171's recipe: EGO ridge + HistGradientBoosting on token features), and the EGO ridge's."""
    A1 = T.A1
    X, EG, y, ci, fo = D["X"], D["EG"], D["y"], D["ci"], D["fo"]
    P = {}
    for sd in seeds:
        FF = T.token_feats(X, fo, sd)
        P[sd], _ = T.oof_read(FF, EG, y, ci, fo, sd, True)
        del FF
    return P, A1.oof_ridge(EG, y, ci, fo)


def r2_diff(M, y, p_a, p_b, ci, W):
    """paired clip bootstrap of R2(p_a) - R2(p_b): the SAME resamples W for both (train173.r2_boot)."""
    (fa, ba), (fb, bb) = M.r2_boot(y, [p_a, p_b], ci, W)
    d = ba - bb
    return {"delta": float(fa - fb), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "r2_a": float(fa), "r2_b": float(fb)}


def contrast(M, y, ci, preds, W, ref="E0"):
    """card section 4: per arm != ref and per read seed, the read's out-of-fold R2 minus E0's on the same rows. preds[arm][seed] -> OOF predictions."""
    out = {}
    for arm in preds:
        if arm == ref:
            continue
        out[arm] = {f"seed{sd}": r2_diff(M, y, preds[arm][sd], preds[ref][sd], ci, W) for sd in SEEDS}
    return out


def f1_ridge(T, X, EG, ci, fo, target, seed=0):
    """Out-of-fold ridge of an ego quantity on the PCA-64 pooled token features (the read's own features), 5 clip-disjoint folds -> (OOF prediction, R2)."""
    from sklearn.linear_model import RidgeCV
    FF = T.token_feats(X, fo, seed)
    P = np.full(len(target), np.nan)
    for f in range(5):
        tr, te = fo != f, fo == f
        mu, sd = FF[f][tr].mean(0), FF[f][tr].std(0) + 1e-6
        m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit((FF[f][tr] - mu) / sd, target[tr])
        P[te] = m.predict((FF[f][te] - mu) / sd)
    return P, float(1 - ((target - P) ** 2).sum() / ((target - target.mean()) ** 2).sum())


def f1_for_arm(T, M, D, W):
    EG, ci, fo, X = D["EG"], D["ci"], D["fo"], D["X"]
    out = {}
    for name, idx in (("ego_speed", EGO_V_IDX), ("yaw_rate", EGO_YR_IDX)):
        P, r2 = f1_ridge(T, X, EG, ci, fo, EG[:, idx].astype(np.float64))
        out[name] = {"r2": r2, "_P": P, "_y": EG[:, idx].astype(np.float64)}
    return out


def f1_contrast(M, f1s, ci, W, arms):
    res = {}
    for arm in arms:
        if arm == "E0":
            continue
        res[arm] = {}
        for name in ("ego_speed", "yaw_rate"):
            d = r2_diff(M, f1s["E0"][name]["_y"], f1s[arm][name]["_P"], f1s["E0"][name]["_P"], ci, W)
            d["FORGETS"] = bool(d["delta"] < F1_BAR)
            res[arm][name] = d
        res[arm]["FORGETS"] = bool(any(res[arm][n]["FORGETS"] for n in ("ego_speed", "yaw_rate")))
    return res


# ------------------------------------------------------------------------------------------------ names (ADD173 section 4/6 rule, unchanged) and the verdict
def arm_name(arm_json, glob_ok, route_ok=True):
    """ADD173's stage-2 name rule on one arm's ARM173 json: WITHHELD when a global control fails (ROUTE when i0 / i1 fail), INSTRUMENT-LIMITED when planted-B or sanity-B
    fails, else the read's own ENCODED / PARTIAL / NOT. c1, shuffled, null-B and the share check are the per-arm controls."""
    b, s6 = arm_json["add171_run_arm"], arm_json["section6"]
    if not route_ok:
        return "ROUTE"
    arm_ok = bool(b["c1"]["PASS"] and b["shuffled"]["PASS"] and s6["null_B"]["PASS"] and s6["share_check"]["PASS"])
    if not glob_ok or not arm_ok:
        return "WITHHELD"
    if not (s6["planted_B"]["PASS"] and s6["sanity_B"]["PASS"]):
        return "INSTRUMENT-LIMITED"
    return b["computed_name"]


def verdict(names, contr, f1, controls_ok, route_ok, e0_repro_ok=True):
    """Card sections 6 and 7. names: {arm: ENCODED|PARTIAL|NOT|...} for the MID bin; contr: contrast() output; f1: f1_contrast() output; controls_ok: r1, r2, d1 and the
    ADD173 build controls hold. Returns {outcome, clauses}."""
    cl = {"route_ok(i0,i1)": route_ok, "e0_reproduces_add173": e0_repro_ok, "controls_ok(r1,r2,d1,add173)": controls_ok}
    if not route_ok or not e0_repro_ok:
        return {"outcome": "ROUTE", "clauses": cl}
    c1 = {s: names.get(f"E1_{s}") for s in ("s0", "s1")}
    cl["c1_name_per_seed"] = c1
    cl["c2_E1_minus_E0_lb_gt0"] = {a: all(contr[a][f"seed{sd}"]["ci"][0] > 0 for sd in SEEDS) for a in ("E1_s0", "E1_s1")}
    ep = contr.get("EP_s0")
    e1p = contr["E1_s0"]
    cl["c3_EP_below_E1"] = bool(ep is not None and all(ep[f"seed{sd}"]["ci"][1] < e1p[f"seed{sd}"]["delta"] for sd in SEEDS) and names.get("EP_s0") != "ENCODED")
    cl["EP_about_E0"] = bool(ep is not None and all(ep[f"seed{sd}"]["ci"][0] <= 0 <= ep[f"seed{sd}"]["ci"][1] for sd in SEEDS))
    forgets = bool(any(f1.get(a, {}).get("FORGETS") for a in ("E1_s0", "E1_s1")))
    cl["f1_forgets"] = forgets
    all_name = lambda n: all(c1[s] == n for s in c1)
    c2 = all(cl["c2_E1_minus_E0_lb_gt0"].values())
    if controls_ok and all_name("ENCODED") and c2 and cl["c3_EP_below_E1"]:
        return {"outcome": "ENCODER-LEARNS-DISTANCE-FORGETS" if forgets else "ENCODER-LEARNS-DISTANCE", "clauses": cl}
    if controls_ok and all(c1[s] in ("ENCODED", "PARTIAL") for s in c1) and c2 and cl["c3_EP_below_E1"]:
        return {"outcome": "PARTIAL", "clauses": cl}
    if names.get("EP_s0") == "ENCODED" or (ep is not None and all(ep[f"seed{sd}"]["ci"][0] > 0 for sd in SEEDS)):
        return {"outcome": "EP-LIFTS", "clauses": cl}
    if controls_ok and all_name("NOT") and cl["EP_about_E0"]:
        return {"outcome": "NOT", "clauses": cl}
    return {"outcome": "UNDECIDED", "clauses": cl}


# ------------------------------------------------------------------------------------------------ commands
def cmd_read(a):
    T, M = setup(a.work, a.refs, a.arm, a.code, f"{a.run}/read/{a.arm}")
    t0 = time.time()
    for arm in ("FAR-DEP-8x20", "MID-DEP-8x20"):
        M.main(["--arm", arm])
    D = T.load_arm("MID-DEP-8x20")
    P, pe = oof_predictions(T, D)
    os.makedirs(f"{a.run}/preds", exist_ok=True)
    np.savez(f"{a.run}/preds/{a.arm}.npz", P0=P[0], P1=P[1], PE=pe, y=D["y"], ci=D["ci"])
    f1 = f1_for_arm(T, M, D, None)
    np.savez(f"{a.run}/preds/{a.arm}_f1.npz", **{f"{n}_{k}": f1[n][k] for n in f1 for k in ("_P", "_y")}, **{f"{n}_r2": np.array(f1[n]["r2"]) for n in f1})
    print(f"{a.arm} read done {time.time() - t0:.0f}s", flush=True)


def _load_preds(run, arms):
    pr, f1 = {}, {}
    for arm in arms:
        z = np.load(f"{run}/preds/{arm}.npz"); pr[arm] = {0: z["P0"], 1: z["P1"]}; y, ci = z["y"], z["ci"]
        g = np.load(f"{run}/preds/{arm}_f1.npz")
        f1[arm] = {n: {"_P": g[f"{n}__P"], "_y": g[f"{n}__y"], "r2": float(g[f"{n}_r2"])} for n in ("ego_speed", "yaw_rate")}
    return pr, f1, y, ci


def cmd_assemble(a):
    sys.path.insert(0, f"{_H}")
    T, M = setup(a.work, a.refs, "E0", a.code)
    A1 = T.A1
    arms = [x for x in ARMS if os.path.exists(f"{a.run}/preds/{x}.npz")]
    pr, f1s, y, ci = _load_preds(a.run, arms)
    W = A1.boot_w(int(ci.max()) + 1)
    contr = contrast(M, y, ci, pr, W)
    f1c = f1_contrast(M, f1s, ci, W, arms)
    ctl = {}
    sel = json.load(open(a.sel_json)); kfd = json.load(open(a.kf_diag)) if a.kf_diag else None
    kF = bool(kfd["max_abs_diff_after_float32_roundtrip_m"] <= 1e-6) if kfd else sel["kF"]["PASS"]
    pull = json.load(open(f"{a.run}/PULL2.json")) if os.path.exists(f"{a.run}/PULL2.json") else None
    build_ok = bool(sel["kL2"]["PASS"] and sel["kO2"]["PASS"] and kF and (pull is None or (pull["PASS"] and pull["kE2"]["PASS"])))
    ctl["add173_build"] = {"kL2": sel["kL2"]["PASS"], "kO2": sel["kO2"]["PASS"], "kF_float32_choice": kF, "pull_kM2_kE2": None if pull is None else bool(pull["PASS"] and pull["kE2"]["PASS"])}
    c_dir = f"{a.run}/controls"
    rd = lambda n: json.load(open(f"{c_dir}/{n}")) if os.path.exists(f"{c_dir}/{n}") else None
    i1, sc, tc = rd("i1.json"), rd("selfcheck_r1r2.json"), rd("TRAIN_CLIPS.json")
    e0re = json.load(open(f"{a.run}/tokens/E0/reencode.json")) if os.path.exists(f"{a.run}/tokens/E0/reencode.json") else None
    i0 = e0re.get("i0") if e0re else None
    route_ok = bool(i0 and i0["PASS"] and i1 and i1["PASS"])
    ctl["i0"] = None if i0 is None else i0["PASS"]; ctl["i1"] = None if i1 is None else i1["PASS"]
    ctl["r1"] = None if sc is None else sc["r1"]["PASS"]; ctl["r2"] = None if sc is None else sc["r2"]["PASS"]; ctl["d1"] = None if tc is None else tc["d1"]["PASS"]
    controls_ok = bool(build_ok and ctl["r1"] and ctl["r2"] and ctl["d1"])
    names, armj = {}, {}
    for arm in arms:
        p = f"{a.run}/read/{arm}/ARM173_MID-DEP-8x20.json"
        if os.path.exists(p):
            armj[arm] = json.load(open(p)); names[arm] = arm_name(armj[arm], controls_ok, route_ok)
    far = {}
    for arm in arms:
        p = f"{a.run}/read/{arm}/ARM173_FAR-DEP-8x20.json"
        if os.path.exists(p):
            far[arm] = arm_name(json.load(open(p)), controls_ok, route_ok)
    # i0 part 2: E0's read reproduces ADD173 stage 2's MID cell (seed 0) within 0.01
    ref = json.load(open(a.s2_result))["arms"]["MID-DEP-8x20"]["cells"]["seed0"]["delta"]
    e0d = armj["E0"]["add171_run_arm"]["cells"]["seed0"]["vs_ego_ridge"]["delta"] if "E0" in armj else None
    e0_ok = bool(e0d is not None and abs(e0d - ref) <= KX_E0_TOL)
    ctl["i0_read_reproduction"] = {"ref_seed0": ref, "E0_seed0": e0d, "tol": KX_E0_TOL, "PASS": e0_ok}
    v = verdict(names, contr, f1c, controls_ok, route_ok, e0_ok)
    res = {"card": "ADD175", "tier": "T0", "family": "LONGITUDINAL", "names_MID": {k: f"B2F2-MID-{k}-{n}" for k, n in names.items()},
           "names_FAR_beside": {k: f"B2F2-FAR-{k}-{n}" for k, n in far.items()}, "contrast_vs_E0": contr, "f1_vs_E0": f1c,
           "controls": ctl, "verdict": v, "read_cells": {k: armj[k]["add171_run_arm"]["cells"]["seed0"]["vs_ego_ridge"] | {"seed1": armj[k]["add171_run_arm"]["cells"]["seed1"]["vs_ego_ridge"]} for k in armj}}
    json.dump(res, open(f"{a.run}/RESULT_ADD175.json", "w"), indent=1)
    print(json.dumps({"names": res["names_MID"], "verdict": v["outcome"]}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("read", "assemble"))
    ap.add_argument("--arm"); ap.add_argument("--run", required=True); ap.add_argument("--work"); ap.add_argument("--refs")
    ap.add_argument("--code", nargs="*", default=[])
    ap.add_argument("--s2-result", dest="s2_result"); ap.add_argument("--sel-json", dest="sel_json", default="F:/TanitAD-scratch/v8proof/encdist/ref/S2_SEL.json")
    ap.add_argument("--kf-diag", dest="kf_diag", default="F:/TanitAD-scratch/v8proof/wua/add173/s2/out/KF_DIAG.json")
    a = ap.parse_args(argv)
    if a.cmd == "read":
        return cmd_read(a)
    if a.cmd == "assemble":
        return cmd_assemble(a)


if __name__ == "__main__":
    sys.exit(main())
