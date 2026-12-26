"""n2_read.py -- note ADD175_N2 (sha256 7503bca7...): ADD173's stage-2 read UNEDITED (train171 / train173 via encdist_read's path switch) on the 4 x 10 tokens
`../tokens/<arm>/DEP4_{MID,FAR}.f16`, arms MID-DEP-4x10 (40 tokens, POOL-MID, LIN_REF `POOL-MID|DEP-4x10` of RESULT_ADD170.json) and FAR-DEP-4x10 beside (LIN_REF
`EVAL-FAR|DEP-4x10` of RESULT_ADD169.json). Writes ONLY new paths: <run>/read4/<arm>/, <run>/preds4/, <run>/ref171_n2/, <run>/RESULT_ADD175_N2.json.

  python -I n2_read.py read     --arm E1_s0 --run RUN --work WORK --refs REFS --code DIR ...
  python -I n2_read.py assemble --run RUN --work WORK --refs REFS --code DIR ... --s2-result ... --sel-json ... --kf-diag ...
RESULT_ADD175.json and RESULT_ADD175_N1.json are read, never written (sha256 recorded in the result before and after).
"""
import argparse, hashlib, json, os, shutil, sys, time
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if _H not in sys.path:
    sys.path.insert(0, _H)
import numpy as np
import encdist_read as R

ARMS = ("E0", "E1_s0", "E1_s1", "E1_s2", "EP_s0")
E1S = ("E1_s0", "E1_s1", "E1_s2")
SEEDS = (0, 1)
MID4, FAR4 = "MID-DEP-4x10", "FAR-DEP-4x10"
NOTE = "PREREG_V8F_PROOF_ADD175_N2.md"
HALF = 0.5


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def setup4(work, refs, arm, run, code=(), out=None):
    """encdist_read.setup's path switch for the 4 x 10 files. ADD171 banked no 4 x 10 arm: its `beside` reference files are the 8 x 20 ARM jsons copied under the 4 x 10 names
    into <run>/ref171_n2 (a stand-in that train173 only prints beside; no verdict reads it)."""
    T, M = R.setup(work, refs, arm, code, out)
    T.ARMS = dict(T.ARMS)
    T.ARMS[MID4] = ("POOL-MID", f"../tokens/{arm}/DEP4_MID.f16", 40)
    T.ARMS[FAR4] = ("EVAL-FAR", f"../tokens/{arm}/DEP4_FAR.f16", 40)
    T.LIN_REF = dict(T.LIN_REF)
    T.LIN_REF[MID4] = (f"{refs}/RESULT_ADD170.json", "POOL-MID|DEP-4x10")
    T.LIN_REF[FAR4] = (f"{refs}/RESULT_ADD169.json", "EVAL-FAR|DEP-4x10")
    d = f"{run}/ref171_n2"; os.makedirs(d, exist_ok=True)
    for a8, a4 in (("MID-DEP-8x20", MID4), ("FAR-DEP-8x20", FAR4)):
        if not os.path.exists(f"{d}/ARM_{a4}.json"):
            shutil.copyfile(f"{refs}/add171/ARM_{a8}.json", f"{d}/ARM_{a4}.json")
    M.REF171 = d
    return T, M


def cmd_read(a):
    T, M = setup4(a.work, a.refs, a.arm, a.run, a.code, f"{a.run}/read4/{a.arm}")
    t0 = time.time()
    for arm in (FAR4, MID4):
        M.main(["--arm", arm])
    D = T.load_arm(MID4)
    P, pe = R.oof_predictions(T, D)
    os.makedirs(f"{a.run}/preds4", exist_ok=True)
    np.savez(f"{a.run}/preds4/{a.arm}.npz", P0=P[0], P1=P[1], PE=pe, y=D["y"], ci=D["ci"])
    f1 = R.f1_for_arm(T, M, D, None)
    np.savez(f"{a.run}/preds4/{a.arm}_f1.npz", **{f"{n}_{k}": f1[n][k] for n in f1 for k in ("_P", "_y")}, **{f"{n}_r2": np.array(f1[n]["r2"]) for n in f1})
    print(f"{a.arm} read4 done {time.time() - t0:.0f}s", flush=True)


def _load(run, arms):
    pr, f1 = {}, {}
    for arm in arms:
        z = np.load(f"{run}/preds4/{arm}.npz"); pr[arm] = {0: z["P0"], 1: z["P1"]}; y, ci = z["y"], z["ci"]
        g = np.load(f"{run}/preds4/{arm}_f1.npz")
        f1[arm] = {n: {"_P": g[f"{n}__P"], "_y": g[f"{n}__y"], "r2": float(g[f"{n}_r2"])} for n in ("ego_speed", "yaw_rate")}
    return pr, f1, y, ci


def reading(contr4, f1c, contr8):
    """The note's section 4 rule, at read seeds 0 and 1. A seed 'counts' when its E1-minus-E0 lower bound is above 0 at BOTH read seeds.
    N2-LOST: fewer than two counting seeds. N2-WEAKENS: >= 2 counting seeds and, for ALL counting seeds, the 4 x 10 contrast is below half of the same seed's 8 x 20 contrast at both
    read seeds (the 8 x 20 contrasts are RESULT_ADD175_N1.json's). Otherwise, with f1 forgetting on any E1 seed: N2-FORGETS (the note's table has no row for it: reported as read);
    else N2-SURVIVES."""
    counting = [a for a in E1S if a in contr4 and all(contr4[a][f"seed{s}"]["ci"][0] > 0 for s in SEEDS)]
    forgets = {a: bool(f1c.get(a, {}).get("FORGETS", False)) for a in E1S if a in f1c}
    half = {a: bool(all(contr4[a][f"seed{s}"]["delta"] < HALF * contr8[a][f"seed{s}"]["delta"] for s in SEEDS)) for a in counting}
    if len(counting) < 2:
        out = "N2-LOST"
    elif all(half.values()):
        out = "N2-WEAKENS"
    elif any(forgets.values()):
        out = "N2-FORGETS"
    else:
        out = "N2-SURVIVES"
    return {"note": NOTE, "reading": out, "counting_seeds_lb_gt0_both_read_seeds": counting, "below_half_of_8x20_at_both_read_seeds": half, "f1_forgets_per_E1_seed": forgets,
            "contrast_4x10": {a: {f"seed{s}": contr4[a][f"seed{s}"]["delta"] for s in SEEDS} for a in contr4},
            "contrast_8x20_N1": {a: {f"seed{s}": contr8[a][f"seed{s}"]["delta"] for s in SEEDS} for a in contr8 if a in E1S}}


def cmd_assemble(a):
    T, M = setup4(a.work, a.refs, "E0", a.run, a.code)
    A1 = T.A1
    r253, rN1 = f"{a.run}/RESULT_ADD175.json", f"{a.run}/RESULT_ADD175_N1.json"
    before = {"RESULT_ADD175.json": sha(r253), "RESULT_ADD175_N1.json": sha(rN1)}
    arms = [x for x in ARMS if os.path.exists(f"{a.run}/preds4/{x}.npz")]
    pr, f1s, y, ci = _load(a.run, arms)
    W = A1.boot_w(int(ci.max()) + 1)
    contr = R.contrast(M, y, ci, pr, W)
    f1c = R.f1_contrast(M, f1s, ci, W, arms)
    prev = json.load(open(r253)); n1 = json.load(open(rN1))
    pc = prev["controls"]
    i0f, i1f = f"{a.run}/tokens/E0/reencode4.json", f"{a.run}/tokens/E0/i1_4x10.json"
    i0 = json.load(open(i0f))["i0"] if os.path.exists(i0f) else None
    i1 = json.load(open(i1f)) if os.path.exists(i1f) else None
    route_ok = bool(i0 and i0["PASS"] and i1 and i1["PASS"])
    controls_ok = bool(pc["add173_build"]["kL2"] and pc["add173_build"]["kO2"] and pc["add173_build"]["kF_float32_choice"] and pc["add173_build"]["pull_kM2_kE2"] is not False
                       and pc["r1"] and pc["r2"] and pc["d1"])
    ctl = {"add173_build": pc["add173_build"], "r1": pc["r1"], "r2": pc["r2"], "d1": pc["d1"], "controls_source": "RESULT_ADD175.json (unchanged by this note)",
           "i0_4x10": None if i0 is None else i0["PASS"], "i1_4x10": None if i1 is None else i1["PASS"]}
    names, armj, far = {}, {}, {}
    for arm in arms:
        p = f"{a.run}/read4/{arm}/ARM173_{MID4}.json"
        if os.path.exists(p):
            armj[arm] = json.load(open(p)); names[arm] = R.arm_name(armj[arm], controls_ok, route_ok)
        p = f"{a.run}/read4/{arm}/ARM173_{FAR4}.json"
        if os.path.exists(p):
            far[arm] = R.arm_name(json.load(open(p)), controls_ok, route_ok)
    kx = armj["E0"]["add171_run_arm"]["kX"] if "E0" in armj else None
    ctl["E0_kX_linear_4x10_vs_ADD170"] = kx
    contr8 = n1["contrast_vs_E0"]
    res = {"card": "ADD175", "note": "ADD175_N2", "tier": "T0", "family": "LONGITUDINAL", "grid": "4x10",
           "names_MID_4x10": {k: f"B2F2-MID4x10-{k}-{n}" for k, n in names.items()}, "names_FAR_4x10_beside": {k: f"B2F2-FAR4x10-{k}-{n}" for k, n in far.items()},
           "contrast_vs_E0_4x10": contr, "f1_vs_E0_4x10": f1c, "controls": ctl,
           "read_cells_4x10": {k: armj[k]["add171_run_arm"]["cells"]["seed0"]["vs_ego_ridge"] | {"seed1": armj[k]["add171_run_arm"]["cells"]["seed1"]["vs_ego_ridge"]} for k in armj},
           "add171_beside_note": "ADD171 banked no 4 x 10 arm; the `beside` values in the ARM173 jsons compare with ADD171's 8 x 20 cells",
           "N2": reading(contr, f1c, contr8) if route_ok and all(x in contr for x in E1S) else {"note": NOTE, "reading": "N2-ROUTE" if not route_ok else "N2-INCOMPLETE"}}
    after = {"RESULT_ADD175.json": sha(r253), "RESULT_ADD175_N1.json": sha(rN1)}
    res["earlier_results_sha256"] = {"before": before, "after": after, "byte_identical": before == after}
    json.dump(res, open(f"{a.run}/RESULT_ADD175_N2.json", "w"), indent=1)
    print(json.dumps({"names": res["names_MID_4x10"], "N2": res["N2"]["reading"], "byte_identical": before == after}, indent=1))
    return 0 if before == after else 9


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("read", "assemble"))
    ap.add_argument("--arm"); ap.add_argument("--run", required=True); ap.add_argument("--work"); ap.add_argument("--refs")
    ap.add_argument("--code", nargs="*", default=[])
    ap.add_argument("--s2-result", dest="s2_result"); ap.add_argument("--sel-json", dest="sel_json"); ap.add_argument("--kf-diag", dest="kf_diag")
    a = ap.parse_args(argv)
    return cmd_read(a) if a.cmd == "read" else cmd_assemble(a)


if __name__ == "__main__":
    sys.exit(main())
