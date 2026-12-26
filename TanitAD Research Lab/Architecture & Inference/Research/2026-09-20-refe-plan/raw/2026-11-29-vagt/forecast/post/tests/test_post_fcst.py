#!/usr/bin/env python3
"""test_post_fcst.py -- SYNTHETIC-fixture tests of the forecast post-training driver's python pieces (stage_inputs, mk_fspec, calib_f, read_f, final_f).  Plain asserts, no pytest, CPU, numpy.
The parents' readers (joint_read, calib_d7, vagt_check_run) run UNCHANGED; only the data is synthetic (the joint tests' own writers are reused).
Every control that can FAIL has a deliberate-regression arm below that must make it FAIL (marked REGRESSION).
usage: test_post_fcst.py [--scratch DIR]   (run: cgate-wrapped, driverl-eval python, -I)"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
POST = HERE.parent
sys.path.insert(0, str(POST))
sys.path.insert(0, "E:/Projects/TanitAD-artifacts/vagt/joint")
import fpost_lib as L  # noqa: E402
import stage_inputs as SI  # noqa: E402
import mk_fspec as MS  # noqa: E402
import calib_f as CF  # noqa: E402
import read_f as RF  # noqa: E402
import final_f as FF  # noqa: E402
import joint_read as J  # noqa: E402
import calib_d7 as CD  # noqa: E402
from test_adapters import make_c1, write_vt  # noqa: E402
from test_d7_final import reporter_for, write_csv, FakeP  # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (("  " + str(detail)) if detail != "" else ""), flush=True)
    return bool(cond)


def refuses(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except SystemExit as e:
        return str(e)
    return None


def write_bits(dirp, tokens, arm_ok, spec_arms, shards=1, extra_spec=None):
    """a bits dir in vagt_check_run.run_bits' format.  arm_ok = {arm: bool [n,64]} -> nc = ok, ttc = 1."""
    dirp = Path(dirp)
    shutil.rmtree(dirp, ignore_errors=True)
    dirp.mkdir(parents=True)
    spec = {"set": "x", "arms": spec_arms, "card_sha256": "x", **(extra_spec or {})}
    (dirp / "SPEC.json").write_text(json.dumps(spec, sort_keys=True, indent=1))
    ix = np.arange(len(tokens))
    for s in range(shards):
        sel = ix[s::shards]
        R = {"token": np.array([tokens[i] for i in sel])}
        for a in spec_arms:
            ok = arm_ok[a["name"]][sel]
            R["nc__" + a["name"]] = ok.astype(np.float64)
            R["ttc__" + a["name"]] = np.ones_like(ok, dtype=np.float64)
            R["na__" + a["name"]] = np.zeros(len(sel), int)
        np.savez(dirp / f"bits_{s}of{shards}_part0000.npz", **R)
        (dirp / f"DONE_{s}of{shards}").write_text("n\n")


def harm(name, tau, extra=None):
    a = {"name": name, "src": "head", "head": "x.npz", "tau": tau, "mode": "fut", "mapfree": True}
    a.update(extra or {})
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=str(HERE / "_scratch"))
    a = ap.parse_args()
    sc = Path(a.scratch)
    shutil.rmtree(sc, ignore_errors=True)
    sc.mkdir(parents=True)

    # ============================================================================================ stage_inputs
    fr, fo = sc / "fcst_run", sc / "frun"
    argvd = sc / "argv"
    argvd.mkdir()
    for a_, b_, _ in L.ARMS:
        (fr / "markers").mkdir(parents=True, exist_ok=True)
        (fr / "markers" / f"TRAIN_{a_}.DONE").write_text("x")
        (fr / "markers" / f"ZG_{a_}.DONE").write_text("x")
        (fr / f"train_{a_}").mkdir()
        (fr / f"train_{a_}" / "vagt_head.pt").write_bytes(b"head-" + a_.encode())
        (fr / f"train_{a_}" / "done.json").write_text(json.dumps({"vagt_head_sha256": L.sha256_file(fr / f"train_{a_}" / "vagt_head.pt"), "trunk_unchanged": True}))
        (argvd / f"{a_}.json").write_text(json.dumps({"argv": ["--vagt-hist-mode", "true"]}))
    r = SI.stage(fr, fo, argvd)
    check("stage: heads, done.json, argv copied into the runner's f0/f1/frep layout", all((fo / "train" / f"train_{b}" / "vagt_head.pt").is_file() and (fo / "inputs" / "argv" / f"{b}.json").is_file() and (fo / "markers" / f"ZG_{b}.DONE").is_file() for b in ("f0", "f1", "frep")), r)
    check("stage: idempotent (second run ok, nothing overwritten)", SI.stage(fr, fo, argvd) == r)
    check("stage: nothing written under the chain's run dir (no f0/ZG_f0 there)", not (fr / "markers" / "ZG_f0.DONE").exists() and not (fr / "train_f0").exists())
    (fr / f"train_s1" / "vagt_head.pt").write_bytes(b"TAMPERED")                                                    # REGRESSION: head sha != done.json
    check("REGRESSION stage: a head whose sha256 != done.json is refused", refuses(SI.stage, fr, sc / "frun2", argvd) is not None)
    (fr / f"train_s1" / "vagt_head.pt").write_bytes(b"head-s1")
    (fr / "markers" / "ZG_rep.DONE").unlink()
    check("REGRESSION stage: a missing ZG marker is refused (zero-grad gate not passed)", "ZG_rep" in (refuses(SI.stage, fr, sc / "frun3", argvd) or ""))
    (fr / "markers" / "ZG_rep.DONE").write_text("x")
    (fo / "train" / "train_f0" / "vagt_head.pt").write_bytes(b"other")
    check("stage: a differing staged copy is never overwritten", refuses(SI.stage, fr, fo, argvd) is not None)
    cj = sc / "calib.json"
    cj.write_text(json.dumps({"tau_star_0": 0.3, "hc40_status": "TARGET", "navtest_allowed": True}))
    check("tau0: writes TAU0.txt", SI.tau0(cj, sc / "TAU0.txt") == 0.3 and (sc / "TAU0.txt").read_text().strip() == "0.3")
    cj.write_text(json.dumps({"tau_star_0": None, "hc40_status": "CAL-NULL (x)", "navtest_allowed": False}))
    check("REGRESSION tau0: a CAL-NULL VAGT calibration is refused", refuses(SI.tau0, cj, sc / "TAU0b.txt") is not None)
    vr, vc = sc / "vread.json", sc / "vtcal.json"
    vr.write_text(json.dumps({"outcome": {"outcome": "9 ADOPT-CANDIDATE"}}))
    vc.write_text(json.dumps({"heads": {"HT_s0": {"m_star": 0.1}}}))
    check("parents: ok parents -> no blocker", SI.parents(vr, vc) == [])
    vr.write_text(json.dumps({"outcome": {"outcome": "1 INVALID"}}))
    check("REGRESSION parents: VAGT INVALID blocks", len(SI.parents(vr, vc)) == 1)
    vr.write_text(json.dumps({"outcome": {"outcome": "3 CAL-NULL"}}))
    vc.write_text(json.dumps({"heads": {"HT_s0": {"m_star": None, "cal_null": True}}}))
    check("REGRESSION parents: VAGT CAL-NULL and VT CAL-NULL both block", len(SI.parents(vr, vc)) == 2)

    # ============================================================================================ mk_fspec
    g = MS.grid_spec("D")
    names = [x["name"] for x in g["arms"]]
    check("grid spec: 3 heads x 10 taus, committed grid, MF-T, fut mode", len(names) == 30 and names[0] == "HF-s0@0.05" and names[-1] == "HF-REP@0.90" and all(x["mapfree"] is True and x["mode"] == "fut" and x["src"] == "head" for x in g["arms"]))
    t = {"tau_star_F0": 0.3, "tau_star_F1": 0.2, "tau_star_FR": None}
    h = MS.hc40_spec("FIN", t, 0.4, "RAW")
    hn = [x["name"] for x in h["arms"]]
    check("hc40 spec: VA-F, VA-F-r, VA-F-SHIST at F taus, VA-TRK3 at tau*_0 (raw dump), CAL-NULL head's arm absent", hn == ["VA-F", "VA-F-r", "VA-F-SHIST", "VA-TRK3"] and h["arms"][3]["tau"] == 0.4 and h["arms"][3]["head"] == "RAW/hc40__trk3.npz" and h["arms"][2]["head"].endswith("f0s__fin.npz"))
    check("REGRESSION mk_fspec: no tau*_F0 -> hc40 / navtest specs refused", refuses(MS.hc40_spec, "F", {"tau_star_F0": None}, 0.4) is not None and refuses(MS.navtest_spec, "F", {"tau_star_F0": None}, "c", "s", "s") is not None)
    n = MS.navtest_spec("FIN", t, "VC.json", "vsha", "fsha")
    check("navtest spec: calib = the VAGT registered calib, calib_f_sha256 recorded, no VA-F-REP when FR is None", [x["name"] for x in n["arms"]] == ["VA-F", "VA-F-r"] and n["calib_f_sha256"] == "fsha" and n["calib_sha256"] == "vsha")

    # ============================================================================================ calib_f.taus
    rng = np.random.default_rng(7)
    c1 = make_c1(N=240, nlogs=12, seed=3)
    N = c1.N
    ready_toks = c1.tokens[:160]
    ready_pairs = [(c1.logs[i], c1.tokens[i]) for i in range(160)]
    # parent bits (all tokens): label-side arms
    gt0map = rng.random((N, 64)) > 0.1
    va_gt0 = (c1.T["nc"] > 0) & (c1.T["ttc"] > 0) | (rng.random((N, 64)) > 0.9)
    pbits = {"GT0-map": gt0map, "VA-GT0": va_gt0}
    for nm in ("A0-HC40",):
        pbits[nm] = rng.random((N, 64)) > 0.4
    pbits["HA-s0@0.30"] = rng.random((N, 64)) > 0.4
    pspec = [harm("GT0-map", None, {"src": "gt0", "mapfree": False}), harm("VA-GT0", None, {"src": "gt0"}), harm("A0-HC40", None, {"src": "gt0"}), harm("HA-s0@0.30", 0.3)]
    for x in pspec:
        if x["tau"] is None:
            x.pop("tau")
    write_bits(sc / "parent_bits", c1.tokens, pbits, pspec)
    # forecast grid bits on the READY tokens: veto strength v, flagged iff v > tau (monotone), per head
    gb, garms = {}, []
    for card, seedoff in (("HF-s0", 0), ("HF-s1", 1), ("HF-REP", 2)):
        v = np.random.default_rng(100 + seedoff).random((160, 64)) ** (1 + seedoff)
        for tau in L.GRID:
            gb[f"{card}@{tau:.2f}"] = ~(v > tau)
            garms.append(harm(f"{card}@{tau:.2f}", tau))
    write_bits(sc / "grid_bits", ready_toks, gb, garms)
    full_for_taus = c1
    tj = sc / "TAUS.json"
    tr = CF.run_taus(sc / "grid_bits", sc / "parent_bits", tj, ready_pairs=ready_pairs, subset_ok=True, c1_full=full_for_taus)
    # independent recomputation of the counts with the SAME rule on the SAME restricted masks
    import vagt_check_run as V
    sub = c1.subset(ready_toks)
    vis, passing, fail = V.label_masks(sub, (gt0map[:160], np.ones((160, 64))))
    # (the parent TTC bits are all-ones in this fixture, so survive(GT0-map) = gt0map)
    floor = int((~((va_gt0[:160])) & passing).sum())
    exp = {}
    for card, key in (("HF-s0", "F0"), ("HF-s1", "F1"), ("HF-REP", "FR")):
        cur = []
        for tau in L.GRID:
            s = gb[f"{card}@{tau:.2f}"]
            cur.append((int((s & vis).sum()), int((~s & passing).sum())))
        e = V.tau_rule(L.GRID, [c[0] for c in cur], int(vis.sum()), [c[1] for c in cur], int(passing.sum()), floor)
        exp[key] = e["tau"]
    check("taus: tau*_F0/F1/FR equal an independent application of VAGT's tau rule on the READY tokens", all(tr["tau_star_" + k] == exp[k] for k in exp), (exp, {k: tr["tau_star_" + k] for k in exp}))
    check("taus: population is the ready tokens (n = 160), CTRL-MONO (ii) PASS for every head", tr["tokens"] == 160 and all(h_["CTRL-MONO-ii"]["PASS"] for h_ in tr["heads"].values()))
    bad = {k: v.copy() for k, v in gb.items()}
    bad["HF-s0@0.90"] = ~bad["HF-s0@0.90"]                                                                       # REGRESSION: break monotonicity
    write_bits(sc / "grid_bad", ready_toks, bad, garms)
    tr_bad = CF.run_taus(sc / "grid_bad", sc / "parent_bits", sc / "TAUS_bad.json", ready_pairs=ready_pairs, subset_ok=True, c1_full=full_for_taus)
    check("REGRESSION taus: a non-monotone head makes CTRL-MONO (ii) FAIL", tr_bad["heads"]["F0"]["CTRL-MONO-ii"]["PASS"] is False)
    write_bits(sc / "grid_all", c1.tokens, {k: np.concatenate([v, np.ones((N - 160, 64), bool)]) for k, v in gb.items()}, garms)
    check("REGRESSION taus: bits that do not cover exactly the ready tokens are refused", refuses(CF.run_taus, sc / "grid_all", sc / "parent_bits", sc / "x.json", ready_pairs=ready_pairs, c1_full=full_for_taus) is not None)
    check("taus: a ready list that does not match the grid bits is refused", refuses(CF.run_taus, sc / "grid_bits", sc / "parent_bits", sc / "x.json", ready_pairs=ready_pairs[:10], c1_full=full_for_taus) is not None)

    # ============================================================================================ calib_f.build
    vtp, vtcal, vacal = sc / "vt_hc40.npz", sc / "vt_cal.json", sc / "va_calib.json"
    write_vt(vtp, c1, np.random.default_rng(5))
    vtcal.write_text(json.dumps({"heads": {"HT_s0": {"m_star": 0.0}, "HT_s1": {"m_star": 0.0}}}))
    vacal.write_text(json.dumps({"tau_star_0": 0.3, "hc40_status": "TARGET", "navtest_allowed": True}))
    pc = sc / "parent_controls.json"
    pc.write_text(json.dumps({"ALL_PASS": True}))
    informed = (c1.T["nc"] > 0) & (c1.T["ttc"] > 0)                                                                # perfect veto: a large positive gain
    shist_rand = np.random.default_rng(9).random((N, 64)) > 0.5
    fin_ok = {"VA-F": informed, "VA-F-r": informed, "VA-F-REP": informed & (np.random.default_rng(10).random((N, 64)) > 0.1), "VA-F-SHIST": shist_rand, "VA-TRK3": informed & (np.random.default_rng(11).random((N, 64)) > 0.3)}
    taus3 = {"tau_star_F0": 0.3, "tau_star_F1": 0.2, "tau_star_FR": 0.4, "heads": {"F0": {"status": "TARGET", "CTRL-MONO-ii": {"PASS": True}}, "F1": {"status": "TARGET", "CTRL-MONO-ii": {"PASS": True}}, "FR": {"status": "TARGET", "CTRL-MONO-ii": {"PASS": True}}}}
    (sc / "TAUS3.json").write_text(json.dumps(taus3))
    farms = [harm("VA-F", 0.3), harm("VA-F-r", 0.2), harm("VA-F-REP", 0.4), harm("VA-F-SHIST", 0.3), harm("VA-TRK3", 0.3)]
    write_bits(sc / "fin_bits", c1.tokens, fin_ok, farms)
    vel = {"VA-F": 1.0, "VA-F-SHIST": 2.0}
    qfn = lambda fin_dir, tau_by_arm, rp, pd, tp: {k: {"forecast_ade_mean": {"cv_head": vel.get(k, 1.5), "head": 1.0}} for k in tau_by_arm}  # noqa: E731
    kw = dict(fin_dir="FIN", parent_dump_s0="p", trk3_path="t", parent_controls=pc, ready_pairs=ready_pairs, c1=c1, quality_fn=qfn, subset_ok=True)
    rec = CF.build(sc / "TAUS3.json", sc / "fin_bits", sc / "parent_bits", vtcal, vtp, vacal, sc / "use" / "CALIB_F.json", **kw)
    check("build: status OK, navtest allowed, R*_JF named, sha256 + sidecar written", rec["status"] == "OK" and rec["navtest_allowed"] is True and rec["R_star_JF"] in ("agg32", "prog") and rec["_sha256"] == L.sha256_file(sc / "use" / "CALIB_F.json") and (sc / "use" / "CALIB_F.sha256").read_text().split()[0] == rec["_sha256"], rec["status"])
    # independent: R* by the unchanged calib_d7 core on the same bits
    vt = J.load_vt_dump(vtp, c1, allow_subset=True, allow_extra=True)
    dk0 = np.empty((N, 64))
    dk0[vt["index"]] = vt["dk"]["s0"]
    ind = CD.calibrate_d7(c1, J.vt_ok_from_dk(dk0, 0.0), informed, g1=True)
    check("build: R*_JF and the HC40 joint gains equal calib_d7.calibrate_d7 (unchanged core) on the same bits", rec["R_star_JF"] == ind["R_star_J"] and rec["guard"]["gain_x100"] == ind["gain_x100"], (rec["R_star_JF"], ind["R_star_J"]))
    check("build: every sec-5 arm has a gain on the ready tokens + C1 ship PDMS + an OOS-stratum block", {"VA-F", "VA-F-r", "VA-F-REP", "VA-F-SHIST", "VA-TRK3", "VA", "A0-HC40", "VA-GT0"} <= set(rec["gains_on_ready_x100"]) and all("c1_ship_pdms_x100" in v and "oos_stratum_descriptive" in v for v in rec["gains_on_ready_x100"].values()))
    check("build: population n = 240 all / 160 ready / 80 fallback", rec["population"] == {"all": 240, "ready": 160, "fallback_missing_history": 80})
    ch = rec["controls"]["CTRL-HIST-SHUF"]
    check("CTRL-HIST-SHUF PASS when SHIST gain < 0.5 x VA-F's and its velocity error is higher", ch["pass"] is True and ch["gain_clause"] and ch["vel_clause"], ch)
    check("build: paired VA-F - VA-F-REP reported (sec 11 input)", "paired_VAF_minus_VAFREP_ready_x100" in rec)
    # REGRESSION: the shuffled arm reads like the true one (history not used) -> FAIL, INVALID, navtest not allowed
    fin_bad = dict(fin_ok)
    fin_bad["VA-F-SHIST"] = informed.copy()
    write_bits(sc / "fin_bits_b", c1.tokens, fin_bad, farms)
    rb = CF.build(sc / "TAUS3.json", sc / "fin_bits_b", sc / "parent_bits", vtcal, vtp, vacal, sc / "cb_b" / "CALIB_F.json", **kw)
    check("REGRESSION build: SHIST == VA-F -> CTRL-HIST-SHUF FAIL -> INVALID, navtest NOT allowed", rb["controls"]["CTRL-HIST-SHUF"]["pass"] is False and rb["invalid"] is True and rb["navtest_allowed"] is False and rb["status"].startswith("INVALID"), rb["status"])
    qv = lambda fin_dir, tau_by_arm, rp, pd, tp: {k: {"forecast_ade_mean": {"cv_head": 1.0}} for k in tau_by_arm}  # noqa: E731
    rv = CF.build(sc / "TAUS3.json", sc / "fin_bits", sc / "parent_bits", vtcal, vtp, vacal, sc / "cb_v" / "CALIB_F.json", **{**kw, "quality_fn": qv})
    check("REGRESSION build: SHIST velocity error NOT higher -> FAIL (the gain clause alone is not enough)", rv["controls"]["CTRL-HIST-SHUF"]["pass"] is False and rv["controls"]["CTRL-HIST-SHUF"]["gain_clause"] is True and rv["invalid"] is True)
    rq = CF.build(sc / "TAUS3.json", sc / "fin_bits", sc / "parent_bits", vtcal, vtp, vacal, sc / "cb_q" / "CALIB_F.json", **{**kw, "quality_fn": lambda *x: {}})
    check("build: quality absent -> CTRL-HIST-SHUF PENDING, navtest not allowed (absent is never PASS)", rq["controls"]["CTRL-HIST-SHUF"]["pass"] is None and rq["navtest_allowed"] is False and rq["invalid"] is False)
    pc.write_text(json.dumps({"ALL_PASS": False}))
    ri = CF.build(sc / "TAUS3.json", sc / "fin_bits", sc / "parent_bits", vtcal, vtp, vacal, sc / "cb_i" / "CALIB_F.json", **kw)
    check("REGRESSION build: a failing inherited (parent) control -> INVALID", ri["invalid"] is True and ri["navtest_allowed"] is False)
    pc.write_text(json.dumps({"ALL_PASS": True}))
    wrong = dict(fin_ok)
    write_bits(sc / "fin_bits_tau", c1.tokens, wrong, [harm("VA-F", 0.25)] + farms[1:])
    check("REGRESSION build: a bits arm built at a tau other than tau*_F0 is refused", refuses(CF.build, sc / "TAUS3.json", sc / "fin_bits_tau", sc / "parent_bits", vtcal, vtp, vacal, sc / "x.json", **kw) is not None)
    dead = dict(fin_ok)
    dead["VA-F"] = np.zeros((N, 64), bool)
    write_bits(sc / "fin_bits_dead", c1.tokens, dead, farms)
    rd = CF.build(sc / "TAUS3.json", sc / "fin_bits_dead", sc / "parent_bits", vtcal, vtp, vacal, sc / "cb_d" / "CALIB_F.json", **kw)
    check("build: VA-F with no HC40 gain under either ranking -> CAL-NULL-F (step 4), navtest not allowed", rd["status"].startswith("CAL-NULL-F") and rd["navtest_allowed"] is False, rd["status"])
    (sc / "TAUS_null.json").write_text(json.dumps({"tau_star_F0": None, "tau_star_F1": None, "tau_star_FR": None, "heads": {"F0": {"status": "CAL-NULL"}}}))
    rn = CF.build(sc / "TAUS_null.json", sc / "fin_bits", sc / "parent_bits", vtcal, vtp, vacal, sc / "cb_n" / "CALIB_F.json", **kw)
    check("build: no tau*_F0 -> CAL-NULL-F recorded (a result, not a crash), R* None", rn["status"] == "CAL-NULL-F" and rn["R_star_JF"] is None and rn["navtest_allowed"] is False)
    vtcal2 = sc / "vt_cal_null.json"
    vtcal2.write_text(json.dumps({"heads": {"HT_s0": {"m_star": None, "cal_null": True}}}))
    rbk = CF.build(sc / "TAUS3.json", sc / "fin_bits", sc / "parent_bits", vtcal2, vtp, vacal, sc / "cb_k" / "CALIB_F.json", **kw)
    check("build: VDAC-TRK CAL-NULL -> BLOCKED", rbk["status"].startswith("BLOCKED") and rbk["navtest_allowed"] is False)

    # ============================================================================================ read_f
    nt = make_c1(N=240, nlogs=12, seed=11, full=True)
    NT = nt.N
    shaF = rec["_sha256"]
    # the registered CALIB_F must name the very vt_cal / va_calib the read gets
    ntp = sc / "vt_nt.npz"
    write_vt(ntp, nt, np.random.default_rng(21))
    inf_nt = (nt.T["nc"] > 0) & (nt.T["ttc"] > 0)
    rep_nt = inf_nt & (np.random.default_rng(22).random((NT, 64)) > 0.2)
    head_npz = sc / "navtest__f0__fin.npz"
    np.savez(head_npz, token=np.array(nt.tokens), fallback=np.array([1 if i < 5 else 0 for i in range(NT)], np.int8))
    nspec = [harm("VA-F", 0.3, {"head": str(head_npz)}), harm("VA-F-r", 0.2), harm("VA-F-REP", 0.4)]
    xs = {"calib_f_sha256": shaF, "forecast_card_sha256": L.CARD_SHA}

    def nt_bits(name, arms_ok, spec=nspec, extra=xs):
        write_bits(sc / name, nt.tokens, arms_ok, spec, extra_spec=extra)

    nt_bits("nt_bits", {"VA-F": inf_nt, "VA-F-r": inf_nt, "VA-F-REP": rep_nt})
    write_bits(sc / "nt_parent", nt.tokens, {"VA-GT0": inf_nt}, [harm("VA-GT0", None, {"src": "gt0"})])
    (sc / "nt_parent" / "SPEC.json").write_text(json.dumps({"set": "navtest", "arms": [{"name": "VA-GT0", "src": "gt0", "mode": "gt_sc", "mapfree": True}]}))
    d7p = sc / "d7_picks.npz"
    J.export_seam_picks(d7p, nt, {"J": nt.kship.copy()})
    rr = RF.run_read(sc / "use" / "CALIB_F.json", shaF, vtcal, vacal, ntp, sc / "nt_bits", sc / "nt_parent", sc / "read_out", c1=nt, oracle_merged="", d7_picks=d7p)
    check("read_f: J_F, J_F-r, J_F-REP arms, bars P1 P2 G R H, forecast ladder outcome, seam picks with VT / VT_r aliases", {"J", "J-r", "J-REP"} <= set(rr["arms"]) and {"P1", "P2", "G", "R", "H"} <= set(rr["bars"]) and rr["outcome"]["outcome"] in ("ADOPT-CANDIDATE", "SHORT", "SINGLE-SEED", "ADVERSE", "UNNAMED") and {"VT", "VT_r", "J_REP"} <= set(np.load(sc / "read_out" / "joint_picks.npz").files), rr["outcome"]["outcome"])
    # independent check of J_F and H
    vtd = J.load_vt_dump(ntp, nt)
    dkn = np.empty((NT, 64))
    dkn[vtd["index"]] = vtd["dk"]["s0"]
    okv = J.vt_ok_from_dk(dkn, 0.0)
    kF = J.joint_pick(nt, okv, inf_nt, rec["R_star_JF"])
    kR = J.joint_pick(nt, okv, rep_nt, rec["R_star_JF"])
    BB = J.Boot(nt.logs)
    check("read_f: J_F PDMS gain and H = paired J_F - J_F-REP equal an independent computation", abs(rr["arms"]["J"]["pdms"]["point"] - BB.ci((nt.T["pdms"][nt.ar, kF] - nt.pd_ship) * 100)["point"]) < 1e-9 and abs(rr["bars"]["H_paired_J_minus_JREP"]["point"] - BB.ci((nt.T["pdms"][nt.ar, kF] - nt.T["pdms"][nt.ar, kR]) * 100)["point"]) < 1e-9)
    check("read_f: paired J_F - J (D7) and the 5 missing-history rows are reported", isinstance(rr["paired_J_F_minus_J_D7"], dict) and rr["missing_history_subset"]["n"] == 5)
    nt_bits("nt_bits_same", {"VA-F": inf_nt, "VA-F-r": inf_nt, "VA-F-REP": inf_nt})
    r_same = RF.run_read(sc / "use" / "CALIB_F.json", shaF, vtcal, vacal, ntp, sc / "nt_bits_same", sc / "nt_parent", sc / "read_out_same", c1=nt, oracle_merged="")
    check("REGRESSION read_f: VA-F-REP identical to VA-F -> paired difference exactly 0 -> H FAILS ('NOT ATTRIBUTED TO HISTORY' when P1 holds)", r_same["bars"]["H_paired_J_minus_JREP"]["point"] == 0.0 and r_same["bars"]["H"] is False and (not r_same["bars"]["P1"] or r_same["outcome"]["attribution_label"] == "NOT ATTRIBUTED TO HISTORY"))
    check("REGRESSION read_f: a wrong registered sha256 is refused", "sha256" in (refuses(RF.run_read, sc / "use" / "CALIB_F.json", "0" * 64, vtcal, vacal, ntp, sc / "nt_bits", sc / "nt_parent", sc / "o", c1=nt, oracle_merged="") or ""))
    nt_bits("nt_bits_wrongsha", {"VA-F": inf_nt, "VA-F-r": inf_nt, "VA-F-REP": rep_nt}, extra={"calib_f_sha256": "f" * 64, "forecast_card_sha256": L.CARD_SHA})
    check("REGRESSION read_f: navtest bits built under another CALIB_F are refused", refuses(RF.run_read, sc / "use" / "CALIB_F.json", shaF, vtcal, vacal, ntp, sc / "nt_bits_wrongsha", sc / "nt_parent", sc / "o", c1=nt, oracle_merged="") is not None)
    nt_bits("nt_bits_tau", {"VA-F": inf_nt, "VA-F-r": inf_nt, "VA-F-REP": rep_nt}, spec=[harm("VA-F", 0.5, {"head": str(head_npz)}), harm("VA-F-r", 0.2), harm("VA-F-REP", 0.4)])
    check("REGRESSION read_f: a VA-F arm built at a tau other than CALIB_F's tau*_F0 is refused", refuses(RF.run_read, sc / "use" / "CALIB_F.json", shaF, vtcal, vacal, ntp, sc / "nt_bits_tau", sc / "nt_parent", sc / "o", c1=nt, oracle_merged="") is not None)
    check("REGRESSION read_f: a CALIB_F that is INVALID / not navtest-allowed is never read", refuses(RF.require_calib_f, sc / "cb_b" / "CALIB_F.json", rb["_sha256"]) is not None and refuses(RF.require_calib_f, sc / "cb_n" / "CALIB_F.json", rn["_sha256"]) is not None)
    check("REGRESSION read_f: CALIB_F.json whose sidecar disagrees is refused", refuses(RF.require_calib_f, sc / "use" / "CALIB_F.json", "1" * 64) is not None)
    vtcal_other = sc / "vt_cal_other.json"
    vtcal_other.write_text(json.dumps({"heads": {"HT_s0": {"m_star": 0.5}, "HT_s1": {"m_star": 0.5}}}))
    check("REGRESSION read_f: VT calibration differing from the one CALIB_F used is refused", refuses(RF.run_read, sc / "use" / "CALIB_F.json", shaF, vtcal_other, vacal, ntp, sc / "nt_bits", sc / "nt_parent", sc / "o", c1=nt, oracle_merged="") is not None)

    # ============================================================================================ final_f
    gb_ = {"P1": True, "P2": True, "P2_bar": J.P2_BAR, "J_pdms_hi": 2.0, "G_separated_worse": [], "G": True, "R": True, "H": True}
    lad = lambda b=None, **k: FF.ladder({**gb_, **(b or {})}, **{"controls_ok": True, "ctrl_t": True, "families": True, "attribution_h": True, "paired_vs_J": {"lo": 0.1}, "goal": {"x": 1}, **k})["outcome"]  # noqa: E731
    check("ladder: all pass -> ADOPT", lad() == "ADOPT")
    check("ladder: ADOPT preference: paired J_F - J CI-lo <= 0 keeps the better arm", "does NOT replace" in FF.ladder(gb_, controls_ok=True, ctrl_t=True, families=True, attribution_h=True, paired_vs_J={"lo": -0.1}, goal=None)["preference_vs_J"])
    check("ladder: CTRL-T / families absent -> ADOPT-CANDIDATE, pending named", FF.ladder(gb_, controls_ok=True, ctrl_t=None, families=None, attribution_h=True)["outcome"] == "ADOPT-CANDIDATE" and FF.ladder(gb_, controls_ok=True, ctrl_t=None, families=None)["pending"] == ["CTRL-T", "FAMILIES"])
    check("ladder: controls pending caps at ADOPT-CANDIDATE", lad(controls_ok=None) == "ADOPT-CANDIDATE")
    check("ladder: R fails -> SINGLE-SEED; P2 fails -> SHORT; P1 fails + G ok -> UNNAMED", lad({"R": False}) == "SINGLE-SEED" and lad({"P2": False}) == "SHORT" and lad({"P1": False}) == "UNNAMED")
    check("ladder: G fails on DAC alone -> ADVERSE, VT is the limiter; on EP -> ADVERSE, agent head (sec 11)", FF.ladder({**gb_, "G": False, "G_separated_worse": ["dac"]}, controls_ok=True)["next"].startswith("VDAC-TRK") and "agent head" in FF.ladder({**gb_, "G": False, "G_separated_worse": ["ep"]}, controls_ok=True)["next"])
    check("ladder: J_F CI-hi < 0 -> ADVERSE", lad({"J_pdms_hi": -0.1}) == "ADVERSE")
    check("ladder: INVALID has precedence over everything (control False; CTRL-T False); BLOCKED next", lad(controls_ok=False) == "INVALID" and lad(ctrl_t=False) == "INVALID" and lad(parents_blocked=["VAGT"]) == "BLOCKED")
    check("ladder: families fail at the ADOPT point -> UNNAMED naming the rows", FF.ladder(gb_, controls_ok=True, ctrl_t=True, families=False, families_rows=["WORSE:VT.x"])["families_rows"] == ["WORSE:VT.x"])
    check("ladder: attribution label only where P1 holds; H false -> NOT ATTRIBUTED TO HISTORY", FF.ladder(gb_, controls_ok=True, attribution_h=False)["attribution_label"] == "NOT ATTRIBUTED TO HISTORY" and FF.ladder({**gb_, "P1": False}, controls_ok=True)["attribution_label"] is None)
    g_ = lambda a_, b_, c_: {"gains_on_ready_x100": {"VA-F": {"pdms": {"point": a_}}, "A0-HC40": {"pdms": {"point": b_}}, "VA-TRK3": {"pdms": {"point": c_}}}}  # noqa: E731
    n1 = FF.next_arm({**g_(1.0, 2.0, 0.5), "paired_VAF_minus_VAFREP_ready_x100": {"lo": -0.1, "point": 0.0, "hi": 0.1}})
    check("next_arm: history unused + TRK3 not better -> full-pool then LoRA; BELOW not claimed", n1["primary"] == "HISTORY-UNUSED" and "full-pool" in n1["next"]["HISTORY-UNUSED"])
    n2 = FF.next_arm({**g_(1.0, 2.0, 1.5), "paired_VAF_minus_VAFREP_ready_x100": {"lo": -0.1, "point": 0.0, "hi": 0.1}})
    check("next_arm: history unused + VA-TRK3 gain > VA-F's -> explicit tracking", "explicit tracking" in n2["next"]["HISTORY-UNUSED"])
    n3 = FF.next_arm({**g_(3.0, 2.0, 1.0), "paired_VAF_minus_VAFREP_ready_x100": {"lo": 0.1, "point": 0.5, "hi": 0.9}})
    check("next_arm: VA-F >= A0 and history used -> KINEMATIC-LEVEL (context-conditioned forecaster)", n3["primary"] == "KINEMATIC-LEVEL" and "context-conditioned" in n3["next"]["KINEMATIC-LEVEL"])
    n4 = FF.next_arm({**g_(1.0, 2.0, 0.5), "paired_VAF_minus_VAFREP_ready_x100": {"lo": 0.1, "point": 0.5, "hi": 0.9}})
    check("next_arm: history used, VA-F < A0 -> BELOW-KINEMATIC", n4["primary"] == "BELOW-KINEMATIC")
    # finalize end to end on the read output: CTRL-T on the harness csv, families via the D7 chain reader (unchanged) with a fake chain output
    rdj = sc / "read_out" / "READ_F.json"
    ctk = np.load(sc / "read_out" / "joint_picks.npz")
    kJ = ctk["J"].astype(int)
    write_csv(sc / "h.csv", nt, kJ)
    write_csv(sc / "h_bad.csv", nt, (kJ + 1) % 64)
    fd = sc / "fam"
    (fd / "families").mkdir(parents=True)
    (fd / "families" / "famci_VT_vs_C1pick.json").write_text("{}")
    import d7_final as D7F  # noqa: E402

    def fin(tag, csvp=None, fam=False, reporter=None):
        return FF.finalize(rdj, sc / "use" / "CALIB_F.json", sc / f"final_{tag}.json", csv_path=csvp, fam_dir=(fd if fam else None), picks_path=sc / "read_out" / "joint_picks.npz", c1=nt, P=FakeP, reporter=reporter, tip=str(sc))
    f0 = fin("absent")
    check("finalize: CTRL-T / families absent -> PROVISIONAL, pending named", f0["evidence"].startswith("PROVISIONAL") and "CTRL-T" in f0["outcome"]["pending"] and "FAMILIES" in f0["outcome"]["pending"], f0["outcome"])
    f1 = fin("csvbad", csvp=sc / "h_bad.csv", fam=True, reporter=reporter_for())
    check("REGRESSION finalize: a harness CSV that differs from the table at J_F's picks -> CTRL-T FAIL -> INVALID", f1["outcome"]["outcome"] == "INVALID", f1["outcome"])
    f2 = fin("ok", csvp=sc / "h.csv", fam=True, reporter=reporter_for())
    check("finalize: CSV equal + four families present -> the read's own ladder outcome, MEASURED, sha256 of every input", f2["evidence"] == "MEASURED on this run" and f2["CTRL-T"]["pass"] is True and f2["families_ok"] is True and len(f2["inputs"]["harness_csv"]["sha256"]) == 64 and f2["next_arm_sec11_hc40"] is not None, f2["outcome"])
    f3 = fin("famworse", csvp=sc / "h.csv", fam=True, reporter=reporter_for(worse=("LATERAL", "b")))
    check("REGRESSION finalize: a binding family component separated worse is never ADOPT", f3["outcome"]["outcome"] != "ADOPT" and f3["families_ok"] is False)

    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} PASS", flush=True)
    shutil.rmtree(sc, ignore_errors=True)                                                                          # own temp, literal path
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
