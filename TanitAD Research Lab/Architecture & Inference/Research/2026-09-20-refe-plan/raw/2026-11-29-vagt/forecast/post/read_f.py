#!/usr/bin/env python3
"""read_f.py -- the J_F navtest read (PREREG_VAGT_FORECAST.md sec 7, B-F5).  CPU, numpy only.  The D7 reader B-J1 (vagt/joint/joint_read.py) is imported UNCHANGED and its functions do the work:
load_navtest_c1, load_vt_dump, vt_ok_from_dk, load_va_bits_dir, va_ok_from_bits, joint_pick, eval_pick, read_joint (bars P1 P2 G R, capture shares, separated-worse rows), export_seam_picks.

WHY AN ADAPTER (the thinnest one): `joint_read.py read` is hard-wired to the VAGT arm names (VA / VA-r / VA-SHUF), to the VAGT CALIB.json and to CALIB_D7.json, and has no J-REP arm; the forecast card needs
J_F = VT o VA-F, J_F-r = VT-r o VA-F-r, J_F-REP = VT o VA-F-REP, the attribution bar H (paired J_F - J_F-REP, CI-lo > 0) and the paired J_F - J.  So this file reuses the reader's FUNCTIONS and replaces only the wiring.

REFUSES unless CALIB_F.json exists, its sha256 equals the registered one (and the sidecar agrees), it says status OK / navtest_allowed, and every input it was computed from is the one used here (sec 5: the sha is registered before the
navtest bits are joined to `tr`).  The J-ORACLE / CTRL-J-* controls are the D7 reader's, inherited unchanged (a --controls file from test_controls.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fpost_lib as L  # noqa: E402


def require_calib_f(path, sha) -> dict:
    p = Path(path)
    if not p.is_file():
        raise SystemExit("REFUSED: CALIB_F.json absent (tau*_F and R*_JF are fixed on HC40 BEFORE any navtest join)")
    if L.sha256_file(p) != sha:
        raise SystemExit("REFUSED: CALIB_F.json sha256 != the registered one")
    side = p.with_name("CALIB_F.sha256")
    if not side.is_file() or side.read_text().split()[0] != sha:
        raise SystemExit("REFUSED: CALIB_F.sha256 sidecar missing or disagrees")
    c = json.loads(p.read_text(encoding="utf-8"))
    if c.get("card_sha256") != L.CARD_SHA:
        raise SystemExit("REFUSED: CALIB_F.json was written against a different card")
    if c.get("status") != "OK" or c.get("navtest_allowed") is not True or c.get("invalid"):
        raise SystemExit(f"REFUSED: CALIB_F status {c.get('status')!r} navtest_allowed {c.get('navtest_allowed')} invalid {c.get('invalid')}: navtest is not read (sec 10)")
    if c.get("R_star_JF") not in ("agg32", "prog") or c.get("tau_star_F0") is None:
        raise SystemExit("REFUSED: CALIB_F.json names no R*_JF / tau*_F0")
    return c


def run_read(calib_f_path, calib_f_sha, vt_cal_path, va_calib_path, vt_nt_path, fin_bits, parent_nt_bits, out_dir, *, controls=None, d7_picks=None, oracle_merged=None, c1=None, J=None) -> dict:
    import joint_read as J_  # noqa: E402
    J = J or J_
    cf = require_calib_f(calib_f_path, calib_f_sha)
    if cf["inputs"]["vt_cal_sha256"] != L.sha256_file(vt_cal_path) or cf["inputs"]["va_calib_sha256"] != L.sha256_file(va_calib_path):
        raise SystemExit("REFUSED: the VT / VAGT calibration records differ from the ones CALIB_F was computed from")
    vt_cal = json.loads(Path(vt_cal_path).read_text(encoding="utf-8"))
    va_cal = json.loads(Path(va_calib_path).read_text(encoding="utf-8"))
    R = cf["R_star_JF"]
    c1 = c1 or J.load_navtest_c1()
    vt = J.load_vt_dump(vt_nt_path, c1)
    dk = {h: np.empty((c1.N, J.NPROP), np.float64) for h in vt["dk"]}
    for h in dk:
        dk[h][vt["index"]] = vt["dk"][h]
    m0 = vt_cal["heads"]["HT_s0"]["m_star"]
    m1 = vt_cal["heads"].get("HT_s1", {}).get("m_star")
    bd = J.load_va_bits_dir(fin_bits)
    if bd["spec"].get("calib_f_sha256") != calib_f_sha:
        raise SystemExit("REFUSED: the navtest bits were built under a different CALIB_F sha256 than the registered one")
    if bd["spec"].get("forecast_card_sha256") != L.CARD_SHA:
        raise SystemExit("REFUSED: the navtest bits spec names a different forecast card")
    names = {a["name"] for a in bd["spec"]["arms"]}

    def va(arm, tau, src=bd):
        ok, ix = J.va_ok_from_bits(src, arm, c1, expect_tau=tau)          # set equality with the 12,146 tokens is enforced (the 12 missing-history tokens ride the fallback rows)
        full = np.empty((c1.N, J.NPROP), bool)
        full[ix] = ok
        return full
    va_f = va("VA-F", cf["tau_star_F0"])
    va_fr = va("VA-F-r", cf["tau_star_F1"]) if ("VA-F-r" in names and cf.get("tau_star_F1") is not None) else None
    va_rep = va("VA-F-REP", cf["tau_star_FR"]) if ("VA-F-REP" in names and cf.get("tau_star_FR") is not None) else None
    pbd = J.load_va_bits_dir(parent_nt_bits)
    gt0 = va("VA-GT0", None, pbd)
    ok0 = J.vt_ok_from_dk(dk["s0"], m0)
    parts = {"J": (ok0, va_f), "J-r": (J.vt_ok_from_dk(dk["s1"], m1), va_fr) if (m1 is not None and va_fr is not None) else None, "J-ORACLE": (J.tracked_dac_ok(c1), gt0)}
    orc = J.load_oracle_bits(oracle_merged or J.F2_MERGED, c1) if oracle_merged != "" else None
    ctl = json.loads(Path(controls).read_text(encoding="utf-8")) if controls else None
    blocked = [n for n, c in (("VDAC-TRK", vt_cal["heads"]["HT_s0"].get("cal_null")), ("VAGT", str(va_cal.get("hc40_status", "")).startswith("CAL-NULL"))) if c]
    res = J.read_joint(c1, parts, R_star=R, oracle_bits=orc, controls=ctl, parents_blocked=blocked)
    picks = res.pop("_picks")
    B = J.Boot(c1.logs)
    # J_F-REP and the attribution bar H (sec 7): paired J_F - J_F-REP, CI-lo > 0
    extra = {}
    if va_rep is not None:
        k_rep = J.joint_pick(c1, ok0, va_rep, R)
        picks["J-REP"] = k_rep
        ev_rep = J.eval_pick(c1, k_rep, B)
        h_ci = B.ci((c1.T["pdms"][c1.ar, picks["J"]] - c1.T["pdms"][c1.ar, k_rep]) * 100)
        extra["J-REP"] = ev_rep
        res["arms"]["J-REP"] = ev_rep
        res["bars"]["H_paired_J_minus_JREP"] = h_ci
        res["bars"]["H"] = bool(h_ci["lo"] > 0)
    else:
        res["bars"]["H"] = False
        res["bars"]["H_why"] = "VA-F-REP not read (HF-REP has no calibrated operating point): H fails by absence"
    res["bars"]["X_note"] = "J-SHUF is a D7 arm and is not part of this card: X is not evaluated (the card's must-lose is CTRL-HIST-SHUF, an HC40 control in CALIB_F)"
    res["separated_worse_rows_every_arm"] = J.separated_worse_rows({n: v for n, v in res["arms"].items()})
    if d7_picks and Path(d7_picks).is_file():
        z = np.load(d7_picks, allow_pickle=False)
        if z["token"].astype(str).tolist() != list(c1.tokens):
            raise SystemExit("REFUSED: D7 joint_picks.npz tokens != the C1 table's tokens")
        res["paired_J_F_minus_J_D7"] = J.paired_vs(c1, picks["J"], z["J"].astype(int), B)
    else:
        res["paired_J_F_minus_J_D7"] = "UNREAD: D7's joint_picks.npz not present (reported when J exists, sec 7)"
    ship = c1.kship
    sw = picks["J"] != ship
    res["switched_split"] = {"n_switched": int(sw.sum()), "recoveries": int((sw & (c1.T["pdms"][c1.ar, picks["J"]] > c1.pd_ship)).sum()), "false_moves": int((sw & (c1.T["pdms"][c1.ar, picks["J"]] < c1.pd_ship)).sum())}
    fb = np.zeros(c1.N, bool)                                                                          # the 12 missing-history tokens as a subset (sec 7)
    z0 = np.load(Path(bd["spec"]["arms"][0]["head"]), allow_pickle=True)
    if "fallback" in z0.files:
        tk = {str(t): bool(f) for t, f in zip(z0["token"], z0["fallback"])}
        fb = np.array([tk.get(t, False) for t in c1.tokens])
    if fb.any():
        sub = J.eval_pick(c1.subset([t for t, f in zip(c1.tokens, fb) if f]), picks["J"][fb], J.Boot([lg for lg, f in zip(c1.logs, fb) if f]))
        res["missing_history_subset"] = {"n": int(fb.sum()), "pdms": sub["pdms"], "note": "descriptive; CI over very few logs"}
    else:
        res["missing_history_subset"] = {"n": 0}
    res["tool"] = "read_f/1 (joint_read functions, imported unchanged)"
    res["forecast_card_sha256"] = L.CARD_SHA
    res["calib_f_sha256"] = calib_f_sha
    res["tau_star"] = {"F0": cf["tau_star_F0"], "F1": cf.get("tau_star_F1"), "FR": cf.get("tau_star_FR"), "fallback_0": cf["tau_star_0_fallback"]}
    res["m_star"] = {"s0": m0, "s1": m1}
    res["arm_names"] = {"J": "J_F = VT(HT-s0, m*_0) o VA-F", "J-r": "J_F-r = VT-r(HT-s1, m*_1) o VA-F-r", "J-REP": "J_F-REP = VT(HT-s0, m*_0) o VA-F-REP"}
    res.pop("outcome", None)                                                                          # joint_read.outcome is D7's ladder; this card's ladder is final_f.ladder
    res.pop("CTRL-J-T", None)
    res.pop("families", None)
    import final_f as FF  # noqa: E402
    res["outcome"] = FF.ladder(res["bars"], controls_ok=res["controls_ok"], parents_blocked=blocked, ctrl_t=None, families=None, attribution_h=res["bars"]["H"],
                               paired_vs_J=res["paired_J_F_minus_J_D7"], goal=res["goal_status"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    J.export_seam_picks(out / "joint_picks.npz", c1, picks)
    L.jdump(res, out / "READ_F.json")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for n in ("calib-f", "calib-f-sha256", "vt-cal", "va-calib", "vt-nt", "fin-bits", "parent-nt-bits", "out"):
        ap.add_argument("--" + n, required=True)
    ap.add_argument("--controls")
    ap.add_argument("--d7-picks")
    ap.add_argument("--oracle-merged")
    a = ap.parse_args(argv)
    r = run_read(a.calib_f, a.calib_f_sha256, a.vt_cal, a.va_calib, a.vt_nt, a.fin_bits, a.parent_nt_bits, a.out, controls=a.controls, d7_picks=a.d7_picks, oracle_merged=a.oracle_merged)
    print("ZZFREAD", r["outcome"]["outcome"], "J_F", r["arms"]["J"]["pdms"], "H", r["bars"]["H"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
