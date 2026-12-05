#!/usr/bin/env python3
"""final_f.py -- the outcome ladder of PREREG_VAGT_FORECAST.md sec 10 and the last step of the J_F read (CTRL-T + four families), plus the sec 11 next-arm label.  CPU, numpy only.

  ladder       sec 10 in precedence order (INVALID, BLOCKED, ADVERSE, SHORT, SINGLE-SEED, ADOPT-CANDIDATE, ADOPT) + the attribution label + the goal status.  (CAL-NULL-F is decided earlier, in calib_f.)
  next_arm     sec 11 (HC40, under R*_JF) from CALIB_F.json.
  finalize     CTRL-T by joint_read.ctrl_j_t on the harness CSV of J_F's seam rows, the four families by d7_final.families_from_dir (VT label = J_F, VTr label = J_F-r), then `ladder` -> READ_F_FINAL.json.
Absent is never PASS: CTRL-T / families / controls that are None are PENDING and cap the outcome at ADOPT-CANDIDATE.

INTERPRETATIONS (for an MM ruling; none changes a bar): (a) a family failure at a point where ADOPT would otherwise be reached is reported UNNAMED (sec 10 names no such outcome; the D7 reader's convention);
(b) ADVERSE with G failing on DAC alone => VT is the limiter, any other failing row (alone or with DAC) => agent head, sec 11;  (c) P1 failing with J_F not separated worse and G holding => UNNAMED (no sec 10 outcome matches);
(d) the three sec 11 labels are not mutually exclusive in the card's text: all that hold are listed, `primary` is the first in the card's order.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fpost_lib as L  # noqa: E402


def ladder(b: dict, *, controls_ok, parents_blocked=(), ctrl_t=None, families=None, attribution_h=None, paired_vs_J=None, goal=None, families_rows=None) -> dict:
    pend = (["CTRL-T"] if ctrl_t is None else []) + (["FAMILIES"] if families is None else []) + (["CONTROLS"] if controls_ok is None else [])
    attr = None
    if b.get("P1"):
        attr = "HISTORY-ATTRIBUTED" if attribution_h else "NOT ATTRIBUTED TO HISTORY"
    base = {"attribution_label": attr, "goal_status": goal, "pending": pend, "H": attribution_h}
    if controls_ok is False or ctrl_t is False:
        return {**base, "outcome": "INVALID", "why": "a sec 6 control failed" if controls_ok is False else "CTRL-T failed", "next": "fix and re-run that step; no bar moves"}
    if parents_blocked:
        return {**base, "outcome": "BLOCKED", "why": f"parent card INVALID or CAL-NULL: {list(parents_blocked)}", "next": "that card's fix"}
    if b["J_pdms_hi"] < 0 or not b["G"]:
        sw = list(b.get("G_separated_worse", []))
        nxt = "VDAC-TRK's named next arm (VT is the limiter)" if sw == ["dac"] else "sec 11 (the agent head is the limiter)"
        return {**base, "outcome": "ADVERSE", "why": "J_F CI-hi < 0" if b["J_pdms_hi"] < 0 else f"G fails: {sw}", "next": nxt}
    if not b["P1"]:
        return {**base, "outcome": "UNNAMED", "why": "P1 fails, J_F not separated worse, G holds: no sec 10 outcome matches (reported as such)"}
    if not b["P2"]:
        return {**base, "outcome": "SHORT", "why": "P1 and G hold, P2 fails", "next": "sec 11"}
    if not b["R"]:
        return {**base, "outcome": "SINGLE-SEED", "why": "P1, P2, G hold, R fails", "next": "HF-s2, read by these bars unchanged"}
    if families is False:
        return {**base, "outcome": "UNNAMED", "why": "families fail (missing or separated worse on a binding component): sec 10 names no such outcome", "families_rows": list(families_rows or [])}
    if ctrl_t is True and families is True and controls_ok is True:
        pref = "UNREAD"
        if isinstance(paired_vs_J, dict):
            pref = "J_F replaces J (paired J_F - J CI-lo > 0)" if paired_vs_J["lo"] > 0 else "J_F does NOT replace J (paired CI-lo <= 0): the better adopted arm is kept, J_F is reported"
        return {**base, "outcome": "ADOPT", "why": "P1, P2, G, R hold, CTRL-T PASS, four families present and none worse", "preference_vs_J": pref, "note": "deploying is the PI's call"}
    return {**base, "outcome": "ADOPT-CANDIDATE", "why": "P1, P2, G, R hold; not final until the pending items pass"}


def next_arm(calib_f: dict) -> dict:
    """sec 11 on HC40 under R*_JF.  Inputs from CALIB_F.json (gains on the ready tokens, paired VA-F - VA-F-REP)."""
    g = calib_f["gains_on_ready_x100"]
    vaf, a0 = g["VA-F"]["pdms"]["point"], g["A0-HC40"]["pdms"]["point"]
    trk = g["VA-TRK3"]["pdms"]["point"]
    pr = calib_f.get("paired_VAF_minus_VAFREP_ready_x100")
    labels = []
    if pr is None:
        labels.append("UNREAD: VA-F-REP absent (HF-REP CAL-NULL); HISTORY-UNUSED cannot be decided")
    elif pr["lo"] <= 0:
        labels.append("HISTORY-UNUSED")
    if vaf >= a0:
        labels.append("KINEMATIC-LEVEL")
    elif pr is not None and pr["lo"] > 0:
        labels.append("BELOW-KINEMATIC")
    nxt = {"HISTORY-UNUSED": ("explicit tracking (VA-TRK3) under its own card, training-free, navtest read once" if trk > vaf else "full-pool data (trainval predecessor re-stream, a PI go), then a LoRA trunk copy"),
           "KINEMATIC-LEVEL": "a context-conditioned learned forecaster (interaction- and scene-aware, map-free, vision-only), own card, oracle target the d0m cell",
           "BELOW-KINEMATIC": "full-pool data (a PI go), then the LoRA trunk copy"}
    return {"labels": labels, "primary": labels[0] if labels else None, "next": {k: nxt[k] for k in labels if k in nxt}, "inputs": {"VA-F": vaf, "A0-HC40": a0, "VA-TRK3": trk, "paired_VAF_minus_VAFREP": pr}}


def finalize(read_path, calib_f_path, out_path, *, csv_path=None, fam_dir=None, tip=None, picks_path=None, c1=None, P=None, reporter=None, D7F=None, J=None) -> dict:
    import joint_read as J_  # noqa: E402
    import d7_final as D7F_  # noqa: E402
    J, D7F = J or J_, D7F or D7F_
    rd = json.loads(Path(read_path).read_text(encoding="utf-8"))
    for key in ("bars", "controls_ok", "parents_blocked", "goal_status", "paired_J_F_minus_J_D7"):
        if key not in rd:
            raise SystemExit(f"REFUSED: the READ json lacks {key!r}: re-run read_f.py")
    cf = json.loads(Path(calib_f_path).read_text(encoding="utf-8"))
    inputs = {"read_json": {"path": str(read_path), "sha256": L.sha256_file(read_path)}, "calib_f": {"path": str(calib_f_path), "sha256": L.sha256_file(calib_f_path)}, "forecast_card_sha256": L.CARD_SHA,
              "final_f.py": {"sha256": L.sha256_file(__file__)}}
    if csv_path is None:
        ct = J.ctrl_j_t(None, None, None)
    else:
        pp = Path(picks_path) if picks_path else Path(read_path).with_name("joint_picks.npz")
        if not pp.is_file():
            raise SystemExit(f"REFUSED: joint_picks.npz not found at {pp}")
        c1 = c1 or J.load_navtest_c1()
        z = np.load(pp, allow_pickle=False)
        if z["token"].astype(str).tolist() != list(c1.tokens):
            raise SystemExit("REFUSED: joint_picks.npz tokens != the C1 table's tokens")
        ct = J.ctrl_j_t(csv_path, c1, z["J"].astype(int))
        inputs["joint_picks"] = {"path": str(pp), "sha256": L.sha256_file(pp)}
        inputs["harness_csv"] = {"path": str(csv_path), "sha256": L.sha256_file(csv_path)}
    fam = None
    if fam_dir is not None:
        fam = D7F.families_from_dir(fam_dir, tip or D7F.TIP, P=P, reporter=reporter)
        fd = Path(fam_dir)
        files = list(fd.rglob("*.json")) + list((fd.parent / "seams").glob("*")) + list((fd.parent / "selq").glob("*"))
        inputs["families_files"] = {str(f.relative_to(fd.parent)).replace("\\", "/"): L.sha256_file(f) for f in sorted(files) if f.is_file()}
    families_ok = None if fam is None else fam["ok"]
    oc = ladder(rd["bars"], controls_ok=rd["controls_ok"], parents_blocked=rd["parents_blocked"], ctrl_t=ct["pass"], families=families_ok, attribution_h=rd["bars"].get("H"),
                paired_vs_J=rd["paired_J_F_minus_J_D7"], goal=rd["goal_status"], families_rows=None if fam is None else fam["rows"])
    final = bool(csv_path and fam_dir and ct.get("full_population") and fam and fam["ok"] is not None)
    res = {"tool": "final_f/1", "card": "vagt/forecast/PREREG_VAGT_FORECAST.md", "R_star_JF": cf.get("R_star_JF"), "read_outcome_before": rd.get("outcome"), "outcome": oc, "CTRL-T": ct, "families": fam, "families_ok": families_ok,
           "next_arm_sec11_hc40": next_arm(cf) if cf.get("gains_on_ready_x100") else None, "inputs": inputs, "goal_status": rd["goal_status"], "capture": rd.get("share"),
           "evidence": "MEASURED on this run" if final else "PROVISIONAL: CTRL-T and / or the families absent or subset (never quotable as final)"}
    L.jdump(res, out_path)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("finalize")
    f.add_argument("--read", required=True)
    f.add_argument("--calib-f", required=True)
    f.add_argument("--csv")
    f.add_argument("--fam-dir")
    f.add_argument("--tip")
    f.add_argument("--picks")
    f.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    r = finalize(a.read, a.calib_f, a.out, csv_path=a.csv, fam_dir=a.fam_dir, tip=a.tip, picks_path=a.picks)
    print("ZZFFINAL", r["outcome"]["outcome"], "pending", r["outcome"].get("pending"), r["evidence"][:40])
    return 0


if __name__ == "__main__":
    sys.exit(main())
