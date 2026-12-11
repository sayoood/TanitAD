#!/usr/bin/env python3
"""calib_f.py -- CALIB_F.json (PREREG_VAGT_FORECAST.md sec 5): the HC40 calibration of the three forecast heads and of the composed ranking.  CPU, numpy only.  navtest is never read here.

Two phases, because the finalized dumps (fallback rows acting at tau*_0 under the head's single tau*_F, ERRATUM_2 sec 1.2) need the taus first:
  taus   VAGT sec 6's tau rule, UNCHANGED (vagt_check_run.tau_rule / head_curve / label_masks), on the 2,247 three-frame-ready HC40 tokens (ERRATUM_1; the card's 2,330 is superseded by it).
         Input: the bits dir of the forecast tau grid (mk_fspec grid) + the PARENT phase-1 bits dir (GT0-map, VA-GT0 arms: `vis` and e_fa_floor are VAGT's definitions restricted to the ready tokens).
         Output CALIB_F_TAUS.json (tau_star_F0 / F1 / FR, status per head, curves, CTRL-MONO (ii) per head).  An INTERMEDIATE: not registered.
  build  R*_JF by D7 sec 2's guard with VA replaced by VA-F: calib_d7.calibrate_d7 (the pure core, imported unchanged) on ALL 3,482 HC40 tokens (missing-history rows via the finalized dump),
         BEFORE any J_F navtest PDMS exists; plus every HC40 number sec 5 lists (gains of VA-F, VA-F-r, VA-F-REP, VA-F-SHIST, VA-TRK3, VA, A0-HC40, VA-GT0 under R*_JF on the ready tokens,
         forecast ADE / FDE / velocity-error, recall / precision at 2 m, C1's HC40 ship PDMS, the 131 out-of-sample keys as a descriptive stratum, CTRL-HIST-SHUF) -> CALIB_F.json + CALIB_F.sha256.
Interpretations the card leaves open (each flagged in the output under "interpretations" for an MM ruling): see INTERPRETATIONS below.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fpost_lib as L  # noqa: E402

INTERPRETATIONS = {
    "I1_gain_definition": "a head's 'gain under R*_JF' (sec 5) = the head's survivors ALONE (no VT) re-ranked by R*_JF, paired vs C1's pick, on the READY tokens; the composed J_F gain over all 3,482 is in guard.gain_x100.",
    "I2_velocity_error": "no separate velocity-error function exists in the parent; 'velocity error on matched true positives' = perception_forecast's forecast_ade_mean.cv_head (ADE of a constant-velocity roll-out of the head's OWN velocity vs the true future, matched TPs).",
    "I3_step4_cal_null": "VAGT sec 6 step 4 (CAL-NULL when neither ranking gains > 1e-9 at tau*_0) is read as: VA-F alone, all 3,482 tokens, under R_A (agg32) and R_G (prog); a CAL-NULL there is CAL-NULL-F.",
    "I4_g1": "D7 sec 2 (g1) 'tau*_0 came from step 1' is read as: HF-s0's tau*_F0 status == TARGET (not TARGET_MISSED).",
    "I5_inherited_controls": "CTRL-ID / CTRL-NOMAP / CTRL-MONO (i) / CTRL-GT0 / CTRL-RL are head-independent: the PARENT VAGT CONTROLS.json ALL_PASS is required (inherited); CTRL-MONO (ii) is recomputed per HF head on its tau grid; CTRL-PLAN / CTRL-DET / CTRL-REP-ID are enforced by the dump runner.",
    "I6_oos_stratum": "the 131 out-of-sample HC40 keys (3 logs, ERRATUM_2 sec 2, INHERITED) are reported as point gains only, n stated; no CI is meaningful on 3 logs.",
}


def _lazy_v():
    import vagt_check_run as V  # noqa: E402
    return V


def _ok(nc, ttc):
    return (np.asarray(nc) > 0.0) & (np.asarray(ttc) > 0.0)               # = vagt_checker.veto_keep (joint_read.va_ok_from_bits)


# ------------------------------------------------------------------------------------------------------------------------ phase 1: the tau rule
def run_taus(grid_bits, parent_bits, out_json, *, ready_pairs=None, subset_ok=False, V=None, c1_full=None) -> dict:
    V = V or _lazy_v()
    if tuple(V.GRID) != tuple(L.GRID):
        raise SystemExit("REFUSED: the committed tau grid differs from vagt_check_run.GRID")
    ready_pairs = ready_pairs or L.read_ready()
    ready = {t for _, t in ready_pairs}
    gb, pb = V.load_bits(grid_bits), V.load_bits(parent_bits)
    if set(gb["tokens"]) != ready and not (subset_ok and set(gb["tokens"]) <= ready):
        raise SystemExit(f"REFUSED: the grid bits cover {len(gb['tokens'])} tokens, the ready list has {len(ready)} (tau*_F is computed on exactly the ready tokens)")
    for n in ("GT0-map", "VA-GT0"):
        if n not in pb["nc"]:
            raise SystemExit(f"REFUSED: the parent bits dir lacks the label-side arm {n!r}")
    full = c1_full or V.load_hc40()
    c1 = full.subset(gb["tokens"])
    ppos = {t: i for i, t in enumerate(pb["tokens"])}
    miss = [t for t in gb["tokens"] if t not in ppos]
    if miss:
        raise SystemExit(f"REFUSED: the parent bits lack {len(miss)} ready tokens (first {miss[0]})")
    ix = np.array([ppos[t] for t in gb["tokens"]])
    vis, passing, fail = V.label_masks(c1, (pb["nc"]["GT0-map"][ix], pb["ttc"]["GT0-map"][ix]))
    sgt = V.survive(pb["nc"]["VA-GT0"][ix], pb["ttc"]["VA-GT0"][ix])
    floor_cnt = int((~sgt & passing).sum())
    res = {"tool": "calib_f.taus/1", "card_sha256": L.CARD_SHA, "population": "HC40_F_READY", "tokens": c1.N, "ready_list_sha256": L.READY_SHA, "n_vis": int(vis.sum()), "n_fail_proposals": int(fail.sum()),
           "n_passing_proposals": int(passing.sum()), "e_fa_floor_va_gt0": floor_cnt / max(int(passing.sum()), 1), "grid_bits_spec_sha256": L.sha256_file(Path(grid_bits) / "SPEC.json"),
           "parent_bits_spec_sha256": L.sha256_file(Path(parent_bits) / "SPEC.json"), "heads": {}}
    for _, h, card in L.ARMS:
        by = {}
        for a in gb["spec"]["arms"]:
            if a["name"].startswith(card + "@"):
                by[float(a["name"].split("@")[1])] = (gb["nc"][a["name"]], gb["ttc"][a["name"]])
        key = {"f0": "F0", "f1": "F1", "frep": "FR"}[h]
        if not by:
            res["heads"][key] = {"status": "NOT_RUN"}
            res["tau_star_" + key] = None
            continue
        if sorted(by) != sorted(L.GRID):
            raise SystemExit(f"{card}: tau grid {sorted(by)} != the committed grid {list(L.GRID)}")
        cur = V.head_curve(c1, by, vis, passing, fail)
        tr = V.tau_rule(L.GRID, [r["miss_vis"] for r in cur], cur[0]["n_vis"], [r["fa"] for r in cur], cur[0]["n_pass"], floor_cnt)
        mono = V.ctrl_mono_tau({t: v[0] for t, v in by.items()}, {t: v[1] for t, v in by.items()})
        res["heads"][key] = {"head": card, "tau_rule": tr, "status": tr["status"], "curve": [{**r, "e_miss_vis": r["miss_vis"] / r["n_vis"], "e_fa": r["fa"] / r["n_pass"]} for r in cur], "CTRL-MONO-ii": mono}
        res["tau_star_" + key] = tr["tau"]
    L.jdump(res, out_json)
    return res


# ------------------------------------------------------------------------------------------------------------------------ phase 2: CALIB_F
def _gain_block(J, c1, ok, ixr, B, ranking, oos_mask):
    sub = c1.subset([c1.tokens[i] for i in ixr])
    k = J.joint_pick(sub, np.ones_like(ok[ixr]), ok[ixr], ranking)
    ev = J.eval_pick(sub, k, B)
    gv = J.gain_vec(sub, k)
    return {"pdms": ev["pdms"], "subs": {m: ev[m] for m in J.SUBS}, "n_switched": ev["n_switched"], "n_switched_better": ev["n_switched_better"], "n_switched_worse": ev["n_switched_worse"],
            "separated_worse_rows": [m for m in ("pdms",) + J.SUBS if J.sep_worse(ev[m])], "c1_ship_pdms_x100": float(sub.pd_ship.mean() * 100),
            "oos_stratum_descriptive": {"n_tokens": int(oos_mask.sum()), "gain_x100_point": (float(gv[oos_mask].mean()) if oos_mask.any() else None)}}


def default_quality(fin_dir, tau_by_arm: dict, ready_pairs, parent_dump_s0, trk3_path):
    """forecast quality + recall/precision at 2 m on the READY HC40 tokens for every head (sec 5 'Reported on HC40').  tau_by_arm = {arm: tau}; uses vagt_check_run.perception_forecast unchanged."""
    V = _lazy_v()
    labels = V.LabelSource("hc40")
    tl = [(t, lg) for lg, t in ready_pairs]
    paths = {"VA-F": f"{fin_dir}/hc40__f0__fin.npz", "VA-F-r": f"{fin_dir}/hc40__f1__fin.npz", "VA-F-REP": f"{fin_dir}/hc40__frep__fin.npz", "VA-F-SHIST": f"{fin_dir}/hc40__f0s__fin.npz",
             "VA-TRK3": trk3_path, "VA": parent_dump_s0}
    out = {}
    for arm, tau in tau_by_arm.items():
        if tau is None or arm not in paths:
            out[arm] = "NOT CALIBRATED"
            continue
        out[arm] = V.perception_forecast(V.HeadDump(paths[arm]), tau, labels, tl)
    return out


def ctrl_hist_shuf(gains, quality) -> dict:
    """sec 6 CTRL-HIST-SHUF (must-lose): VA-F-SHIST's HC40 gain under R*_JF < 0.5 x VA-F's AND its velocity error > VA-F's (I1, I2)."""
    gs, gf = gains["VA-F-SHIST"]["pdms"]["point"], gains["VA-F"]["pdms"]["point"]
    vs = ((quality.get("VA-F-SHIST") or {}).get("forecast_ade_mean") or {}).get("cv_head") if isinstance(quality.get("VA-F-SHIST"), dict) else None
    vf = ((quality.get("VA-F") or {}).get("forecast_ade_mean") or {}).get("cv_head") if isinstance(quality.get("VA-F"), dict) else None
    if vs is None or vf is None:
        return {"pass": None, "why": "velocity error not measured (quality absent): PENDING, never PASS", "gain_shist": gs, "gain_f0": gf}
    c1_ok, c2_ok = bool(gs < 0.5 * gf), bool(vs > vf)
    return {"pass": bool(c1_ok and c2_ok), "gain_shist": gs, "gain_f0": gf, "half_gain_f0": 0.5 * gf, "gain_clause": c1_ok, "vel_err_shist": vs, "vel_err_f0": vf, "vel_clause": c2_ok}


def build(taus_path, fin_bits, parent_bits, vt_cal_path, vt_hc40_path, va_calib_path, out_json, *, fin_dir=None, parent_dump_s0=None, trk3_path=None, parent_controls=None,
          ready_pairs=None, c1=None, quality_fn=None, subset_ok=False, J=None, CD=None) -> dict:
    import joint_read as J_  # noqa: E402
    import calib_d7 as CD_  # noqa: E402
    J, CD = J or J_, CD or CD_
    ready_pairs = ready_pairs or L.read_ready()
    taus = json.loads(Path(taus_path).read_text(encoding="utf-8"))
    out = Path(out_json)
    inputs = {"taus_sha256": L.sha256_file(taus_path), "fin_bits_spec_sha256": None, "parent_bits_spec_sha256": L.sha256_file(Path(parent_bits) / "SPEC.json"), "vt_cal_sha256": L.sha256_file(vt_cal_path),
              "va_calib_sha256": L.sha256_file(va_calib_path), "ready_list_sha256": L.READY_SHA, "card_sha256": L.CARD_SHA, "erratum1_sha256": L.ERR1_SHA, "erratum2_sha256": L.ERR2_SHA}
    head = {"tool": "calib_f/1", "card": "vagt/forecast/PREREG_VAGT_FORECAST.md", "card_sha256": L.CARD_SHA, "tier": "T1 (HC40 tracked table; likely IN-SAMPLE for C1 on 37 of 40 logs, D9 / ERRATUM_2 sec 2)",
            "interpretations": INTERPRETATIONS, "tau_star_F0": taus.get("tau_star_F0"), "tau_star_F1": taus.get("tau_star_F1"), "tau_star_FR": taus.get("tau_star_FR"),
            "head_status": {k: v.get("status") for k, v in taus["heads"].items()}, "tau_curves_sha256": inputs["taus_sha256"], "inputs": inputs}
    if taus.get("tau_star_F0") is None:                                          # sec 10 outcome 3
        rec = {**head, "status": "CAL-NULL-F", "navtest_allowed": False, "invalid": False, "R_star_JF": None,
               "why": "HF-s0 has no tau*_F0 under the tau rule (sec 10 outcome 3): a RESULT, not a failure. Next: sec 11 read on HC40."}
        return _write(rec, out)
    vt_cal, va_cal = json.loads(Path(vt_cal_path).read_text(encoding="utf-8")), json.loads(Path(va_calib_path).read_text(encoding="utf-8"))
    h0 = vt_cal["heads"].get("HT_s0")
    blocked = []
    if h0 is None or h0.get("cal_null") or h0.get("m_star") is None:
        blocked.append("VDAC-TRK HT-s0 CAL-NULL (no m*_0)")
    if va_cal.get("tau_star_0") is None or va_cal.get("navtest_allowed") is not True:
        blocked.append("VAGT HA-s0 CAL-NULL or navtest not allowed (no tau*_0)")
    if blocked:
        return _write({**head, "status": "BLOCKED: " + "; ".join(blocked), "navtest_allowed": False, "invalid": False, "R_star_JF": None}, out)
    tau0, m0 = float(va_cal["tau_star_0"]), h0["m_star"]
    c1 = c1 or CD.load_hc40_c1()
    full = c1.N == L.N_HC40
    if not full and not subset_ok:
        raise SystemExit("REFUSED: HC40 C1 set is not the full list (--subset-ok = FIXTURE)")
    fb = J.load_va_bits_dir(fin_bits)
    pbd = J.load_va_bits_dir(parent_bits)
    inputs["fin_bits_spec_sha256"] = L.sha256_file(Path(fin_bits) / "SPEC.json")

    def full_ok(bd, arm, tau):
        ok, ix = J.va_ok_from_bits(bd, arm, c1, expect_tau=tau, allow_subset=True)
        if len(ix) != c1.N:
            raise SystemExit(f"REFUSED: arm {arm} covers {len(ix)} of {c1.N} HC40 tokens (set equality required: the finalized dump covers every token)")
        o = np.empty((c1.N, J.NPROP), bool)
        o[ix] = ok
        return o
    arms = {"VA-F": full_ok(fb, "VA-F", taus["tau_star_F0"]), "VA-F-SHIST": full_ok(fb, "VA-F-SHIST", taus["tau_star_F0"]), "VA-TRK3": full_ok(fb, "VA-TRK3", tau0)}
    if taus.get("tau_star_F1") is not None:
        arms["VA-F-r"] = full_ok(fb, "VA-F-r", taus["tau_star_F1"])
    if taus.get("tau_star_FR") is not None:
        arms["VA-F-REP"] = full_ok(fb, "VA-F-REP", taus["tau_star_FR"])
    arms["VA"] = full_ok(pbd, f"HA-s0@{tau0:.2f}", tau0)
    for n in ("A0-HC40", "VA-GT0"):
        arms[n] = full_ok(pbd, n, None)
    B = J.Boot(c1.logs)
    ones = np.ones((c1.N, J.NPROP), bool)
    # step 4 (I3)
    g_alone = {rn: J.eval_pick(c1, J.joint_pick(c1, ones, arms["VA-F"], rn), B)["pdms"]["point"] for rn in J.RANKINGS}
    # vt
    vt = J.load_vt_dump(vt_hc40_path, c1, allow_subset=True, allow_extra=True)
    if len(vt["index"]) != c1.N:
        raise SystemExit(f"REFUSED: VT HC40 bits cover {len(vt['index'])} of {c1.N} HC40 tokens (set equality required)")
    dk0 = np.empty((c1.N, J.NPROP), np.float64)
    dk0[vt["index"]] = vt["dk"]["s0"]
    vt_ok = J.vt_ok_from_dk(dk0, m0)
    g1 = taus["heads"]["F0"].get("status") == "TARGET"
    guard = CD.calibrate_d7(c1, vt_ok, arms["VA-F"], g1=g1, B=B, full_hc40_list=full, extra_inputs=inputs, context={"tool": "calib_d7.calibrate_d7 (imported unchanged)", "m_star_0": m0, "tau_star_0": tau0})
    R = guard["R_star_J"]
    # gains on the ready tokens under R*
    pos = {t: i for i, t in enumerate(c1.tokens)}
    rtoks = [t for _, t in ready_pairs if t in pos]
    if len(rtoks) != len(ready_pairs) and not subset_ok:
        raise SystemExit("REFUSED: ready tokens missing from the HC40 C1 set")
    ixr = np.array([pos[t] for t in rtoks])
    Br = J.Boot([c1.logs[i] for i in ixr])
    oos = np.array([c1.logs[i] in L.OOS_LOGS for i in ixr])
    gains = {n: _gain_block(J, c1, ok, ixr, Br, R, oos) for n, ok in arms.items()}
    # quality (reported) and CTRL-HIST-SHUF
    tau_by_arm = {"VA-F": taus["tau_star_F0"], "VA-F-r": taus.get("tau_star_F1"), "VA-F-REP": taus.get("tau_star_FR"), "VA-F-SHIST": taus["tau_star_F0"], "VA-TRK3": tau0, "VA": tau0}
    quality = (quality_fn or default_quality)(fin_dir, tau_by_arm, ready_pairs, parent_dump_s0, trk3_path) if (quality_fn or fin_dir) else {}
    chs = ctrl_hist_shuf(gains, quality)
    pc = json.loads(Path(parent_controls).read_text(encoding="utf-8")) if parent_controls else None
    inh = {"parent_controls_path": str(parent_controls) if parent_controls else None, "ALL_PASS": (None if pc is None else bool(pc.get("ALL_PASS")))}
    mono = {k: v.get("CTRL-MONO-ii") for k, v in taus["heads"].items() if isinstance(v, dict) and "CTRL-MONO-ii" in v}
    controls = {"CTRL-HIST-SHUF": chs, "CTRL-MONO-ii": mono, "inherited_head_independent": inh}
    verdicts = {"CTRL-HIST-SHUF": chs.get("pass"), "INHERITED-head-independent": inh["ALL_PASS"], **{f"CTRL-MONO-ii {k}": bool(v.get("PASS")) for k, v in mono.items()}}
    failed = [n for n, v in verdicts.items() if v is False]
    pending = [n for n, v in verdicts.items() if v is None]
    invalid = bool(failed)
    cal_null4 = not (g_alone["agg32"] > 1e-9 or g_alone["prog"] > 1e-9)
    status = "INVALID (a sec 6 HC40 control failed)" if invalid else ("CAL-NULL-F (step 4: neither ranking has a VA-F HC40 gain > 1e-9 at tau*_F0)" if cal_null4 else "OK")      # sec 10: INVALID has precedence
    rec = {**head, "status": status, "navtest_allowed": bool(status == "OK" and not pending), "invalid": invalid, "failed_controls": failed, "pending_controls": pending,
           "R_star_JF": R, "tau_star_0_fallback": tau0, "m_star_0": m0, "guard": guard, "va_f_alone_gain_x100": g_alone, "gains_on_ready_x100": gains, "ranking_for_gains": R, "controls": controls, "quality": quality,
           "c1_hc40_ship_pdms_x100_all": float(c1.pd_ship.mean() * 100), "population": {"all": c1.N, "ready": len(ixr), "fallback_missing_history": c1.N - len(ixr)},
           "next_arm_rule_sec11_inputs": {"VA-F": gains["VA-F"]["pdms"]["point"], "VA-F-REP": gains.get("VA-F-REP", {}).get("pdms", {}).get("point"), "A0-HC40": gains["A0-HC40"]["pdms"]["point"], "VA-TRK3": gains["VA-TRK3"]["pdms"]["point"],
                                          "note": "the sec 11 label itself is computed by final_f.py (paired VA-F - VA-F-REP CI)"}}
    if "VA-F-REP" in arms:
        sub = c1.subset([c1.tokens[i] for i in ixr])
        kf = J.joint_pick(sub, np.ones_like(arms["VA-F"][ixr]), arms["VA-F"][ixr], R)
        kr = J.joint_pick(sub, np.ones_like(arms["VA-F"][ixr]), arms["VA-F-REP"][ixr], R)
        rec["paired_VAF_minus_VAFREP_ready_x100"] = Br.ci((sub.T["pdms"][sub.ar, kf] - sub.T["pdms"][sub.ar, kr]) * 100)
    return _write(rec, out)


def _write(rec, out) -> dict:
    L.jdump(rec, out)
    rec["_sha256"] = L.write_sidecar(out, "CALIB_F.sha256")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("taus")
    t.add_argument("--grid-bits", required=True)
    t.add_argument("--parent-bits", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--subset-ok", action="store_true")
    b = sp.add_parser("build")
    for n in ("taus", "fin-bits", "parent-bits", "vt-cal", "vt-hc40", "va-calib", "out", "fin-dir", "parent-dump-s0", "trk3", "parent-controls"):
        b.add_argument("--" + n, required=True)
    b.add_argument("--subset-ok", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "taus":
        r = run_taus(a.grid_bits, a.parent_bits, a.out, subset_ok=a.subset_ok)
        print("ZZTAUS_F", {k: r.get(k) for k in ("tau_star_F0", "tau_star_F1", "tau_star_FR")}, {k: v.get("status") for k, v in r["heads"].items()})
    else:
        r = build(a.taus, a.fin_bits, a.parent_bits, a.vt_cal, a.vt_hc40, a.va_calib, a.out, fin_dir=a.fin_dir, parent_dump_s0=a.parent_dump_s0, trk3_path=a.trk3, parent_controls=a.parent_controls, subset_ok=a.subset_ok)
        print("ZZCALIB_F", r.get("status"), "R*", r.get("R_star_JF"), "navtest_allowed", r.get("navtest_allowed"), "invalid", r.get("invalid"), "sha256", r["_sha256"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
