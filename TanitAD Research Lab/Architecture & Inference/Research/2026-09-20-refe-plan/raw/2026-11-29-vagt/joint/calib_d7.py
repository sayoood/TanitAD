#!/usr/bin/env python3
"""calib_d7.py -- AMENDMENT_D7 sec. 2: choose R*_J on HC40 with VT-s0 o VA-s0 BEFORE any joint navtest PDMS exists, write CALIB_D7.json (+ CALIB_D7.sha256).
CPU only, numpy only.  No margin and no tau is re-chosen: m*_0 comes from VDAC-TRK's calibration record, tau*_0 from VAGT's CALIB.json.

  R*_J = R_G (prog) iff ALL THREE hold, else R_A (agg32):
    (g1) VA's tau*_0 came from step 1 of VAGT's tau rule: CALIB.json hc40_status == "TARGET" (not TARGET_MISSED)   [vagt_check_run.tau_rule :237, calibrate :758]
    (g2) the HC40 joint gain under R_G >= that under R_A (points; the paired difference is reported with its CI)
    (g3) R_G adds no separated-worse HC40 sub-score row (NC, DAC, TTC, EP, C): a row separated-worse under R_G and NOT already under R_A   [ranking_guard :276]
  p_ep and pdac*p_ep are excluded by sec. 2.

HC40 INPUTS (both parents write per-proposal HC40 bits; this file only reads them):
  VT : dump npz of `vdt_dump.py --assemble ... --hc40` = token, s_plan, k_ship, dk_HT_s0 / dk_HT_s1 / dk_HT_SHUF [N,64] (vdt_read.py docstring :22-31, run_vdt_chain.sh :88-91),
       calibration record of `vdt_read.py calibrate --out` -> heads.HT_s0.m_star (vdt_read.py :222-262).
  VA : bits dir of `vagt_check_run.py bits --set hc40 --spec <phase 1>` (arms `HA-s0@0.10` ... , `nc__<arm>` / `ttc__<arm>` [N,64], SPEC.json, DONE_*), CALIB.json (tau_star_0, hc40_status).
  C1 + the harness-exact tracked table on HC40: HC40_DUMP (s_plan, k_ship) + `<log>.lab.npz` tr_* (vagt_check_run.load_hc40 :159, copied), token list pinned by sha256 (3,482 tokens, 40 logs).
Estimator: paired log-cluster bootstrap, 10,000 draws, seed 20260927, over the HC40 logs (as the parents' calibrations).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import joint_read as J  # noqa: E402

HC40_TOKENS = J.ART + "vagt/card/HC40_VAGT_TOKENS.txt"
HC40_TOKENS_JSON = J.ART + "vagt/card/HC40_VAGT_TOKENS.json"
HC40_DUMP = "F:/vdactrk_hc40_c1/hc40_dump.npz"
HC40_LAB = "F:/vdactrk_trk_hc40/lab/"
N_HC40_TOKENS, N_HC40_LOGS = 3482, 40


def load_hc40_c1(tokens_txt=HC40_TOKENS, tokens_json=HC40_TOKENS_JSON, dump=HC40_DUMP, lab_dir=HC40_LAB, expect_full=True) -> J.C1Set:
    """copy of vagt_check_run.load_hc40 (:159), same refusals, returning a joint_read.C1Set (HC40, 3,482 tokens / 40 logs)."""
    want = json.load(open(tokens_json))["sha256"]
    if J.sha256_file(tokens_txt) != want:
        raise SystemExit("REFUSED: HC40 token list sha256 differs from its json")
    pairs = [ln.split() for ln in open(tokens_txt, encoding="utf-8") if ln.strip()]
    d = np.load(dump, allow_pickle=True)
    dpos = {str(t): i for i, t in enumerate(d["token"])}
    lab = {}
    for lg in sorted({p[0] for p in pairs}):
        z = np.load(f"{str(lab_dir).rstrip('/')}/{lg}.lab.npz", allow_pickle=True)
        for i, t in enumerate(z["token"]):
            lab[str(t)] = {m: z["tr_" + m][i].astype(np.float64) for m in J.METRICS}
    toks, logs = [p[1] for p in pairs], [p[0] for p in pairs]
    ix = np.array([dpos[t] for t in toks])
    S, kship = d["s_plan"][ix].astype(np.float32), d["k_ship"][ix].astype(int)
    T = {m: np.stack([lab[t][m] for t in toks]) for m in J.METRICS}
    c1 = J.C1Set(toks, logs, S, kship, T, full=True)
    if not (J.agg32(S).argmax(1) == kship).all():
        raise SystemExit("REFUSED: HC40 k_ship != argmax agg32(s_plan)")
    if expect_full and (c1.N != N_HC40_TOKENS or len(set(c1.logs)) != N_HC40_LOGS):
        raise SystemExit(f"REFUSED: HC40 has {c1.N} tokens / {len(set(c1.logs))} logs, expected {N_HC40_TOKENS} / {N_HC40_LOGS}")
    return c1


def va_arm_name(tau: float, head="HA-s0") -> str:
    return f"{head}@{tau:.2f}"                        # vagt_check_run.make_spec :1096


def calibrate_d7(c1: J.C1Set, vt_ok, va_ok, *, g1: bool, extra_inputs: dict | None = None, B: J.Boot | None = None, full_hc40_list: bool = True, context: dict | None = None) -> dict:
    """pure core: bits in, record out (no file IO).  vt_ok / va_ok [N,64] bool in c1's row order."""
    B = B or J.Boot(c1.logs)
    ev, picks = {}, {}
    for rn in J.RANKINGS:
        k = J.joint_pick(c1, vt_ok, va_ok, rn)
        picks[rn] = k
        ev[rn] = J.eval_pick(c1, k, B)
    ga, gp = ev["agg32"]["pdms"]["point"], ev["prog"]["pdms"]["point"]
    g2 = bool(gp >= ga)
    worse_a = {m: J.sep_worse(ev["agg32"][m]) for m in J.SUBS}
    worse_p = {m: J.sep_worse(ev["prog"][m]) for m in J.SUBS}
    g3_rows = [m for m in J.SUBS if worse_p[m] and not worse_a[m]]
    g3 = not g3_rows
    star = "prog" if (g1 and g2 and g3) else "agg32"
    paired = B.ci((c1.T["pdms"][c1.ar, picks["prog"]] - c1.T["pdms"][c1.ar, picks["agg32"]]) * 100)
    return {"R_star_J": star, "guards": {"g1": bool(g1), "g2": g2, "g3": g3, "g3_new_separated_worse": g3_rows},
            "gain_x100": {"agg32": ga, "prog": gp}, "paired_prog_minus_agg32": paired, "arms": {"agg32": ev["agg32"], "prog": ev["prog"]},
            "separated_worse_rows": {"agg32": [m for m in J.SUBS if worse_a[m]], "prog": [m for m in J.SUBS if worse_p[m]]},
            "tokens": c1.N, "logs": B.L, "full_hc40_list": bool(full_hc40_list), "c1_hc40_ship_pdms_x100": float(c1.pd_ship.mean() * 100),
            "estimator": f"paired log-cluster bootstrap, {J.N_BOOT} draws, seed {J.SEED}, {B.L} logs", "tier": "T1 (HC40 tracked table; likely IN-SAMPLE for C1, D9 of the VAGT card)", **(context or {}),
            "inputs": extra_inputs or {}}


def run(vt_cal_path, vt_hc40_path, va_calib_path, va_bits_dir, out_json, *, c1=None, subset_ok=False) -> dict:
    vt_cal = json.load(open(vt_cal_path, encoding="utf-8"))
    va_cal = json.load(open(va_calib_path, encoding="utf-8"))
    h0 = vt_cal["heads"].get("HT_s0")
    blocked = []
    if h0 is None or h0.get("cal_null") or h0.get("m_star") is None:
        blocked.append("VDAC-TRK HT-s0 CAL-NULL (no m*_0)")
    if va_cal.get("tau_star_0") is None or str(va_cal.get("hc40_status", "")).startswith("CAL-NULL") or va_cal.get("navtest_allowed") is not True:
        blocked.append("VAGT HA-s0 CAL-NULL or navtest not allowed (no tau*_0)")
    out = Path(out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = {"vt_cal_sha256": J.sha256_file(vt_cal_path), "va_calib_sha256": J.sha256_file(va_calib_path), "vt_hc40_dump_sha256": J.sha256_file(vt_hc40_path),
              "va_bits_spec_sha256": hashlib.sha256((Path(va_bits_dir) / "SPEC.json").read_bytes()).hexdigest(), "hc40_token_list_sha256": J.sha256_file(HC40_TOKENS) if c1 is None else None,
              "amendment_sha256": J.sha256_file(J.AMENDMENT)}
    if blocked:
        rec = {"tool": "calib_d7/1", "R_star_J": None, "status": "BLOCKED: " + "; ".join(blocked), "navtest_allowed": False, "full_hc40_list": False, "inputs": inputs}
    else:
        c1 = c1 or load_hc40_c1()
        full = c1.N == N_HC40_TOKENS
        if not full and not subset_ok:
            raise SystemExit("REFUSED: HC40 C1 set is not the full list (--subset-ok = FIXTURE)")
        vt = J.load_vt_dump(vt_hc40_path, c1, allow_subset=True, allow_extra=True)
        dk0 = np.empty((c1.N, J.NPROP), np.float64)
        dk0[vt["index"]] = vt["dk"]["s0"]
        m0, t0 = h0["m_star"], va_cal["tau_star_0"]
        bd = J.load_va_bits_dir(va_bits_dir)
        va_ok, vix = J.va_ok_from_bits(bd, va_arm_name(t0), c1, expect_tau=t0, allow_subset=True)
        va_full = np.empty((c1.N, J.NPROP), bool)
        va_full[vix] = va_ok
        if len(vix) != c1.N or len(vt["index"]) != c1.N:
            raise SystemExit(f"REFUSED: VT HC40 bits cover {len(vt['index'])}, VA bits cover {len(vix)} of {c1.N} HC40 tokens (set equality required)")
        vt_ok = J.vt_ok_from_dk(dk0, m0)
        g1 = va_cal.get("hc40_status") == "TARGET"
        B = J.Boot(c1.logs)
        rec = calibrate_d7(c1, vt_ok, va_full, g1=g1, extra_inputs=inputs, B=B, full_hc40_list=full,
                           context={"tool": "calib_d7/1", "m_star_0": m0, "tau_star_0": t0, "m_star_1": vt_cal["heads"].get("HT_s1", {}).get("m_star"), "tau_star_1": va_cal.get("tau_star_1"),
                                    "va_hc40_status": va_cal.get("hc40_status"), "vt_only_gain_x100": {rn: J.eval_pick(c1, J.joint_pick(c1, vt_ok, np.ones_like(vt_ok), rn), B)["pdms"]["point"] for rn in J.RANKINGS},
                                    "va_only_gain_x100": {rn: J.eval_pick(c1, J.joint_pick(c1, np.ones_like(va_full), va_full, rn), B)["pdms"]["point"] for rn in J.RANKINGS},
                                    "navtest_allowed": True})
    rec["_sha256"] = write_calib_d7(rec, out)
    return rec


def write_calib_d7(rec, out) -> str:
    """CALIB_D7.json + the CALIB_D7.sha256 sidecar; returns the sha256 the MM registers BEFORE the joint bits are joined to navtest `tr`."""
    out = Path(out)
    rec = {k: v for k, v in rec.items() if k != "_sha256"}
    out.write_text(json.dumps(rec, sort_keys=True, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    sha = J.sha256_file(out)
    out.with_name("CALIB_D7.sha256").write_text(f"{sha} *{out.name}\n")
    return sha


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for n in ("vt-cal", "vt-hc40", "va-calib", "va-bits-hc40", "out"):
        ap.add_argument("--" + n, required=True)
    ap.add_argument("--subset-ok", action="store_true")
    a = ap.parse_args(argv)
    r = run(a.vt_cal, a.vt_hc40, a.va_calib, a.va_bits_hc40, a.out, subset_ok=a.subset_ok)
    print("ZZCALIB_D7", r.get("R_star_J"), r.get("guards"), "sha256", r["_sha256"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
