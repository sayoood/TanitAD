#!/usr/bin/env python3
"""X3 read (PREREG_X3 sha256 147f8abf..., frozen 2026-12-02): what does refc's grounded attention ``bev_wp`` contribute at inference?

MM 2026-12-03, written BEFORE any knocked-out number was read.  Reuses ``x2_read.py``'s arm loader (token-set, duplicate, invalid-row and
scorer count guards) and the same paired log-cluster bootstrap (``navsim_bars8.pair_record``: single-stage, B 2000, seed 0, cluster
log_name, sensitivity nuplan_drive).  Per checkpoint (refcv8 EMA-48,852; A1 chosen EMA):

  cost = PDMS(off) - PDMS(knock), two-seed mean (x100).  "Separated" = the paired off - knock interval excludes 0 at log_name AND at
  nuplan_drive, at BOTH inference seeds, on the same side (a drive level that CANNOT-RULE is NOT separated).
  F = mean over the two OFF arms (R8-off, A1-off) of |PDMS_s0 - PDMS_s1|;  T = max(2 F, 0.5).
  Outcome (PREREG_X3 sec. 4, incl. the MARGINAL row the MM added before freezing):
    separated & cost >= T -> LOAD-BEARING; separated & cost <= -T -> HURTS; separated & |cost| < T -> MARGINAL (sign stated);
    not separated & |cost| < T -> NOTHING; not separated & |cost| >= T -> INCONCLUSIVE.
  ``nt_decide_rules.x3_outcome`` predates the MARGINAL row and ignores T for a separated cost: its answer is reported BESIDE, never deciding.
Controls: X3-C2 knockout records (4 gates; knocked arms all exactly 0.0 after); X3-C4 self-pair knock - knock = 0.0, CI [0, 0];
X3-C5 the scorer count guards (12,146 rows) via the x2_read loader.  X3-C1 (unit tests) and X3-C3 (identity, pod) are cited, not re-run.
Beside, never deciding: NC/DAC/TTC/EP/C means per arm.  Families: paired_families_navsim.py, run separately (knock vs off seams).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

SEEDS = ("s0", "s1")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def outcome(cost: float, separated: bool, T: float) -> str:
    if separated:
        if cost >= T:
            return "LOAD-BEARING"
        if cost <= -T:
            return "HURTS"
        return "MARGINAL(+)" if cost > 0 else "MARGINAL(-)"
    return "NOTHING" if abs(cost) < T else "INCONCLUSIVE"


def side(rec: dict) -> dict:
    iv = rec["interval"]
    if iv.get("status") != "OK":
        raise RuntimeError(f"interval UNAVAILABLE: {iv.get('reason')}")
    dr = iv["drive_level"]
    dok = dr.get("status") == "OK"
    pos = bool(iv["lo"] > 0 and dok and dr["lo"] > 0)
    neg = bool(iv["hi"] < 0 and dok and dr["hi"] < 0)
    return {"delta_x100": rec["delta_x100"], "wins": rec["wins"], "ties": rec["ties"], "losses": rec["losses"], "n": rec["n"],
            "log_name": {"lo": iv["lo"], "hi": iv["hi"], "n_clusters": iv["n_clusters"]},
            "nuplan_drive": ({"lo": dr["lo"], "hi": dr["hi"], "n_clusters": dr["n_clusters"]} if dok else {"status": dr.get("status"), "reason": dr.get("reason")}),
            "excludes_0_above": pos, "excludes_0_below": neg}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x2read", required=True)
    ap.add_argument("--inputs", required=True)
    for k in ("r8off", "r8knock", "a1off", "a1knock"):
        for s in SEEDS:
            ap.add_argument(f"--{k}-{s}", required=True)
    for k in ("r8off", "r8knock", "a1knock"):
        ap.add_argument(f"--rec-{k}", required=True)
    ap.add_argument("--bars8-path", required=True)
    ap.add_argument("--ci-path", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    X = _load(a.x2read, "x2_read_for_x3")
    R = X.R
    B = X.load_bars8(a.bars8_path, a.ci_path)
    cfg = {**B.DEFAULT_CFG}
    if cfg["n_boot"] != 2000 or cfg["seed"] != 0:
        raise SystemExit(f"bootstrap config {cfg['n_boot']}/{cfg['seed']} is not B 2000 seed 0")
    ti = B.load_inputs(a.inputs)
    toks = sorted(ti.index)
    if len(toks) != 12146:
        raise SystemExit(f"inputs carry {len(toks)} tokens, expected 12146")
    cl = [str(x) for x in ti.loc[toks]["log"]]
    guards: dict = {}
    arm = {k: {s: X.read_arm(B, getattr(a, f"{k}_{s}"), f"{k}_{s}", set(toks), require_counts=True, guards=guards) for s in SEEDS}
           for k in ("r8off", "r8knock", "a1off", "a1knock")}
    P = {k: {s: round(X._pdms(arm[k][s], toks), 4) for s in SEEDS} for k in arm}
    Pm = {k: round((P[k]["s0"] + P[k]["s1"]) / 2.0, 4) for k in P}
    F_arm = {k: round(abs(P[k]["s0"] - P[k]["s1"]), 4) for k in ("r8off", "a1off")}
    F = round((F_arm["r8off"] + F_arm["a1off"]) / 2.0, 4)
    T = round(max(2.0 * F, 0.5), 4)

    # controls
    ctrl = {}
    recs = {k: json.load(open(getattr(a, f"rec_{k}"), encoding="utf-8")) for k in ("r8off", "r8knock", "a1knock")}
    flat = lambda d: [float(v) for vs in (d or {}).values() for v in vs]  # noqa: E731
    for k, r in recs.items():
        gb, ga, ge = flat(r.get("gates_before")), flat(r.get("gates_after")), flat(r.get("gates_at_end"))
        knock = k.endswith("knock")
        ok = (r.get("n_gates") == 4 and len(gb) == len(ga) == len(ge) == 4 and r.get("rc") == 0
              and r.get("mode") == ("knockout" if knock else "observe") and r.get("x3_knockout_flag") == ("on" if knock else "off")
              and any(v != 0.0 for v in gb)
              and (all(v == 0.0 for v in ga + ge) if knock else (ga == gb and ge == gb)))
        ctrl[f"X3-C2_record_{k}"] = {"pass": bool(ok), "mode": r.get("mode"), "flag": r.get("x3_knockout_flag"), "rc": r.get("rc"),
                                     "ckpt": r.get("ckpt"), "gates_before": gb, "gates_after": ga, "gates_at_end": ge}
    same = (recs["r8knock"].get("ckpt") == recs["r8off"].get("ckpt") and flat(recs["r8knock"].get("gates_before")) == flat(recs["r8off"].get("gates_before")))
    ctrl["X3-C2_r8_same_checkpoint"] = {"pass": bool(same), "r8off_ckpt": recs["r8off"].get("ckpt"), "r8knock_ckpt": recs["r8knock"].get("ckpt")}
    for k in ("r8knock", "a1knock"):
        sp = side(B.pair_record(arm[k]["s0"], arm[k]["s0"], toks, cl, cfg))
        ctrl[f"X3-C4_self_pair_{k}"] = {"pass": sp["delta_x100"] == 0.0 and sp["log_name"]["lo"] == 0.0 and sp["log_name"]["hi"] == 0.0,
                                        "delta_x100": sp["delta_x100"], "log_ci": [sp["log_name"]["lo"], sp["log_name"]["hi"]]}
    ctrl["X3-C5_count_guards"] = {"pass": all(g.get("status") == "PASS" for g in guards.values()), "guards": guards}
    all_pass = all(v["pass"] for v in ctrl.values())

    res = {"id": "X3", "prereg": "PREREG_X3.md sha256 147f8abfd0344e05baff5dc655d7ed3a545f6ed56963a77580693d675ee21ece",
           "tier": "T1-family, NAVSIM v1.1 PDMS, non-reactive open loop, B_POD (RunPod A5000 roll + pod CPU scorer)",
           "estimator": {"name": "paired_navsim_log_cluster_bootstrap", "B": 2000, "seed": 0, "cluster": "log_name", "sensitivity": "nuplan_drive",
                         "n_tokens": len(toks), "n_logs": len(set(cl)), "answers": "another draw of LOGS; inference = F; training = NOT answered (one seed per arm)"},
           "controls": ctrl, "controls_all_pass": all_pass, "PDMS": P, "PDMS_seed_mean": Pm, "F_per_off_arm": F_arm, "F": F, "T": T}
    if not all_pass:
        res["status"] = "STOPPED_CONTROL_FAILED"
    else:
        res["status"] = "OK"
        per = {}
        for ck, off, kn in (("refcv8", "r8off", "r8knock"), ("A1", "a1off", "a1knock")):
            pairs = {s: side(B.pair_record(arm[off][s], arm[kn][s], toks, cl, cfg)) for s in SEEDS}
            cost = round(Pm[off] - Pm[kn], 4)
            sep_pos = all(pairs[s]["excludes_0_above"] for s in SEEDS)
            sep_neg = all(pairs[s]["excludes_0_below"] for s in SEEDS)
            sep = sep_pos or sep_neg
            subs = {m: {arm_k: {s: round(100.0 * float(arm[arm_k][s].loc[toks][m].mean()), 4) for s in SEEDS} for arm_k in (off, kn)}
                    for m in ("NC", "DAC", "TTC", "EP", "C") if m in arm[off]["s0"].columns}
            per[ck] = {"cost_x100": cost, "cost_per_seed": {s: round(P[off][s] - P[kn][s], 4) for s in SEEDS}, "paired_off_minus_knock": pairs,
                       "separated": sep, "outcome": outcome(cost, sep, T),
                       "outcome_T_per_checkpoint_beside": outcome(cost, sep, round(max(2.0 * F_arm[off], 0.5), 4)),
                       "x3_outcome_function_beside": R.x3_outcome(cost, sep, F), "sub_scores_x100_beside": subs}
        res["per_checkpoint"] = per
        oc = {k: v["outcome"] for k, v in per.items()}
        res["joint"] = (f"AGREE: {oc['refcv8']}" if oc["refcv8"] == oc["A1"] else
                        f"DISAGREE (report both, do not pool): refcv8 {oc['refcv8']}, A1 {oc['A1']}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({"status": res["status"], "joint": res.get("joint"), "T": T, "F": F,
                      "cost": {k: v["cost_x100"] for k, v in res.get("per_checkpoint", {}).items()}}))
    return 0 if res["status"] == "OK" else 3


if __name__ == "__main__":
    sys.exit(main())
