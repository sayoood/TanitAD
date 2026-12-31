#!/usr/bin/env python3
"""run_cap0 -- the CAP-0 baseline driver (dev box, CPU): A1 (both inference seeds, the banked X2 navtest seams) and the logged human on CAP-1..CAP-9.

Re-analysis of EXISTING outputs: pod labels (cap_labels_navtest.*.jsonl), the A1 scorer CSVs, the banked human per-token scores (HUMAN_navtest.csv, 12,146 tokens, 94.55 PDMS),
the per-token ADE/FDE (cap_ade.json) and, for the sample tier, cap_labels_sample.* + cap_fan_s*.jsonl.  Runs no model and no NAVSIM scoring.

    python run_cap0.py --labels-dir L --a1-s0 csv --a1-s1 csv --human csv --ade cap_ade.json --out OUT [--sample-labels-dir S --fan-s0 f --fan-s1 f]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cap_scorecard as S  # noqa: E402


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def read_scores(path, tokens, label):
    df = pd.read_csv(path)
    df = df[df["token"].isin(set(tokens))]
    if df["token"].duplicated().any():
        raise SystemExit(f"{label}: duplicate tokens in {path}")
    if len(df) != len(tokens):
        raise SystemExit(f"{label}: {len(df)} scored rows for {len(tokens)} tokens (a partial score reads like a result; refused)")
    if "valid" in df and not df["valid"].astype(bool).all():
        raise SystemExit(f"{label}: invalid rows in {path}")
    df = df.set_index("token").loc[list(tokens)]
    if df[list(S.CSV_COLS.values())].isna().any().any():
        raise SystemExit(f"{label}: NaN scores in {path}")
    cj = path[:-4] + ".counts.json"
    guard = None
    if os.path.exists(cj):
        guard = json.load(open(cj, encoding="utf-8")).get("status") or json.load(open(cj, encoding="utf-8")).get("log_failed")
    return {k: df[c].to_numpy(float) for k, c in S.CSV_COLS.items()}, guard


def load_shards(d, tag):
    paths = sorted(glob.glob(os.path.join(d, f"cap_labels_{tag}.shard*.jsonl")))
    if not paths:
        raise SystemExit(f"no cap_labels_{tag}.shard*.jsonl in {d}")
    recs, errs = S.load_labels(paths)
    return recs, errs, paths


def f1(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def fc(c, nd=2):
    """'point [lo, hi] n=..' for a cell; flags UNDERPOWERED / CANNOT-RULE / UNAVAILABLE"""
    if not isinstance(c, dict):
        return str(c)
    st = c.get("status")
    if st == "UNAVAILABLE":
        return f"UNAVAILABLE (n {c.get('n', 0)})"
    s = f"{f1(c.get('point'), nd)}"
    if c.get("lo") is not None:
        s += f" [{f1(c['lo'], nd)}, {f1(c['hi'], nd)}]"
    s += f" n={c.get('n')}"
    if st in ("UNDERPOWERED", "CANNOT-RULE"):
        s += f" **{st}**"
    return s


def row(label, path, arms, res, nd=2):
    cells = []
    for a in arms:
        node = res
        try:
            for k in path:
                node = node[k]
            cells.append(fc(node, nd))
        except (KeyError, TypeError):
            cells.append("-")
    return f"| {label} | " + " | ".join(cells) + " |"


def render(res: dict, sample: dict, meta: dict) -> str:
    A = ["A1_s0", "A1_s1", "human"]
    L = [f"# CAP-0 report: A1 and the logged human on CAP-1 .. CAP-9", "",
         f"* Tier: **{S.TIER_PRIMARY}**. Evidence class of every number: **MEASURED** (ours; artifacts named in `CAP0_RESULT.json` `inputs`, sha256 pinned). A re-analysis of banked per-token outputs: no model, no new NAVSIM scoring.",
         f"* Tokens {meta['n_tokens']} over {meta['n_logs']} logs. Estimator: {meta['estimator']}. It answers 'another draw of LOGS' only; training variance (H-ESTIM-SEED-1) is not measured; the two inference seeds (s0, s1) are separate columns, never averaged.",
         "* Cells read `point [95 % interval] n=`. UNDERPOWERED = n < 50 (decides nothing); CANNOT-RULE = fewer than 8 logs. Bars are the TARGETs of CAPABILITY_CRITERIA (22c29248), read from the point, informational in CAP-0.",
         "* `human` = the logged future (the absolute reading; human PDMS = the banked `HUMAN_navtest.csv`). Percent units unless the label says m / s / deg.", ""]
    hdr = "| metric | A1 s0 | A1 s1 | human |\n|---|---|---|---|"
    c1 = res["CAP-1"]
    L += ["## CAP-1 Keeping lane (LATERAL)", f"Slice n = **{c1['slice_n']}**.", "", hdr]
    for lab, key in (("offset 1 s mean (m)", "off_1_m_mean"), ("offset 2 s mean (m)", "off_2_m_mean"), ("offset 3 s mean (m)", "off_3_m_mean"), ("offset 4 s mean (m)", "off_4_m_mean"),
                     ("offset 4 s p95 (m)", "off_4_m_p95"), ("heading error 4 s mean (deg)", "herr_4_deg_mean"), ("lane-departure rate (%)", "depart_pct"), ("slice PDMS", "slice_pdms")):
        L.append(row(lab, ["arms", "{a}", key], A, c1) if False else "| " + lab + " | " + " | ".join(fc(c1["arms"][a][key]) for a in A) + " |")
    L.append("| slice PDMS minus human (paired) | " + " | ".join(fc(c1["arms"][a]["pdms_minus_human_slice"]) for a in A[:2]) + " | - |")
    L += ["", "Bars read (A1 s0 / s1): " + _bars(c1["arms"]), ""]
    c2 = res["CAP-2"]
    L += ["## CAP-2 Lane change (TACTICAL)", f"Slice n = **{c2['slice_n']}** (left / right / any); false-lane-change control slice = CAP-1 (n {c2['control_slice_n_cap1']}).", "", hdr]
    for lab, key in (("direction agreement, any (%)", "direction_agreement_pct_any"), ("direction agreement, left (%)", "direction_agreement_pct_left"), ("direction agreement, right (%)", "direction_agreement_pct_right"),
                     ("completion, any (%)", "completion_pct_any"), ("completion, left (%)", "completion_pct_left"), ("completion, right (%)", "completion_pct_right"),
                     ("false lane change on CAP-1 slice (%)", "false_lane_change_pct_on_cap1"), ("NC on slice", "nc_slice"), ("NC all tokens", "nc_all_tokens"), ("NC slice minus all", "nc_slice_minus_all"),
                     ("TTC on slice", "ttc_slice"), ("TTC all tokens", "ttc_all_tokens"), ("TTC slice minus all", "ttc_slice_minus_all")):
        L.append("| " + lab + " | " + " | ".join(fc(c2["arms"][a][key]) for a in A) + " |")
    L += ["", "Bars read: " + _bars(c2["arms"]), ""]
    c3 = res["CAP-3"]
    L += ["## CAP-3 Turning in intersections (TACTICAL + STRATEGIC)", f"Slice n = **{c3['slice_n']}**.", "", hdr]
    for lab, key in (("turn direction correct vs the human (%)", "direction_correct_vs_human_pct"), ("turn direction correct vs the nav command (%)", "direction_correct_vs_nav_pct"),
                     ("exit match (%)", "exit_match_pct"), ("DAC on turn slice", "dac_turn"), ("PDMS turn", "pdms_turn"), ("PDMS straight-through", "pdms_straight_through"),
                     ("PDMS turn minus straight (same draws)", "pdms_turn_minus_straight")):
        L.append("| " + lab + " | " + " | ".join(fc(c3["arms"][a][key]) for a in A) + " |")
    L += ["", "Bars read: " + _bars(c3["arms"]), ""]
    c4 = res["CAP-4"]
    L += ["## CAP-4 Stay in road (LATERAL)", "", hdr]
    for lab, key in (("DAC all tokens", "dac_all"), ("off-road rate (%) all", "off_road_rate_pct_all"), ("max distance outside drivable, mean (m)", "max_dist_outside_drivable_m_mean_all"),
                     ("max distance outside drivable, p95 (m)", "max_dist_outside_drivable_m_p95_all")):
        L.append("| " + lab + " | " + " | ".join(fc(c4["arms"][a][key]) for a in A) + " |")
    L += ["", "DAC by slice:", "", hdr]
    for k in c4["arms"]["A1_s0"]["dac_by_slice"]:
        L.append(f"| DAC {k} | " + " | ".join(fc(c4["arms"][a]["dac_by_slice"][k]) for a in A) + " |")
    L += ["", "Bars read (A1 s0 / s1): all-token " + " / ".join(c4["arms"][a]["bars_read"]["dac_all"]["read"] for a in A[:2]) + "; slices with n >= 50 failing the 95.0 bar: "
          + "; ".join(f"{a}: {c4['arms'][a]['bars_read']['slices_failing']}" for a in A[:2]), ""]
    c5 = res["CAP-5"]
    L += ["## CAP-5 Reacting on the leading vehicle, by situation (LONGITUDINAL)", f"Situation n = {c5['slice_n']}; tokens with a lead {c5['n_lead']}, without {c5['n_no_lead']}.", ""]
    for s in S.SITS:
        L += [f"### {s} (n {c5['slice_n'][s]})", "", hdr]
        for lab, key in (("min time gap (s)", "time_gap_min_s"), ("min TTC (s, 30 = censored)", "min_ttc_s"), ("headway min (m)", "headway_min_m"), ("time gap at 2 s (s)", "tg2_s"),
                         ("collision (NC < 1) (%)", "collision_pct"), ("TTC term", "ttc_term"), ("progress ratio vs human", "progress_ratio_vs_human")):
            L.append("| " + lab + " | " + " | ".join(fc(c5["arms"][a][s][key]) for a in A) + " |")
        L.append("| collision minus human (paired, pp) | " + " | ".join(fc(c5["arms"][a][s]["collision_pct_minus_human"]) for a in A[:2]) + " | - |")
        if s == "a_steady":
            L.append("| tg2 >= 1.0 s fraction | " + " | ".join(fc(c5["arms"][a][s]["tg2_ge_1s_fraction"]) for a in A) + " |")
        L.append("")
    L += ["Bars read: " + " ; ".join(f"{a}: " + ", ".join(f"{k}={v['read']}" for k, v in c5["arms"][a]["bars_read"].items()) for a in A[:2]), ""]
    c6 = res["CAP-6"]
    L += ["## CAP-6 Reacting on traffic lights (TACTICAL + LONGITUDINAL)", f"Slice n = {c6['slice_n']}. Secondary tier: {c6['secondary_physicalai_T1']['status']} ({c6['secondary_physicalai_T1']['reason']}).", "", hdr]
    for lab, key in (("red-light violation (%)", "red_violation_pct"), ("stopping distance to the line, not crossed (m)", "stopping_distance_m_mean"), ("green false stop (%)", "green_false_stop_pct")):
        L.append("| " + lab + " | " + " | ".join(fc(c6["arms"][a][key]) for a in A) + " |")
    L.append("| red violation minus human (paired, pp) | " + " | ".join(fc(c6["arms"][a]["red_violation_pct_minus_human"]) for a in A[:2]) + " | - |")
    L += ["", "Bars read: " + _bars(c6["arms"]), ""]
    c7 = res["CAP-7"]
    L += ["## CAP-7 Content and quality of the trajectory fan (TACTICAL, selection)", f"**navtest: {c7['status']} (n {c7['n']}).** {c7['reason']}", ""]
    if sample:
        L += [f"### Sample tier ({sample['tier']}); n {sample['n_tokens']} tokens, {sample['n_logs']} logs", ""]
        for sd, per in sample["seeds"].items():
            L += [f"**A1 {sd}** (all tokens, then slices):", "", "| slice | n | oracle PDMS | safe-candidate share % | minADE 4 s (m) | good candidate >= 0.90 % | lateral modes | selected PDMS | regret | selected percentile (median) |", "|---|---|---|---|---|---|---|---|---|---|"]
            for k, cell in per.items():
                if k == "bars_read":
                    continue
                L.append(f"| {k} | {cell['n']} | {fc(cell['cap7']['oracle_pdms'])} | {fc(cell['cap7']['safe_candidate_share_pct'])} | {fc(cell['cap7']['minADE_4s_m'])} | "
                         f"{fc(cell['cap7']['good_candidate_any_pct'])} | {fc(cell['cap7']['distinct_lateral_modes_mean'])} | {fc(cell['cap8']['selected_pdms'])} | {fc(cell['cap8']['selection_regret'])} | "
                         f"{fc(cell['cap8']['selected_percentile_median'])} |")
            L += ["", "Bars read: " + ", ".join(f"{k}={v['read']}" for k, v in per["bars_read"].items()), ""]
    c8 = res["CAP-8"]
    L += ["## CAP-8 Quality of the selected trajectory (all families)", f"Unavailable on navtest: {c8['unavailable']}", "", hdr]
    for k in [x for x in c8["arms"]["A1_s0"] if x != "bars_read"]:
        for lab, key in (("PDMS", "pdms"), ("NC", "nc"), ("DAC", "dac"), ("EP", "ep"), ("TTC", "ttc"), ("C (comfort)", "c"), ("DDC", "ddc")):
            L.append(f"| {k}: {lab} (n {c8['arms']['A1_s0'][k]['n']}) | " + " | ".join(fc(c8["arms"][a][k][key]) for a in A) + " |")
        L.append(f"| {k}: ADE to human (m) | " + " | ".join(fc(c8["arms"][a][k]["ade_m"]) for a in A[:2]) + " | - |")
        L.append(f"| {k}: FDE to human (m) | " + " | ".join(fc(c8["arms"][a][k]["fde_m"]) for a in A[:2]) + " | - |")
        L.append(f"| {k}: PDMS minus human (paired) | " + " | ".join(fc(c8["arms"][a][k]["pdms_minus_human"]) for a in A[:2]) + " | - |")
    L += ["", "Bars read (A1 s0 / s1): " + _bars(c8["arms"]), ""]
    c9 = res["CAP-9"]
    L += ["## CAP-9 Driving in free space without road markings (LATERAL)", f"Slice n = **{c9['slice_n']}**. {c9['power_note']}", "", hdr]
    for s in ("nc", "dac", "ep", "pdms"):
        L.append(f"| {s.upper()} | " + " | ".join(fc(c9["arms"][a][s]) for a in A) + " |")
    L.append("| PDMS minus human (paired) | " + " | ".join(fc(c9["arms"][a]["pdms_minus_human_slice"]) for a in A[:2]) + " | - |")
    L += ["", "Bars read: " + _bars(c9["arms"]), ""]
    return "\n".join(L)


def _bars(arms: dict) -> str:
    def one(a):
        b = arms[a].get("bars_read", {})
        return ", ".join(f"{k}={v['read']}" for k, v in b.items() if isinstance(v, dict) and "read" in v)
    return " | ".join(f"{a}: {one(a)}" for a in ("A1_s0", "A1_s1"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-dir", required=True)
    ap.add_argument("--a1-s0", required=True)
    ap.add_argument("--a1-s1", required=True)
    ap.add_argument("--human", required=True)
    ap.add_argument("--ade", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample-labels-dir", default="")
    ap.add_argument("--fan-s0", default="")
    ap.add_argument("--fan-s1", default="")
    ap.add_argument("--max-label-errors", type=int, default=0)
    ap.add_argument("--x2-verdict", default="", help="X2_VERDICT.json: a tie-out of A1 PDMS / sub-scores / command cells (the existing X2 tables must reproduce)")
    a = ap.parse_args(argv)
    recs, errs, shard_paths = load_shards(a.labels_dir, "navtest")
    if len(errs) > a.max_label_errors:
        raise SystemExit(f"{len(errs)} label errors (e.g. {errs[:2]}); refused (allowed {a.max_label_errors})")
    tokens = sorted(recs)
    logs = [recs[t]["log"] for t in tokens]
    cmd = [recs[t]["cmd"] for t in tokens]
    pdm, guards = {}, {}
    for arm, p in (("A1_s0", a.a1_s0), ("A1_s1", a.a1_s1), ("human", a.human)):
        pdm[arm], guards[arm] = read_scores(p, tokens, arm)
    d = S.build_data(recs, tokens, logs, cmd, pdm)
    ade_j = json.load(open(a.ade))
    ade = {arm: {"ade": np.array([ade_j[sm][t][0] for t in tokens]), "fde": np.array([ade_j[sm][t][1] for t in tokens])} for arm, sm in (("A1_s0", "s0"), ("A1_s1", "s1"))}
    res = S.run_navtest(d, ade)
    tie = None
    if a.x2_verdict:
        v = json.load(open(a.x2_verdict, encoding="utf-8"))
        cmd_a = np.asarray(cmd)
        turn = (cmd_a == 0) | (cmd_a == 2)
        chk = {}
        for sd, arm in (("s0", "A1_s0"), ("s1", "A1_s1")):
            p_ = pdm[arm]
            chk[f"PDMS_{sd}"] = (100 * p_["pdms"].mean(), v["A1_per_inference_seed"][sd])
            chk[f"turn_cell_{sd}"] = (100 * p_["pdms"][turn].mean(), v["cells"]["turn"]["A1"][sd])
            chk[f"straight_cell_{sd}"] = (100 * p_["pdms"][~turn].mean(), v["cells"]["straight"]["A1"][sd])
            for m, c in (("NC", "nc"), ("DAC", "dac"), ("TTC", "ttc"), ("EP", "ep"), ("C", "c")):
                chk[f"{m}_{sd}"] = (100 * p_[c].mean(), v["sub_scores_x100"][m]["A1"][sd])
        tie = {k: {"computed": float(a_), "X2_VERDICT": float(b_), "abs_diff": float(abs(a_ - b_)), "pass": bool(abs(a_ - b_) < 5e-4)} for k, (a_, b_) in chk.items()}
        tie = {"source": a.x2_verdict, "sha256": sha(a.x2_verdict), "n_cells": len(tie), "all_pass": all(t["pass"] for t in tie.values()), "cells": tie}
        if not tie["all_pass"]:
            raise SystemExit(f"X2 tie-out FAILED: {[k for k, t in tie['cells'].items() if not t['pass']]}")
    sample = None
    inputs = {"labels_shards": {os.path.basename(p): sha(p) for p in shard_paths}, "a1_s0_csv": {"path": a.a1_s0, "sha256": sha(a.a1_s0), "counts_guard": guards["A1_s0"]},
              "a1_s1_csv": {"path": a.a1_s1, "sha256": sha(a.a1_s1), "counts_guard": guards["A1_s1"]}, "human_csv": {"path": a.human, "sha256": sha(a.human), "note": "HUMAN_navtest.csv, repo 2026-09-19-navsim-v1-navtest"},
              "ade": {"path": a.ade, "sha256": sha(a.ade)}}
    if a.sample_labels_dir and a.fan_s0 and a.fan_s1:
        srecs, serrs, spaths = load_shards(a.sample_labels_dir, "sample")
        fan = {}
        fl = {}
        for sd, p in (("s0", a.fan_s0), ("s1", a.fan_s1)):
            rows = [json.loads(x) for x in open(p, encoding="utf-8")]
            ferr = [r for r in rows if "error" in r]
            if ferr:
                raise SystemExit(f"cap_fan {sd}: {len(ferr)} errors e.g. {ferr[:2]}")
            fl[sd] = {r["token"]: r for r in rows}
        st = sorted(set(fl["s0"]) & set(srecs))
        slog = [fl["s0"][t]["log"] for t in st]
        Lb = {t: srecs[t]["lab"] for t in st}
        slices = {"cap1": np.array([Lb[t]["cap1"] for t in st]), "cap2_any": np.array([Lb[t]["cap2_dir"] != 0 for t in st]),
                  "cap3_turn": np.array([abs(Lb[t]["cap3"]) == 1 for t in st]), "cap3_straight_through": np.array([Lb[t]["cap3"] == 2 for t in st]),
                  "cap9": np.array([Lb[t]["cap9"] for t in st]), "cap6_light": np.array([Lb[t]["cap6_light"] != 0 for t in st])}
        for sd in ("s0", "s1"):
            fan[sd] = {k: np.array([fl[sd][t][k] for t in st], float) for k in ("oracle", "own", "regret", "pct", "safe_share", "good_any", "minade_m", "minfde_m", "lat_spread_m", "n_modes")}
        sample = S.cap7_cap8_sample(fan, slog, slices)
        sample["slice_n"] = {k: int(v.sum()) for k, v in slices.items()}
        sample["label_errors"] = len(serrs)
        inputs["sample_labels_shards"] = {os.path.basename(p): sha(p) for p in spaths}
        inputs["fan_s0"], inputs["fan_s1"] = {"path": a.fan_s0, "sha256": sha(a.fan_s0)}, {"path": a.fan_s1, "sha256": sha(a.fan_s1)}
    meta = {"n_tokens": d.N, "n_logs": int(len(d.bt.uniq)), "estimator": "paired / single-arm log-cluster bootstrap, single-stage token mean, cluster log_name, B 2000, seed 0 (navsim_ci draws)",
            "label_errors": len(errs)}
    out = {"id": "CAP0_RESULT", "criteria": "CAPABILITY_CRITERIA.md @ 22c29248 (bars unchanged)", "tier": S.TIER_PRIMARY, "evidence_class": "MEASURED (ours; inputs pinned by sha256 below)",
           "scope": "A1 (nt-a1-s0, ckpt_ema_12478, R8_LEGAL, inference seeds s0 and s1) and the logged human; a re-analysis, no model, no new NAVSIM scoring",
           "meta": meta, "inputs": inputs, "x2_tieout": tie, "navtest": res, "sample_tier": sample,
           "unavailable": {"CAP-7 navtest": "no fan on navtest", "CAP-8 regret/percentile navtest": "no fan on navtest", "CAP-8 jerk": "A3", "CAP-6 yellow": "A1 (frames carry is_red only)",
                           "CAP-6 PhysicalAI T1 secondary": "A5", "CAP-5 PhysicalAI secondary": "no banked T1 rollout"}}
    os.makedirs(a.out, exist_ok=True)
    S.dump_json(out, os.path.join(a.out, "CAP0_RESULT.json"))
    open(os.path.join(a.out, "CAP0_REPORT.md"), "w", encoding="utf-8").write(render(res, sample, meta))
    print("ZZCAP0 done tokens", d.N, "label_errors", len(errs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
