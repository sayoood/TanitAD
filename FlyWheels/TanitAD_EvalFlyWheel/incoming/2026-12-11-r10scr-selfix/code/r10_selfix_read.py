#!/usr/bin/env python3
"""r10_selfix_read -- the dev-box reader of the R10-SCR-SELFIX read (zero-training selector fix, two arms). CPU only. REUSES the arm-read / attribution machinery; no new estimator.

The read is the attribution read with the rank key changed: the SAME R10-SCR checkpoint (step 21,837), navtest 12,146 tokens, two inference seeds, read under
  sv = G  TANITAD_R10_EVAL_RANK=veto      (blended, with NC/DAC-failing candidates removed; fallback blended)
  sp = P  TANITAD_R10_EVAL_RANK=ep_geom   (the heads' aggregate with EP replaced by path length / fan max)
and compared with `attr` = the same checkpoint ranked by `blended` (banked by the attribution read, 84.1148 / 84.0838).

    python r10_selfix_read.py read --inputs navtest_inputs.json.gz --attr-s0 .. --attr-s1 .. --ctrl-s0 <A1X-C> --ctrl-s1 .. --arm-step 21837 --ctrl-step 21837
        --f-inf-file F_INF_A1XC.json --a1xc-selection SELECTION_A1XC.json --run-dir <nt-r10scr-s0 pulled> --glive-json .. --glive-metrics .. --cap-labels-dir .. --attr-verdict R10_R10SCR_ATTR_VERDICT.json
        --tree-id <commit>_selfix_<blob8> --k0pod-json K0_POD.json
        --sv-s0 .. --sv-s1 .. --sv-eq-json .. --sv-reach-json .. --sv-reach-selfix-json .. --sv-diag-json .. --sv-stats-json .. --sv-fam-a1xc-dir .. --sv-fam-attr-dir ..
        --sp-s0 .. (same, `--sp-*`) --out-dir OUT

Writes OUT/R10_R10SCR_SELFIX_VERDICT.json with `selfix` (the read-level outcome, per-arm rows, winner, named next arm; PREREG_R10SCR_SELFIX sec. 3), per-arm blocks
(`arms.sv`, `arms.sp`: D_X per seed paired vs attr, sub-scores, CAP slices, X minus A1X-C, four families X minus attr, selected-plan length, veto / fallback / floor rates, every
separated-worse row, controls) and the shared controls. ESTIMATOR / QUESTION: paired log-cluster bootstrap; it answers 'another draw of LOGS' only (not another training run, not another
inference run): D is read against F_inf and the inference-seed spread beside it.
Controls (any False or NOT SUPPLIED -> no verdict is quotable): K6 self-pair 0 and shuffled pairing widens (per arm vs attr), K0-POD identity, scorer count guards on every score set, the attr re-read
check (the banked attr seam is the comparator; its scores equal its banked verdict within 5e-4 per seed), EQ-A1XC on the patched tree in the arm's mode, the per-mode reach check,
`switch_reached_the_roll` (the arm's seam differs from the attr seam on >= 1 token at each seed).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.abspath(os.path.join(HERE, "..", "..", "2026-12-07-r10-arm-read", "code"))
for _p in (HERE, os.environ.get("R10_OLD_KIT_CODE", "") or OLD):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
import r10_read as R10R  # noqa: E402
import r10_rules as RR  # noqa: E402
import r10_selfix_rules as SR  # noqa: E402

TIER = R10R.TIER
ESTIMATOR = R10R.ESTIMATOR
EQ_TOL_M = 1e-4
ATTR_BANK_TOL = 5e-4
SUB_METRICS = ("NC", "DAC", "TTC", "EP", "C")


def _load_json(p):
    return json.load(open(p, encoding="utf-8"))


def _ctl(passed, **kw):
    return {"pass": passed, **kw}


def control_eq(eq_json, tree_id):
    if not eq_json or not os.path.exists(eq_json):
        return _ctl(None, note="NOT SUPPLIED: the arm's EQ-A1XC json (a must-pass control)")
    j = _load_json(eq_json)
    mx = j.get("max_abs_m") or {}
    ok = bool(j.get("verdict") == "PASS" and j.get("tree_commit") == tree_id and j.get("n_tokens") == 20 and set(mx) >= {"R8_LEGAL", "R8_LEGAL_s1"}
              and all(float(v) <= EQ_TOL_M for v in mx.values()))
    return _ctl(ok, verdict=j.get("verdict"), tree_commit=j.get("tree_commit"), want_tree_id=tree_id, n_tokens=j.get("n_tokens"), max_abs_m=mx, tolerance_m=EQ_TOL_M,
                note="A1X-C's ckpt_ema_21837.pt re-rolled on SMOKE20 under the PATCHED tree in this arm's mode reproduces A1X-C's banked plans to 1e-4 m at both inference seeds (no heads: every mode is the identity)")


def control_reach(arm, reach_json, reach_selfix_json):
    mode = SR.ARM_MODE[arm]
    if not (reach_json and os.path.exists(reach_json) and reach_selfix_json and os.path.exists(reach_selfix_json)):
        return _ctl(None, note="NOT SUPPLIED: the arm's --reach-json and --reach-selfix-json (the per-mode reach check is a must-pass control)")
    a, b = _load_json(reach_json), _load_json(reach_selfix_json)
    names = {c["name"]: c["ok"] for c in b.get("checks", [])}
    need = [f"env_is_{mode}", "model_eval", "scorer_is_selfix_tree", f"ranks_by_{mode}"]
    if mode == "ep_geom":
        need.append("floor_matches_quote")
    ok = bool(a.get("verdict") == "PASS" and b.get("verdict") == "PASS" and b.get("mode") == mode and all(names.get(n) is True for n in need))
    return _ctl(ok, arm_read_checks=a.get("verdict"), mode=b.get("mode"), want_mode=mode, eval_rank_checks=names, required=need, note=f"refusal ZZREFUSE_eval_rank_not_{mode} on the pod")


def control_attr_bank(attr_verdict, attr_reads):
    """the attr CSVs given ARE the banked attribution read: their PDMS x100 equal the banked verdict's `reads_x100.attr` within 5e-4 per seed."""
    if not attr_verdict or not os.path.exists(attr_verdict):
        return _ctl(None, note="NOT SUPPLIED: --attr-verdict (the banked R10_R10SCR_ATTR_VERDICT.json of the attribution read)")
    bk = _load_json(attr_verdict)["reads_x100"]["attr"]
    ok = all(abs(float(bk[s]) - float(attr_reads[s])) <= ATTR_BANK_TOL for s in SR.SEEDS)
    return _ctl(bool(ok), banked=bk, read_now=attr_reads, tolerance=ATTR_BANK_TOL, note="the comparator is the banked attr read; it must reproduce its own verdict")


def control_roll(diag_s0, diag_s1):
    """`switch_reached_the_roll` (card sec. 4 (2)): the arm's seam differs from the attr seam (max |pose diff| > 1e-3) on >= 1 token at EACH seed. A missing diag FAILS."""
    got = {}
    for s, d in (("s0", diag_s0), ("s1", diag_s1)):
        rr = (d or {}).get("reach_roll")
        if not rr:
            return _ctl(False, reason=f"diag for {s} not supplied (dev/r10_selfix_pull_read.sh diag writes both seeds)")
        got[s] = rr
    ok = all(int(got[s]["n_tokens_x_ne_attr_gt_1e-3"]) >= 1 for s in got)
    return _ctl(bool(ok), min_tokens=1, per_seed=got)


def families_block_vs(fdir, arm_label, cmp_label):
    """summarise paired_families_navsim.py outputs `families_<ARM>_minus_<CMP>_<seed>.json` (arm minus attr, per inference seed); same reading as r10_read.families_block."""
    out = {"complete": False, "estimator": "paired log-cluster bootstrap via refav1_arm._paired_families (B 2000, seed 0); NavSim tier T1", "per_seed": {}}
    if not fdir or not os.path.isdir(fdir):
        out["reason"] = "families dir not supplied: run dev/r10_selfix_pull_read.sh families"
        out["families"] = {f: {"status": "NOT COMPUTED", "reason": out["reason"], "n": None} for f in R10R.FAMS}
        return out
    ok = True
    for s in RR.SEEDS:
        p = os.path.join(fdir, f"families_{arm_label}_minus_{cmp_label}_{R10R.SEED_ARM[s]}.json")
        if not os.path.exists(p):
            out["per_seed"][s] = {"status": "NOT COMPUTED", "reason": f"missing {os.path.basename(p)}"}
            ok = False
            continue
        j = _load_json(p)
        ok = ok and j.get("status") == "OK"
        fam = (j.get("paired") or {}).get("families") or {}
        out["per_seed"][s] = {"status": j.get("status"), "n_tokens": j.get("n_tokens"), "n_log_clusters": j.get("n_log_clusters"), "controls": j.get("controls"),
                              "paired": {k.upper(): v for k, v in fam.items()}, "unavailable": j.get("unavailable") or {}, "direction": j.get("direction")}
    out["complete"] = bool(ok)
    out["families"] = {}
    for f in R10R.FAMS:
        have = {s: v for s, v in out["per_seed"].items() if v.get("status") == "OK"}
        if f == "STRATEGIC":
            u = next((v["unavailable"].get("strategic") for v in have.values() if v.get("unavailable")), None)
            out["families"][f] = u or {"status": "NOT COMPUTED", "reason": "no families file", "n": None}
        else:
            out["families"][f] = {s: v["paired"].get(f, "NOT COMPUTED") for s, v in have.items()} or {"status": "NOT COMPUTED", "reason": "no families file"}
    return out


def _rates(stats):
    if not stats:
        return {"status": "NOT SUPPLIED", "reason": "the pod's TANITAD_R10_SELFIX_STATS counters were not pulled (selfix_stats.json of the FULL roll)"}
    rows = max(int(stats.get("rows", 0)), 1)
    cands = max(int(stats.get("cands", 0)), 1)
    return {"rows_seen_both_seeds_pooled": int(stats.get("rows", 0)), "veto_rate_candidates": stats.get("veto_cands", 0) / cands, "rows_with_any_veto": stats.get("veto_rows_any", 0) / rows,
            "fallback_rate_rows": stats.get("fallback_rows", 0) / rows, "ep_floor_rate_rows": stats.get("floor_rows", 0) / rows,
            "note": "counters are pooled over the two inference seeds of one process (both see the same 12,146 rows); a rate not meaningful for the arm is 0 by construction"}


def read_arm_block(arm, spec, ctx):
    """everything about ONE arm X: D_X vs attr (the deciding quantity), beside items, the arm's controls."""
    B, X, toks, cl, cfg, ATTR, CTRL, guards = (ctx[k] for k in ("B", "X", "toks", "cl", "cfg", "ATTR", "CTRL", "guards"))
    req = spec.get("require_counts", True)
    ARMD = {s: X.read_arm(B, spec["x_csv"][arm][s], f"{arm}_{s}", set(toks), require_counts=req, guards=guards) for s in RR.SEEDS}
    pairs = {s: R10R._pair(B, ARMD[s], ATTR[s], toks, cl, cfg, "PDMS") for s in RR.SEEDS}
    if any(p.get("status") != "OK" for p in pairs.values()):
        raise R10R.R10Refusal(f"the all-token paired PDMS interval {arm} minus attr is unavailable: {pairs}")
    deltas = {s: pairs[s]["delta_x100"] for s in RR.SEEDS}
    row = SR.arm_outcome(deltas, pairs)
    by_metric = {m: {s: R10R._pair(B, ARMD[s], ATTR[s], toks, cl, cfg, m) for s in RR.SEEDS} for m in SUB_METRICS}
    P = lambda df: round(100.0 * float(df.loc[toks]["PDMS"].mean()), 4)   # noqa: E731
    reads = {s: P(ARMD[s]) for s in RR.SEEDS}
    recs = R10R.load_cap_labels(spec["cap_labels_dir"])
    capr = R10R.cap_block(B, ARMD, ATTR, toks, cl, cfg, R10R.cap_slices(recs, toks), spec.get("sub_scores", True))
    # (i) the arm minus A1X-C: the arm-read machinery unchanged (beside; its R10-SCR outcome row decides nothing here)
    v1 = R10R.read({**spec, "arm": "r10scr", "arm_csv": spec["x_csv"][arm], "families_dir": (spec.get("fam_a1xc_dir") or {}).get(arm, "")})
    # controls of this arm
    selfp = R10R._pair(B, ARMD["s0"], ARMD["s0"], toks, cl, cfg)
    shuf = ATTR["s0"].copy()
    shuf.index = list(reversed(list(shuf.index)))
    true_w, shuf_w = R10R._width(pairs["s0"]), R10R._width(R10R._pair(B, ARMD["s0"], shuf, toks, cl, cfg))
    dj = (spec.get("diag_json") or {}).get(arm, "") or ""
    dj1 = dj[:-5] + "_s1.json" if dj.endswith(".json") else ""
    diag = _load_json(dj) if dj and os.path.exists(dj) else None
    diag1 = _load_json(dj1) if dj1 and os.path.exists(dj1) else None
    ctl = {"K6_self_pair_zero": _ctl(bool(selfp.get("status") == "OK" and selfp["delta_x100"] == 0.0 and selfp["log"]["lo"] == 0.0 and selfp["log"]["hi"] == 0.0), read=selfp),
           "K6_shuffled_pairing_widens": _ctl(bool(shuf_w > true_w), width_true=true_w, width_shuffled=shuf_w),
           "EQ_A1XC_in_this_mode_on_the_patched_tree": control_eq((spec.get("eq_json") or {}).get(arm, ""), spec.get("tree_id", "")),
           "eval_rank_reach_check": control_reach(arm, (spec.get("reach_json") or {}).get(arm, ""), (spec.get("reach_selfix_json") or {}).get(arm, "")),
           "switch_reached_the_roll": control_roll(diag, diag1)}
    stats = _load_json(spec["stats_json"][arm]) if (spec.get("stats_json") or {}).get(arm) and os.path.exists(spec["stats_json"][arm]) else None
    pi = []
    for m in ("PDMS",) + SUB_METRICS:
        for s in RR.SEEDS:
            r = pairs[s] if m == "PDMS" else by_metric[m][s]
            if r.get("status") == "OK" and r["log"]["hi"] < 0:
                pi.append({"row": f"{arm} minus attr, all tokens {m} {s}", "delta_x100": r["delta_x100"], "ci_log": [r["log"]["lo"], r["log"]["hi"]], "ci_drive": r["drive"], "n": r["n"]})
    for name, r in capr.items():
        for s in RR.SEEDS:
            p = r["pdms"][s]
            if p.get("status") == "OK" and p["log"]["hi"] < 0:
                pi.append({"row": f"{arm} minus attr, {name} PDMS {s}", "n": r["n"], "delta_x100": p["delta_x100"], "ci_log": [p["log"]["lo"], p["log"]["hi"]], "ci_drive": p["drive"]})
            for c, q in (r.get("sub_scores_beside", {}).get(s, {}) or {}).items():
                if q.get("status") == "OK" and q["log"]["hi"] < 0:
                    pi.append({"row": f"{arm} minus attr, {name} {c} {s}", "n": r["n"], "delta_x100": q["delta_x100"], "ci_log": [q["log"]["lo"], q["log"]["hi"]], "ci_drive": q["drive"]})
    fam = families_block_vs((spec.get("fam_attr_dir") or {}).get(arm, ""), f"{arm.upper()}", "ATTR")
    blk = {"arm": arm, "arm_name": SR.ARM_NAME[arm], "mode": SR.ARM_MODE[arm], "reads_x100": reads, "outcome_row": row,
           "paired_vs_attr": {"PDMS": pairs, **{m: by_metric[m] for m in SUB_METRICS}}, "cap_slices_vs_attr": capr,
           "inference_seed_spread_of_D": abs(deltas["s0"] - deltas["s1"]),
           "vs_a1xc_beside": {k: v1[k] for k in ("reads_x100", "paired_all_tokens", "families", "cap_slices", "pi_list_every_separated_worse_row")},
           "vs_a1xc_note": "two runs, one seed each: read against H-ESTIM-SEED-1; decides nothing",
           "four_families_vs_attr": fam, "selected_plan_length": {"s0": diag, "s1": diag1} if diag else {"status": "NOT SUPPLIED", "reason": "run dev/r10_selfix_pull_read.sh diag"},
           "rates": _rates(stats), "pi_list_every_separated_worse_row": pi, "controls": ctl,
           "v1_controls": {k: v1["controls"][k] for k in ("K0_POD_identity_record", "scorer_count_guards", "F_inf_record_matches_the_control_reads", "F_inf_basis_is_A1XC_read_step",
                                                         "read_step_is_A1XC_read_step")}}
    return blk, v1


def read_selfix(spec: dict) -> dict:
    X, B = R10R.load_a1_read(spec.get("a1read_code", ""), spec.get("bars8_path", ""), spec.get("ci_path", ""))
    cfg = {**B.DEFAULT_CFG}
    ti = B.load_inputs(spec["inputs"])
    toks = sorted(ti.index)
    cl = [str(c) for c in ti.loc[toks]["log"]]
    guards, req = {}, spec.get("require_counts", True)
    ATTR = {s: X.read_arm(B, spec["attr_csv"][s], f"attr_{s}", set(toks), require_counts=req, guards=guards) for s in RR.SEEDS}
    CTRL = {s: X.read_arm(B, spec["ctrl_csv"][s], f"a1xc_{s}", set(toks), require_counts=req, guards=guards) for s in RR.SEEDS}
    P = lambda df: round(100.0 * float(df.loc[toks]["PDMS"].mean()), 4)   # noqa: E731
    attr_reads = {s: P(ATTR[s]) for s in RR.SEEDS}
    ctx = {"B": B, "X": X, "toks": toks, "cl": cl, "cfg": cfg, "ATTR": ATTR, "CTRL": CTRL, "guards": guards}
    arms, v1s = {}, {}
    for a in SR.ARMS:
        arms[a], v1s[a] = read_arm_block(a, spec, ctx)
    shared = {"attr_read_equals_its_banked_verdict": control_attr_bank(spec.get("attr_verdict", ""), attr_reads)}
    bad = {k: v["status"] for k, v in guards.items() if v["status"] != "PASS"}
    shared["scorer_count_guards_all_score_sets"] = _ctl(not bad, n_guards=len(guards), bad=bad)
    shared["K0_POD_identity_record"] = v1s["sv"]["controls"]["K0_POD_identity_record"]
    shared["F_inf_record_matches_the_control_reads"] = v1s["sv"]["controls"]["F_inf_record_matches_the_control_reads"]
    shared["read_step_is_A1XC_read_step"] = v1s["sv"]["controls"]["read_step_is_A1XC_read_step"]
    controls = {k: dict(v, scope="shared") for k, v in shared.items()}
    for a in SR.ARMS:
        for k, v in arms[a]["controls"].items():
            controls[f"{a}.{k}"] = v
        for k in ("K0_POD_identity_record", "scorer_count_guards"):
            controls[f"{a}.{k}"] = arms[a]["v1_controls"][k]
    failed = [k for k, c in controls.items() if c.get("pass") is not True]    # a control that was not supplied / not checked is NOT a pass
    rd = SR.read_outcome({a: arms[a]["outcome_row"] for a in SR.ARMS})
    fam_ok = all(arms[a]["four_families_vs_attr"]["complete"] for a in SR.ARMS)
    res = {"id": "R10SCR_SELFIX_VERDICT", "arm": "r10scr", "variant": "selector-fix read: R10-SCR ckpt_ema_21837 ranked by `veto` (sv) and `ep_geom` (sp), compared with the banked `blended` read (attr)",
           "sealed": spec.get("sealed", "PREREG_R10SCR_SELFIX.md (SEALED by the MM 2026-12-10)"), "tier": TIER, "estimator": ESTIMATOR, "evidence_class": "MEASURED (artifact paths in `inputs`)",
           "inputs": {"attr_csv": spec["attr_csv"], "x_csv": spec["x_csv"], "ctrl_csv": spec["ctrl_csv"], "inputs": spec["inputs"], "tree_id": spec.get("tree_id"),
                      "eq_json": spec.get("eq_json"), "reach_json": spec.get("reach_json"), "reach_selfix_json": spec.get("reach_selfix_json")},
           "checkpoint": {"step": int(spec["arm_step"]), "ctrl_step": int(spec["ctrl_step"]), "matched": True},
           "reads_x100": {"attr": attr_reads, "a1xc": {s: P(CTRL[s]) for s in RR.SEEDS}, **{a: arms[a]["reads_x100"] for a in SR.ARMS}},
           "quantity": "D_X(s) = PDMS(X, seed s) - PDMS(attr, seed s), x100, paired on the 12,146 navtest tokens; X = G (veto) and P (ep_geom)",
           "selfix": (rd if not failed else {**rd, "WITHHELD": "a control did not read its known value: " + ", ".join(failed)}),
           "arms": arms, "F_inf_x100": float(_load_json(spec["f_inf_file"])["F_inf"]), "controls": controls, "failed_controls": failed,
           "claim_status": ("a selector-fix read of ONE checkpoint at ONE training seed on fixed weights: it says whether a zero-training rank key recovers the progress the heads' choices "
                            "gave up; it does not say the R10-SCR TRAINING lever helps, and a comparison with A1X-C is two runs with one seed each (H-ESTIM-SEED-1)"),
           "cannot_say": ["the R10-SCR training lever helps", "anything against A1X-C as a decision", "that a TUNED calibration would not work (G's 0.5 and P's normaliser are fixed by convention)"]}
    res["presentable"] = bool(not failed and fam_ok and not spec.get("dry_standin"))
    res["status"] = "OK" if not failed else "STOPPED_CONTROL_FAILED"
    if failed:
        res["verdict_withheld_reason"] = "a control did not read its known value (or was not supplied): no verdict may be quoted"
    if spec.get("dry_standin"):
        res["WARNING"] = "DRY RUN on STAND-IN data. NOT A RESULT. Never quote."
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("read")
    r.add_argument("--inputs", required=True)
    for k in ("attr-s0", "attr-s1", "ctrl-s0", "ctrl-s1", "f-inf-file", "a1xc-selection", "run-dir", "cap-labels-dir", "out-dir", "glive-json", "glive-metrics",
              "sv-s0", "sv-s1", "sp-s0", "sp-s1"):
        r.add_argument(f"--{k}", required=True)
    r.add_argument("--arm-step", required=True, type=int)
    r.add_argument("--ctrl-step", required=True, type=int)
    for k in ("k0pod-json", "attr-verdict", "tree-id", "a1read-code", "bars8-path", "ci-path"):
        r.add_argument(f"--{k}", default="")
    for a in SR.ARMS:
        for k in ("eq-json", "reach-json", "reach-selfix-json", "diag-json", "stats-json", "fam-a1xc-dir", "fam-attr-dir"):
            r.add_argument(f"--{a}-{k}", default="")
    r.add_argument("--dry-standin", action="store_true")
    r.add_argument("--no-sub-scores", action="store_true")
    r.add_argument("--no-require-counts", action="store_true")
    r.add_argument("--expect-n", type=int, default=12146)
    a = ap.parse_args(argv)
    g = lambda arm, k: getattr(a, f"{arm}_{k}")   # noqa: E731
    spec = {"inputs": a.inputs, "attr_csv": {"s0": a.attr_s0, "s1": a.attr_s1}, "ctrl_csv": {"s0": a.ctrl_s0, "s1": a.ctrl_s1},
            "x_csv": {arm: {"s0": g(arm, "s0"), "s1": g(arm, "s1")} for arm in SR.ARMS},
            "arm_step": a.arm_step, "ctrl_step": a.ctrl_step, "f_inf_file": a.f_inf_file, "a1xc_selection": a.a1xc_selection, "run_dir": a.run_dir, "glive_json": a.glive_json,
            "glive_metrics": a.glive_metrics, "cap_labels_dir": a.cap_labels_dir, "k0pod_json": a.k0pod_json, "attr_verdict": a.attr_verdict, "tree_id": a.tree_id,
            "eq_json": {arm: g(arm, "eq_json") for arm in SR.ARMS}, "reach_json": {arm: g(arm, "reach_json") for arm in SR.ARMS},
            "reach_selfix_json": {arm: g(arm, "reach_selfix_json") for arm in SR.ARMS}, "diag_json": {arm: g(arm, "diag_json") for arm in SR.ARMS},
            "stats_json": {arm: g(arm, "stats_json") for arm in SR.ARMS}, "fam_a1xc_dir": {arm: g(arm, "fam_a1xc_dir") for arm in SR.ARMS},
            "fam_attr_dir": {arm: g(arm, "fam_attr_dir") for arm in SR.ARMS}, "dry_standin": a.dry_standin, "sub_scores": not a.no_sub_scores,
            "require_counts": not a.no_require_counts, "expect_n": a.expect_n, "a1read_code": a.a1read_code, "bars8_path": a.bars8_path, "ci_path": a.ci_path}
    try:
        res = read_selfix(spec)
    except (R10R.R10Refusal, ValueError) as e:
        print(f"[r10_selfix_read] REFUSED: {e}", file=sys.stderr)
        return 2
    except Exception as e:   # noqa: BLE001
        if type(e).__name__ == "ReadRefusal":
            print(f"[r10_selfix_read] REFUSED: {e}", file=sys.stderr)
            return 2
        raise
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, "R10_R10SCR_SELFIX_VERDICT.json")
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1, default=R10R._jd)
    print(json.dumps({"outcome": res["selfix"]["outcome"], "arm_outcomes": res["selfix"]["arm_outcomes"], "mean_D_x100": res["selfix"]["mean_D_x100"], "status": res["status"],
                      "presentable": res["presentable"], "out": path}))
    return 0 if res["status"] == "OK" else 3


if __name__ == "__main__":
    sys.exit(main())
