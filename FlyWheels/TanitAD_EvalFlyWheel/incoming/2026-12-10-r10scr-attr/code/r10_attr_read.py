#!/usr/bin/env python3
"""r10_attr_read -- the dev-box reader of the R10-SCR ATTRIBUTION read (selector vs decoder). CPU only. REUSES the arm-read machinery; no new estimator.

The attribution read is the R10-SCR arm read with exactly two differences: tag `ra`, and TANITAD_R10_EVAL_RANK=blended (R10-SCR's checkpoint, step 21,837, ranked by A1X-C's key).

    python r10_attr_read.py read --inputs navtest_inputs.json.gz --attr-s0 r8nt_ra_R8_LEGAL.csv --attr-s1 .. --heads-s0 <banked R10-SCR read> --heads-s1 ..
        --ctrl-s0 <A1X-C> --ctrl-s1 .. --arm-step 21837 --ctrl-step 21837 --f-inf-file F_INF_A1XC.json --a1xc-selection SELECTION_A1XC.json --run-dir <nt-r10scr-s0 pulled>
        --glive-json .. --glive-metrics .. --cap-labels-dir .. --heads-verdict R10_R10SCR_VERDICT.json --eq-json EQ_A1XC.json --reach-json r10_reach.json --reach-attr-json r10_reach_attr.json
        --tree-id <commit>+attr-<blob8> --k0pod-json K0_POD.json --families-dir <attr vs A1X-C> [--diag-json diag_progress_attr.json] --out-dir OUT

Writes OUT/R10_R10SCR_ATTR_VERDICT.json with
  (i)  attr_vs_a1xc  : `r10_read.read` unchanged (arm r10scr; paired log-cluster bootstrap, B 2000, seed 0, drive-level sensitivity; both inference seeds; sub-scores; four families;
                       CAP slices). Its sealed R10-SCR OUTCOME row is reported beside and decides nothing here (that table belongs to the R10-SCR card).
  (ii) attr_vs_heads : the SAME estimator (`r10_read._pair` over A1's pinned instrument) on attr minus the banked heads-rank read, on the same 12,146 tokens; sub-scores, CAP slices.
  the attribution OUTCOME (`r10_attr_rules.attr_outcome`) from (ii) only: SELECTOR-DOMINANT | DECODER-DOMINANT.
ESTIMATOR / QUESTION: paired log-cluster bootstrap; it answers 'another draw of LOGS' only (not another training run, not another inference run): R is read against F_inf and the
inference-seed spread beside it, and the outcome never says more than the card's two rows.
Controls (any False or NOT-SUPPLIED -> no verdict is quotable): K6 self-pair 0, shuffled pairing widens (both pairings), K0-POD identity, EQ-A1XC on the PATCHED tree, the eval-rank reach check,
the heads read equals its banked verdict, and the three-way identity delta(attr-A1XC) = delta(heads-A1XC) + delta(attr-heads).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.abspath(os.path.join(HERE, "..", "..", "2026-12-07-r10-arm-read", "code"))
for _p in (HERE, os.environ.get("R10_OLD_KIT_CODE", "") or OLD):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
import r10_read as R10R  # noqa: E402
import r10_rules as RR  # noqa: E402
import r10_attr_rules as AR  # noqa: E402

TIER = R10R.TIER
ESTIMATOR = R10R.ESTIMATOR
EQ_TOL_M = 1e-4
HEADS_BANK_TOL = 5e-4
IDENT_TOL = 1e-3


def _load_json(p):
    return json.load(open(p, encoding="utf-8"))


def _ctl(passed, **kw):
    return {"pass": passed, **kw}


def control_eq(eq_json, tree_id):
    if not eq_json or not os.path.exists(eq_json):
        return _ctl(None, note="NOT SUPPLIED: --eq-json (EQ-A1XC on the patched tree is a must-pass control)")
    j = _load_json(eq_json)
    mx = j.get("max_abs_m") or {}
    ok = bool(j.get("verdict") == "PASS" and j.get("tree_commit") == tree_id and j.get("n_tokens") == 20 and set(mx) >= {"R8_LEGAL", "R8_LEGAL_s1"}
              and all(float(v) <= EQ_TOL_M for v in mx.values()))
    return _ctl(ok, verdict=j.get("verdict"), tree_commit=j.get("tree_commit"), want_tree_id=tree_id, n_tokens=j.get("n_tokens"), max_abs_m=mx, tolerance_m=EQ_TOL_M,
                note="A1X-C's ckpt_ema_21837.pt re-rolled on SMOKE20 under the PATCHED tree reproduces A1X-C's banked plans to 1e-4 m at both inference seeds")


def control_reach(reach_json, reach_attr_json):
    if not (reach_json and os.path.exists(reach_json) and reach_attr_json and os.path.exists(reach_attr_json)):
        return _ctl(None, note="NOT SUPPLIED: --reach-json and --reach-attr-json (the eval-rank reach check is a must-pass control)")
    a, b = _load_json(reach_json), _load_json(reach_attr_json)
    names = {c["name"]: c["ok"] for c in b.get("checks", [])}
    need = ("env_is_blended", "model_eval", "scorer_is_attr_tree", "ranks_by_blended")
    ok = bool(a.get("verdict") == "PASS" and b.get("verdict") == "PASS" and all(names.get(n) is True for n in need))
    return _ctl(ok, arm_read_checks=a.get("verdict"), eval_rank_blended_checks=names, required=list(need), note="refusal ZZREFUSE_eval_rank_not_blended on the pod")


def control_heads_bank(heads_verdict, heads_vs_ctrl_deltas, registered=AR.HEADS_DELTA_VS_A1XC):
    if not heads_verdict or not os.path.exists(heads_verdict):
        return _ctl(None, note="NOT SUPPLIED: --heads-verdict (the banked R10_R10SCR_VERDICT.json of the heads read)")
    bk = _load_json(heads_verdict)["reads_x100"]["delta"]
    ok = all(abs(bk[s] - heads_vs_ctrl_deltas[s]) <= HEADS_BANK_TOL for s in RR.SEEDS)
    mean_now = sum(heads_vs_ctrl_deltas[s] for s in RR.SEEDS) / 2
    return _ctl(bool(ok and abs(mean_now - registered) <= 2e-3), banked=bk, read_now=heads_vs_ctrl_deltas, mean_now=mean_now, mean_registered=registered,
                note="the heads CSVs given are the banked R10-SCR read (delta vs A1X-C -2.183)")


ROLL_MIN_FRAC = 0.01   # MM 2026-12-10: the switch must change the plan (> 1e-3) on at least 1 % of tokens at EACH seed


def control_roll(diag_s0, diag_s1, min_frac=ROLL_MIN_FRAC):
    """`switch_reached_the_roll`: attr and heads are the same checkpoint at the same inference seed, so if the env switch never reached
    the roll the two seams are equal on every token. Both seeds' diag files are required; a missing one FAILS."""
    got = {}
    for s, d in (("s0", diag_s0), ("s1", diag_s1)):
        rr = (d or {}).get("reach_roll")
        if not rr:
            return _ctl(False, reason=f"diag for {s} not supplied (dev/r10_attr_pull_read.sh diag writes both seeds)")
        got[s] = rr
    ok = all(got[s]["frac_tokens_attr_ne_heads_gt_1e-3"] >= min_frac for s in got)
    return _ctl(bool(ok), min_frac=min_frac, per_seed=got)


def read_attr(spec: dict) -> dict:
    # (i) the arm-read machinery, unchanged; arm csv = the attribution read
    v1 = R10R.read({**spec, "arm": "r10scr", "arm_csv": spec["attr_csv"]})
    X, B = R10R.load_a1_read(spec.get("a1read_code", ""), spec.get("bars8_path", ""), spec.get("ci_path", ""))
    cfg = {**B.DEFAULT_CFG}
    ti = B.load_inputs(spec["inputs"])
    toks = sorted(ti.index)
    cl = [str(c) for c in ti.loc[toks]["log"]]
    expect, guards, req = set(toks), {}, spec.get("require_counts", True)
    ATTR = {s: X.read_arm(B, spec["attr_csv"][s], f"attr_{s}", expect, require_counts=req, guards=guards) for s in RR.SEEDS}
    HEADS = {s: X.read_arm(B, spec["heads_csv"][s], f"heads_{s}", expect, require_counts=req, guards=guards) for s in RR.SEEDS}
    CTRL = {s: X.read_arm(B, spec["ctrl_csv"][s], f"a1xc_{s}", expect, require_counts=req, guards=guards) for s in RR.SEEDS}
    P = lambda df: round(100.0 * float(df.loc[toks]["PDMS"].mean()), 4)   # noqa: E731
    reads = {"attr": {s: P(ATTR[s]) for s in RR.SEEDS}, "heads": {s: P(HEADS[s]) for s in RR.SEEDS}, "a1xc": {s: P(CTRL[s]) for s in RR.SEEDS}}
    # (ii) attr minus heads, same estimator, same tokens
    pairs = {s: R10R._pair(B, ATTR[s], HEADS[s], toks, cl, cfg, "PDMS") for s in RR.SEEDS}
    if any(p.get("status") != "OK" for p in pairs.values()):
        raise R10R.R10Refusal(f"the all-token paired PDMS interval attr minus heads is unavailable: {pairs}")
    deltas = {s: pairs[s]["delta_x100"] for s in RR.SEEDS}
    by_metric = {m: {s: R10R._pair(B, ATTR[s], HEADS[s], toks, cl, cfg, m) for s in RR.SEEDS} for m in RR.GUARD_METRICS}
    recs = R10R.load_cap_labels(spec["cap_labels_dir"])
    capr = R10R.cap_block(B, ATTR, HEADS, toks, cl, cfg, R10R.cap_slices(recs, toks), spec.get("sub_scores", True))
    oc = AR.attr_outcome(deltas, pairs)
    hv = {s: R10R._pair(B, HEADS[s], CTRL[s], toks, cl, cfg, "PDMS") for s in RR.SEEDS}
    av = {s: R10R._pair(B, ATTR[s], CTRL[s], toks, cl, cfg, "PDMS") for s in RR.SEEDS}
    hd = {s: hv[s]["delta_x100"] for s in RR.SEEDS}
    ad = {s: av[s]["delta_x100"] for s in RR.SEEDS}
    selfp = R10R._pair(B, ATTR["s0"], ATTR["s0"], toks, cl, cfg)
    shuf = HEADS["s0"].copy()
    shuf.index = list(reversed(list(shuf.index)))
    true_w, shuf_w = R10R._width(pairs["s0"]), R10R._width(R10R._pair(B, ATTR["s0"], shuf, toks, cl, cfg))
    bad = {k: v["status"] for k, v in guards.items() if v["status"] != "PASS"}
    controls = {k: v1["controls"][k] for k in ("K6_self_pair_zero", "K6_shuffled_pairing_widens", "K0_POD_identity_record", "F_inf_record_matches_the_control_reads",
                                              "F_inf_basis_is_A1XC_read_step", "read_step_is_A1XC_read_step", "scorer_count_guards")}
    controls["K6_self_pair_zero_attr_heads"] = _ctl(bool(selfp.get("status") == "OK" and selfp["delta_x100"] == 0.0 and selfp["log"]["lo"] == 0.0 and selfp["log"]["hi"] == 0.0), read=selfp)
    controls["K6_shuffled_pairing_widens_attr_heads"] = _ctl(bool(shuf_w > true_w), width_true=true_w, width_shuffled=shuf_w)
    controls["scorer_count_guards_attr_heads"] = _ctl(not bad, n_guards=len(guards), bad=bad)
    controls["three_way_identity"] = _ctl(bool(all(abs(ad[s] - (hd[s] + deltas[s])) <= IDENT_TOL for s in RR.SEEDS)), attr_minus_a1xc=ad, heads_minus_a1xc=hd, attr_minus_heads=deltas,
                                          note="paired means add: delta(attr-A1X-C) = delta(heads-A1X-C) + delta(attr-heads)")
    controls["heads_read_equals_its_banked_verdict"] = control_heads_bank(spec.get("heads_verdict", ""), hd, float(spec.get("heads_delta_registered", AR.HEADS_DELTA_VS_A1XC)))
    controls["EQ_A1XC_on_the_patched_tree"] = control_eq(spec.get("eq_json", ""), spec.get("tree_id", ""))
    controls["eval_rank_reach_check"] = control_reach(spec.get("reach_json", ""), spec.get("reach_attr_json", ""))
    _dj = spec.get("diag_json") or ""
    _dj1 = _dj[:-5] + "_s1.json" if _dj.endswith(".json") else ""
    controls["switch_reached_the_roll"] = control_roll(_load_json(_dj) if _dj and os.path.exists(_dj) else None,
                                                       _load_json(_dj1) if _dj1 and os.path.exists(_dj1) else None)
    failed = [k for k, c in controls.items() if c.get("pass") is not True]    # a control that was not supplied / not checked is NOT a pass
    # reported beside, deciding nothing
    ep = by_metric["EP"]
    diag = _load_json(spec["diag_json"]) if spec.get("diag_json") and os.path.exists(spec["diag_json"]) else None
    pi_list = []
    for m in ("PDMS",) + RR.GUARD_METRICS:
        for s in RR.SEEDS:
            r = pairs[s] if m == "PDMS" else by_metric[m][s]
            if r["log"]["hi"] < 0:
                pi_list.append({"row": f"attr minus heads, all tokens {m} {s}", "delta_x100": r["delta_x100"], "ci_log": [r["log"]["lo"], r["log"]["hi"]], "ci_drive": r["drive"], "n": r["n"]})
    for name, r in capr.items():
        for s in RR.SEEDS:
            p = r["pdms"][s]
            if p.get("status") == "OK" and p["log"]["hi"] < 0:
                pi_list.append({"row": f"attr minus heads, {name} PDMS {s}", "n": r["n"], "delta_x100": p["delta_x100"], "ci_log": [p["log"]["lo"], p["log"]["hi"]], "ci_drive": p["drive"]})
    res = {"id": "R10SCR_ATTR_VERDICT", "arm": "r10scr", "run": v1["run"], "variant": "attribution read: R10-SCR ckpt_ema_21837 ranked by A1X-C's key (TANITAD_R10_EVAL_RANK=blended), tag ra",
           "sealed": spec.get("sealed", "PREREG_R10SCR_ATTR.md (DRAFT until the MM seals it)"), "tier": TIER, "estimator": ESTIMATOR,
           "evidence_class": "MEASURED (artifact paths in `inputs`)",
           "inputs": {"attr_csv": spec["attr_csv"], "heads_csv": spec["heads_csv"], "ctrl_csv": spec["ctrl_csv"], "inputs": spec["inputs"], "tree_id": spec.get("tree_id"),
                      "eq_json": spec.get("eq_json"), "reach_json": spec.get("reach_json"), "reach_attr_json": spec.get("reach_attr_json")},
           "checkpoint": {"step": int(spec["arm_step"]), "ctrl_step": int(spec["ctrl_step"]), "matched": True},
           "reads_x100": reads,
           "quantity": "R = mean over the two inference seeds of (PDMS_attr - PDMS_heads) x100, paired on the 12,146 navtest tokens",
           "attribution": (oc if not failed else {**oc, "WITHHELD": "a control did not read its known value: " + ", ".join(failed)}),
           "attr_vs_heads": {"paired_all_tokens": {"PDMS": pairs, **{m: by_metric[m] for m in RR.GUARD_METRICS}}, "cap_slices": capr,
                             "F_inf_x100": float(_load_json(spec["f_inf_file"])["F_inf"]),
                             "inference_seed_spread_of_R": abs(deltas["s0"] - deltas["s1"]),
                             "note": "the interval answers 'another draw of LOGS'; the spread between the two seeds' deltas is the inference-variance read beside it"},
           "attr_vs_a1xc": {k: v1[k] for k in ("reads_x100", "paired_all_tokens", "lever_pass", "metric_guard", "cap_guard", "cap_slices", "families", "run_record", "fail_build",
                                               "outcome", "outcome_inputs", "pi_list_every_separated_worse_row", "checkpoint")},
           "attr_vs_a1xc_outcome_note": "the R10-SCR card's outcome row (PASS/NULL/ADVERSE/FAIL-BUILD) for the attribution read is reported beside and decides nothing here",
           "beside_deciding_nothing": {"EP_delta_attr_minus_heads_x100": {s: ep[s]["delta_x100"] for s in RR.SEEDS},
                                       "EP_delta_attr_minus_a1xc_x100": {s: v1["paired_all_tokens"]["EP"][s]["delta_x100"] for s in RR.SEEDS},
                                       "selected_plan_length": diag if diag is not None else {"status": "NOT SUPPLIED", "reason": "run dev/r10_attr_pull_read.sh diag (diag_progress_attr.py on the three seam files) and pass --diag-json"},
                                       "four_families_attr_vs_a1xc": v1["families"]},
           "pi_list_attr_vs_heads_every_separated_worse_row": pi_list, "controls": controls, "failed_controls": failed,
           "heads_delta_vs_a1xc_registered": float(spec.get("heads_delta_registered", AR.HEADS_DELTA_VS_A1XC)),
           "claim_status": "an attribution read of ONE checkpoint at ONE training seed: it localises where this run's loss sits (rank key or decoder), it does not say the lever works or fails elsewhere (H-ESTIM-SEED-1)"}
    res["presentable"] = bool(not failed and v1["families"]["complete"] and not spec.get("dry_standin"))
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
    for k in ("attr-s0", "attr-s1", "heads-s0", "heads-s1", "ctrl-s0", "ctrl-s1", "f-inf-file", "a1xc-selection", "run-dir", "cap-labels-dir", "out-dir", "glive-json", "glive-metrics"):
        r.add_argument(f"--{k}", required=True)
    r.add_argument("--arm-step", required=True, type=int)
    r.add_argument("--ctrl-step", required=True, type=int)
    for k in ("families-dir", "k0pod-json", "heads-verdict", "eq-json", "reach-json", "reach-attr-json", "tree-id", "diag-json", "a1read-code", "bars8-path", "ci-path"):
        r.add_argument(f"--{k}", default="")
    r.add_argument("--dry-standin", action="store_true")
    r.add_argument("--no-sub-scores", action="store_true")
    r.add_argument("--no-require-counts", action="store_true")
    r.add_argument("--expect-n", type=int, default=12146)
    a = ap.parse_args(argv)
    spec = {"inputs": a.inputs, "attr_csv": {"s0": a.attr_s0, "s1": a.attr_s1}, "heads_csv": {"s0": a.heads_s0, "s1": a.heads_s1}, "ctrl_csv": {"s0": a.ctrl_s0, "s1": a.ctrl_s1},
            "arm_step": a.arm_step, "ctrl_step": a.ctrl_step, "f_inf_file": a.f_inf_file, "a1xc_selection": a.a1xc_selection, "run_dir": a.run_dir, "glive_json": a.glive_json,
            "glive_metrics": a.glive_metrics, "cap_labels_dir": a.cap_labels_dir, "families_dir": a.families_dir, "k0pod_json": a.k0pod_json, "heads_verdict": a.heads_verdict,
            "eq_json": a.eq_json, "reach_json": a.reach_json, "reach_attr_json": a.reach_attr_json, "tree_id": a.tree_id, "diag_json": a.diag_json, "dry_standin": a.dry_standin,
            "sub_scores": not a.no_sub_scores, "require_counts": not a.no_require_counts, "expect_n": a.expect_n, "a1read_code": a.a1read_code, "bars8_path": a.bars8_path, "ci_path": a.ci_path}
    try:
        res = read_attr(spec)
    except (R10R.R10Refusal, ValueError) as e:
        print(f"[r10_attr_read] REFUSED: {e}", file=sys.stderr)
        return 2
    except Exception as e:   # noqa: BLE001
        if type(e).__name__ == "ReadRefusal":
            print(f"[r10_attr_read] REFUSED: {e}", file=sys.stderr)
            return 2
        raise
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, "R10_R10SCR_ATTR_VERDICT.json")
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1, default=R10R._jd)
    print(json.dumps({"outcome": res["attribution"]["outcome"], "R_x100": res["attribution"]["R_x100"], "status": res["status"], "presentable": res["presentable"], "out": path}))
    return 0 if res["status"] == "OK" else 3


if __name__ == "__main__":
    sys.exit(main())
