#!/usr/bin/env python3
"""gatek_read -- the read of E-GATE-K (PREREG_A1_GATE_SCALE.md sha256 d449a8fb7ce923ad4a7ed6b954107131bfc6de0a6452b7c96c48489b619be01a).

Is A1 (ckpt_ema_12478.pt) under-using its grounded ``bev_wp`` branch?  Scale the four trained gates by k in {0.5, 2, 4} at inference, score the
2,089-token navtrain selection sample at inference seeds 0 and 1, and compare each k arm with the registered k = 1 read of the same snapshot
(``results/selection_pod/scores/r8sel_ema12478_R8_LEGAL{,_s1}/``).  Reuses ``x2_read.py`` (``read_arm`` count guards, ``load_bars8``) and
``navsim_bars8.pair_record``; nothing is re-implemented.  Written BEFORE any scaled-gate number exists.

  D_k = PDMS(k) - PDMS(1) x100, two-seed mean.  Per seed: paired log-cluster bootstrap (B 2000, seed 0, cluster log_name, sensitivity nuplan_drive).
  SEPARATED (above / below 0) = the interval excludes 0 at log level AND at drive level where the drive level is OK (a drive level that CANNOT-RULE
  is NOT separated), at BOTH inference seeds, on the same side.   F = |PDMS_s0(1) - PDMS_s1(1)|;   T = max(2F, 0.5).
  UNDER-USED   some k in {2, 4}: D_k >= T and separated above 0
  AT-OPTIMUM   no k in {2, 4} is UNDER-USED  AND  D_0.5 <= -T separated below 0
  INCONCLUSIVE anything else.   (A k > 1 with D_k <= -T separated below 0 is reported as HURTS and is evidence for AT-OPTIMUM's second clause only.)
Controls (all must PASS before any outcome): G1 record per arm (4 gates, after = k x before exactly in float32, unchanged at the end, rc 0; same
checkpoint md5 and the same gates_before in every arm), G1-MUT (the 3-of-4 mutation of each REAL record must FAIL G1), G2 identity (the pod smoke's
tol-0 JSON + its mutate arm), G3 (scorer count guards on every CSV, token set = the sample, 0 invalid), G4 (self-pair of each arm = 0.0, CI [0, 0]).
Beside, never deciding: NC / DAC / TTC / EP / C per arm and seed.  Families (the four families of each k vs k = 1) are run separately.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

SEEDS = ("s0", "s1")
KS = (("0p5", 0.5), ("2", 2.0), ("4", 4.0))
PREREG_SHA = "d449a8fb7ce923ad4a7ed6b954107131bfc6de0a6452b7c96c48489b619be01a"
A1_EMA_MD5 = "0dcb5056cde01233cb43185d52cb0118"
X3_TEXT_GATES = [0.0742, -0.0507, -0.0238, 0.0561]      # PREREG sec. 1 (prose; compared to 4 dp, beside, never deciding)
TIER = "T1-family, NAVSIM v1.1 PDMS, non-reactive open loop, B_POD (pod GPU roll through the unedited bridge + gate wrapper; pod CPU harness scorer)"
HERE = os.path.dirname(os.path.abspath(__file__))


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m          # before exec_module: @dataclass in the loaded module needs it
    spec.loader.exec_module(m)
    return m


def side(rec: dict) -> dict:
    """One seed's paired record -> numbers + 'excludes 0 above / below' (log AND drive-where-OK; a CANNOT-RULE drive level is NOT separated)."""
    iv = rec["interval"]
    if iv.get("status") != "OK":
        raise RuntimeError(f"interval UNAVAILABLE: {iv.get('reason')}")
    dr = iv["drive_level"]
    dok = dr.get("status") == "OK"
    pos = bool(iv["lo"] > 0 and dok and dr["lo"] > 0)
    neg = bool(iv["hi"] < 0 and dok and dr["hi"] < 0)
    return {"delta_x100": rec["delta_x100"], "wins": rec["wins"], "ties": rec["ties"], "losses": rec["losses"], "n": rec["n"],
            "log_name": {"lo": iv["lo"], "hi": iv["hi"], "n_clusters": iv["n_clusters"]},
            "nuplan_drive": ({"lo": dr["lo"], "hi": dr["hi"], "n_clusters": dr["n_clusters"]} if dok
                             else {"status": dr.get("status"), "reason": dr.get("reason")}),
            "excludes_0_above": pos, "excludes_0_below": neg}


def outcome(arms: dict, T: float) -> dict:
    """PREREG sec. 4.  ``arms`` = {k(float): {"D": float, "sep_pos": bool, "sep_neg": bool}} for k in {0.5, 2, 4}.  Pure; the table's three rows."""
    under = sorted(k for k in (2.0, 4.0) if arms[k]["D"] >= T and arms[k]["sep_pos"])
    hurts = sorted(k for k in (2.0, 4.0) if arms[k]["D"] <= -T and arms[k]["sep_neg"])
    half_hurts = bool(arms[0.5]["D"] <= -T and arms[0.5]["sep_neg"])
    if under:
        best = max(under, key=lambda k: arms[k]["D"])
        return {"outcome": "UNDER-USED", "best_k": best, "qualifying_k": under, "hurts_k_gt_1": hurts, "half_hurts": half_hurts,
                "next": "confirm the best such k ONCE on navtest (its own short prereg, paired vs A1, both seeds) before any adoption claim; "
                        "then (ii) fine-tune pair with the gate re-scaled / its LR raised vs a no-lever control (PI go)"}
    if half_hurts:
        return {"outcome": "AT-OPTIMUM", "best_k": None, "qualifying_k": [], "hurts_k_gt_1": hurts, "half_hurts": True,
                "next": "stronger grounding needs TRAINING (richer BEV / fine-tune pair; PI go), not a gate edit"}
    return {"outcome": "INCONCLUSIVE", "best_k": None, "qualifying_k": [], "hurts_k_gt_1": hurts, "half_hurts": False,
            "next": "report every arm as measured; no gate-edit claim"}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x2read", required=True, help="path of x2_read.py (read_arm, load_bars8)")
    ap.add_argument("--gate-scale-py", default=os.path.join(HERE, "gate_scale.py"))
    ap.add_argument("--inputs", required=True, help="navtrain_sample_inputs.json.gz (token -> log_name)")
    ap.add_argument("--sample", required=True, help="NAVTRAIN_SAMPLE_TOKENS.json ({'tokens': [...]})")
    ap.add_argument("--expect-n", type=int, default=2089)
    ap.add_argument("--k1-s0", required=True)
    ap.add_argument("--k1-s1", required=True)
    for tag, _ in KS:
        for s in SEEDS:
            ap.add_argument(f"--k{tag}-{s}", required=True)
        ap.add_argument(f"--rec-k{tag}", required=True)
    ap.add_argument("--g2-identity", required=True, help="x3_identity_check.py --tol 0 JSON of the k = 1 wrapper vs the plain roll (SMOKE20)")
    ap.add_argument("--g2-mutate", required=True, help="the same with --mutate (must read PASS false)")
    ap.add_argument("--g2-visible", default="", help="optional: identity JSON of the k = 2 smoke vs the plain roll (must read PASS false)")
    ap.add_argument("--expect-md5", default=A1_EMA_MD5)
    ap.add_argument("--bars8-path", required=True)
    ap.add_argument("--ci-path", required=True)
    ap.add_argument("--no-require-counts", action="store_true", help="synthetic data ONLY")
    ap.add_argument("--out", required=True)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)

    X = _load(a.x2read, "x2_read_for_gatek")
    GS = _load(a.gate_scale_py, "gate_scale_for_gatek")
    B = X.load_bars8(a.bars8_path, a.ci_path)
    cfg = {**B.DEFAULT_CFG}
    if cfg["n_boot"] != 2000 or cfg["seed"] != 0:
        raise SystemExit(f"bootstrap config {cfg['n_boot']}/{cfg['seed']} is not B 2000 seed 0")
    sample = json.load(open(a.sample, encoding="utf-8"))["tokens"]
    toks = sorted(sample)
    if len(toks) != a.expect_n or len(set(toks)) != len(toks):
        raise SystemExit(f"the sample file carries {len(toks)} tokens ({len(set(toks))} distinct), expected {a.expect_n}")
    ti = B.load_inputs(a.inputs)
    absent = [t for t in toks if t not in ti.index]
    if absent:
        raise SystemExit(f"{len(absent)} sample tokens are absent from the inputs file (e.g. {absent[:3]})")
    cl = [str(x) for x in ti.loc[toks]["log"]]

    paths = {"1": {"s0": a.k1_s0, "s1": a.k1_s1}}
    for tag, _ in KS:
        paths[tag] = {s: getattr(a, f"k{tag}_{s}") for s in SEEDS}
    ctrl: dict = {}
    guards: dict = {}
    arm: dict = {}
    refusal = None
    try:
        for tag in paths:
            arm[tag] = {s: X.read_arm(B, paths[tag][s], f"k{tag}_{s}", set(toks), require_counts=not a.no_require_counts, guards=guards)
                        for s in SEEDS}
    except X.ReadRefusal as e:
        refusal = str(e)
    g3_ok = refusal is None and (a.no_require_counts or (len(guards) == 8 and all(g.get("status") == "PASS" for g in guards.values())))
    ctrl["G3_count_guards"] = {"pass": bool(g3_ok), "guards": guards, "refusal": refusal, "n_tokens": len(toks),
                               "token_set": "the sample (every CSV's token set == the sample file's, 0 invalid rows, counts.json PASS)"}
    # ---- G1 / G1-MUT on the records --------------------------------------------------------------------------------------------------
    recs = {tag: json.load(open(getattr(a, f"rec_k{tag}"), encoding="utf-8")) for tag, _ in KS}
    for tag, k in KS:
        r = recs[tag]
        bad = GS.verify_record(r, k, expect_layers=GS.EXPECT_LAYERS_DEFAULT)
        if r.get("all_loads_identical") is not True:
            bad.append("all_loads_identical is not True")
        md5 = None
        argv_b = r.get("bridge_argv") or []
        if "--ckpt-md5" in argv_b:
            md5 = argv_b[argv_b.index("--ckpt-md5") + 1]
        if md5 != a.expect_md5:
            bad.append(f"bridge --ckpt-md5 {md5!r} != {a.expect_md5}")
        ctrl[f"G1_record_k{tag}"] = {"pass": not bad, "violations": bad, "k": r.get("k"), "rc": r.get("rc"), "n_loads": r.get("n_loads"),
                                     "gates_before": GS._flat(r.get("gates_before")), "gates_after": GS._flat(r.get("gates_after")),
                                     "gates_at_end": GS._flat(r.get("gates_at_end")), "ckpt": r.get("ckpt"), "ckpt_md5": md5}
        try:
            mut = GS.mutate_record_skip_last(r, k)
            mbad = GS.verify_record(mut, k, expect_layers=GS.EXPECT_LAYERS_DEFAULT)
            nontrivial = mut["gates_after"] != r["gates_after"]
        except Exception as e:  # noqa: BLE001
            mbad, nontrivial = [], False
            ctrl[f"G1-MUT_k{tag}"] = {"pass": False, "error": repr(e)}
            continue
        ctrl[f"G1-MUT_k{tag}"] = {"pass": bool(mbad) and nontrivial, "mutant_is_different_from_the_real_record": nontrivial,
                                  "mutant_violations": mbad[:3]}
    gb = {tag: GS._flat(recs[tag].get("gates_before")) for tag, _ in KS}
    ctrl["G1_same_checkpoint_gates_before"] = {"pass": gb["0p5"] == gb["2"] == gb["4"] and len(gb["2"]) == 4, "gates_before": gb["2"],
                                                "beside_vs_prereg_text_4dp": [round(v, 4) for v in gb["2"]] == X3_TEXT_GATES}
    # ---- G2 -------------------------------------------------------------------------------------------------------------------------
    g2 = json.load(open(a.g2_identity, encoding="utf-8"))
    g2m = json.load(open(a.g2_mutate, encoding="utf-8"))
    ctrl["G2_identity_k1_vs_plain_smoke20"] = {
        "pass": bool(g2.get("PASS") is True and g2.get("tol") == 0 and g2.get("max_abs_delta") == 0.0 and g2.get("n_new", 0) >= 20
                     and g2.get("n_bit_identical") == g2.get("n_new") and g2m.get("PASS") is False and g2m.get("mutate") is True
                     and g2m.get("tol") == 0),
        "identity": {k: g2.get(k) for k in ("PASS", "tol", "n_new", "max_abs_delta", "n_bit_identical")},
        "mutate_arm_reads_FAIL": g2m.get("PASS") is False}
    if a.g2_visible:
        g2v = json.load(open(a.g2_visible, encoding="utf-8"))
        ctrl["G2b_k2_smoke_differs_from_plain"] = {"pass": bool(g2v.get("PASS") is False and (g2v.get("max_abs_delta") or 0) > 0 and g2v.get("tol") == 0),
                                                   "max_abs_delta": g2v.get("max_abs_delta"), "note": "the probe can see the gate edit (beside; counted when provided)"}
    # ---- G4 + the numbers (only when every CSV loaded) --------------------------------------------------------------------------------
    P, Pm, F, T = {}, {}, None, None
    if refusal is None:
        for tag in paths:
            for s in SEEDS:
                sp = side(B.pair_record(arm[tag][s], arm[tag][s], toks, cl, cfg))
                ctrl[f"G4_self_pair_k{tag}_{s}"] = {"pass": sp["delta_x100"] == 0.0 and sp["log_name"]["lo"] == 0.0 and sp["log_name"]["hi"] == 0.0,
                                                    "delta_x100": sp["delta_x100"], "log_ci": [sp["log_name"]["lo"], sp["log_name"]["hi"]]}
        P = {tag: {s: round(X._pdms(arm[tag][s], toks), 4) for s in SEEDS} for tag in arm}
        Pm = {tag: round((P[tag]["s0"] + P[tag]["s1"]) / 2.0, 4) for tag in P}
        F = round(abs(P["1"]["s0"] - P["1"]["s1"]), 4)
        T = round(max(2.0 * F, 0.5), 4)
    all_pass = all(v["pass"] for v in ctrl.values())
    res = {"id": "E-GATE-K", "prereg": f"PREREG_A1_GATE_SCALE.md sha256 {PREREG_SHA}", "tier": TIER,
           "estimator": {"name": "paired_navsim_log_cluster_bootstrap", "B": 2000, "seed": 0, "cluster": "log_name", "sensitivity": "nuplan_drive",
                         "n_tokens": len(toks), "n_logs": len(set(cl)),
                         "answers": "another draw of LOGS; inference = F (two seeds); training = NOT answered (one training seed)"},
           "controls": ctrl, "controls_all_pass": bool(all_pass), "PDMS": P, "PDMS_seed_mean": Pm, "F": F, "T": T}
    if not all_pass:
        res["status"] = "STOPPED_CONTROL_FAILED"
        res["failed_controls"] = sorted(k for k, v in ctrl.items() if not v["pass"])
    else:
        res["status"] = "OK"
        per, tab = {}, {}
        for tag, k in KS:
            pairs = {s: side(B.pair_record(arm[tag][s], arm["1"][s], toks, cl, cfg)) for s in SEEDS}
            D = round(Pm[tag] - Pm["1"], 4)
            sp = all(pairs[s]["excludes_0_above"] for s in SEEDS)
            sn = all(pairs[s]["excludes_0_below"] for s in SEEDS)
            subs = {m: {t: {s: round(100.0 * float(arm[t][s].loc[toks][m].mean()), 4) for s in SEEDS} for t in (tag, "1")}
                    for m in ("NC", "DAC", "TTC", "EP", "C") if m in arm[tag]["s0"].columns}
            per[f"k={k}"] = {"k": k, "D_x100": D, "D_per_seed": {s: round(P[tag][s] - P["1"][s], 4) for s in SEEDS},
                             "paired_k_minus_1": pairs, "separated_above_0_both_seeds": sp, "separated_below_0_both_seeds": sn,
                             "D_ge_T": D >= T, "D_le_minus_T": D <= -T, "sub_scores_x100_beside": subs}
            tab[k] = {"D": D, "sep_pos": sp, "sep_neg": sn}
        res["per_k"] = per
        res.update(outcome(tab, T))
        res["claim_scope"] = ("a gate edit changes no input (vision-only inference untouched; no situation-classifier output enters); one training seed; "
                              "A1 was CHOSEN on this sample, equally for every arm: a k chosen here is confirmed on navtest before any claim; "
                              "navtest is not read by this prereg")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print("ZZGATEK " + json.dumps({"status": res["status"], "outcome": res.get("outcome"), "best_k": res.get("best_k"), "T": T, "F": F,
                                   "D": {k: v["D_x100"] for k, v in res.get("per_k", {}).items()}, "failed": res.get("failed_controls")}))
    return 0 if res["status"] == "OK" else 3


if __name__ == "__main__":
    sys.exit(main())
