#!/usr/bin/env python3
"""xtac_read -- the dev-box / pod reader of the X-TACK / X-TACO read (SPEC_REFCV10_S3 sec. 3.4-3.6; PREREG_XTAC.md DRAFT).  CPU.

    python xtac_read.py read --inputs <sample inputs json.gz> --scores-root <D> --roll-root <R> --gt <xtac_gt.npz> --out-dir OUT \\
           [--harness-s0 <A1 banked sample csv s0>] [--harness-s1 ...] [--families-dir F] [--bars8-path P] [--ci-path P]

Layout it reads (written by ``pod/xtac_chain.sh``):  ``<R>/roll_<ARM>/bridge/{seam_R8_LEGAL.npz, seam_R8_LEGAL_s1.npz, xtac_record.json, tac_<ARM>_s{0,1}.npz}`` and the
scorer CSVs ``<D>/r8sel_xt<ARM without '-'>_<R8ARM>/r8sel_xt..._<R8ARM>.csv`` (+ ``.counts.json``).

THE ESTIMATOR is the harness's own: ``navsim_bars8.pair_record`` -> ``navsim_ci.paired_log_cluster_bootstrap`` (single stage, B 2000, seed 0, cluster ``log_name``,
sensitivity ``nuplan_drive``), every arm paired to OWN at the SAME inference seed, on the identical tokens.  It answers *another draw of LOGS* only.  F_inf is the
inference-seed floor (max(|lo|, |hi|) of OWN s0 - OWN s1); training variance is NOT answered (one checkpoint).  ``decide_taco`` / ``decide_tack`` are PURE functions
of the paired records (SPEC sec. 3.5, both outcomes committed before data); ``c6_control`` feeds OWN as every arm and demands NO-HEADROOM and DECORATIVE.
The families (ADE / LONGITUDINAL / LATERAL / TACTICAL; STRATEGIC = UNAVAILABLE on A1 with n, the bridge runs ``strategic_off``) come from
``paired_families_navsim.py`` runs per arm vs OWN (``--families-dir``); a missing one is a WORK ITEM stamped INCOMPLETE, never a silent drop.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tac_probe as TP  # noqa: E402

INC = os.path.dirname(os.path.dirname(HERE))
X2READ = os.path.join(INC, "2026-12-02-nt-a1-navtest-read", "code", "x2_read.py")
SEEDS = ("s0", "s1")
R8ARM = {"s0": "R8_LEGAL", "s1": "R8_LEGAL_s1"}
ARMS_SCORED = ("OWN", "K-CUT", "K-SHUF", "O-SHARP", "O-HYP", "O-GOAL2", "O-ALL")
TIER = ("OWN / K-CUT / K-SHUF: T1-family (the model conditioned on its own tactical output; NAVSIM v1.1 PDMS, non-reactive open loop, B_POD).  "
        "O-SHARP / O-HYP / O-GOAL2 / O-ALL: T0 ORACLE diagnostics (conditioned on the human future) -- a headroom CEILING, never a driving result.")
#: R10S3-MECH (opt-in ``read --s3-tgp``): the S3 mechanism check on R10-H s0 has THREE scored arms (SPEC sec. 3.8; PREREG_R10S3 sec. 2.3): OWN, K-SHUF, O-TGP4 (+ SELF on its subset for C2).
ARMS_SCORED_S3 = ("OWN", "K-SHUF", "O-TGP4")
TGP4_HEADROOM_LT = 1.0       # PREREG_R10S3 sec. 2.3 (MM 9.1): "O-TGP4 reads < 1.0 PDMS headroom" = the paired mean O-TGP4 - OWN < 1.0 at BOTH inference seeds
#: SPEC sec. 3.5 constants
HEADROOM_MIN = 1.0
NOHEADROOM_BELOW = 0.5
FAMILIES = ("ADE", "longitudinal", "lateral", "tactical")


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the committed decision rules (pure)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _ci(rec: dict) -> tuple:
    """(delta_x100, lo, hi) of a ``pair_record`` (log_name level).  Refuses an UNAVAILABLE interval: no CI = no verdict."""
    iv = rec["interval"]
    if iv.get("status") != "OK":
        raise ValueError(f"interval UNAVAILABLE: {iv.get('reason')}")
    return float(rec["delta_x100"]), float(iv["lo"]), float(iv["hi"])


def f_inf(rec_s0_minus_s1: dict) -> float:
    """The inference-seed floor: max(|lo|, |hi|) of OWN s0 - OWN s1 (R8-ORACLE sec. 4)."""
    _, lo, hi = _ci(rec_s0_minus_s1)
    return max(abs(lo), abs(hi))


def decide_taco(recs: dict, floor: float) -> dict:
    """X-TACO on O-ALL - OWN, per inference seed.  ``recs = {"s0": pair_record, "s1": pair_record}`` (a - b = O-ALL - OWN).

    HEADROOM    at BOTH seeds: delta >= 1.0 PDMS, CI-lo > 0 and CI-lo > 2 * F_inf.
    NO-HEADROOM at EITHER seed: delta < 0.5, or the CI includes 0.
    WEAK        otherwise (treated as NO-HEADROOM for the L8 mandate; logged).
    The two outer rules cannot both hold; NO-HEADROOM is tested first and HEADROOM needs the conjunction."""
    per = {}
    for s, r in recs.items():
        d, lo, hi = _ci(r)
        per[s] = {"delta": d, "lo": lo, "hi": hi, "ci_includes_0": bool(lo <= 0.0 <= hi),
                  "headroom_clear": bool(d >= HEADROOM_MIN and lo > 0.0 and lo > 2.0 * floor),
                  "noheadroom_hit": bool(d < NOHEADROOM_BELOW or (lo <= 0.0 <= hi))}
    if any(v["noheadroom_hit"] for v in per.values()):
        return {"verdict": "NO-HEADROOM", "per_seed": per, "F_inf": floor}
    if all(v["headroom_clear"] for v in per.values()):
        return {"verdict": "HEADROOM", "per_seed": per, "F_inf": floor}
    return {"verdict": "WEAK", "per_seed": per, "F_inf": floor}


def decide_tack(recs: dict) -> dict:
    """X-TACK on cost = OWN - K-SHUF, per inference seed.  ``recs`` is a - b = OWN - K-SHUF.

    DECORATIVE   the CI includes 0 at EITHER seed (a MEASURED zero).   LOAD-BEARING  CI-lo > 0 at both.   ADVERSE  CI-hi < 0 at both.
    A seed pair that excludes 0 on opposite sides is INCONCLUSIVE (reported, never forced into a row)."""
    per = {}
    for s, r in recs.items():
        d, lo, hi = _ci(r)
        per[s] = {"cost": d, "lo": lo, "hi": hi, "ci_includes_0": bool(lo <= 0.0 <= hi)}
    if any(v["ci_includes_0"] for v in per.values()):
        return {"verdict": "DECORATIVE", "per_seed": per}
    if all(v["lo"] > 0.0 for v in per.values()):
        return {"verdict": "LOAD-BEARING", "per_seed": per}
    if all(v["hi"] < 0.0 for v in per.values()):
        return {"verdict": "ADVERSE", "per_seed": per}
    return {"verdict": "INCONCLUSIVE", "per_seed": per}


def decide_tgp4(recs: dict) -> dict:
    """S3: O-TGP4 - OWN per inference seed (``recs`` = a - b = O-TGP4 - OWN).  ``lt_1`` per seed = the paired MEAN delta < 1.0 PDMS (MM 9.1; the CI is reported, not used).  The reading
    is NO-HEADROOM-LT1 only if it holds at BOTH seeds (conservative toward continuing: a stop forfeits the thesis test).  T0: a ceiling, never driving performance."""
    per = {}
    for s, r in recs.items():
        d, lo, hi = _ci(r)
        per[s] = {"delta": d, "lo": lo, "hi": hi, "lt_1": bool(d < TGP4_HEADROOM_LT)}
    return {"verdict": "NO-HEADROOM-LT1" if all(v["lt_1"] for v in per.values()) else "HEADROOM-GE1-AT-A-SEED", "per_seed": per}


def s3_stop_rule(tack: dict, tgp4: dict) -> dict:
    """PREREG_R10S3 sec. 2.3 + sec. 9 item 1 (MM): STOP iff K-SHUF on R10-H s0 reads DECORATIVE at BOTH inference seeds (the cost OWN - K-SHUF has a CI that includes 0 at both) AND O-TGP4 reads
    < 1.0 PDMS headroom at both seeds.  A split across inference seeds (decorative at exactly one) is reported to the PI and the chain CONTINUES.  ``tack`` = ``decide_tack`` output (its
    ``per_seed.ci_includes_0`` is read per seed, NOT its pooled verdict, which is DECORATIVE at EITHER seed); ``tgp4`` = ``decide_tgp4`` output."""
    inc = {s: bool(v["ci_includes_0"]) for s, v in tack["per_seed"].items()}
    lt1 = {s: bool(v["lt_1"]) for s, v in tgp4["per_seed"].items()}
    dec_both, lt1_both = bool(inc) and all(inc.values()), bool(lt1) and all(lt1.values())
    split = bool(inc) and any(inc.values()) and not all(inc.values())
    return {"stop": bool(dec_both and lt1_both), "decorative_at_both_seeds": dec_both, "decorative_per_seed": inc, "tgp4_lt_1_at_both_seeds": lt1_both, "tgp4_lt_1_per_seed": lt1,
            "split_across_inference_seeds_report_to_PI": split,
            "consequence": ("STOPPED-BY-RULE: R10-F s0 is stopped, the seed-1 pair is not launched, L8 is redesigned (PREREG_R10S3 sec. 6.1)" if dec_both and lt1_both else
                            "the chain continues to the seed-1 pair" + ("; K-SHUF split across inference seeds: reported to the PI (MM 9.1)" if split else ""))}


def c6_control_s3(floor: float = 0.05) -> dict:
    """C6 for the S3 rule (mutation): OWN fed as K-SHUF and as O-TGP4 (every Delta 0, CI [0, 0]) must read DECORATIVE-at-both AND LT1 -> stop True; the rule must NOT stop on a load-bearing
    cost (CI-lo > 0 at both), on a cost decorative at ONE seed only (MM 9.1), or on O-TGP4 >= 1.0 at one seed."""
    zero = {"delta_x100": 0.0, "interval": {"status": "OK", "lo": 0.0, "hi": 0.0, "n_clusters": 30}}
    own = s3_stop_rule(decide_tack({s: zero for s in SEEDS}), decide_tgp4({s: zero for s in SEEDS}))
    lb = {"delta_x100": 2.0, "interval": {"status": "OK", "lo": 1.0, "hi": 3.0, "n_clusters": 30}}
    lbr = s3_stop_rule(decide_tack({s: lb for s in SEEDS}), decide_tgp4({s: zero for s in SEEDS}))
    spl = s3_stop_rule(decide_tack({"s0": zero, "s1": lb}), decide_tgp4({s: zero for s in SEEDS}))      # decorative at ONE seed only: MM 9.1 -> reported, the chain continues
    hr = {"delta_x100": 1.5, "interval": {"status": "OK", "lo": 0.5, "hi": 2.5, "n_clusters": 30}}
    hdr = s3_stop_rule(decide_tack({s: zero for s in SEEDS}), decide_tgp4({"s0": zero, "s1": hr}))      # O-TGP4 >= 1.0 at one seed: headroom exists at that seed -> no stop
    return {"pass": bool(own["stop"] is True and lbr["stop"] is False and spl["stop"] is False and spl["split_across_inference_seeds_report_to_PI"] is True and hdr["stop"] is False),
            "own_as_every_arm_stops": own["stop"], "load_bearing_cost_stops": lbr["stop"], "split_across_seeds_stops": spl["stop"], "headroom_at_one_seed_stops": hdr["stop"]}


def headroom_path(goal2: dict | None, hyp: dict | None) -> str:
    """Which oracle carries a HEADROOM: the split by path (SPEC sec. 3.6 rows 2-3), read from O-GOAL2 and O-HYP with the HEADROOM rule (beside, never deciding)."""
    g = bool(goal2 and goal2["verdict"] == "HEADROOM")
    h = bool(hyp and hyp["verdict"] == "HEADROOM")
    return {(True, False): "O-GOAL2 (the continuous goal path)", (False, True): "O-HYP (the maneuver class path)", (True, True): "BOTH (O-GOAL2 and O-HYP)",
            (False, False): "NEITHER individually (the joint O-ALL only)"}[(g, h)]


def l8_consequence(taco: str, tack: str, path: str) -> str:
    """SPEC sec. 3.6, the consequence table (the L8 mandate).  Several rows can apply at once; every applicable row is returned."""
    rows = []
    if taco in ("NO-HEADROOM", "WEAK") and tack == "DECORATIVE":
        rows.append("A1's tactical layer is decorative on NAVSIM and its wiring cannot carry a correct decision: L8-A and L8-B are MANDATORY before any hierarchy arm; "
                    "R10-F's cut costs ~0, so HIER-1 rests entirely on L8.  Build as specified.")
    if taco == "HEADROOM" and path.startswith("O-GOAL2"):
        rows.append("the continuous goal path carries information, the class path does not: L8-A is the priority (goal to 4 s, add generation); L8-B kept but secondary.")
    if taco == "HEADROOM" and path.startswith("O-HYP"):
        rows.append("a correct maneuver helps today and the deficit is the head's accuracy: keep A1's r8 wiring; L8-B (trusted posterior) and head accuracy (L8-C, R10-LIGHT) first.")
    if taco == "HEADROOM" and path.startswith(("BOTH", "NEITHER")):
        rows.append(f"HEADROOM via {path}: both consequence rows above apply / the split is not attributable to one path; the MM reads the beside arms.")
    if tack == "LOAD-BEARING":
        rows.append("A1 already uses its hierarchy on NAVSIM; R10-F will start below A1 (K-CUT): HIER-1 has a non-zero baseline, the convergence guard (sec. 1.6) binds, "
                    "R10-HOFF S2 becomes informative.")
    if tack == "ADVERSE":
        rows.append("today's feeds HURT: L8 must REPLACE them, not add to them; R10-H is then specified with F1-F5 at const and only L8 live (MM decision, Q9).")
    if tack == "INCONCLUSIVE":
        rows.append("X-TACK seeds disagree in sign: no Q9 consequence is drawn; the MM reads the per-seed intervals.")
    if taco == "NO-HEADROOM" and tack != "DECORATIVE" and not rows:
        rows.append("no oracle headroom; see the X-TACK row.")
    return " | ".join(rows) if rows else "no row of sec. 3.6 applies as written; the MM reads the per-arm records"


def c6_control(taco_fn=decide_taco, tack_fn=decide_tack, pair_fn=None, floor: float = 0.05) -> dict:
    """C6 (mutation): the decision functions fed OWN as EVERY arm.  ``pair_fn(a, b)`` returns the paired record of arms a, b (default: a Delta = 0 record with the
    CI [0, 0] the estimator returns for identical inputs).  Must read NO-HEADROOM and DECORATIVE; anything else = the decision function is wrong."""
    zero = {"delta_x100": 0.0, "interval": {"status": "OK", "lo": 0.0, "hi": 0.0, "n_clusters": 30}}
    rec = (lambda a, b: zero) if pair_fn is None else pair_fn
    taco = taco_fn({s: rec("OWN", "OWN") for s in SEEDS}, floor)
    tack = tack_fn({s: rec("OWN", "OWN") for s in SEEDS})
    ok = taco["verdict"] == "NO-HEADROOM" and tack["verdict"] == "DECORATIVE"
    return {"pass": bool(ok), "taco": taco["verdict"], "tack": tack["verdict"]}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the estimator + controls over per-arm score frames
# ---------------------------------------------------------------------------------------------------------------------------------------------
def score_label(xarm: str, seed: str) -> str:
    return f"r8sel_xt{xarm.replace('-', '')}_{R8ARM[seed]}"


def _drive(rec: dict) -> dict:
    iv = rec["interval"]
    dr = iv.get("drive_level") or {}
    return {"status": dr.get("status"), "lo": dr.get("lo"), "hi": dr.get("hi")}


def analyse(frames: dict, toks: list, clusters: list, B, cfg: dict, *, own_harness: dict | None = None) -> dict:
    """``frames[arm][seed]`` = per-token score frame (NC..PDMS, index token).  Returns the arm table, the paired records, F_inf, the two decisions and the
    score-level controls.  ``B`` = ``navsim_bars8`` (its ``pair_record`` is the estimator)."""
    if cfg["n_boot"] != 2000 or cfg["seed"] != 0:
        raise SystemExit(f"bootstrap config {cfg['n_boot']}/{cfg['seed']} is not B 2000 seed 0")
    pdms = {a: {s: round(100.0 * float(frames[a][s].loc[toks]["PDMS"].mean()), 4) for s in SEEDS} for a in frames}
    subs = {a: {s: {m: round(100.0 * float(frames[a][s].loc[toks][m].mean()), 4) for m in ("NC", "DAC", "TTC", "EP", "C")} for s in SEEDS} for a in frames}
    own = frames["OWN"]
    pair = lambda a, b: B.pair_record(a, b, toks, clusters, cfg)  # noqa: E731
    fl_rec = pair(own["s0"], own["s1"])
    floor = f_inf(fl_rec)
    vs_own = {a: {s: pair(frames[a][s], own[s]) for s in SEEDS} for a in frames if a != "OWN"}               # arm - OWN
    ctrl = {}
    sp = pair(own["s0"], own["s0"])
    ctrl["C6a_self_pair"] = {"pass": sp["delta_x100"] == 0.0 and sp["interval"].get("lo") == 0.0 and sp["interval"].get("hi") == 0.0,
                             "delta_x100": sp["delta_x100"], "ci": [sp["interval"].get("lo"), sp["interval"].get("hi")]}
    ctrl["C6_decision_fed_OWN_as_every_arm"] = c6_control(pair_fn=lambda a, b: sp, floor=floor)
    # the same control through the REAL estimator: OWN fed as O-ALL and as K-SHUF at both seeds
    taco_own = decide_taco({s: pair(own[s], own[s]) for s in SEEDS}, floor)
    tack_own = decide_tack({s: pair(own[s], own[s]) for s in SEEDS})
    ctrl["C6b_real_estimator_OWN_as_every_arm"] = {"pass": taco_own["verdict"] == "NO-HEADROOM" and tack_own["verdict"] == "DECORATIVE",
                                                   "taco": taco_own["verdict"], "tack": tack_own["verdict"]}
    res = {"estimator": {"name": "paired_navsim_log_cluster_bootstrap", "B": cfg["n_boot"], "seed": cfg["seed"], "cluster": "log_name", "sensitivity": "nuplan_drive",
                         "n_tokens": len(toks), "n_logs": len(set(clusters)), "pairing": "every arm paired to OWN at the same inference seed, identical tokens",
                         "answers": "another draw of LOGS; inference = F_inf; training = NOT answered (one checkpoint)"},
           "PDMS_x100": pdms, "sub_scores_x100_beside": subs, "F_inf": round(floor, 4), "F_inf_record": {"delta_x100": fl_rec["delta_x100"], "ci": _ci(fl_rec)[1:]},
           "vs_OWN": {a: {s: {"delta_x100": r["delta_x100"], "wins": r["wins"], "ties": r["ties"], "losses": r["losses"], "n": r["n"],
                              "log_ci": list(_ci(r)[1:]), "drive_level_beside": _drive(r)} for s, r in d.items()} for a, d in vs_own.items()},
           "controls": ctrl}
    if "O-ALL" in vs_own:
        res["X-TACO"] = decide_taco(vs_own["O-ALL"], floor)
    if "K-SHUF" in vs_own:
        res["X-TACK"] = decide_tack({s: pair(own[s], frames["K-SHUF"][s]) for s in SEEDS})
    beside = {}
    for a in ("O-HYP", "O-GOAL2", "O-SHARP"):
        if a in vs_own:
            beside[a] = decide_taco(vs_own[a], floor)
    if "K-CUT" in vs_own:
        beside["K-CUT_cost_OWN_minus_KCUT"] = decide_tack({s: pair(own[s], frames["K-CUT"][s]) for s in SEEDS})
    res["beside_never_deciding"] = beside
    if "O-TGP4" in vs_own:      # S3 only; absent in the sealed A1 read, so its result bytes are unchanged
        res["O-TGP4"] = decide_tgp4(vs_own["O-TGP4"])
        ctrl["C6c_s3_stop_rule_decision_fed_OWN"] = c6_control_s3(floor)
        if "X-TACK" in res:
            res["S3_stop_rule"] = s3_stop_rule(res["X-TACK"], res["O-TGP4"])
    if "X-TACO" in res and "X-TACK" in res:
        path = headroom_path(beside.get("O-GOAL2"), beside.get("O-HYP"))
        res["headroom_path"] = path
        res["l8_consequence"] = l8_consequence(res["X-TACO"]["verdict"], res["X-TACK"]["verdict"], path)
    return res


# ---------------------------------------------------------------------------------------------------------------------------------------------
# artifact-level controls (dumps, seams, records)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _dump(root: str, arm: str, seed: int) -> dict | None:
    p = os.path.join(root, f"roll_{arm}", "bridge", f"tac_{arm}_s{seed}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=False)
    d = {"token": [str(t) for t in z["token"]], **{k: z[k] for k in z.files if k not in ("token", "seed", "arm", "slot2s")}}
    d["slot2s"] = int(z["slot2s"])
    z.close()
    return d


def _seam(root: str, arm: str, seed: str) -> dict | None:
    p = os.path.join(root, f"roll_{arm}", "bridge", f"seam_{R8ARM[seed]}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=False)
    out = {str(t): z["poses"][i] for i, t in enumerate(z["token"])}
    z.close()
    return out


def artifact_controls(root: str, gt: "TP.GT", sample_tokens: list, s3: bool = False) -> dict:
    """C2 (SELF == OWN bit-exact on SELF's tokens), C3/C4 (the probe's own records), K-CUT replaced-tensor differences, K-SHUF fed == donor, D-1, C5."""
    c: dict = {}
    c["C5_derangement"] = {"pass": True, **TP.check_derangement(gt.tokens, gt.logs, gt.donor)}
    # C2
    for s in SEEDS:
        so, ss = _seam(root, "OWN", s), _seam(root, "SELF", s)
        if so is None or ss is None:
            c[f"C2_self_equals_own_{s}"] = {"pass": False, "why": "OWN or SELF seam missing"}
            continue
        common = sorted(set(so) & set(ss))
        bad = [t for t in common if not np.array_equal(so[t], ss[t])]
        c[f"C2_self_equals_own_{s}"] = {"pass": bool(common) and not bad, "n_compared": len(common), "n_unequal": len(bad)}
    # C3 / C4 from the probe's records
    for arm in (ARMS_SCORED if not s3 else ARMS_SCORED_S3) + ("SELF",):
        rp = os.path.join(root, f"roll_{arm}", "bridge", TP.RECORD_NAME)
        if not os.path.exists(rp):
            c[f"C3_record_{arm}"] = {"pass": False, "why": "no xtac_record.json"}
            continue
        r = json.load(open(rp, encoding="utf-8"))
        cn = r["counts"]
        n_tok = len(sample_tokens) * 2 if arm != "SELF" else None
        ok = r["rc"] == 0 and (n_tok is None or cn["tokens"] == n_tok) and cn["pairing_checks"] == cn["tokens"]
        exp_rb = {"O-HYP": cn["forced_lat3"] + cn["forced_lon6"], "O-SHARP": cn["forced_lat3"] + cn["forced_lon6"], "O-GOAL2": cn["goal_edits"],
                  "O-ALL": cn["forced_lat3"] + cn["forced_lon6"] + cn["goal_edits"], **({"O-TGP4": cn.get("tgp4_edits")} if s3 else {})}.get(arm)
        if exp_rb is not None:
            ok = ok and cn["readbacks_ok"] == exp_rb
        c[f"C3_record_{arm}"] = {"pass": bool(ok), "rc": r["rc"], "counts": cn}
        if arm in ("O-HYP", "O-ALL"):
            c[f"C4_untagged_{arm}"] = {"n_lat3_untagged": cn["untagged_lat3"], "n_lon6_untagged": cn["untagged_lon6"], "tokens": cn["tokens"]}
        if arm in ("O-GOAL2", "O-ALL"):
            c[f"C4_goal_untagged_{arm}"] = {"n": cn["goal_untagged"]}
        if s3 and arm == "O-TGP4":
            c[f"C4_tgp4_untagged_{arm}"] = {"n": cn.get("tgp4_untagged"), "tokens": cn["tokens"]}
    # K-CUT: every replaced tensor differs from OWN on >= 1 token; K-SHUF: fed == the donor token's row (bit exact)
    for s in (0, 1):
        own, kc, ks = _dump(root, "OWN", s), _dump(root, "K-CUT", s), _dump(root, "K-SHUF", s)
        if own is not None and kc is not None:
            io = {t: i for i, t in enumerate(own["token"])}
            diff = {}
            for k in TP.KCUT_FEEDS:
                d = False
                for i, t in enumerate(kc["token"]):
                    if t in io and not np.array_equal(kc[k][i], own[k][io[t]]):
                        d = True
                        break
                diff[k] = d
            c[f"C4_kcut_every_replaced_tensor_differs_s{s}"] = {"pass": all(diff.values()), "differs": diff}
        if own is not None and ks is not None:
            io = {t: i for i, t in enumerate(own["token"])}
            bad = []
            for i, t in enumerate(ks["token"]):
                dt = gt.donor[gt.row(t)]
                for k in (TP.FEED_NAMES_S3 if s3 else TP.FEED_NAMES):
                    if dt not in io or k not in ks or k not in own or not np.array_equal(ks[k][i], own[k][io[dt]]):
                        bad.append((t, k))
            c[f"C4_kshuf_fed_equals_donor_s{s}"] = {"pass": not bad, "n_bad": len(bad), "n_tokens": len(ks["token"])}
    # D-1 on A1 under K-CUT: the plan is bit-identical under the tactical-head scaling (the optional K-CUT_D1 arm, on a token subset)
    for s in SEEDS:
        a, b = _seam(root, "K-CUT", s), _seam(root, "K-CUT_D1", s)
        if a is not None and b is not None:
            common = sorted(set(a) & set(b))
            bad = [t for t in common if not np.array_equal(a[t], b[t])]
            c[f"C4_D1_plan_identical_under_KCUT_{s}"] = {"pass": bool(common) and not bad, "n_compared": len(common), "n_unequal": len(bad)}
    return c


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def read_families(fam_dir: str, arms) -> dict:
    """Per arm vs OWN, per seed: the four families' paired cells (copied), STRATEGIC / distance-keeping UNAVAILABLE with n (from the tool's own record).  Missing = INCOMPLETE."""
    out, missing = {}, []
    for a in arms:
        if a == "OWN":
            continue
        for s in SEEDS:
            p = os.path.join(fam_dir or "", f"families_{a}_minus_OWN_{s}.json")
            if not fam_dir or not os.path.exists(p):
                missing.append(f"{a}/{s}")
                continue
            d = json.load(open(p, encoding="utf-8"))
            out.setdefault(a, {})[s] = {"status": d.get("status"), "n_tokens": d.get("n_tokens"), "n_log_clusters": d.get("n_log_clusters"),
                                         "paired": {fam: d["paired"]["families"].get(fam) for fam in FAMILIES}, "unavailable": d.get("unavailable"),
                                         "controls": d.get("controls")}
    return {"families": out, "missing": missing, "complete": not missing and all(v["status"] == "OK" for d in out.values() for v in d.values())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read")
    r.add_argument("--inputs", required=True)
    r.add_argument("--scores-root", required=True)
    r.add_argument("--roll-root", required=True)
    r.add_argument("--gt", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--harness-s0", default="")
    r.add_argument("--harness-s1", default="")
    r.add_argument("--families-dir", default="")
    r.add_argument("--bars8-path", default="")
    r.add_argument("--ci-path", default="")
    r.add_argument("--s3-tgp", action="store_true", help="R10S3-MECH: read the S3 mechanism check (arms OWN, K-SHUF, O-TGP4 [+ SELF]) of an S3 checkpoint; adds the stop rule")
    k = sub.add_parser("mkconst", help="a FALLBACK hier-const table from OWN's dumps (sample marginals, stamped)")
    k.add_argument("--own-dump", nargs="+", required=True)
    k.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "mkconst":
        t = TP.table_from_own_dump(a.own_dump)
        json.dump(t, open(a.out, "w", encoding="utf-8"), indent=1)
        print("ZZXTACCONST " + json.dumps({"out": a.out, "md5": TP.md5_file(a.out), "n": t["n"], "source": t["source"]}))
        return 0
    X = _load(X2READ, "x2_read_for_xtac")
    B = X.load_bars8(a.bars8_path, a.ci_path)
    cfg = {**B.DEFAULT_CFG}
    gt = TP.GT(a.gt)
    ti = B.load_inputs(a.inputs)
    toks = sorted(gt.tokens)
    if not set(toks) <= set(ti.index):
        raise SystemExit("the GT tokens are not all in --inputs")
    cl = [str(x) for x in ti.loc[toks]["log"]]
    guards: dict = {}
    frames = {}
    arms_scored = ARMS_SCORED_S3 if a.s3_tgp else ARMS_SCORED
    for arm in arms_scored:
        frames[arm] = {}
        for s in SEEDS:
            lab = score_label(arm, s)
            frames[arm][s] = X.read_arm(B, os.path.join(a.scores_root, lab, lab + ".csv"), f"{arm}_{s}", set(toks), require_counts=True, guards=guards)
    res = analyse(frames, toks, cl, B, cfg)
    res["controls"].update(artifact_controls(a.roll_root, gt, toks, s3=a.s3_tgp))
    res["controls"]["C5_scorer_count_guards"] = {"pass": all(g.get("status") == "PASS" for g in guards.values()), "guards": guards}
    # C1: OWN reproduces A1's banked sample rows (same backend / device class) to 1e-5, else NOT-ANCHORED
    anchored = []
    for s, p in (("s0", a.harness_s0), ("s1", a.harness_s1)):
        if not p:
            anchored.append(None)
            continue
        h = X.read_arm(B, p, f"harness_{s}", set(toks), require_counts=False, guards={})
        dmax = float(np.abs(h.loc[toks]["PDMS"].to_numpy(float) - frames["OWN"][s].loc[toks]["PDMS"].to_numpy(float)).max())
        anchored.append(dmax <= 1e-5)
        res["controls"][f"C1_own_reproduces_banked_{s}"] = {"pass": dmax <= 1e-5, "max_abs_pdms_diff": dmax, "tol": 1e-5}
    res["anchor"] = ("ANCHORED" if anchored and all(x is True for x in anchored) else
                     "NOT-ANCHORED (C1 failed or no --harness csv given)")
    fam = read_families(a.families_dir, arms_scored)
    res["families"] = fam
    res["families_note"] = ("STRATEGIC: UNAVAILABLE on A1 (the bridge runs strategic_off; n = the sample tokens); distance-keeping UNAVAILABLE (no lead track on the NavSim "
                            "bridge); a work item, not a pass.  The families are reported beside the PDMS rows, per family, never pooled.")
    res["tier"] = TIER
    if a.s3_tgp:
        res["s3_tgp"] = True
        res["tier_s3_note"] = "O-TGP4 injects the GT 4 s pose into R10-H's TGP feed: a T0 diagnostic, a ceiling, never driving performance (PREREG_R10S3 sec. 6.4)."
    # C1 failing = NOT-ANCHORED (stamped, SPEC 3.4), not a stop; every other failed control stops the verdict
    gate = {k: v["pass"] for k, v in res["controls"].items() if isinstance(v, dict) and "pass" in v and not k.startswith("C1_")}
    res["controls_all_pass"] = all(gate.values())
    voided = [k for k, v in gate.items() if not v]
    constraint_arms_void = bool(not res["controls"].get("C2_self_equals_own_s0", {}).get("pass", False) or not res["controls"].get("C2_self_equals_own_s1", {}).get("pass", False))
    if not res["controls_all_pass"]:
        res["status"] = "STOPPED_CONTROL_FAILED"
        res["failed_controls"] = voided
        if constraint_arms_void:
            res["note_C2"] = "C2 failed: every constraint-bearing arm (SELF, O-SHARP, O-HYP, O-ALL) is VOID (SPEC 3.4)."
    elif not fam["complete"]:
        res["status"] = "INCOMPLETE_FAMILIES"
    else:
        res["status"] = "OK"
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, "XTAC_VERDICT.json")
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, default=str)
    print("ZZXTACREAD " + json.dumps({"status": res["status"], "X-TACO": res.get("X-TACO", {}).get("verdict"), "X-TACK": res.get("X-TACK", {}).get("verdict"),
                                      "F_inf": res["F_inf"], "anchor": res["anchor"], "failed": res.get("failed_controls")}))
    return 0 if res["status"] in ("OK", "INCOMPLETE_FAMILIES") else 3


if __name__ == "__main__":
    sys.exit(main())
