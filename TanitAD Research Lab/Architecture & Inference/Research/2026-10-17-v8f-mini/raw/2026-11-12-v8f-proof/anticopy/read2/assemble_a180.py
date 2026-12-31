#!/usr/bin/env python3
r"""assemble_a180.py -- ADD180 (ACTCONS-L1 + U2) assembler, card PREREG_V8F_PROOF_ADD180.md sections 5 and 6, written before any read exists; NOT run on real data by its author.
Derived from assemble_a179.py (unedited). One base (RH_s0). Inputs (READ_DIR = $A180_READ_DIR or C:/Users/Admin/v8proof_reads_a180; REUSED = $A180_REUSED_DIR or C:/Users/Admin/v8proof_reads_a157; A179 = $A180_A179_DIR or C:/Users/Admin/v8proof_reads_a179):
  anticopy/A180_<RUN>/imag/RESULT_IMAG_s<P>.json     A2/A3/A4 of ADD155 on each new arm (T0), pseudo seeds 9034 (L1F_s0) and 9035 (U2_s0) (ac_reads_driver_a180.py)
  REUSED/anticopy/A157_C0R0_s0/imag/RESULT_IMAG_s9019.json   C0R0_s0 of ADD157 (reused, not re-read); its A4 L1 k10 / L2 k5 cells and A3 cells at levels 1 and 2 are all in this file
  anticopy_r1/A180_<RUN>/R1_RESULT.json              control r1 (copy-last) on each new arm
  anticopy/r3/imag/RESULT_IMAG_s9008.json            control r3: RH_s0 re-read vs ADD155's RESULT_IMAG_s0.json (rel 1e-9)
  ceiling/<label>/READER_CEILING_L<level>.json       reader ceiling c*_X (actcons180/read/reader_ceiling_a180.py): each new arm at ITS level (L1F level 1, U2 level 2) and the reused C0R0_s0 extraction at both levels
  REUSED/RESULT_A157.json floor.A4_L2_slope_abs_C0R0b_minus_C0R0_s0 (0.257) and floor.A4_L1_slope_abs_C0R0b_minus_C0R0_s0 (0.422): the bar 4 floors, each cross-checked against the two A157 imag files
  A179/RESULT_A179.json bar5 (NEG3_s0 -1.305 vs C0R0_s0 -0.966), cross-checked against A179/anticopy/A179_NEG3_s0/imag/RESULT_IMAG_s9030.json and the reused C0R0_s0 file: bar 5 of U2
  fam/read/acfam_a180/READ_ACFAM.json               the four families (read_acfam_a180.py: bar 3 pairs L1F-C0R0 and U2-C0R0, one base)   [PENDING while absent]
  build: F:/TanitAD-scratch/v8proof/actcons180/probe/{PROBE180_L1_RH_s0.pt, PROBE180_L1RAW_RH_s0.pt, PROBE180_U2_RH_s0.pt, L1PROBE180_s0.json, U2PROBE180_s0.json}, next_arms/a180code/PROBES_ADD180.json, actcons180/checks/identity180.json
  trainer: C:/Users/Admin/v8proof_runs/A180_<RUN>/{selfcheck.json, PASS.json, RUN_RECORD.json, train_log.jsonl}
Bars (card section 5; X in L1F (level 1, cell L1 k10), U2 (level 2, cell L2 k5); C0R0 = C0R0_s0):
  1 response   the A4 lead-gap slope s_X at the arm's cell has clip-bootstrap lower bound > 0 AND s_X / c*_X in [0.5, 1.5] (c*_X: the arm's own extraction at the arm's level)
  2 level kept no lead_gap / speed A3 cell of ADD155 section 3 at levels 1 and 2 reads WORSE-THAN-COPY (ADD155 label on the one base), AND the A3 lead_gap skill at 2 s (L1 k10 and L2 k5) of X is not separated worse than C0R0_s0's
               (X's copy-minus-imag interval lies entirely below C0R0's: the frozen output holds per-cell intervals only; instrument decision of ADD157, kept)
  3 cost       no cell of the four families separated worse than C0R0_s0 (read_acfam_a180.py: paired interval entirely on the worse side)
  4 floor      s_X - s_C0R0_s0 at the arm's cell exceeds that cell's floor (L1 k10 0.422; L2 k5 0.257)
  5 regression U2: NEG3_s0's A4 L2 k5 slope lies below C0R0_s0's by more than 0.257 (reused, ADD179). L1F: OPEN (no level-1 regression arm in this card)
Names (first failing, card order): L1F: ACTCONS-L1-PASS-PENDING-NEG-NOREG; else INVALID-NOREG (a control), FAIL-COST-NOREG (3), FAIL-LEVEL-NOREG (2), FAIL-RESPONSE-NOREG (1 or 4) with -WRONG-SIGN after -NOREG when s_X < 0.
       U2: ACTCONS-U2-PASS; else INVALID (a control or bar 5), -FAIL-COST, -FAIL-LEVEL, -FAIL-RESPONSE, suffix -WRONG-SIGN when s_X < 0.
A name is written only when no EARLIER check is pending; if one is, the first failing check so far is shown as information inside a PENDING line. The -WRONG-SIGN suffix is only ever attached to FAIL-RESPONSE (instrument decision: the card's consequence section names it there only); a negative slope under an earlier failing name is reported beside.
Beside, deciding nothing: the uncalibrated ADD155 band label on s_X, the other level's A4 lead-gap cell per arm, the term's train-log trajectory, the own-probe readings (own_probe_read180.py), headway.
Writes READ_DIR/RESULT_A180.json and VERDICT_A180.md."""
import hashlib, io, json, math, os, sys
import numpy as np

V = "F:/TanitAD-scratch/v8proof"
OUT = os.environ.get("A180_READ_DIR", "C:/Users/Admin/v8proof_reads_a180")
REUSED = os.environ.get("A180_REUSED_DIR", "C:/Users/Admin/v8proof_reads_a157")
A179 = os.environ.get("A180_A179_DIR", "C:/Users/Admin/v8proof_reads_a179")
RUNS = os.environ.get("A180_RUNS_DIR", "C:/Users/Admin/v8proof_runs")
ADD155 = V + "/wua/results/RESULT_IMAG_s0.json"
PROBE_DIR = os.environ.get("A180_PROBE_DIR", V + "/actcons180/probe")
PROBES_JSON = os.environ.get("A180_PROBES_JSON", V + "/next_arms/a180code/PROBES_ADD180.json")
IDENTITY = os.environ.get("A180_IDENTITY_JSON", V + "/actcons180/checks/identity180.json")
CEIL_ART_L1 = os.environ.get("A180_CEIL_L1_ARTIFACT", V + "/actcons180/read/ceiling/A157_C0R0_s0/READER_CEILING_L1.json")
RUNLIST = ["L1F_s0", "U2_s0"]
A157_RUNLIST = ["C0R0_s0", "C1R1_s0", "C1R0_s0", "C0R1_s0", "C0R0_s1", "C1R1_s1", "C1R0_s1", "C0R1_s1", "C0R0b_s0", "NEG_s0"]
A179_RUNLIST = ["C1P_s0", "NEG3_s0", "C1P_s1", "C0R0_s2", "C1P_s2"]
PSEUDO = ["CTL_s0", "CTL_s1", "CTLb_s0", "RKLO_s0", "RKLO_s1", "RKHI_s0", "RKHI_s1", "r1", "r3", "AXRK_s0", "AXRK_s1", "AX1_s0", "AX1_s1", "AXRK4_s0", "AXRK4_s1", "AXC1_s0", "AXC1_s1", "AXC1D_s0", "AXC1D_s1"] + \
         ["A157_" + r for r in A157_RUNLIST] + ["A179_" + r for r in A179_RUNLIST] + ["A180_" + r for r in RUNLIST]
SEED = lambda label: 9000 + PSEUDO.index(label)
REUSED_SEED = {"C0R0_s0": 9019, "C0R0b_s0": 9027}
RH_SHA = "351bb5f26ed0e1566ac9a3dd1c94f5d8b7b5dde5888654a09b859044e56348d5"
K_A4_L2, K_A4_L1 = "L2|k5|lon|lead_gap", "L1|k10|lon|lead_gap"
K_A3_L2GAP, K_A3_L1GAP = "L2|k5|lead_gap", "L1|k10|lead_gap"
ARM = {
    "L1F_s0": {"level": 1, "a4": K_A4_L1, "a4_other": K_A4_L2, "a3": K_A3_L1GAP, "prefix": "ACTCONS-L1-", "pass_name": "ACTCONS-L1-PASS-PENDING-NEG-NOREG", "noreg": True, "own_target": 0.245},
    "U2_s0": {"level": 2, "a4": K_A4_L2, "a4_other": K_A4_L1, "a3": K_A3_L2GAP, "prefix": "ACTCONS-U2-", "pass_name": "ACTCONS-U2-PASS", "noreg": False, "own_target": 0.236},
}
FLOOR_KEY = {1: "A4_L1_slope_abs_C0R0b_minus_C0R0_s0", 2: "A4_L2_slope_abs_C0R0b_minus_C0R0_s0"}
FLOOR_CARD = {1: 0.422, 2: 0.257}            # card section 1 / 5 constants (3 decimals)
CEIL_CARD = {1: 0.152, 2: 0.169}             # card section 6: the reader-ceiling control values of the reused C0R0_s0 (3 decimals)
RATIO_BAND = (0.5, 1.5)
NEG3_FLOOR_BAR5 = 0.257
J = lambda p: json.load(io.open(p, encoding="utf-8"))
STRIP = ("seconds", "written_utc", "seed", "ckpt_sha256", "ext_sha256", "card", "tool_sha256")


def strip(d):
    if isinstance(d, dict): return {k: strip(v) for k, v in d.items() if k not in STRIP}
    if isinstance(d, list): return [strip(x) for x in d]
    return d


def maxrel(x, y):
    if isinstance(x, dict): return max([maxrel(x[k], y[k]) for k in x] + [0.0]) if set(x) == set(y) else float("inf")
    if isinstance(x, list): return max([maxrel(a, b) for a, b in zip(x, y)] + [0.0]) if len(x) == len(y) else float("inf")
    if isinstance(x, (int, float)) and isinstance(y, (int, float)): return abs(x - y) / max(abs(x), abs(y), 1e-300) if x != y else 0.0
    return 0.0 if x == y else float("inf")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def a3_label(per):
    if any(p is None or "skill" not in p for p in per): return "n/a"
    if np.mean([p["oracle_r2"] for p in per]) < 0.10: return "UNREADABLE"
    if all(p["ci"][0] > 0 for p in per): return "IMAGINES"
    if all(p["ci"][1] < 0 for p in per): return "WORSE-THAN-COPY"
    if all(p["ci"][0] <= 0 <= p["ci"][1] for p in per): return "COPIES"
    return "SEEDS-DISAGREE"


def a4_label(per):
    if any(p is None or "slope" not in p for p in per): return "n/a"
    mean = float(np.mean([p["slope"] for p in per])); lo = [p["ci"][0] for p in per]; hi = [p["ci"][1] for p in per]
    if all(l > 0 for l in lo): return "KINEMATIC" if 0.5 <= mean <= 1.5 else ("WEAK" if mean < 0.5 else "OVERSHOOT")
    if all(h < 0 for h in hi): return "WRONG-SIGN"
    return "INERT"


def worse_than_copy_cells(R):
    """the lead_gap / speed A3 cells at levels 1 and 2 (ADD155 section 3) of one arm that read WORSE-THAN-COPY (ADD155 label on the one base)"""
    keys = [k for k in R["A3"] if k.startswith(("L1|", "L2|")) and (k.endswith("|lead_gap") or k.endswith("|speed"))]
    return sorted(k for k in keys if a3_label([R["A3"].get(k)]) == "WORSE-THAN-COPY"), keys


def and3(*xs):
    """three-valued AND: False beats None beats True"""
    if any(x is False for x in xs): return False
    if any(x is None for x in xs): return None
    return True


def decide(imag, ceil, fam, controls_ok, floors, neg3, hw=None):
    """imag: {run: RESULT_IMAG dict or None} for L1F_s0, U2_s0, C0R0_s0; ceil: {arm: c* or None}; fam: READ_ACFAM-like dict or None; controls_ok: {arm: True / False / None};
    floors: {1: floor or None, 2: floor or None}; neg3: {"neg3": slope, "c0r0": slope} or None (bar 5 of U2). Pure; the tests drive it with planted inputs."""
    g = lambda r: imag.get(r)
    out = {"bars": {}, "names": {}, "floors": floors}
    ref = g("C0R0_s0")
    for arm, S in ARM.items():
        k4, k3, lvl = S["a4"], S["a3"], S["level"]
        floor = (floors or {}).get(lvl)
        have = g(arm) is not None and ref is not None
        b = {"complete_inputs": have, "level": lvl, "cell": k4}
        s_x = None if g(arm) is None else g(arm)["A4"][k4]["slope"]
        s_c = None if ref is None else ref["A4"][k4]["slope"]
        # bar 1
        c = (ceil or {}).get(arm)
        if g(arm) is None or c is None:
            b["bar1"] = {"slope": s_x, "ceiling": c, "pass": None, "band": list(RATIO_BAND)}
        else:
            c4 = g(arm)["A4"][k4]; ratio = c4["slope"] / c if c else float("nan")
            lb, inb = bool(c4["ci"][0] > 0), bool(RATIO_BAND[0] <= ratio <= RATIO_BAND[1])
            b["bar1"] = {"slope": c4["slope"], "ci": c4["ci"], "ceiling": c, "ratio_s_over_cstar": ratio, "lower_bound_positive": lb, "ratio_in_band": inb, "pass": bool(lb and inb), "band": list(RATIO_BAND)}
        # bar 2
        if have:
            worse, keys = worse_than_copy_cells(g(arm))
            sw = {kk: bool(g(arm)["A3"][kk]["ci"][1] < ref["A3"][kk]["ci"][0]) for kk in (K_A3_L1GAP, K_A3_L2GAP)}
            b["bar2"] = {"worse_than_copy_cells": worse, "cells_checked": keys, "A3_skill_L1k10_L2k5_lead_gap": {kk: g(arm)["A3"][kk]["skill"] for kk in sw}, "C0R0_skill": {kk: ref["A3"][kk]["skill"] for kk in sw},
                         "separated_worse_than_C0R0": sw, "pass": (not worse) and not any(sw.values())}
            b["A4_uncalibrated_ADD155_label_beside"] = a4_label([g(arm)["A4"][k4]])
            b["A4_other_level_cell_beside"] = {"cell": S["a4_other"], "slope": g(arm)["A4"][S["a4_other"]]["slope"], "ci": g(arm)["A4"][S["a4_other"]]["ci"], "C0R0_s0_slope": ref["A4"][S["a4_other"]]["slope"]}
        # bar 4
        d4 = None if s_x is None or s_c is None else s_x - s_c
        b["bar4"] = {"diff_X_minus_C0R0_s0": d4, "floor": floor, "pass": (None if d4 is None or floor is None else bool(d4 > floor))}
        # bar 3
        pr = (((fam or {}).get("bar3") or {}).get("ADD180") or {}).get("pairs", {}).get(arm.split("_")[0] + "-C0R0")
        st = None if pr is None else pr["bar3"]
        b["bar3"] = {"status": st or "PENDING (no READ_ACFAM)", "separated_worse_cells": (pr or {}).get("separated_worse_cells"), "pass": (False if st == "FAIL" else (True if st == "PASS" else None))}
        # bar 5
        if S["noreg"]:
            b["bar5"] = {"status": "OPEN (no level-1 regression arm in this card; PASS-PENDING-NEG until NEG1_s0 reads)", "pass": None}
            b5 = True                                                        # not a check of this card for L1F
        else:
            drop = None if not neg3 or neg3.get("neg3") is None or neg3.get("c0r0") is None else neg3["c0r0"] - neg3["neg3"]
            b5 = None if drop is None or floor is None else bool(drop > NEG3_FLOOR_BAR5)
            b["bar5"] = {"NEG3_s0_slope": (neg3 or {}).get("neg3"), "C0R0_s0_slope": (neg3 or {}).get("c0r0"), "drop_C0R0_minus_NEG3": drop, "bar": NEG3_FLOOR_BAR5, "pass": b5}
        out["bars"][arm] = b
        # name, first failing in the card's order; a name needs every EARLIER check decided
        resp = and3(b["bar1"]["pass"], b["bar4"]["pass"])
        chk = [("INVALID", and3((controls_ok or {}).get(arm), b5)), ("FAIL-COST", b["bar3"]["pass"]), ("FAIL-LEVEL", (b.get("bar2") or {}).get("pass")), ("FAIL-RESPONSE", resp)]
        name = None; pending = []; first_fail = None
        for nm, v in chk:
            if v is False: first_fail = nm; break
            if v is None: pending.append(nm)
        wrong = bool(s_x is not None and s_x < 0)
        nreg = "-NOREG" if S["noreg"] else ""
        def full(ff): return S["prefix"] + ff + nreg + ("-WRONG-SIGN" if ff == "FAIL-RESPONSE" and wrong else "")
        if first_fail is None and not pending: name = S["pass_name"]
        elif first_fail is not None and not pending: name = full(first_fail)
        else:
            name = "PENDING (undecided checks: %s)" % ", ".join(pending)
            if first_fail is not None: name += "; first failing so far: %s" % full(first_fail)
        out["names"][arm] = name
        b["negative_slope_beside"] = wrong
    out["headway_beside"] = ("read" if hw else "not read")
    return out


# ---------------------------------------------------------------- build controls (card section 6, Build)
def build_controls(probe_dir=None, probes_json=None, identity=None):
    probe_dir = probe_dir or PROBE_DIR; probes_json = probes_json or PROBES_JSON; identity = identity or IDENTITY
    import torch
    pj = J(probes_json)
    files = {"L1F_s0": "PROBE180_L1_RH_s0.pt", "U2_s0": "PROBE180_U2_RH_s0.pt"}
    C = {a: {} for a in RUNLIST}
    exist = {a: os.path.exists(f"{probe_dir}/{n}") for a, n in files.items()}
    for a, n in files.items():
        C[a]["probe_file_sha_equals_PROBES_ADD180"] = bool(exist[a] and sha_file(f"{probe_dir}/{n}") == pj["probes"].get(a))
        C[a]["probes_json_level_and_declared"] = pj.get("level", {}).get(a) == ARM[a]["level"]
    lp = {a: torch.load(f"{probe_dir}/{n}", map_location="cpu", weights_only=False) for a, n in files.items() if exist[a]}
    for a in RUNLIST:
        C[a]["probe_meta_base_sha256_equals_RH_s0"] = bool(a in lp and lp[a]["meta"].get("base_sha256") == RH_SHA)
    # L1F: meta.level 1; w = raw w / 0.245; U2: b = 0, |w| equals the probe build record, probe_form
    if "L1F_s0" in lp and os.path.exists(f"{probe_dir}/PROBE180_L1RAW_RH_s0.pt"):
        raw = torch.load(f"{probe_dir}/PROBE180_L1RAW_RH_s0.pt", map_location="cpu", weights_only=False)
        cr = float(pj["c_r"]["L1F_s0"])
        C["L1F_s0"]["probe_meta_level_1"] = lp["L1F_s0"]["meta"].get("level") == 1
        C["L1F_s0"]["probe_w_equals_raw_w_over_c_r1"] = bool(torch.allclose(lp["L1F_s0"]["w"].double(), raw["w"].double() / cr, rtol=1e-5, atol=1e-9))
        C["L1F_s0"]["W_equals_0.0001_c_r1"] = abs(float(pj["w"]["L1F_s0"]) - 1e-4 * cr) <= 1e-9
    else:
        for k in ("probe_meta_level_1", "probe_w_equals_raw_w_over_c_r1", "W_equals_0.0001_c_r1"): C["L1F_s0"][k] = False
    up = f"{probe_dir}/U2PROBE180_s0.json"
    if "U2_s0" in lp and os.path.exists(up):
        u = J(up)
        w = lp["U2_s0"]["w"].double()
        C["U2_s0"]["probe_b_zero_and_form_u_response_direction"] = bool(float(lp["U2_s0"]["b"]) == 0.0 and lp["U2_s0"]["meta"].get("probe_form") == "u_response_direction")
        C["U2_s0"]["probe_norm_equals_build_record"] = abs(float(w.norm()) - float(u["norm_w_probe180_U2"])) <= 1e-4 * float(u["norm_w_probe180_U2"])
        wu = float(u["W_C1P"]) * float(u["norm_w_probe179_RH_s0"]) / float(u["norm_w_probe180_U2"])
        C["U2_s0"]["W_equals_stiffness_matched_W_C1P"] = abs(float(pj["w"]["U2_s0"]) - wu) <= 1e-9 and abs(float(u["W_u"]) - float(pj["w"]["U2_s0"])) <= 1e-9
        C["U2_s0"]["probe_sha_equals_build_record"] = u.get("probe_sha256") == pj["probes"].get("U2_s0")
    else:
        for k in ("probe_b_zero_and_form_u_response_direction", "probe_norm_equals_build_record", "W_equals_stiffness_matched_W_C1P", "probe_sha_equals_build_record"): C["U2_s0"][k] = False
    # the sources named by PROBES_ADD180.json are the files on disk
    for a, n in (("L1F_s0", "L1PROBE180_s0.json"), ("U2_s0", "U2PROBE180_s0.json")):
        C[a]["probes_json_source_sha_equals_file"] = bool(os.path.exists(f"{probe_dir}/{n}") and sha_file(f"{probe_dir}/{n}") == pj.get("sources", {}).get(n))
    # trainer identity at the default level (build-time check, MEASURED in the build): max abs state-dict difference 0.0 in every shape
    try:
        idn = J(identity); ok = bool(idn.get("pass") is True and idn["shapes"] and all(s["max_abs_diff"] == 0.0 and s["pass"] is True for s in idn["shapes"].values()))
    except Exception:                                                                     # noqa: BLE001
        ok = False
    for a in RUNLIST: C[a]["trainer_identity_at_default_level_max_abs_diff_zero"] = ok
    for a in RUNLIST: C[a]["PASS"] = all(v is True for k, v in C[a].items() if k != "PASS")
    exp = {"files": {a: pj["probes"].get(a) for a in RUNLIST}, "W": {a: float(pj["w"][a]) for a in RUNLIST}}
    return C, exp


# ---------------------------------------------------------------- run controls (card section 6, Trainer)
def run_controls(runs_dir, exp):
    C = {}
    for r in RUNLIST:
        S = ARM[r]; d = f"{runs_dir}/A180_{r}"
        e = {"present": all(os.path.exists(f"{d}/{n}") for n in ("selfcheck.json", "PASS.json", "RUN_RECORD.json", "train_log.jsonl"))}
        if e["present"]:
            sc = J(f"{d}/selfcheck.json"); lv = sc["levers"]; ini = lv["init_ckpt"]; pas = J(f"{d}/PASS.json"); rr = J(f"{d}/RUN_RECORD.json")
            terms = (sc.get("live") or {}).get("terms") or {}
            e["selfcheck_declared_vs_built_PASS"] = sc.get("declared_vs_built") == "PASS" and (sc.get("live") or {}).get("pass") is True
            e["glive_terms_finite"] = bool(terms) and all(math.isfinite(float(v)) for v in terms.values()) and not (sc["live"].get("missing_terms")) and not (sc["live"].get("unexpected_terms"))
            e["PASS_json_pass"] = pas.get("PASS") is True and pas.get("run") == r
            e["run_record_argv_equals_PASS"] = rr.get("argv_sha256") == pas.get("argv_sha256") and rr.get("run") == r
            e["init_step0_equals_RH"] = bool(ini["sha256"] == RH_SHA and ini["n_mismatch_after_load"] == 0 and ini["applied"] is True)
            e["dagger_p_zero"] = lv.get("dagger_p") == 0.0
            rows = [json.loads(l) for l in io.open(f"{d}/train_log.jsonl", encoding="utf-8") if l.strip()]
            has = [("act_cons" in x, "act_cons_n" in x) for x in rows]
            want_sha, want_w = exp["files"].get(r), exp["W"].get(r)
            e["w_act_cons_equals_PROBES_ADD180"] = lv.get("w_act_cons") == want_w
            e["probe_sha_declared"] = lv.get("act_cons_probe_sha256") == want_sha and pas.get("probe_sha256") == want_sha
            e["logs_act_cons_finite"] = bool(rows) and all(a and b for a, b in has) and all(math.isfinite(float(x["act_cons"])) and math.isfinite(float(x["act_cons_n"])) for x in rows)
            ap = sc.get("act_cons_probe", {}); built = sc.get("act_cons", {})
            e["selfcheck_n_valid_positive"] = bool(ap.get("n_valid", 0) > 0)
            e["grad_abs_sum_elsewhere_exactly_zero"] = ap.get("grad_abs_sum_elsewhere") == 0.0
            e["all_invalid_control_exactly_zero_no_graph"] = ap.get("control_all_invalid_term") == 0.0 and ap.get("control_all_invalid_has_graph") is False
            e["act_cons_probe_pass"] = ap.get("pass") is True
            if S["level"] == 1:
                e["grad_norms_positive_L1_predictor_actembed"] = bool(ap.get("grad_norm_predictor_L1", 0) > 0 and ap.get("grad_norm_act_embed", 0) > 0)
                e["no_level2_reach_key"] = not any(k in ap for k in ("grad_norm_predictor_L2", "grad_norm_macro_L2"))
                e["built_record_level1_k10_probe_level1_reads"] = bool(built.get("level") == 1 and built.get("l1_k") == 10 and built.get("probe_level") == 1 and built.get("reads") == [[6, 1.2], [10, 2.0]])
                e["levers_act_cons_level_1"] = lv.get("act_cons_level") == 1
            else:
                e["grad_norms_positive_L2_predictor_macro_actembed"] = bool(ap.get("grad_norm_predictor_L2", 0) > 0 and ap.get("grad_norm_macro_L2", 0) > 0 and ap.get("grad_norm_act_embed", 0) > 0)
                e["no_level1_reach_key"] = "grad_norm_predictor_L1" not in ap
                e["built_record_level2_k5"] = bool(built.get("level") == 2 and built.get("l2_k") == 5)
                e["no_levers_act_cons_level_key"] = "act_cons_level" not in lv
                e["u2_probe_sha_is_03c9abe3"] = str(lv.get("act_cons_probe_sha256", "")).startswith("03c9abe3")
            e["PASS"] = all(v is True for k, v in e.items() if k not in ("present", "PASS"))
        C[r] = e
    return C


def reader_controls(out_dir=None):
    out_dir = out_dir or OUT
    R = {}
    r1, c9 = {}, {}
    for r in RUNLIST:
        p = f"{out_dir}/anticopy_r1/A180_{r}/R1_RESULT.json"
        r1[r] = (J(p)["pass"] if os.path.exists(p) else None)
        p = f"{out_dir}/anticopy/A180_{r}/imag/RESULT_IMAG_s{SEED('A180_' + r)}.json"
        c9[r] = (all(abs(v) <= 1e-12 for v in J(p)["controls"]["c9_zero_offset_maxabs"].values()) if os.path.exists(p) else None)
    R["r1_copylast_exact_zero_per_arm"] = r1
    R["r2_c9_zero_offset_all_zero_per_arm"] = c9
    p3 = f"{out_dir}/anticopy/r3/imag/RESULT_IMAG_s9008.json"
    if os.path.exists(p3) and os.path.exists(ADD155):
        m = maxrel(strip(J(p3)), strip(J(ADD155))); R["r3_RH_s0_reread_vs_ADD155"] = {"max_rel_diff": m, "tolerance": 1e-9, "pass": bool(m <= 1e-9)}
    else:
        R["r3_RH_s0_reread_vs_ADD155"] = {"pass": None, "note": "r3 result or ADD155 reference absent"}
    return R


def load_ceilings(out_dir=None):
    """c* per (label, level): the new arms at their level (ceiling/A180_<RUN>/READER_CEILING_L<level>.json) and the reused C0R0_s0 at both levels; None when absent"""
    out_dir = out_dir or OUT
    c = {}
    for lab, lv in [("A180_" + r, ARM[r]["level"]) for r in RUNLIST] + [("A157_C0R0_s0", 1), ("A157_C0R0_s0", 2)]:
        p = f"{out_dir}/ceiling/{lab}/READER_CEILING_L{lv}.json"
        c[f"{lab}|L{lv}"] = J(p)["lead_gap"]["reader_ceiling_slope"] if os.path.exists(p) else None
    return c


def ceiling_control(ceilings, a179_dir=None, l1_artifact=None):
    """section 6: c* of the reused C0R0_s0 extraction reproduces 0.152 at L1 k10 (the build's artifact, exactly) and 0.169 at L2 k5 (ADD179's RESULT_A179.json, exactly); both also round to the card values; else the bar 1 ratio is INVALID"""
    a179_dir = a179_dir or A179; l1_artifact = l1_artifact or CEIL_ART_L1
    res = {}
    ref = {1: None, 2: None}
    if os.path.exists(l1_artifact): ref[1] = J(l1_artifact)["lead_gap"]["reader_ceiling_slope"]
    p = f"{a179_dir}/RESULT_A179.json"
    if os.path.exists(p): ref[2] = (J(p).get("reader_ceilings_c_star_lead_gap_L2_k5") or {}).get("A157_C0R0_s0")
    for lv in (1, 2):
        c = ceilings.get(f"A157_C0R0_s0|L{lv}")
        if c is None: res[f"L{lv}"] = {"c_star": None, "pass": None}; continue
        r = ref[lv]
        res[f"L{lv}"] = {"c_star": c, "reference_artifact_value": r, "card_value": CEIL_CARD[lv], "equals_artifact_1e-9": (None if r is None else bool(abs(c - r) <= 1e-9)), "rounds_to_card_value": bool(round(c, 3) == CEIL_CARD[lv]),
                         "pass": (None if r is None else bool(abs(c - r) <= 1e-9 and round(c, 3) == CEIL_CARD[lv]))}
    res["PASS"] = and3(res["L1"]["pass"], res["L2"]["pass"])
    return res


def load_floors(reused_dir=None):
    """the floors: REUSED/RESULT_A157.json floor.A4_L<l>_slope_abs_C0R0b_minus_C0R0_s0, each cross-checked with the two A157 imag files and with the card constant (3 decimals)"""
    reused_dir = reused_dir or REUSED
    p = f"{reused_dir}/RESULT_A157.json"
    if not os.path.exists(p): return {1: None, 2: None}, {l: {"pass": None, "note": "RESULT_A157.json absent"} for l in (1, 2)}
    d = J(p)
    a = f"{reused_dir}/anticopy/A157_C0R0_s0/imag/RESULT_IMAG_s9019.json"; bb = f"{reused_dir}/anticopy/A157_C0R0b_s0/imag/RESULT_IMAG_s9027.json"
    vals, chk = {}, {}
    for lv, k4 in ((1, K_A4_L1), (2, K_A4_L2)):
        v = d["floor"][FLOOR_KEY[lv]]; vals[lv] = v
        if not (os.path.exists(a) and os.path.exists(bb)): chk[lv] = {"pass": None, "note": "A157 imag files absent for the cross-check", "floor": v}; continue
        rec = abs(J(bb)["A4"][k4]["slope"] - J(a)["A4"][k4]["slope"])
        chk[lv] = {"pass": bool(abs(rec - v) <= 1e-9 and round(v, 3) == FLOOR_CARD[lv]), "floor": v, "recomputed_from_imag_files": rec, "card_value": FLOOR_CARD[lv], "key_path": f"{p} :: floor.{FLOOR_KEY[lv]}"}
    return vals, chk


def load_neg3(a179_dir=None, reused_dir=None):
    """bar 5 of U2: NEG3_s0 -1.305 vs C0R0_s0 -0.966 (ADD179 RESULT_A179.json bar5), cross-checked against the two imag files"""
    a179_dir = a179_dir or A179; reused_dir = reused_dir or REUSED
    p = f"{a179_dir}/RESULT_A179.json"
    if not os.path.exists(p): return None, {"pass": None, "note": "RESULT_A179.json absent"}
    b5 = J(p)["bar5"]
    n = f"{a179_dir}/anticopy/A179_NEG3_s0/imag/RESULT_IMAG_s9030.json"; c = f"{reused_dir}/anticopy/A157_C0R0_s0/imag/RESULT_IMAG_s9019.json"
    if not (os.path.exists(n) and os.path.exists(c)): return {"neg3": b5["NEG3_s0_slope"], "c0r0": b5["C0R0_s0_slope"]}, {"pass": None, "note": "imag files absent for the cross-check"}
    sn, sc = J(n)["A4"][K_A4_L2]["slope"], J(c)["A4"][K_A4_L2]["slope"]
    ok = bool(abs(sn - b5["NEG3_s0_slope"]) <= 1e-9 and abs(sc - b5["C0R0_s0_slope"]) <= 1e-9)
    return {"neg3": b5["NEG3_s0_slope"], "c0r0": b5["C0R0_s0_slope"]}, {"pass": ok, "recomputed": {"neg3": sn, "c0r0": sc}, "source": f"{p} :: bar5"}


def trajectory(runs_dir):
    T = {}
    for r in RUNLIST:
        p = f"{runs_dir}/A180_{r}/train_log.jsonl"
        if os.path.exists(p):
            rows = [json.loads(l) for l in io.open(p, encoding="utf-8") if l.strip()]
            T[r] = {"steps": [rows[0]["step"], rows[-1]["step"]], "act_cons_first_last": [rows[0].get("act_cons"), rows[-1].get("act_cons")], "act_cons_n_first_last": [rows[0].get("act_cons_n"), rows[-1].get("act_cons_n")]}
    return T


def arm_controls_ok(arm, build_c, run_c, rd_c, ceil_c, floor_c, neg3_c):
    """per-arm three-valued control verdict: its build / trainer / reader controls, the shared r3, its level's ceiling control and floor, and (U2) the NEG3 cross-check"""
    lv = ARM[arm]["level"]
    vals = [build_c[arm]["PASS"], run_c[arm]["PASS"] if run_c[arm]["present"] else None, rd_c["r1_copylast_exact_zero_per_arm"][arm], rd_c["r2_c9_zero_offset_all_zero_per_arm"][arm],
            rd_c["r3_RH_s0_reread_vs_ADD155"]["pass"], ceil_c[f"L{lv}"]["pass"], floor_c[lv]["pass"]]
    if arm == "U2_s0": vals.append(neg3_c["pass"])
    return False if any(v is False for v in vals) else (None if any(v is None for v in vals) else True)


def gather_imag(out_dir=None, reused_dir=None):
    out_dir = out_dir or OUT; reused_dir = reused_dir or REUSED
    imag = {}
    for r in RUNLIST:
        p = f"{out_dir}/anticopy/A180_{r}/imag/RESULT_IMAG_s{SEED('A180_' + r)}.json"
        imag[r] = J(p) if os.path.exists(p) else None
    p = f"{reused_dir}/anticopy/A157_C0R0_s0/imag/RESULT_IMAG_s9019.json"
    imag["C0R0_s0"] = J(p) if os.path.exists(p) else None
    return imag


def main(argv=None):
    imag = gather_imag()
    ceilings = load_ceilings()
    cx = {a: ceilings.get(f"A180_{a}|L{ARM[a]['level']}") for a in RUNLIST}
    pf = f"{OUT}/fam/read/acfam_a180/READ_ACFAM.json"; fam = J(pf) if os.path.exists(pf) else None
    ph = f"{OUT}/fam/read/hw_a180/RESULT_HEADWAY.json"; hw = J(ph) if os.path.exists(ph) else None
    floors, floor_c = load_floors(); neg3, neg3_c = load_neg3()
    try:
        build_c, exp = build_controls()
    except Exception as ex:                                              # a build input that cannot be read is a failed control, never a silent pass
        build_c, exp = {a: {"PASS": False, "error": "%s: %s" % (type(ex).__name__, str(ex)[:300])} for a in RUNLIST}, {"files": {}, "W": {}}
    run_c = run_controls(RUNS, exp) if exp["files"] else {r: {"present": False} for r in RUNLIST}
    rd_c = reader_controls(); ceil_c = ceiling_control(ceilings)
    ok = {a: arm_controls_ok(a, build_c, run_c, rd_c, ceil_c, floor_c, neg3_c) for a in RUNLIST}
    res = decide(imag, cx, fam, ok, floors, neg3, hw)
    res.update({"card": "PREREG_V8F_PROOF_ADD180", "tier": "A3/A4 T0 (world-model diagnostics on logged frames, never driving performance); families T1-kin/hb0.2", "base": "RH_s0 (one base, seed 0)",
                "controls": {"build": build_c, "run": run_c, "reader": rd_c, "ceiling": ceil_c, "floor_source": floor_c, "neg3_source": neg3_c, "ALL_PASS_per_arm": ok},
                "reader_ceilings_c_star_lead_gap": ceilings, "term_train_log_trajectory_beside": trajectory(RUNS),
                "own_probe_readings_beside": (J(f"{OUT}/beside/OWN_PROBE_READ_A180.json") if os.path.exists(f"{OUT}/beside/OWN_PROBE_READ_A180.json") else "NOT READ (see driver.log)"),
                "headway_file": ph if hw else None, "families_file": pf if fam else None})
    io.open(f"{OUT}/RESULT_A180.json", "w", encoding="utf-8", newline="\n").write(json.dumps(res, indent=1, default=str))
    L = ["# ADD180 ACTCONS-L1 / U2 verdict (generated by assemble_a180.py)", ""]
    for a in RUNLIST:
        b = res["bars"][a]
        L += ["## %s (level %d, cell %s)" % (a, b["level"], b["cell"]), "Name: **%s**" % res["names"][a], "Controls ALL_PASS: %s" % ok[a], ""]
        L += ["* bar %s: %s" % (k, (b.get(k) or {}).get("pass")) for k in ("bar1", "bar2", "bar3", "bar4", "bar5")] + [""]
        L += ["Bar 1 (s, ci, c*, ratio): %s" % json.dumps(b["bar1"], default=str), "Bar 4 (X - C0R0_s0 vs floor): %s" % json.dumps(b["bar4"], default=str), "",
              "Beside (decide nothing): uncalibrated ADD155 band label on s_X: %s; other level A4 cell: %s." % (b.get("A4_uncalibrated_ADD155_label_beside"), json.dumps(b.get("A4_other_level_cell_beside"), default=str)), ""]
    L += ["Tier stamps: A3/A4 T0; families T1-kin/hb0.2. Estimators: A3/A4 per-cell intervals of ADD155 (clip-cluster bootstrap); c* clip-cluster bootstrap; families paired episode-cluster bootstrap B 2,000, one seed level (read_acfam_a180.py). One base, one seed: a PASS is single-base and named PENDING until replicated."]
    io.open(f"{OUT}/VERDICT_A180.md", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("WROTE", f"{OUT}/RESULT_A180.json", res["names"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
