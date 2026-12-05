#!/usr/bin/env python3
"""LEVEL 2 navtest reader (PREREG_LEVEL2.md sha256 fb33a40a...; AMENDMENT_1 sec 2.6; AMENDMENT_2; AMENDMENT_3).  Mechanics only, mirroring ens_read.py: it prints every measure of card 4.2 / 5 and every
control of card 6 that the navtest stage owns, and DECIDES NOTHING after the numbers: bars and outcomes are typed ONCE below (BARS, OUTCOMES), before any number is read.

  python l2_navtest_read.py --p5c-dir <eval/p5c> --out-dir <dir> [--config <json>]

Judged route (card 4.2) = PDMS by TABLE LOOKUP at the pick on the sha-pinned banked C1 64-proposal tables full_C1_s{0,1}of2.jsonl (tr.* at the new pick; C1 = its banked pick), tier T1
(NAVSIM v1.1, LQR-tracked).  CTRL-T then checks the pinned harness: CSV == table at the pick (<= 1e-6) and the pass-1 identity (p5c_read_prep identity).  Estimator = p5c_read.Boot (paired log-cluster
bootstrap over the 136 navtest logs, 10,000 draws, seed 20260927, 95 % percentile).  Units: PDMS and sub-scores x 100.
WHICH VARIANCE EACH INTERVAL ANSWERS: logs (the bootstrap: 'another draw of LOGS'); TRAINING = L2_s1 (R, F), the bootstrap is blind to it; INFERENCE = zero by CTRL-DET (the same C1 forward, bit for bit).
A stage that has not run is PENDING, never a pass.  Any control FAIL = INVALID (numbers descriptive); PENDING with no FAIL = PROVISIONAL and ADOPT is withheld.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------------------------- typed ONCE, before any number (card 5)
CARD = "PREREG_LEVEL2.md (sha256 fb33a40a...) + AMENDMENT_1/2/3"
F_REFE, GOAL = 0.1158, 94.55
BARS = {"P1": "CI-lo(D0) > 0", "P2": "D0 >= 2*max(F, F_REFe), F = |PDMS(s0) - PDMS(s1)|, F_REFe = 0.1158",
        "G": "none of NC, DAC, TTC, EP, C on s0 is separated worse (CI-hi(delta) < 0)",
        "R": "D1 > 0 with no separated-adverse PDMS or sub-score on s1", "FAMILIES": "all four present (LONGITUDINAL, LATERAL, TACTICAL, STRATEGIC in full), none separated worse on a binding component"}
OUTCOME_ORDER = ("INVALID", "NULL-CV", "ADVERSE", "NULL", "SEPARATED-SMALL", "ADOPT")        # precedence, card 5
NEXT = {"INVALID": "fix the failed control under a dated amendment and re-read; no bar moves",
        "NULL-CV": "Level 1 and Level 2 both NULL-CV: the new-information levers in flight (VAGT / D7 / H-VAGT-FCAST-1) carry the safety terms; the scorer re-opens only via 8.2 Level 3 (PI decision)",
        "ADVERSE": "CV-eligible and did not transfer: the navtrain -> navtest shift is the defect: next 8.1 DATA-L2",
        "NULL": "as NULL-CV: new-information levers in flight; scorer re-opens only via 8.2 Level 3 (PI decision)",
        "SEPARATED-SMALL": "not adopted; next L2_s2 by these bars",
        "ADOPT": "L2_s0 becomes C1's read-out (SPEC amendment + registry row, landed by the MM); next: composition with the D7 selector under its own card"}
SUBS = ("nc", "dac", "ttc", "ep", "c", "ddc")
JUDGED = ("nc", "dac", "ttc", "ep", "c")
COLS = {"nc": "no_at_fault_collisions", "dac": "drivable_area_compliance", "ep": "ego_progress", "ttc": "time_to_collision_within_bound", "c": "comfort", "ddc": "driving_direction_compliance", "pdms": "score"}
NEW, CMP = "L2s0", "C1"                                  # the p5c-chain arm labels (decision arm / comparator)

HERE = Path(__file__).resolve().parent
DATA = "E:/Projects/TanitAD/data/refe_navtest"
PROP = "E:/Projects/TanitAD-artifacts/scorer_gym_20261107/p5c_next/propscore"
REAL = {"rehearsal": None, "n_tokens": 12146, "n_logs": 136,
        "tbl": [PROP + "/full_C1_s0of2.jsonl", PROP + "/full_C1_s1of2.jsonl"],
        "tbl_sha": ["9d1239a250c021b89480b0079f2d66ac7b319a3eaee73c80a3deac208b89b42e", "77588849ce5a3080e5ec941f71ba1b52f380fdc04d406849416e8c73c99a99d0"],
        "csv_c1": DATA + "/score/refe_stage2_p5c_c1/refe_stage2_p5c_c1.csv", "csv_c1_sha": "7ae39f85d3c3dc875ccbbb43036f59b03fe953d09f47356ad134dd30e9a49d25",
        "csv_arm": DATA + "/score/refe_stage2_{name}/refe_stage2_{name}.csv", "names": {"s0": "l2_s0", "s1": "l2_s1"},
        "run": "F:/l2_run", "csv_lines": 12148}


def sha256_file(p, chunk=1 << 22):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def ctrl(passed, **kw):
    return {"pass": passed, "status": "PENDING" if passed is None else ("PASS" if passed else "FAIL"), **kw}


def sep(c):
    return bool(c["lo"] > 0 or c["hi"] < 0)


def fmt(c):
    return f"{c['point']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]"


def fmtl(c):
    return f"{c['point']:.4f} [{c['lo']:.4f}, {c['hi']:.4f}]"


def jload(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def load_tables(paths):
    T = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                j = json.loads(line)
                T[j["token"]] = {"log": j["log"], "tr": {m: np.asarray(v, float) for m, v in j["tr"].items()}}
    return T


def read_csv(p):
    out = {}
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["token"] == "average":
                continue
            if r["valid"] != "True":
                raise SystemExit(f"REFUSED: invalid row {r['token']} in {p}")
            out[r["token"]] = {k: float(r[c]) for k, c in COLS.items()}
    return out


# ---------------------------------------------------------------------------------------------- the pure decision (typed once; tested on synthetic numbers)
def bars_from_deltas(d0, d1, f_point):
    """d0 / d1: {metric: {point, lo, hi}} for 'pdms' and SUBS (arm - C1, x100).  -> the card's P1, P2, G, R.  `f_point` = |PDMS(s0) - PDMS(s1)| (x100)."""
    p2_bar = 2.0 * max(float(f_point), F_REFE)
    g_adv = [m for m in JUDGED if d0[m]["hi"] < 0]
    r_adv = [m for m in ("pdms",) + JUDGED if d1[m]["hi"] < 0]
    return {"P1": bool(d0["pdms"]["lo"] > 0), "P2": bool(d0["pdms"]["point"] >= p2_bar), "P2_threshold": p2_bar, "F": float(f_point), "G": not g_adv, "G_separated_adverse": g_adv,
            "R": bool(d1["pdms"]["point"] > 0 and not r_adv), "R_separated_adverse": r_adv, "CI_contains_0": bool(d0["pdms"]["lo"] <= 0 <= d0["pdms"]["hi"]), "ADVERSE_CIhi_lt_0": bool(d0["pdms"]["hi"] < 0)}



def outcome_of(b, *, null_cv, invalid, families_ok, ctrl_t_pass, pending):
    """Card 5, precedence order.  Returns (outcome, note).  ADOPT needs P1, P2, G, R + CTRL-T PASS + the four families present with none separated worse; with controls/families PENDING it is withheld."""
    if invalid:
        return "INVALID", "a control FAILED"
    if null_cv:
        return "NULL-CV", "no step is eligible for L2_s0: navtest is not read for a decision"
    if b["ADVERSE_CIhi_lt_0"] or not b["G"]:
        return "ADVERSE", "CI-hi(D0) < 0" if b["ADVERSE_CIhi_lt_0"] else "G fails: " + ",".join(m.upper() for m in b["G_separated_adverse"])
    if b["CI_contains_0"] or not b["P1"]:
        return "NULL", "the CI of D0 contains 0"
    if not (b["P2"] and b["R"]):
        return "SEPARATED-SMALL", "P1 and G hold; " + ", ".join(n for n, v in (("P2", b["P2"]), ("R", b["R"])) if not v) + " fails"
    if ctrl_t_pass is not True or families_ok is not True or pending:
        return "PENDING (P1, P2, G, R hold)", "ADOPT withheld: CTRL-T / families / other controls " + ("PENDING" if (pending or ctrl_t_pass is None or families_ok is None) else "not all satisfied")
    return "ADOPT", "P1, P2, G, R, CTRL-T PASS, all four families present and none separated worse"


# ---------------------------------------------------------------------------------------------- families (stage outputs, discovered by fixed names)
def families_block(O, R):
    low = NEW.lower()
    fam = {"longitudinal": None, "lateral": None, "tactical": None, "strategic": None}
    note, adverse = [], []
    fp = f"{O}/families_{low}/famci_{NEW}_vs_{CMP}.json"
    fj = jload(fp)
    if fj:
        fr = (fj.get("frames") or {}).get("executed_tracked")
        for fname in ("longitudinal", "lateral"):
            comps = (fr or {}).get("families", {}).get(fname)
            if not isinstance(comps, dict) or not comps:
                fam[fname] = {"status": "ABSENT", "reason": f"no {fname} components in {fp} (executed_tracked)"}
                continue
            rows, n_ok = {}, 0
            for k, e in comps.items():
                if isinstance(e, dict) and e.get("status") == "OK":
                    dd = e["diff_B_minus_A"]
                    adv = R.entry_adverse(k, e)
                    rows[k] = {"diff_arm_minus_c1": dd, "n_tokens": e.get("n_tokens"), "n_logs": e.get("n_logs"), "separated": sep(dd), "separated_worse": adv}
                    n_ok += 1
                    if adv:
                        adverse.append(f"{fname}:{k}")
                elif isinstance(e, dict):
                    rows[k] = {"status": e.get("status"), "reason": e.get("reason")}
            fam[fname] = {"status": "OK" if n_ok else "NO COMPONENT COMPUTED", "components": rows, "n_computed": n_ok}
    else:
        for fname in ("longitudinal", "lateral"):
            fam[fname] = {"status": "PENDING", "reason": f"NOT RUN: {fp} absent (pass-1 and p5c_families are stages of the read chain)"}
    tact = jload(f"{O}/tactical_{low}.json")
    if tact:
        ca = tact.get("command_adherence", {})
        try:
            ad = ca["paired_C1_minus_x"]["C1-C0"]["turn_active"]["accuracy_delta"]
            w = bool(ad["hi"] < 0)
            if w:
                adverse.append("tactical:command_adherence.turn_active.accuracy")
            fam["tactical"] = {"status": ca.get("status", "OK"), "command_adherence_accuracy_delta_arm_minus_c1": ad, "separated_worse": w, "goal_setting": (tact.get("goal_setting") or {}).get("status"),
                               "goal_setting_reason": ((tact.get("goal_setting") or {}).get("reason") or "")[:160]}
        except (KeyError, TypeError) as e:
            fam["tactical"] = {"status": "UNDECIDED", "reason": f"tactical json has no paired accuracy delta ({e!r}); command_adherence status {ca.get('status')}"}
    else:
        fam["tactical"] = {"status": "PENDING", "reason": f"NOT RUN: tactical_{low}.json absent"}
    st = jload(f"{O}/strategic_{NEW}_vs_{CMP}.json")
    if st:
        try:
            pk = list(st["paired_vs_base"])[0]
            sd = st["paired_vs_base"][pk]["S_DEC"]["turn_active"]
            w = bool(sd["accuracy_delta"]["hi"] < 0)
            if w:
                adverse.append("strategic:S_DEC.turn_active.accuracy")
            goal = {sub: {"n": blk.get("n"), "endpoint_error_m": blk.get("endpoint_error_m"), "route_progress_ratio": blk.get("route_progress_ratio")}
                    for sub, blk in st["paired_vs_base"][pk].get("S_GOAL", {}).items() if isinstance(blk, dict) and "endpoint_error_m" in blk}
            fam["strategic"] = {"status": "OK", "pair": pk, "S_DEC_turn_active_accuracy_delta": sd["accuracy_delta"], "n": sd.get("n"), "separated_worse": w, "S_GOAL": goal}
        except (KeyError, TypeError, IndexError) as e:
            fam["strategic"] = {"status": "UNDECIDED", "reason": f"strategic json shape unexpected ({e!r})"}
    else:
        fam["strategic"] = {"status": "PENDING", "reason": f"NOT RUN: strategic_{NEW}_vs_{CMP}.json absent"}
    present = [k for k, v in fam.items() if v and v.get("status") not in ("PENDING", "ABSENT", "UNDECIDED", "NO COMPONENT COMPUTED")]
    any_pending = any(v.get("status") == "PENDING" for v in fam.values())
    ok = None if any_pending else bool(len(present) == 4 and not adverse)
    return {"families": fam, "all_four_present": len(present) == 4, "separated_worse_binding": adverse, "ok": ok, "note": note,
            "binding_components": "longitudinal/lateral: every component with a decidable polarity (p5c_read.entry_adverse); tactical: turn-active command-adherence accuracy; strategic: S_DEC turn-active accuracy"}


# ---------------------------------------------------------------------------------------------- earlier card-6 controls (run dir)
def earlier_controls(cfg, gate):
    run, C = cfg["run"], {}
    for nm, rel in (("CTRL-REPRO", "controls/ctrl_repro.json"), ("CTRL-PASS", "controls/ctrl_pass_real.json")):
        j = jload(f"{run}/{rel}")
        C[nm] = ctrl(None if j is None else bool(j.get("pass") is True), file=f"{run}/{rel}")
    for seed in (0, 1):
        j = jload(f"{run}/runs/l2_seed{seed}/ctrl_frozen.json")
        C[f"CTRL-FROZEN-seed{seed}"] = ctrl(None if j is None else bool(j["frozen"]["unchanged"] and j["frozen"]["optimizer_param_ids_in_trunk"] == 0 and j["zg"]["all_nonzero"]),
                                            file=f"{run}/runs/l2_seed{seed}/ctrl_frozen.json")
    for arm in ("s0", "s1", "red"):
        j = jload(f"{run}/cv_select_{arm}.json")
        C[f"CTRL-CV-{arm}"] = ctrl(None if j is None else bool((j.get("ctrl_cv") or {}).get("pass") is True), file=f"{run}/cv_select_{arm}.json")
    red = (gate or {}).get("red")
    C["CTRL-RED"] = ctrl(None if not red else bool(red["pass"]), chosen_step=(red or {}).get("chosen_step"), card="L2_red must choose step 0")
    return C


# ---------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p5c-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config", default=None, help="JSON overriding REAL (rehearsal / tests only); a config with 'rehearsal' set stamps the run REHEARSAL")
    a = ap.parse_args(argv)
    cfg = dict(REAL)
    if a.config:
        cfg.update(json.load(open(a.config, encoding="utf-8")))
    sys.path.insert(0, a.p5c_dir)
    import p5c_read as R
    O = a.out_dir
    os.makedirs(O, exist_ok=True)
    gate = jload(f"{O}/gate.json")
    if gate is None:
        msg = "gate.json absent: the CV gate (l2_nav_arms.py gate) has not run; nothing computed"
        print("L2-NAVTEST-READ PENDING", msg)
        json.dump({"status": "NOT RUN", "reason": msg}, open(f"{O}/read_L2.json", "w"), indent=1)
        return 2
    if gate["verdict"] != "ELIGIBLE":
        out = {"instrument": "l2_navtest_read.py", "card": CARD, "outcome": "NULL-CV", "run_stamp": "VALID (no navtest read)", "next": NEXT["NULL-CV"], "gate": gate,
               "note": "L2_s0 is not CV-eligible: the arm IS C1 and navtest is NOT read for a decision (card 4.2 / 5.2)"}
        json.dump(out, open(f"{O}/read_L2.json", "w"), indent=1)
        v = f"L2-NAVTEST-READ outcome=NULL-CV (navtest not read) s0 chosen_step={gate['s0']['step']} eligible={gate['s0']['eligible_steps']}"
        open(f"{O}/VERDICT_L2.txt", "w").write(v + "\n")
        print(v)
        return 0
    C = {}
    # ---- table integrity + tokens
    th = [sha256_file(p) == s for p, s in zip(cfg["tbl"], cfg["tbl_sha"])]
    C["CTRL-TBL-SHA"] = ctrl(all(th), per_shard=th)
    T = load_tables(cfg["tbl"])
    det = jload(f"{O}/ctrl_det.json")
    pk = np.load(f"{O}/picks.npz", allow_pickle=False) if os.path.exists(f"{O}/picks.npz") else None
    C["CTRL-DET"] = ctrl(None if det is None else bool(det["CTRL-DET"]["pass"]), n=None if det is None else det["CTRL-DET"]["n"])
    C["CTRL-IDENTITY"] = ctrl(None if det is None else bool(det["CTRL-IDENTITY"]["pass"]), detail=None if det is None else {k: det["CTRL-IDENTITY"][k] for k in ("n_pick_mismatch", "max_abs_dlogit_vs_banked", "logits_within_tol")})
    C["CTRL-PICK-RECOMPUTE"] = ctrl(None if det is None else bool(det["CTRL-PICK-RECOMPUTE"]["pass"]))
    C.update(earlier_controls(cfg, gate))
    if pk is None or det is None:
        print("L2-NAVTEST-READ PENDING: ctrl_det.json / picks.npz absent (the seam pass and l2_nav_arms.py arms have not run)")
        json.dump({"status": "NOT RUN", "reason": "seam pass / arms stage absent", "controls": C}, open(f"{O}/read_L2.json", "w"), indent=1, default=float)
        return 2
    tok = [str(t) for t in pk["token"]]
    if set(tok) != set(T) or len(tok) != cfg["n_tokens"]:
        raise SystemExit(f"REFUSED: the seam tokens ({len(tok)}) are not the banked tables' tokens ({len(T)}) / {cfg['n_tokens']}")
    log = [T[t]["log"] for t in tok]
    bt = R.Boot(log)
    n, idx = len(tok), np.arange(len(tok))
    tr = {m: np.stack([T[t]["tr"][m] for t in tok]) for m in COLS}                   # [n, 64] each, 0..1
    ks = {"c1": pk["k_c1_banked"], "s0": pk["k_s0"], "s1": pk["k_s1"]}
    lev = {w: {m: tr[m][idx, k] * 100.0 for m in COLS} for w, k in ks.items()}
    # ---- CTRL-T (c): table at pick == harness CSV; (b) pass-1 identity; both PENDING when their stage has not run
    csvs = {"c1": cfg["csv_c1"], "s0": cfg["csv_arm"].format(name=cfg["names"]["s0"]), "s1": cfg["csv_arm"].format(name=cfg["names"]["s1"])}
    tc, csv_lev = {}, {}
    for w, p in csvs.items():
        if not os.path.exists(p):
            tc[w] = {"status": "PENDING", "reason": f"{p} absent"}
            continue
        lines = sum(1 for _ in open(p, encoding="utf-8"))
        A = read_csv(p)
        if set(A) == set(tok):
            csv_lev[w] = {m: np.array([A[t][m] for t in tok]) * 100.0 for m in COLS}   # Amendment 4 sec 3: the CSV delta, descriptive
        mx = max(abs(tr[m][i, ks[w][i]] - A[t][m]) for i, t in enumerate(tok) for m in COLS) if set(A) == set(tok) else None
        tc[w] = {"status": "OK", "csv_lines": lines, "max_abs_table_at_pick_vs_csv": mx, "pass": bool(mx is not None and mx <= 1e-6 and lines == cfg["csv_lines"]), "csv_sha256": sha256_file(p)}
        if w == "c1":
            tc[w]["csv_sha_equal_pinned"] = tc[w]["csv_sha256"] == cfg["csv_c1_sha"]
            tc[w]["pass"] = bool(tc[w]["pass"] and tc[w]["csv_sha_equal_pinned"])
    C["CTRL-T-c"] = ctrl(None if any(v["status"] == "PENDING" for v in tc.values()) else all(v["pass"] for v in tc.values()), items=tc,
                         note="table at the pick == pinned-harness CSV (<= 1e-6), C1 (banked pick, pinned csv sha), L2_s0, L2_s1")
    ids = {}
    for nm in (NEW, CMP):
        j = jload(f"{O}/identity_{nm}.json")
        if j:
            ids[nm] = {"verdict": j["verdict"], "n": j["n_scored"], "bar": j["bar"], "max_abs_diff": max(j["max_abs_diff"].values())}
    C["CTRL-T-b"] = ctrl(None if any(k not in ids for k in (NEW, CMP)) else all(v["verdict"] == "PASS" and v["n"] == cfg["n_tokens"] and v["bar"] <= 1e-6 for v in ids.values()), items=ids,
                         note="harness CSV == pass-1 tracked rows (p5c_read_prep identity) for L2_s0 and C1; pass-1 not run => PENDING")
    C["CTRL-SET"] = ctrl(bool(n == cfg["n_tokens"] and bt.L == cfg["n_logs"]), n_tokens=n, n_logs=bt.L, expected=[cfg["n_tokens"], cfg["n_logs"]])
    # ---- measures
    d0 = {m: bt.ci(lev["s0"][m] - lev["c1"][m]) for m in COLS}
    d1 = {m: bt.ci(lev["s1"][m] - lev["c1"][m]) for m in COLS}
    fpt = bt.ci(lev["s0"]["pdms"] - lev["s1"]["pdms"])
    F = abs(fpt["point"])
    b = bars_from_deltas(d0, d1, F)
    level = {w: {m: bt.ci(v[m]) for m in COLS} for w, v in lev.items()}
    famb = families_block(O, R)
    # ---- validity / outcome
    fails = [k for k, v in C.items() if v["pass"] is False]
    pend = [k for k, v in C.items() if v["pass"] is None]
    reh = cfg.get("rehearsal")
    stamp = ("REHEARSAL: " + str(reh)) if reh else ("INVALID (numbers descriptive): " + ",".join(fails) if fails else (f"PROVISIONAL (controls pending: {','.join(pend)})" if pend else "VALID"))
    outcome, onote = outcome_of(b, null_cv=False, invalid=bool(fails), families_ok=famb["ok"], ctrl_t_pass=(C["CTRL-T-b"]["pass"] and C["CTRL-T-c"]["pass"]) if (C["CTRL-T-b"]["pass"] is not None and C["CTRL-T-c"]["pass"] is not None) else None, pending=bool(pend))
    adv_names = [m.upper() for m in SUBS + ("pdms",) if d0[m]["hi"] < 0]
    nxt = NEXT.get(outcome.split(" ")[0], "ADOPT needs the pending controls / families first")
    goal_status = "BELOW GOAL" if level["s0"]["pdms"]["point"] < GOAL else "AT/ABOVE GOAL (level half only)"
    sw = {w: int((ks[w] != ks["c1"]).sum()) for w in ("s0", "s1")}
    out = {"instrument": "l2_navtest_read.py", "card": CARD, "run_stamp": stamp, "outcome": outcome, "outcome_note": onote, "next": nxt, "outcome_precedence": list(OUTCOME_ORDER), "bars_typed_once": BARS,
           "tier": "T1 (NAVSIM v1.1, LQR-tracked): PDMS by table lookup at the pick on the sha-pinned banked C1 tables; CTRL-T on the pinned harness",
           "evidence": "MEASURED (this run)", "units": "PDMS and sub-scores x 100",
           "estimator": "paired log-cluster bootstrap, 10,000 draws, seed 20260927, 95 % percentile; answers 'another draw of LOGS' only",
           "variance": {"logs": "the bootstrap (this interval)", "training": "L2_s1 (R, F): a SECOND training seed; the bootstrap is blind to it", "inference": "zero by CTRL-DET (the same C1 forward, bit for bit)"},
           "n_tokens": n, "n_logs": bt.L, "steps": {"s0": gate["s0"], "s1": gate["s1"]}, "switches_vs_c1": sw,
           "D0_s0_minus_c1": d0, "D1_s1_minus_c1": d1, "F_abs_pdms_s0_minus_s1": fpt, "bars": b, "goal": GOAL, "goal_status": goal_status, "separated_adverse_s0": adv_names,
           "level": level, "controls": C, "families": famb,
           "descriptive_harness_csv_delta": ({w: {m: bt.ci(csv_lev[w][m] - csv_lev["c1"][m]) for m in COLS} for w in ("s0", "s1") if w in csv_lev} if "c1" in csv_lev else "PENDING (no C1 CSV)"),
           "descriptive_harness_csv_delta_note": "Amendment 4 sec 3: printed beside the judged table-lookup delta; decides nothing"}
    json.dump(out, open(f"{O}/read_L2.json", "w", encoding="utf-8", newline="\n"), indent=1, default=float)
    L = [f"L2-NAVTEST-READ s0 vs C1  stamp: {stamp}", f"outcome (card 5, precedence {' > '.join(OUTCOME_ORDER)}): {outcome} ({onote})", f"next: {nxt}",
         f"tier T1; n={n} tokens, {bt.L} logs; paired log-cluster bootstrap 10,000 draws seed 20260927 95 % percentile; MEASURED; steps s0={gate['s0']['step']} s1={gate['s1']['step']}",
         "variance answered: logs = the bootstrap; training = L2_s1 (R, F); inference = zero by CTRL-DET",
         f"D0 = s0 - C1 PDMS = {fmt(d0['pdms'])}  ({sw['s0']} tokens switched)   D1 = s1 - C1 PDMS = {fmt(d1['pdms'])}  ({sw['s1']} tokens switched)   F = |s0 - s1| = {F:.4f}",
         f"levels: C1 {fmtl(level['c1']['pdms'])}  s0 {fmtl(level['s0']['pdms'])}  s1 {fmtl(level['s1']['pdms'])}   goal {GOAL}: {goal_status}",
         "s0 sub-score deltas: " + "  ".join(f"{m.upper()} {fmt(d0[m])}" for m in SUBS), "s1 sub-score deltas: " + "  ".join(f"{m.upper()} {fmt(d1[m])}" for m in SUBS),
         f"bars: P1 {b['P1']}  P2(>= {b['P2_threshold']:.4f}) {b['P2']}  G {b['G']} {b['G_separated_adverse']}  R {b['R']} {b['R_separated_adverse']}"]
    for fname in ("longitudinal", "lateral", "tactical", "strategic"):
        v = famb["families"][fname]
        L.append(f"family {fname.upper()}: {v.get('status')} " + (v.get("reason", "") if v.get("status") != "OK" else ""))
        for k, e in (v.get("components") or {}).items():
            L.append(f"    {k}: " + (f"{fmt(e['diff_arm_minus_c1'])} n={e['n_tokens']} logs={e['n_logs']}{' SEPARATED' if e['separated'] else ''}{' WORSE' if e.get('separated_worse') else ''}" if "diff_arm_minus_c1" in e else f"{e.get('status')} {e.get('reason')}"))
    L.append(f"families: all four present {famb['all_four_present']}; separated worse (binding) {famb['separated_worse_binding']}; ok {famb['ok']}")
    L.append("CONTROLS: " + "  ".join(f"{k}={v['status']}" for k, v in C.items()))
    for k, v in C.items():
        L.append(f"  {k}: {json.dumps(v, default=float)[:500]}")
    open(f"{O}/report_L2.txt", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    v1 = (f"L2-NAVTEST-READ {stamp} n={n} logs={bt.L} D0={fmt(d0['pdms'])} D1={fmt(d1['pdms'])} F={F:.4f} outcome={outcome} P1={b['P1']} P2={b['P2']} G={b['G']} R={b['R']} "
          f"level={fmtl(level['s0']['pdms'])} {goal_status}; controls " + ",".join(f"{k}={v['status']}" for k, v in C.items()))
    open(f"{O}/VERDICT_L2.txt", "w", encoding="utf-8", newline="\n").write(v1 + "\n")
    print("\n".join(L[:14]))
    print(v1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
