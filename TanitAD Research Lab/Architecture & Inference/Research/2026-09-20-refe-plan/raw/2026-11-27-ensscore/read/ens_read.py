#!/usr/bin/env python3
"""ENS-SCORE full reader (PREREG_ENSSCORE.md sha256 7423cf9dabe92915a8a4c4532878a68a813591fc7fd14ab083c8a98c33466d63; AMENDMENT_1; AMENDMENT_2_ENSMIN.md for ENSMIN).
Mechanics only, following c1r_read.py. It prints every measure of card section 4 and every control of section 6 and decides nothing after the numbers:
the bars and outcomes are the card's section 5 (ENSMIN: amendment 2 section 5), typed once below.

  python ens_read.py --arm ENS1|ENS1r|ENSMIN --p5c-dir <eval/p5c> --out-dir <dir> [--rehearsal TEXT] [--min-csv PATH]

Judged route = the pinned harness CSV (card section 3 / amendment 2 section 3). Estimator = p5c_read.Boot (paired log-cluster bootstrap, 10,000 draws,
seed 20260927, 95 % percentile, full_set means; answers 'another draw of LOGS' only). Units: PDMS and sub-scores x 100. Tier T1 (NAVSIM v1.1 LQR-tracked).
Stage artifacts are discovered under --out-dir by fixed names; a stage that has not run is printed as NOT RUN / PENDING, never as a pass:
  pass1_<arm>/rows_s*.jsonl   identity_<ARM>.json identity_<CMP>.json   families_<arm>/famci_<ARM>_vs_<CMP>.json
  tactical_<arm>.json         strategic_<ARM>_vs_<CMP>.json            strategic_<ARM>_vs_C0.json
A control with a missing input is PENDING; any FAIL = INVALID (numbers descriptive); PENDING with no FAIL = PROVISIONAL.
"""
from __future__ import annotations

import argparse, csv, glob, hashlib, json, os, re, sys
import numpy as np

CARD_SHA = "7423cf9dabe92915a8a4c4532878a68a813591fc7fd14ab083c8a98c33466d63"
P2_BAR, GOAL = 0.2316, 94.55          # 2*max(F, F_REFe) = 2*0.1158
DATA = "E:/Projects/TanitAD/data/refe_navtest"
ENS = "E:/Projects/TanitAD-artifacts/ensscore"
STAGE = (ENS + "/stage/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/raw/2026-11-27-ensscore")
TBL = "E:/Projects/TanitAD-artifacts/scorer_gym_20261107/p5c_next/propscore/full_C1_s%dof2.jsonl"
TBL_SHA = {0: "9d1239a250c021b89480b0079f2d66ac7b319a3eaee73c80a3deac208b89b42e", 1: "77588849ce5a3080e5ec941f71ba1b52f380fdc04d406849416e8c73c99a99d0"}
CSV_SHA = {"C1": "7ae39f85d3c3dc875ccbbb43036f59b03fe953d09f47356ad134dd30e9a49d25", "C1r": "246c694142a8a41e3e74d38a0253cccde7ccf327a2bb96b2c1b53950d90a9acc"}
M1_JSON = ENS + "/read/m1_csv_ENS1_vs_C1.json"        # the MM's early M1 (ens_m1_csv.py); this reader must reproduce it
COLS = {"nc": "no_at_fault_collisions", "dac": "drivable_area_compliance", "ep": "ego_progress", "ttc": "time_to_collision_within_bound",
        "c": "comfort", "ddc": "driving_direction_compliance", "pdms": "score"}
SUBS = ("nc", "dac", "ttc", "ep", "c", "ddc")
JUDGED = ("nc", "dac", "ttc", "ep", "c")                # DDC is reported, not judged
TERM = {"nc": 0, "dac": 1, "ep": 2, "ttc": 3, "c": 4, "ddc": 5}     # ens_ctrl.agg_np / model score-head order
ARMS = {  # arm -> (harness csv name, comparator, comparator csv name, dump, ctrl json, table route available)
    "ENS1": ("ens_ens1", "C1", "p5c_c1", ENS + "/work/ens_ens1/ens_ens1.npz", ENS + "/work/ens_ens1/ctrl_ENS1.json", True),
    "ENS1r": ("ens_ens1r", "C1r", "p5c_c1r", ENS + "/work/ens_ens1r/ens_ens1r.npz", ENS + "/work/ens_ens1r/ctrl_ENS1r.json", False),
    "ENSMIN": ("ensmin_ens1", "C1", "p5c_c1", ENS + "/work/ens_ens1/ens_ens1.npz", ENS + "/read/ensmin_ens1/ens_min_ENS1.json", True),
}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def csv_path(name):
    return f"{DATA}/score/refe_stage2_{name}/refe_stage2_{name}.csv"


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


def sep(c):
    return bool(c["lo"] > 0 or c["hi"] < 0)


def fmt(c):
    return f"{c['point']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]"


def fmtl(c):
    return f"{c['point']:.4f} [{c['lo']:.4f}, {c['hi']:.4f}]"


def load_tables():
    T = {}
    for s in (0, 1):
        for line in open(TBL % s, encoding="utf-8"):
            j = json.loads(line)
            T[j["token"]] = {"log": j["log"], "tr": {m: np.asarray(v, float) for m, v in j["tr"].items()},
                             "tp": {m: np.asarray(v, float) for m, v in j["tp"].items()}}
    return T


def in_order(z, tok, keys=None):
    """dump arrays reordered to `tok` order (the CSV's sorted order), by token, never by position."""
    dt = [str(t) for t in z["token"]]
    pos = {t: i for i, t in enumerate(dt)}
    if set(pos) != set(tok) or len(pos) != len(dt):
        raise SystemExit("REFUSED: dump tokens differ from the CSV tokens")
    perm = np.array([pos[t] for t in tok])
    return {k: np.asarray(z[k])[perm] for k in (keys or [f for f in z.files if f not in ("meta", "token")])}


def ctrl(passed, **kw):
    """passed: True / False / None (PENDING)."""
    return {"pass": passed, "status": "PENDING" if passed is None else ("PASS" if passed else "FAIL"), **kw}


# ------------------------------------------------------------------------------------------------ CTRL-CODE
def code_ctrl():
    rec = {}
    for ln in open(STAGE + "/CODE.sha256", encoding="utf-8"):
        ln = ln.strip()
        if ln:
            h, n = ln.split(None, 1)
            rec[n.lstrip("*")] = h
    bad = {n: [h, sha256_file(f"{STAGE}/{n}") if os.path.exists(f"{STAGE}/{n}") else "MISSING"] for n, h in rec.items()
           if not os.path.exists(f"{STAGE}/{n}") or sha256_file(f"{STAGE}/{n}") != h}
    card_ok = sha256_file(STAGE + "/PREREG_ENSSCORE.md") == CARD_SHA
    return ctrl(not bad and card_ok, n_files=len(rec), mismatches=bad, card_sha_equal=card_ok, note="every file in CODE.sha256 re-hashed; the card re-hashed against 7423cf9d")


def dump_code_ctrl(dump_meta):
    rec = {}
    for ln in open(STAGE + "/CODE.sha256", encoding="utf-8"):
        ln = ln.strip()
        if ln:
            h, n = ln.split(None, 1)
            rec[n.lstrip("*")] = h
    code = dump_meta.get("code", {})
    eq = {n: code.get(n) == rec.get(n) for n in ("ens_lib.py", "ens_select.py")}
    return ctrl(all(eq.values()), per_file=eq)


def shard_ctrls():
    out = {}
    for nm, p, want in (("CTRL-SHARD", ENS + "/work/logs/ctrl_shard.log", "CTRL-SHARD PASS"),
                        ("CTRL-SHARD-REGRESSION", ENS + "/work/logs/ctrl_shard_regression.log", "DETECTED")):
        txt = open(p, encoding="utf-8", errors="replace").read() if os.path.exists(p) else ""
        out[nm] = ctrl(bool(txt) and want in txt and "FAIL (unexpected" not in txt, log=p)
    sm = ENS + "/work/smoke/ctrl_smoke.json"
    out["CTRL-SMOKE"] = ctrl(json.load(open(sm, encoding="utf-8")).get("all_pass") is True if os.path.exists(sm) else False, json=sm)
    return out


def sha_ctrl(tag):
    pat = f"{ENS}/work/logs/seam_ens_{tag}*.log"
    want = {"ens1": ("f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4", "6e39a57c9a2e3ead0fef2b0d00d1684a708c901b6602ffe0717444f6180654a8"),
            "ens1r": ("6e39a57c9a2e3ead0fef2b0d00d1684a708c901b6602ffe0717444f6180654a8", "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4")}[tag]
    logs = [p for p in sorted(glob.glob(pat)) if "_smoke" not in p and (tag == "ens1r" or "ens1r" not in os.path.basename(p))]
    if not logs:
        return ctrl(None, reason=f"no seam logs match {pat}")
    ok, n = True, 0
    for p in logs:
        txt = open(p, encoding="utf-8", errors="replace").read()
        m = re.search(r"CTRL-SHA PASS primary (\w+) member (\w+)", txt)
        if m:
            n += 1
            ok &= (m.group(1), m.group(2)) == want
    return ctrl(ok and n > 0, n_logs_with_ctrl_sha_pass=n, n_logs=len(logs), primary_member=want,
                note="the launcher's CTRL-SHA PASS line (primary and member sha256) read from every seam/shard log")


# ------------------------------------------------------------------------------------------------ core (CSV route)
def core(arm, R, T, out_dir, min_csv=None):
    """M1/M2 + bars on the harness CSV. Returns (dict, per-token arrays, tokens, Boot)."""
    name, cmp_arm, cmp_name, dump, ctrl_json, has_tbl = ARMS[arm]
    pa = min_csv or csv_path(name)
    pc = csv_path(cmp_name)
    res = {"arm": arm, "comparator": cmp_arm, "csv": pa, "csv_exists": os.path.exists(pa)}
    if not os.path.exists(pa):
        return res, None, None, None
    A, C = read_csv(pa), read_csv(pc)
    lines = sum(1 for _ in open(pa, encoding="utf-8"))
    tok = sorted(A)
    log = {t: T[t]["log"] for t in tok} if T else None
    if log is None:
        raise SystemExit("REFUSED: token->log map needs the banked tables")
    cs = {"pass": bool(set(A) == set(C) == set(log) and len(tok) == 12146 and lines == 12148),
          "csv_lines": lines, "n_valid": len(A), "tokens_equal_comparator_and_tables": set(A) == set(C) == set(log)}
    cmp_sha = sha256_file(pc)
    cs["comparator_csv_sha_equal_card"] = cmp_sha == CSV_SHA[cmp_arm]
    cs["pass"] = bool(cs["pass"] and cs["comparator_csv_sha_equal_card"])
    res["CTRL-SET-CSV"] = ctrl(cs["pass"], **cs)
    res["arm_csv_sha256"] = sha256_file(pa)
    bt = R.Boot([log[t] for t in tok])
    v = lambda d, m: np.array([d[t][m] * 100.0 for t in tok])  # noqa: E731
    res["n_tokens"], res["n_logs"] = len(tok), bt.L
    res["M2_level"] = {m: bt.ci(v(A, m)) for m in COLS}
    res["M2_comparator_level"] = {m: bt.ci(v(C, m)) for m in COLS}
    res["M1_delta"] = {m: bt.ci(v(A, m) - v(C, m)) for m in COLS}
    res["tokens_score_differently"] = int(sum(abs(A[t]["pdms"] - C[t]["pdms"]) > 1e-12 for t in tok))
    d = res["M1_delta"]
    adv = [m for m in JUDGED if d[m]["hi"] < 0]
    res["bars"] = {"P1": bool(d["pdms"]["lo"] > 0), "P2": bool(d["pdms"]["point"] >= P2_BAR), "G": not adv, "G_separated_adverse": adv,
                   "CI_contains_0": bool(d["pdms"]["lo"] <= 0 <= d["pdms"]["hi"]), "ADVERSE_CIhi_lt_0": bool(d["pdms"]["hi"] < 0),
                   "P2_threshold": P2_BAR, "goal": GOAL, "goal_status": "BELOW GOAL" if res["M2_level"]["pdms"]["point"] < GOAL else "AT/ABOVE GOAL (level half only)"}
    res["separated_adverse_components"] = [m for m in SUBS + ("pdms",) if d[m]["hi"] < 0]
    return res, {"A": A, "C": C}, tok, bt


def adverse_R(c):
    return [m for m in ("pdms",) + JUDGED if c["M1_delta"][m]["hi"] < 0]


# ------------------------------------------------------------------------------------------------ M5 / M6 (descriptive)
def m5_m6(arm, R, T, bt, tok, A, C, dump_path):
    z = in_order(np.load(dump_path, allow_pickle=False), tok, ["k_ship", "k_ens", "k_b_only", "s_a", "s_b"])
    ks, ke, kb = z["k_ship"], z["k_ens"], z["k_b_only"]
    n = len(tok)
    out = {"n": n, "switch_k_ens_ne_k_ship": int((ke != ks).sum()), "switch_rate_k_ens": float((ke != ks).mean()),
           "member_alone_k_b_only_ne_k_ship": int((kb != ks).sum()), "member_alone_rate": float((kb != ks).mean()),
           "k_b_only_def": "argmax aggregate(p_B) on A's set (the dump's k_b_only)"}
    if T is None:
        return out
    idx = np.arange(n)
    tr = {m: np.stack([T[t]["tr"][m] for t in tok]) for m in list(COLS)}        # [n, 64] each, 0..1
    pd = tr["pdms"]
    at = lambda m, k: tr[m][idx, k] * 100.0                                    # noqa: E731
    out["table_pdms_k_b_only"] = {"level": bt.ci(at("pdms", kb)), "delta_vs_C1_table_at_k_ship": bt.ci(at("pdms", kb) - at("pdms", ks)),
                                  "label": "descriptive; splits 'other heads' from 'averaging'; NEVER adoptable (selection on noise, C1r card 4c)"}
    out["table_pdms_k_ens_delta_vs_k_ship"] = bt.ci(at("pdms", ke) - at("pdms", ks))
    sw = ke != ks
    tr_sw = {}
    for m in SUBS + ("pdms",):
        a_, b_ = tr[m][idx, ks][sw], tr[m][idx, ke][sw]
        e = {"up": int((b_ > a_ + 1e-9).sum()), "down": int((b_ < a_ - 1e-9).sum()), "same": int((np.abs(b_ - a_) <= 1e-9).sum())}
        if m in ("nc", "dac", "ttc"):
            e["pass_to_fail"] = int(((a_ >= 1 - 1e-9) & (b_ < 1 - 1e-9)).sum())
            e["fail_to_pass"] = int(((a_ < 1 - 1e-9) & (b_ >= 1 - 1e-9)).sum())
        tr_sw[m] = e
    out["transitions_on_switched_tokens"] = {"n_switched": int(sw.sum()), "def": "ship (k_ship) -> ENS (k_ens) on the banked C1 table tracked values; pass = value == 1",
                                             "by_metric": tr_sw}
    # unsafe-as-planned (MM 2026-12-01, the definition of PLAN_REFE_9455.md §1.2, the source D-REFE-HEADATTR-1 and the card cite):
    # SAFETY MISS = the pick fails NC / DAC / TTC / DDC TRACKED while a proposal passing all four (tracked) exists;
    # UNSAFE AS PLANNED = a safety miss whose pick also fails one of its tracked-failing terms on the PLANNED (transparent, `tp`) trajectory;
    # TRACKER-INDUCED = a safety miss whose pick passes every tracked-failing term as planned.
    ST = ("nc", "dac", "ttc", "ddc")
    tp = {m: np.stack([T[t]["tp"][m] for t in tok]) for m in ST}
    fail_tr = {m: tr[m] < 1 - 1e-9 for m in ST}
    safe = ~np.logical_or.reduce([fail_tr[m] for m in ST])                                   # [n,64]
    exists_safe = safe.any(1)

    def miss(k):
        sm = ~safe[idx, k] & exists_safe
        uap = sm & np.logical_or.reduce([fail_tr[m][idx, k] & (tp[m][idx, k] < 1 - 1e-9) for m in ST])
        return sm, uap
    (sm_s, ua_s), (sm_e, ua_e), (sm_b, ua_b) = miss(ks), miss(ke), miss(kb)
    out["unsafe_as_planned"] = {
        "definition": "PLAN_REFE_9455.md §1.2 (D-REFE-HEADATTR-1): safety miss = pick fails NC/DAC/TTC/DDC tracked while an all-pass proposal exists; "
                      "unsafe as planned = it also fails a tracked-failing term on the planned (tp) trajectory; else tracker-induced",
        "tokens_with_a_safe_proposal": int(exists_safe.sum()),
        "safety_misses": {"k_ship": int(sm_s.sum()), "k_ens": int(sm_e.sum()), "k_b_only": int(sm_b.sum())},
        "unsafe_as_planned": {"k_ship": int(ua_s.sum()), "k_ens": int(ua_e.sum()), "k_b_only": int(ua_b.sum())},
        "tracker_induced": {"k_ship": int((sm_s & ~ua_s).sum()), "k_ens": int((sm_e & ~ua_e).sum()), "k_b_only": int((sm_b & ~ua_b).sum())},
        "unsafe_as_planned_fixed_by_ens": int((ua_s & ~sm_e).sum()), "unsafe_as_planned_created_by_ens": int((~sm_s & ua_e).sum())}
    # M6 Brier, p_A p_B p_ens vs table tracked NC / DAC / TTC over all 64 proposals
    import ens_ctrl as EC   # the card's own independent numpy sigmoid
    pA, pB = EC.sig(z["s_a"]), EC.sig(z["s_b"])
    pE = ((pA + pB) / np.float32(2)).astype(np.float32)
    br = {}
    for m in ("nc", "dac", "ttc"):
        y = tr[m].astype(np.float32)
        br[m] = {nm: float(np.mean((p[..., TERM[m]].astype(np.float64) - y) ** 2)) for nm, p in (("p_A", pA), ("p_B", pB), ("p_ens", pE))}
    out["M6_brier"] = {"per_term": br, "n_values_per_term": int(n * 64),
                       "def": "mean over tokens x 64 proposals of (p - y)^2; y = banked C1 table tracked value of the term (nc may be 0/0.5/1); p_A = sig(s_a) C1 heads, p_B = sig(s_b) C1r heads on C1's set"}
    # M4 tactical selection quality from the table (C1's set only)
    best = pd.max(1) * 100.0
    sel = lambda k: at("pdms", k)                                                          # noqa: E731
    top1 = lambda k: (pd[idx, k] >= pd.max(1) - 1e-9).astype(float)                         # noqa: E731
    out["tactical_selection_quality_table"] = {
        "set": "C1's 64 proposals (no C1r table exists)", "best_of_64_pdms": bt.ci(best), "random_pick_pdms": bt.ci(pd.mean(1) * 100.0),
        "ship": {"pdms": bt.ci(sel(ks)), "regret_to_oracle": bt.ci(best - sel(ks)), "top1_rate": bt.ci(top1(ks))},
        "ens": {"pdms": bt.ci(sel(ke)), "regret_to_oracle": bt.ci(best - sel(ke)), "top1_rate": bt.ci(top1(ke))},
        "paired_ens_minus_ship": {"regret": bt.ci((best - sel(ke)) - (best - sel(ks))), "top1_rate": bt.ci(top1(ke) - top1(ks))}}
    return out


def ctrl_t_c(tok, T, dump_path, A):
    ke, n = in_order(np.load(dump_path, allow_pickle=False), tok, ["k_ens"])["k_ens"], len(tok)
    mx = max(abs(T[t]["tr"][m][ke[i]] - A[t][m]) for i, t in enumerate(tok) for m in COLS)
    return ctrl(bool(mx <= 1e-6 and n == 12146), max_abs_table_at_k_ens_vs_arm_csv=float(mx), n=n, bar=1e-6)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--p5c-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rehearsal", default=None)
    ap.add_argument("--min-csv", default=None, help="ENSMIN rehearsal only: a stand-in CSV path")
    a = ap.parse_args()
    sys.path.insert(0, a.p5c_dir)
    sys.path.insert(0, STAGE)
    import p5c_read as R
    arm = a.arm
    name, cmpa, cmp_name, dump, ctrl_json, has_tbl = ARMS[arm]
    O = a.out_dir
    os.makedirs(O, exist_ok=True)
    reh = a.rehearsal
    T = load_tables()
    C = {}
    # ---- table integrity
    th = {s: sha256_file(TBL % s) == TBL_SHA[s] for s in (0, 1)}
    C["CTRL-TBL-SHA"] = ctrl(all(th.values()), per_shard=th)
    # ---- core
    core_res, pt, tok, bt = core(arm, R, T, O, a.min_csv)
    if pt is None:
        msg = f"{arm}: harness CSV {core_res['csv']} does not exist yet; nothing computed"
        print("ENS-READ", msg)
        json.dump({"arm": arm, "status": "NOT RUN", "reason": msg}, open(f"{O}/read_{arm}.json", "w"), indent=1)
        return 2
    A, Cm = pt["A"], pt["C"]
    C["CTRL-SET-CSV"] = core_res.pop("CTRL-SET-CSV")
    # ---- M1 reproduction (ENS1 only: the MM's early number)
    if arm == "ENS1" and os.path.exists(M1_JSON):
        m1 = json.load(open(M1_JSON, encoding="utf-8"))["delta"]["pdms"]
        d = core_res["M1_delta"]["pdms"]
        mx = max(abs(d[k] - m1[k]) for k in ("point", "lo", "hi"))
        core_res["M1_reproduction"] = {"ens_m1_csv.json": m1, "this_reader": d, "max_abs_diff": mx, "pass": bool(mx <= 1e-9),
                                       "expected_text": "-0.0187 [-0.1158, +0.0825]"}
        C["CTRL-M1-REPRO"] = ctrl(bool(mx <= 1e-9), max_abs_diff=mx, expected="ENS1-C1 = -0.0187 [-0.1158, +0.0825] (m1_csv_ENS1_vs_C1.json)")
    # ---- controls from the card chain
    cj = json.load(open(ctrl_json, encoding="utf-8")) if os.path.exists(ctrl_json) else None
    if arm in ("ENS1", "ENS1r"):
        if cj is None:
            C["CTRL-CHAIN"] = ctrl(None, reason=f"{ctrl_json} absent")
        else:
            for k, v in cj["controls"].items():
                C[k] = ctrl(bool(v["pass"]), **{kk: vv for kk, vv in v.items() if kk != "pass"})
        C["CTRL-SHA"] = sha_ctrl("ens1" if arm == "ENS1" else "ens1r")
        C["CTRL-CODE-STAGE"] = code_ctrl()
        if cj:
            C["CTRL-CODE-DUMP"] = dump_code_ctrl(cj["meta"])
        C.update(shard_ctrls())
        meta = cj["meta"] if cj else {}
    else:   # ENSMIN: amendment 2 section 6 controls
        if cj is None:
            C["CTRL-MIN-PRE"] = ctrl(None, reason=f"{ctrl_json} absent")
        else:
            for k, v in cj["controls"].items():
                C[k] = ctrl(bool(v["pass"]), **{kk: vv for kk, vv in v.items() if kk != "pass"})
        C["CTRL-CODE-STAGE"] = code_ctrl()
        meta = {}
        kmin = in_order(np.load(f"{ENS}/read/ensmin_ens1/k_min_ENS1.npz"), tok, ["k_min"])["k_min"]
        th_ = max(abs(T[t]["tr"][m][kmin[i]] - A[t][m]) for i, t in enumerate(tok) for m in COLS)
        C["CTRL-TH"] = ctrl(bool(th_ <= 1e-6), max_abs_harness_vs_table_at_k_min=float(th_))
    # ---- CTRL-T (b): identity (pass-1) and (c): table at k_ens == ENS1 CSV
    ids = {}
    for nm in (arm, cmpa):
        p = f"{O}/identity_{nm}.json"
        if os.path.exists(p):
            j = json.load(open(p, encoding="utf-8"))
            ids[nm] = {"verdict": j["verdict"], "n": j["n_scored"], "n_over_bar": j["n_over_bar"], "bar": j["bar"], "max_abs_diff": max(j["max_abs_diff"].values())}
    need = (arm, cmpa)
    C["CTRL-T-b"] = ctrl(None if any(k not in ids for k in need) else all(v["verdict"] == "PASS" and v["n"] == 12146 and v["bar"] <= 1e-6 for v in ids.values()),
                         items=ids, note="harness CSV == pass-1 tracked rows to 1e-6 (p5c_read_prep identity); pass-1 not run => PENDING")
    if arm == "ENS1":
        C["CTRL-T-c"] = ctrl_t_c(tok, T, dump, A)
    elif arm == "ENSMIN":
        C["CTRL-T-c"] = ctrl(True, note="n/a by name: ENSMIN's table route is CTRL-TH (amendment 2)")
    else:
        C["CTRL-T-c"] = ctrl(True, note="n/a for ENS1r, by name (no C1r table exists; card section 6)", na=True)
    # CTRL-REUSE (extra, non-judged): the arm-independent comparator rows equal those of the C1r read's pass-1 rows
    reuse = None
    pr = sorted(glob.glob(f"{O}/pass1_{arm.lower()}/rows_s*.jsonl"))
    old = sorted(glob.glob("E:/Projects/TanitAD-artifacts/scorer_gym_20261107/c1r/read/out/pass1/rows_s*.jsonl"))
    rows_new = None
    if pr:
        rows_new, bad = R.load_rows(pr)
        if bad:
            C["CTRL-PASS1-ROWS"] = ctrl(False, error_rows=bad[:3])
        else:
            C["CTRL-PASS1-ROWS"] = ctrl(len(rows_new) == 12146 and set(rows_new) == set(tok), n=len(rows_new))
            if cmpa in ("C1", "C1r") and old and arm != "ENSMIN":
                ro, _ = R.load_rows(old)
                mx = 0.0
                for t in tok:
                    for s in R.SCORERS:
                        for m in R.METRICS:
                            mx = max(mx, abs(rows_new[t]["arms"][cmpa][s][m] - ro[t]["arms"][cmpa][s][m]))
                reuse = {"max_abs_diff_comparator_rows_vs_C1r_read_pass1": float(mx), "pass": bool(mx == 0.0), "extra": True}
    else:
        C["CTRL-PASS1-ROWS"] = ctrl(None, reason="pass-1 rows not present")
    # ---- R (replicate) for ENS1
    Rblk = None
    if arm == "ENS1":
        rr, _, _, _ = core("ENS1r", R, T, O)
        if rr.get("csv_exists") and os.path.exists(ARMS["ENS1r"][4]):
            cj_r = json.load(open(ARMS["ENS1r"][4], encoding="utf-8"))
            adv_r = adverse_R(rr)
            Rblk = {"delta_r": rr["M1_delta"]["pdms"], "M3_subscore_deltas": {m: rr["M1_delta"][m] for m in SUBS}, "separated_adverse": adv_r,
                    "R": bool(rr["M1_delta"]["pdms"]["point"] > 0 and not adv_r), "ens1r_controls_all_pass": cj_r.get("all_pass") is True,
                    "ENS1r_level": rr["M2_level"]["pdms"], "C1r_level": rr["M2_comparator_level"]["pdms"]}
        else:
            Rblk = {"R": "PENDING (ENS1r not run: no harness CSV and/or no ctrl_ENS1r.json yet)"}
    elif arm == "ENSMIN":
        Rblk = {"R": "PENDING (ENS-MINr: no builder for the C1r-set replicate exists yet; it needs the ENS1r dump and a harness pass, amendment 2 section 3)"}
    # ---- validity and outcome
    judged = {k: v for k, v in C.items() if not v.get("na")}
    fails = [k for k, v in judged.items() if v["pass"] is False]
    pend = [k for k, v in judged.items() if v["pass"] is None]
    b, d = core_res["bars"], core_res["M1_delta"]["pdms"]
    rflag = Rblk["R"] if Rblk else None
    if reh:
        stamp = "REHEARSAL: " + reh
    elif fails:
        stamp = "INVALID (numbers descriptive): " + ",".join(fails)
    elif pend:
        stamp = "PROVISIONAL (controls pending: " + ",".join(pend) + ")"
    else:
        stamp = "VALID"
    if Rblk and isinstance(rflag, bool) and arm == "ENS1" and not Rblk.get("ens1r_controls_all_pass"):
        stamp += " | R: ENS1r controls not all PASS => R INVALID"
    if fails:
        outcome = "INVALID"
    elif d["hi"] < 0 or not b["G"]:
        outcome = "ADVERSE (separated-adverse: " + ", ".join(m.upper() for m in core_res["separated_adverse_components"]) + ")"
    elif d["lo"] <= 0:
        outcome = "NULL"
    elif not b["P2"]:
        outcome = "SEPARATED-SMALL (P2 fails)"
    elif rflag is True:
        outcome = "ADOPT"
    elif rflag is False:
        outcome = "SEPARATED-SMALL (R fails)"
    else:
        outcome = "PENDING R (P1, P2, G hold; ADOPT needs the replicate)"
    outcome_rule = ("card section 5" if arm != "ENSMIN" else "amendment 2 section 5") + ("; ENS-MIN R timing: NULL/ADVERSE is final even before ENS-MINr" if arm == "ENSMIN" else "")

    # ---- M5 / M6 / tactical selection
    desc = m5_m6(arm, R, T if has_tbl else None, bt, tok, A, Cm, dump) if arm != "ENSMIN" else {}
    if arm == "ENSMIN":     # ENSMIN has no ens dump of its own: switch rates vs ship/ens come from the k_min file
        kz = in_order(np.load(f"{ENS}/read/ensmin_ens1/k_min_ENS1.npz"), tok, ["k_min"])
        z = in_order(np.load(dump, allow_pickle=False), tok, ["k_ship", "k_ens"])
        desc = {"k_min_ne_k_ship": int((kz["k_min"] != z["k_ship"]).sum()), "k_min_ne_k_ens": int((kz["k_min"] != z["k_ens"]).sum()), "n": len(tok)}
        idx = np.arange(len(tok))
        tr = {m: np.stack([T[t]["tr"][m] for t in tok]) for m in COLS}
        sw = kz["k_min"] != z["k_ship"]
        trn = {}
        for m in SUBS + ("pdms",):
            a_, b_ = tr[m][idx, z["k_ship"]][sw], tr[m][idx, kz["k_min"]][sw]
            e = {"up": int((b_ > a_ + 1e-9).sum()), "down": int((b_ < a_ - 1e-9).sum()), "same": int((np.abs(b_ - a_) <= 1e-9).sum())}
            if m in ("nc", "dac", "ttc"):
                e["pass_to_fail"] = int(((a_ >= 1 - 1e-9) & (b_ < 1 - 1e-9)).sum()); e["fail_to_pass"] = int(((a_ < 1 - 1e-9) & (b_ >= 1 - 1e-9)).sum())
            trn[m] = e
        desc["transitions_on_switched_tokens_ship_to_min"] = {"n_switched": int(sw.sum()), "by_metric": trn}
        safe = (tr["nc"] >= 1 - 1e-9) & (tr["dac"] >= 1 - 1e-9) & (tr["ttc"] >= 1 - 1e-9)
        ex = safe.any(1)
        ms, mm = (~safe[idx, z["k_ship"]]) & ex, (~safe[idx, kz["k_min"]]) & ex
        pdm, best = tr["pdms"], tr["pdms"].max(1) * 100.0
        sel_ = lambda k: tr["pdms"][idx, k] * 100.0                                         # noqa: E731
        top1_ = lambda k: (pdm[idx, k] >= pdm.max(1) - 1e-9).astype(float)                  # noqa: E731
        desc["tactical_selection_quality_table"] = {"set": "C1's 64 proposals", "ship": {"regret_to_oracle": bt.ci(best - sel_(z["k_ship"])), "top1_rate": bt.ci(top1_(z["k_ship"]))},
            "ens": {"regret_to_oracle": bt.ci(best - sel_(kz["k_min"])), "top1_rate": bt.ci(top1_(kz["k_min"]))}, "label_note": "'ens' = ENS-MIN's k_min here",
            "paired_ens_minus_ship": {"regret": bt.ci((best - sel_(kz["k_min"])) - (best - sel_(z["k_ship"]))), "top1_rate": bt.ci(top1_(kz["k_min"]) - top1_(z["k_ship"]))}}
        desc["unsafe_as_planned_STANDIN_def_see_ENS1_block"] = {"misses_k_ship": int(ms.sum()), "misses_k_min": int(mm.sum()), "fixed": int((ms & ~mm).sum()), "created": int((~ms & mm).sum())}

    # ---- families (from stage outputs)
    fam, fam_note = {}, None
    fp = f"{O}/families_{arm.lower()}/famci_{arm}_vs_{cmpa}.json"
    if os.path.exists(fp):
        fj = json.load(open(fp, encoding="utf-8"))
        for frame in ("executed_tracked", "executed_transparent", "reference"):
            fr = (fj.get("frames") or {}).get(frame)
            if not fr:
                continue
            fam[frame] = {}
            for fname, comps in fr["families"].items():
                if not isinstance(comps, dict):
                    continue
                rows = {}
                for k, e in comps.items():
                    if isinstance(e, dict) and e.get("status") == "OK":
                        dd = e["diff_B_minus_A"]
                        rows[k] = {"diff_arm_minus_cmp": dd, "n_tokens": e.get("n_tokens"), "n_logs": e.get("n_logs"), "separated": sep(dd)}
                    elif isinstance(e, dict):
                        rows[k] = {"status": e.get("status"), "reason": e.get("reason")}
                fam[frame][fname] = rows
        if arm == "ENSMIN":
            fam_note = "ENSMIN has no pick20 for k_min (the dump keeps the 20-pose plan only for the picked proposal), so the transparent frame is the plans8 form (dt 0.5, NOT the registered form); the tracked frame is unaffected"
    else:
        fam_note = f"NOT RUN: {fp} absent (pass-1 and p5c_families are stage 2)"
    tact = json.load(open(f"{O}/tactical_{arm.lower()}.json", encoding="utf-8")) if os.path.exists(f"{O}/tactical_{arm.lower()}.json") else None
    strat = json.load(open(f"{O}/strategic_{arm}_vs_{cmpa}.json", encoding="utf-8")) if os.path.exists(f"{O}/strategic_{arm}_vs_{cmpa}.json") else None
    strat0 = json.load(open(f"{O}/strategic_{arm}_vs_C0.json", encoding="utf-8")) if os.path.exists(f"{O}/strategic_{arm}_vs_C0.json") else None

    out = {"instrument": "ens_read.py", "card": f"PREREG_ENSSCORE.md {CARD_SHA}" + ("; AMENDMENT_2_ENSMIN.md" if arm == "ENSMIN" else "; AMENDMENT_1.md"),
           "arm": arm, "comparator": cmpa, "run_stamp": stamp, "outcome": outcome, "outcome_rule": outcome_rule,
           "tier": "T1 (NAVSIM v1.1, LQR-tracked), pinned harness CSV", "evidence": "MEASURED (this run)",
           "estimator": "paired log-cluster bootstrap, 10,000 draws, seed 20260927, 95 % percentile, full_set means; answers 'another draw of LOGS' only", "units": "PDMS and sub-scores x 100",
           "core": core_res, "R": Rblk, "controls": C, "controls_extra": {"CTRL-REUSE": reuse},
           "M4_families": {"longitudinal_lateral_components_fam_ci": fam, "families_note": fam_note,
                           "tactical_command_adherence": (tact or {}).get("command_adherence"), "tactical_selection_quality_table": (desc or {}).get("tactical_selection_quality_table"),
                           "tactical_goal_setting": (tact or {}).get("goal_setting"), "strategic": strat, "strategic_vs_C0_descriptive": strat0},
           "M5_M6_descriptive": desc}
    json.dump(out, open(f"{O}/read_{arm}.json", "w", encoding="utf-8", newline="\n"), indent=1, default=float)

    # ---- text
    L = [f"ENS-READ {arm} vs {cmpa}  stamp: {stamp}", f"outcome ({outcome_rule}): {outcome}",
         f"tier T1; n={core_res['n_tokens']} tokens, {core_res['n_logs']} logs; paired log-cluster bootstrap 10,000 draws seed 20260927 95% percentile; MEASURED"]
    lv = core_res["M2_level"]
    L.append(f"M1  {arm} - {cmpa} PDMS = {fmt(d)}  ({core_res['tokens_score_differently']} tokens score differently)")
    L.append(f"M2  {arm} PDMS {fmtl(lv['pdms'])}  " + "  ".join(f"{m.upper()} {fmtl(lv[m])}" for m in SUBS) + f"   [{cmpa} PDMS {fmtl(core_res['M2_comparator_level']['pdms'])}]")
    L.append("    sub-score deltas: " + "  ".join(f"{m.upper()} {fmt(core_res['M1_delta'][m])}" for m in SUBS))
    L.append(f"bars: P1 {b['P1']}  P2(>= {P2_BAR}) {b['P2']}  G {b['G']} {b['G_separated_adverse']}  R {rflag}  goal {GOAL}: {b['goal_status']}")
    if "M1_reproduction" in core_res:
        r_ = core_res["M1_reproduction"]
        L.append(f"M1 reproduction vs m1_csv_ENS1_vs_C1.json: max|diff| {r_['max_abs_diff']:.3g} -> {'PASS' if r_['pass'] else 'FAIL'}")
    if Rblk and isinstance(Rblk.get("R"), bool):
        L.append(f"R   Delta_r = ENS1r - C1r = {fmt(Rblk['delta_r'])}; separated-adverse {Rblk['separated_adverse']}; R={Rblk['R']}")
    elif Rblk:
        L.append("R   " + str(Rblk["R"]))
    L.append("M4 families (executed_tracked, arm - comparator; separated = CI excludes 0; n per component):")
    if not fam:
        L.append("  " + str(fam_note))
    for fname, comps in (fam.get("executed_tracked") or {}).items():
        sl = [k for k, e in comps.items() if e.get("separated")]
        L.append(f"  {fname.upper()}: {len(comps)} components, {len(sl)} separated")
        for k, e in comps.items():
            if "diff_arm_minus_cmp" in e:
                L.append(f"    {k}: {fmt(e['diff_arm_minus_cmp'])} n={e['n_tokens']} logs={e['n_logs']}{' SEPARATED' if e['separated'] else ''}")
            else:
                L.append(f"    {k}: {e.get('status')} {e.get('reason')}")
    if fam_note and fam:
        L.append("  note: " + fam_note)
    if tact:
        ca = tact["command_adherence"]
        L.append(f"  TACTICAL command adherence status {ca['status']}: turn-active accuracy {ca['arms']['C1']['turn_active']['accuracy']['point']:.4f}; paired vs comparator "
                 + json.dumps(ca["paired_C1_minus_x"]["C1-C0"]["turn_active"]["accuracy_delta"]) + f"; goal-setting: {tact['goal_setting']['status']} ({tact['goal_setting']['reason'][:70]}... n={tact['goal_setting']['n']})")
    else:
        L.append("  TACTICAL command adherence: NOT RUN (tactical_%s.json absent)" % arm.lower())
    sq = (desc or {}).get("tactical_selection_quality_table")
    if sq:
        L.append(f"  TACTICAL selection quality (C1's set, table): regret ship {fmtl(sq['ship']['regret_to_oracle'])} ens {fmtl(sq['ens']['regret_to_oracle'])}; paired regret {fmt(sq['paired_ens_minus_ship']['regret'])}; "
                 f"top1 ship {sq['ship']['top1_rate']['point']:.4f} ens {sq['ens']['top1_rate']['point']:.4f} paired {fmt(sq['paired_ens_minus_ship']['top1_rate'])}")
    if strat:
        pk = list(strat["paired_vs_base"])[0]
        sd = strat["paired_vs_base"][pk]
        L.append(f"  STRATEGIC (in full) paired {pk}: S_DEC turn-active accuracy delta {json.dumps(sd['S_DEC']['turn_active']['accuracy_delta'])} n={sd['S_DEC']['turn_active']['n']}")
        for sub, blk in sd["S_GOAL"].items():
            if isinstance(blk, dict) and "endpoint_error_m" in blk:
                L.append(f"    S_GOAL {sub} n={blk['n']}: endpoint_error_m {json.dumps(blk['endpoint_error_m'])}  route_progress_ratio {json.dumps(blk['route_progress_ratio'])}")
    else:
        L.append("  STRATEGIC: NOT RUN (strategic json absent)")
    L.append("M5 (descriptive): " + json.dumps({k: v for k, v in (desc or {}).items() if k not in ("tactical_selection_quality_table", "M6_brier")}, default=float)[:2500])
    if (desc or {}).get("M6_brier"):
        L.append("M6 Brier (p_A, p_B, p_ens vs banked C1 table tracked, all 64 proposals): " + json.dumps(desc["M6_brier"]["per_term"], default=float))
    L.append("CONTROLS: " + "  ".join(f"{k}={v['status']}" for k, v in C.items()))
    for k, v in C.items():
        L.append(f"  {k}: {json.dumps(v, default=float)[:600]}")
    if reuse:
        L.append("  (extra, not judged) CTRL-REUSE: " + json.dumps(reuse))
    open(f"{O}/report_{arm}.txt", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    v1 = (f"ENS-READ {arm} {stamp} n={core_res['n_tokens']} logs={core_res['n_logs']} d={fmt(d)} outcome={outcome} P1={b['P1']} P2={b['P2']} G={b['G']} R={rflag} "
          f"level={fmtl(lv['pdms'])} {b['goal_status']}; controls " + ",".join(f"{k}={v['status']}" for k, v in C.items()))
    open(f"{O}/VERDICT_{arm}.txt", "w", encoding="utf-8", newline="\n").write(v1 + "\n")
    print("\n".join(L[:12]))
    print(v1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
