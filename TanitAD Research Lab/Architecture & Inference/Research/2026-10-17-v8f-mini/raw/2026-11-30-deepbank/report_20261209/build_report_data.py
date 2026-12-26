"""build_report_data.py (MM, 2026-12-08): collect the numbers the deep-bank progress report draws.
Every number is read from a banked artifact; the artifact path travels with it in `src`.
Writes report_data.json next to this file. Reads only."""
import json, os

NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/"
DB = "F:/TanitAD-scratch/rollhist/deepbank/"
RUNS = "C:/Users/Admin/lever3/runs/"
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")


def J(p):
    return json.load(open(p))


def ci(x, k="ci95"):
    return {"D": x["D"], "lo": x[k][0], "hi": x[k][1], "per_seed": x.get("per_seed_D", x.get("per_seed"))}


out = {"evidence": "MEASURED unless a field says otherwise; tier T1-kin/hb0.2 aged P30, readout K, CPU, unless stated"}

# 1. the along gap and the paired lever reads
sp = J(NR + "speeddb/RESULT_SPEEDDB.json")
do = J(NR + "dose/RESULT_DOSE.json")
out["along"] = {
    "src": ["next_recov/speeddb/RESULT_SPEEDDB.json", "next_recov/dose/RESULT_DOSE.json"],
    "bar_m": do["bar_m"], "F_m": do["F_card_m"], "estimator": do["estimator"],
    "S": {"T6": sp["beside_names_nothing"]["S_along_per_arm"]["T6"],
          "T8": sp["beside_names_nothing"]["S_along_per_arm"]["T8"],
          "T9": do["beside_names_nothing"]["S_along_per_arm"]["T9"]},
    "D": {"T8 speed labels (L1)": dict(ci(sp["D_T8"]), name=sp["name"]),
          "T9 DAgger dose p 0.5 (D1)": dict(ci(do["D_T9"]), name=do["name"]),
          "L2B along head on h (B-h)": dict(ci(J(NR + "l2b/RESULT_L2B.json")["D_B"]), name=J(NR + "l2b/RESULT_L2B.json")["name"])},
    "beta": {k: v["beta"] for k, v in do["beside_names_nothing"]["beta_per_arm"].items()},
    "beta_T8": sp["beside_names_nothing"].get("beta_per_arm", {}).get("T8", {}).get("beta"),
}

# 2. the earlier tactical-track reads (other metric: ade_tac_m)
r6 = J(DB + "read/RESULT_AGED_DECIDE.json")["primary"]
r7 = J(NR + "read7/RESULT_AGED_DECIDE.json")["primary"]
out["tactical_primary"] = {
    "src": ["read/RESULT_AGED_DECIDE.json", "next_recov/read7/RESULT_AGED_DECIDE.json"],
    "T6 deeper bank vs D3K": dict(D=r6["read"]["D"], lo=r6["read"]["interval"][0], hi=r6["read"]["interval"][1], per_seed=r6["read"]["per_seed"], F=r6["read"]["F"], verdict=r6["read"]["verdict"]),
    "T7 recovery labels vs T6": dict(D=r7["read"]["D"], lo=r7["read"]["interval"][0], hi=r7["read"]["interval"][1], per_seed=r7["read"]["per_seed"], F=r7["read"]["F"], verdict=r7["read"]["verdict"]),
}

# 3. why a head: the speed gap persists (prior split)
ps = J(NR + "priorsplit/RESULT_PRIORSPLIT.json")
out["priorsplit"] = {"src": "next_recov/priorsplit/RESULT_PRIORSPLIT.json", "name": ps["name"],
                     "beta_plan": ps["beta_plan"], "beta_prior": ps["beta_prior"], "G": ps["G"]}

# 4. what the planner's inputs carry (L2 attribution) and the offset probe
at = J(NR + "l2/RESULT_L2_ATTR.json")
blocks = {"scene": {"dR2_mean": at["primary_scene"]["dR2_mean"], "ci95": at["primary_scene"]["ci95"]}}
for k, v in at["beside_names_nothing"].items():
    if isinstance(v, dict) and "dR2_mean" in v:
        blocks[k] = {"dR2_mean": v["dR2_mean"], "ci95": v["ci95"]}
out["attr"] = {"src": "next_recov/l2/RESULT_L2_ATTR.json", "name": at["name"], "added_alone": blocks,
               "leave_one_out": {k: {"dR2_mean": v["dR2_mean"], "ci95": v["ci95"]} for k, v in at["leave_one_block_out_drop_names_nothing"].items() if isinstance(v, dict) and "dR2_mean" in v}}
pr = J(NR + "l2/RESULT_L2_PROBE.json")
out["probe_h"] = {"src": "next_recov/l2/RESULT_L2_PROBE.json", "name": pr["name"], "dR2_mean": pr["primary_y6"]["dR2_mean"], "ci95": pr["primary_y6"]["ci95"], "per_seed": pr["primary_y6"]["dR2_per_seed"]}
op = J(NR + "RESULT_OFFSET_PROBE.json")
out["offset"] = {"src": "next_recov/RESULT_OFFSET_PROBE.json", "name": op["name"],
                 "F_win": op["F_win"], "F_scene": op["F_scene"]}

# 5. the trainer logs (T0 training batches; NOT an eval number)
curves = {}
for arm in ["L2B_s0", "L2B_s1", "T6_s0", "T6_s1"]:
    rows = [json.loads(l) for l in open(RUNS + arm + "/train/train_log.jsonl") if l.strip()]
    curves[arm] = {k: [r.get(k) for r in rows] for k in ["step", "total", "lon", "lat", "ade", "fde"]}
out["curves"] = {"src": "C:/Users/Admin/lever3/runs/<arm>/train/train_log.jsonl", "tier": "trainer log on training batches (T0); watches a curve, never quotable as an eval", "arms": curves}
out["train_summary"] = {a: J(DB + "kit10/records/train_summary_" + a + ".json") for a in ["L2B_s0", "L2B_s1"]}
out["along_trained"] = J(DB + "kit10/records/along_trained_l2b.json")

# 6. the C1 control and its diagnosis
L2B = NR + "l2b/"
c1 = J(L2B + "C1_L2B.json"); c1f = J(L2B + "C1FULL_L2B.json"); dg = J(L2B + "C1B_DIAG.json")
def arr(x):
    return {k: v["max_abs_diff"] for k, v in x["arrays"].items()}
out["c1"] = {"src": ["next_recov/l2b/C1_L2B.json", "next_recov/l2b/C1FULL_L2B.json", "next_recov/l2b/C1B_DIAG.json"],
             "bar": 1e-3,
             "c1_64": {"n": c1["n_candidate_windows"], "exact": c1["n_windows_exactly_equal"], "pass": c1["pass"], "max_abs": arr(c1)},
             "c1_full": {"n": c1f["n_candidate_windows"], "exact": c1f["n_windows_exactly_equal"], "pass": c1f["pass"], "max_abs": arr(c1f)},
             "diag": {k: {"pass": v.get("pass"), "exact": v.get("n_windows_exactly_equal"), "n": v.get("n_candidate_windows")} for k, v in dg.items() if isinstance(v, dict) and "arrays" in v}}

# 7. four families, T9 - T6 (the last finished read), aged and fresh
bf = J(NR + "l2b/BESIDE_FAMILIES.json")
fam = {}
for pair, v in bf["frozen_decide"].items():
    fam[pair] = {"families": v["families"], "cells": v["cells"]}
ae = bf["aged_engine"]["pairs"]["aged:L2B_minus_T6"]
fam["aged:L2B_minus_T6"]["families"]["STRATEGIC"] = ae["families"].get("STRATEGIC")
fam["fresh:L2B_minus_T6"]["families"]["STRATEGIC"] = bf["aged_engine"]["fresh_strategic_families"]["fresh:L2B_minus_T6"]
fam["fresh:L2B_minus_T6"]["strategic_cells"] = bf["aged_engine"]["fresh_strategic_cells"]["fresh:L2B_minus_T6"]
out["families_T9"] = {"src": "next_recov/l2b/BESIDE_FAMILIES.json", "note": bf["note"], "pairs": fam}
out["dvhat"] = dict(J(NR + "l2b/diag/DIAG_DVHAT.json"), src="next_recov/l2b/diag/DIAG_DVHAT.json (MM diagnostic, 20 grid clips per seed, not pre-registered)")
out["along"]["beta"]["L2B"] = J(NR + "l2b/RESULT_L2B.json")["beside_names_nothing"]["beta_on_dv_times_t_k"]["L2B"]["beta"]

# 8. the L2B read sequence so far
seq = J(L2B + "L2B_SEQ.json")
out["read_seq"] = {"src": "next_recov/l2b/L2B_SEQ.json + run_l2b_read.out", "seq": seq,
                   "log_tail": open(L2B + "run_l2b_read.out", encoding="utf-8", errors="replace").read().splitlines()[-6:]}

json.dump(out, open(HERE + "/report_data.json", "w"), indent=1)
print("wrote", HERE + "/report_data.json", os.path.getsize(HERE + "/report_data.json"), "bytes")
print("families:", {k: v["families"] for k, v in fam.items()})
print("fresh strategic cells:", len(fam["fresh:L2B_minus_T6"]["strategic_cells"]))
print("attr blocks:", list(blocks), "| beta:", out["along"]["beta"], out["along"]["beta_T8"])
print("diag:", out["c1"]["diag"])
