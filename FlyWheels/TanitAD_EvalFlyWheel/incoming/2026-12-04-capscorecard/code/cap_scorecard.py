#!/usr/bin/env python3
"""cap_scorecard -- the refcv10 capability scorecard CAP-1 .. CAP-9 (CAPABILITY_CRITERIA.md at 22c29248), DEV-BOX side, CPU only.

It re-analyses EXISTING per-token outputs: the pod labeller's ``cap_labels_*.jsonl`` (slice labels + per-path metrics for the logged human and each arm's plan), the scorer CSVs
(NC DAC EP TTC C DDC PDMS per token) and, for the sample tier, ``cap_fan_*.jsonl``.  It runs no model and no scoring.  Per capability, never pooled; every cell carries its n,
its n_logs, its estimator and UNDERPOWERED (n < 50) / CANNOT-RULE (< 8 logs).  Bars are READ from the point estimate, informational in CAP-0 (they bind at S3).

Estimator = the bridge's: single-stage token mean, cluster ``log_name``, B 2000, seed 0, percentile 95 % interval (``navsim_ci`` / ``taniteval.ci._draws``).  The mean-type statistics
are computed by per-log sums over the SAME draws (identical to resampling tokens by log; a test asserts equality with ``navsim_ci.log_cluster_bootstrap``).
Answers "another draw of LOGS" only; training variance (H-ESTIM-SEED-1) is not measured and the two inference seeds are reported separately, never averaged.

Every headline value passes through ``E(name, value)``: the tests replace it per name (a mutant) and require the analytic control to go RED.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_N = 50
MIN_LOGS = 8
B_BOOT = 2000
SEED = 0
TIER_PRIMARY = "NAVSIM v1.1 navtest, non-reactive open loop, the model's own plan (T1-family); agents are the LOGGED tracks"
TIER_SAMPLE = "SECONDARY: navtrain log-held-out sample (2,089 tokens, 30 logs); A1 was CHOSEN on it (winner's curse); not comparable to the navtest bars"
SUBS = ("nc", "dac", "ep", "ttc", "c", "ddc", "pdms")
CSV_COLS = {"nc": "no_at_fault_collisions", "dac": "drivable_area_compliance", "ep": "ego_progress", "ttc": "time_to_collision_within_bound", "c": "comfort",
            "ddc": "driving_direction_compliance", "pdms": "score"}
SITS = ("a_steady", "b_braking", "c_stopped_queue", "d_cut_in", "e_leaving", "f_unlabelled")
# the TARGETs of CAPABILITY_CRITERIA.md (fixed; informational in CAP-0)
BARS = {
    "cap1": {"depart_pct_le": 2.0, "mean_off4_m_le": 0.50, "p95_off4_m_le": 1.20, "pdms_minus_human_ge": -6.0},
    "cap2": {"direction_pct_ge": 90.0, "completion_pct_ge": 70.0, "false_lc_pct_le": 2.0, "nc_gap_ge": -3.0, "ttc_gap_ge": -3.0},
    "cap3": {"direction_pct_ge": 95.0, "exit_pct_ge": 85.0, "dac_ge": 95.0, "turn_minus_straight_pdms_ge": -3.0},
    "cap4": {"dac_all_ge": 97.0, "dac_slice_ge": 95.0},
    "cap5": {"bc_collision_le_human": True, "bc_ttc_ge": 95.0, "a_tg2_ge1_frac_ge": 0.90, "d_ttc_ge": 93.0, "e_progress_ratio_ge": 0.85},
    "cap6": {"red_violation_pct_le": 1.0, "green_false_stop_pct_le": 5.0},
    "cap7": {"oracle_ge": 97.0, "safe_share_pct_ge": 60.0, "minade4_m_le": 1.0, "good_any_pct_ge": 98.0, "modes_ge": 2},
    "cap8": {"regret_le": 5.0, "pct_median_ge": 85.0, "c_eq": 100.0, "dd_pdms_ge": 88.1},
    "cap9": {"dac_ge": 95.0, "nc_ge": 98.0, "pdms_minus_human_ge": -8.0},
}


def E(name: str, value):
    """identity marker of an emitted value (tests monkeypatch this per name)"""
    return value


# ---------------------------------------------------------------------------------------------------------------- the estimator
class Boot:
    """log-cluster draws, identical to ``taniteval.ci._draws`` (rng.choice(uniq, n, replace=True) per draw), held as a [B, L] count matrix"""

    def __init__(self, logs, n_boot: int = B_BOOT, seed: int = SEED):
        self.logs = np.asarray([str(x) for x in logs])
        self.uniq = np.unique(self.logs)
        self.li = np.searchsorted(self.uniq, self.logs)
        rng = np.random.default_rng(seed)
        L = len(self.uniq)
        self.W = np.zeros((n_boot, L))
        for b in range(n_boot):
            pick = rng.choice(self.uniq, size=L, replace=True)
            self.W[b] = np.bincount(np.searchsorted(self.uniq, pick), minlength=L)
        self.n_boot, self.seed = n_boot, seed
        self._sels = None

    def per_log(self, x):
        return np.bincount(self.li, weights=np.asarray(x, float), minlength=len(self.uniq))

    def ratio(self, num, den):
        """per-draw sum(num)/sum(den) over the resampled logs, point, and the draws"""
        sn, sd = self.per_log(num), self.per_log(den)
        with np.errstate(divide="ignore", invalid="ignore"):
            draws = (self.W @ sn) / (self.W @ sd)
            point = sn.sum() / sd.sum() if sd.sum() > 0 else float("nan")
        return float(point), draws

    def sels(self):
        if self._sels is None:
            idx = {u: np.flatnonzero(self.logs == u) for u in self.uniq}
            rng = np.random.default_rng(self.seed)
            self._sels = [np.concatenate([idx[p] for p in rng.choice(self.uniq, size=len(self.uniq), replace=True)]) for _ in range(self.n_boot)]
        return self._sels


def _interval(point, draws, n, n_logs, scale=1.0, extra=None):
    cell = {"n": int(n), "n_logs": int(n_logs), "underpowered": bool(n < MIN_N), "estimator": "log-cluster bootstrap B 2000 seed 0 (single-stage token mean)"}
    if n == 0 or not np.isfinite(point):
        return {**cell, "status": "UNAVAILABLE", "reason": "no token has the metric defined" if n == 0 else "undefined point", **(extra or {})}
    cell["point"] = float(point * scale)
    if n_logs < MIN_LOGS:
        return {**cell, "status": "CANNOT-RULE", "reason": f"{n_logs} logs < {MIN_LOGS}", **(extra or {})}
    d = draws[np.isfinite(draws)]
    if d.size < 0.9 * len(draws):
        return {**cell, "status": "CANNOT-RULE", "reason": f"{len(draws) - d.size} of {len(draws)} draws undefined", **(extra or {})}
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {**cell, "status": "UNDERPOWERED" if n < MIN_N else "OK", "lo": float(lo * scale), "hi": float(hi * scale), **(extra or {})}


def mean_cell(bt: Boot, v, mask=None, scale=1.0):
    v = np.asarray(v, float)
    m = np.isfinite(v) if mask is None else (np.asarray(mask, bool) & np.isfinite(v))
    num = np.where(m, v, 0.0)
    point, draws = bt.ratio(num, m.astype(float))
    return _interval(point, draws, m.sum(), len(set(bt.logs[m].tolist())), scale)


def delta_cell(bt: Boot, a, b, mask=None, scale=1.0):
    """a - b on the tokens where BOTH are finite (paired; the same resampled logs)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if mask is not None:
        m &= np.asarray(mask, bool)
    num = np.where(m, a - b, 0.0)
    point, draws = bt.ratio(num, m.astype(float))
    cell = _interval(point, draws, m.sum(), len(set(bt.logs[m].tolist())), scale)
    if cell.get("lo") is not None:
        cell["separated"] = bool(cell["lo"] > 0 or cell["hi"] < 0)
    return cell


def ratio_cell(bt: Boot, num, den, mask):
    """ratio of sums over the slice (e.g. path length plan / human)"""
    num, den = np.asarray(num, float), np.asarray(den, float)
    m = np.asarray(mask, bool) & np.isfinite(num) & np.isfinite(den)
    point, draws = bt.ratio(np.where(m, num, 0.0), np.where(m, den, 0.0))
    return _interval(point, draws, m.sum(), len(set(bt.logs[m].tolist())))


def gap_cell(bt: Boot, v, m1, m2, scale=1.0):
    """mean(v | m1) - mean(v | m2), the same draws (two DIFFERENT token sets)"""
    v = np.asarray(v, float)
    a, b = np.asarray(m1, bool) & np.isfinite(v), np.asarray(m2, bool) & np.isfinite(v)
    pa, da = bt.ratio(np.where(a, v, 0.0), a.astype(float))
    pb, db = bt.ratio(np.where(b, v, 0.0), b.astype(float))
    n = min(a.sum(), b.sum())
    nl = len(set(bt.logs[a | b].tolist()))
    c = _interval(pa - pb, da - db, n, nl, scale, {"n_a": int(a.sum()), "n_b": int(b.sum())})
    if c.get("lo") is not None:
        c["separated"] = bool(c["lo"] > 0 or c["hi"] < 0)
    return c


def q_cell(bt: Boot, v, mask, q=95.0):
    v = np.asarray(v, float)
    m = np.asarray(mask, bool) & np.isfinite(v)
    if not m.any():
        return _interval(float("nan"), np.array([]), 0, 0)
    point = float(np.percentile(v[m], q))
    draws = np.array([np.percentile(v[s][m[s]], q) if m[s].any() else np.nan for s in bt.sels()])
    return _interval(point, draws, m.sum(), len(set(bt.logs[m].tolist())))


def bar(cell, op: str, thr, scale_note: str = ""):
    """informational bar reading from the POINT estimate; 'n/a' when the slice cannot decide (UNDERPOWERED / CANNOT-RULE / UNAVAILABLE)"""
    if cell is None or cell.get("status") not in ("OK",):
        return {"read": "n/a", "why": (cell or {}).get("status", "absent"), "bar": f"{op} {thr}"}
    p = cell["point"]
    ok = {"le": p <= thr, "ge": p >= thr, "eq": abs(p - thr) < 0.005}[op]
    return {"read": "bar met" if ok else "bar not met", "point": p, "bar": f"{op} {thr}"}


# ---------------------------------------------------------------------------------------------------------------- data
class Data:
    """aligned per-token arrays.  ``arms`` = {'A1_s0': ..., 'A1_s1': ..., 'human': ...}."""

    def __init__(self, tokens, logs, cmd, lab: dict, paths: dict, cap5: dict, pdm: dict):
        self.tokens, self.logs, self.cmd = np.asarray(tokens), np.asarray(logs), np.asarray(cmd, int)
        self.lab, self.paths, self.cap5, self.pdm = lab, paths, cap5, pdm
        self.N = len(self.tokens)
        self.bt = Boot(self.logs)


def load_labels(paths, tokens=None):
    """list of cap_labels shards -> (records by token); refuses errors silently dropped: error rows are counted and returned"""
    recs, errs = {}, []
    for p in paths:
        for ln in open(p, encoding="utf-8"):
            r = json.loads(ln)
            if "error" in r:
                errs.append(r)
            else:
                recs[r["token"]] = r
    return recs, errs


ARM_SEAM = {"A1_s0": "s0", "A1_s1": "s1", "human": "human"}
PATH_KEYS = ("off_1", "off_2", "off_3", "off_4", "herr_1", "herr_2", "herr_3", "herr_4", "depart", "side_sign", "lc_complete", "false_lc", "turn_rad", "turn_dir",
             "exit_match", "off_drive_max_m", "red_cross", "stop_dist_m", "len_m", "light_front_arc_m", "cross_line")
DK_KEYS = ("headway_min_m", "time_gap_min_s", "min_ttc_s", "tg2_s")


def _f(x):
    return float("nan") if x is None else float(x)


def build_data(recs: dict, tokens: list, logs: list, cmd: list, csvs: dict) -> Data:
    """``csvs`` = {arm: {sub: array aligned to tokens}} (0-1 scale).  Every token must have a label record."""
    miss = [t for t in tokens if t not in recs]
    if miss:
        raise ValueError(f"{len(miss)} tokens without a label record (e.g. {miss[:3]})")
    R = [recs[t] for t in tokens]
    lab = {"cap1": np.array([r["lab"]["cap1"] for r in R], bool), "cap2_dir": np.array([r["lab"]["cap2_dir"] for r in R], int),
           "cap3": np.array([r["lab"]["cap3"] for r in R], int), "cap9": np.array([r["lab"]["cap9"] for r in R], bool),
           "cap6_light": np.array([r["lab"]["cap6_light"] for r in R], bool), "cap6_state": np.array([r["lab"]["cap6_state"] for r in R], object),
           "on_graph": np.array([r["lab"]["on_graph"] for r in R], bool), "cap3_between": np.array([r["lab"]["cap3_class"] == "between" for r in R], bool), "hum_turn_rad": np.array([_f(r["lab"]["hum_turn_rad"]) for r in R]),
           "sit": np.array([r["cap5"]["situation"]["cap5_situation"] for r in R], object),
           "lead_present": np.array([r["cap5"]["situation"]["cap5_lead_present"] for r in R], bool)}
    paths = {arm: {k: np.array([_f(r["paths"][sm][k]) for r in R]) for k in PATH_KEYS} for arm, sm in ARM_SEAM.items() if sm in R[0]["paths"]}
    cap5 = {arm: {k: np.array([_f(r["cap5"][sm][k]) for r in R]) for k in DK_KEYS} | {"lead_found": np.array([bool(r["cap5"][sm]["lead_found"]) for r in R])}
            for arm, sm in ARM_SEAM.items() if sm in R[0]["cap5"]}
    return Data(tokens, logs, cmd, lab, paths, cap5, csvs)


# ---------------------------------------------------------------------------------------------------------------- per-capability builders
def _arms(d: Data):
    return [a for a in ("A1_s0", "A1_s1") if a in d.paths]


def _sub(d: Data, arm, sub):
    return d.pdm[arm][sub]


def cap1(d: Data) -> dict:
    bt, m = d.bt, d.lab["cap1"]
    out = {"capability": "CAP-1 keeping lane", "family": "LATERAL", "slice": "logged future stays in the start lane or its successors for 4 s, nav command straight/none",
           "slice_n": int(m.sum()), "arms": {}, "bars": BARS["cap1"]}
    for arm in _arms(d) + ["human"]:
        P = d.paths[arm]
        c = {f"off_{t}_m_mean": mean_cell(bt, E("cap1.off", P[f"off_{t}"]), m) for t in (1, 2, 3, 4)}
        c["off_4_m_p95"] = q_cell(bt, P["off_4"], m)
        c["herr_4_deg_mean"] = mean_cell(bt, np.degrees(E("cap1.herr", P["herr_4"])), m)
        c["depart_pct"] = mean_cell(bt, E("cap1.depart", P["depart"]), m, 100.0)
        c["slice_pdms"] = mean_cell(bt, _sub(d, arm, "pdms"), m, 100.0)
        out["arms"][arm] = c
    for arm in _arms(d):
        c = out["arms"][arm]
        c["pdms_minus_human_slice"] = delta_cell(bt, _sub(d, arm, "pdms"), _sub(d, "human", "pdms"), m, 100.0)
        c["bars_read"] = {"depart": bar(c["depart_pct"], "le", BARS["cap1"]["depart_pct_le"]), "mean_off4": bar(c["off_4_m_mean"], "le", BARS["cap1"]["mean_off4_m_le"]),
                          "p95_off4": bar(c["off_4_m_p95"], "le", BARS["cap1"]["p95_off4_m_le"]),
                          "pdms_vs_human": bar(c["pdms_minus_human_slice"], "ge", BARS["cap1"]["pdms_minus_human_ge"])}
    return out


def cap2(d: Data) -> dict:
    bt = d.bt
    L, Rm = d.lab["cap2_dir"] == 1, d.lab["cap2_dir"] == -1
    any_ = L | Rm
    out = {"capability": "CAP-2 lane change", "family": "TACTICAL", "slice": "logged 4 s point in a lateral neighbour of the start lane (not a successor)",
           "slice_n": {"left": int(L.sum()), "right": int(Rm.sum()), "any": int(any_.sum())}, "control_slice_n_cap1": int(d.lab["cap1"].sum()), "arms": {}, "bars": BARS["cap2"]}
    dirn = d.lab["cap2_dir"].astype(float)
    for arm in _arms(d) + ["human"]:
        P = d.paths[arm]
        agree = np.where(any_, (P["side_sign"] == dirn).astype(float), np.nan)
        agree = np.where(np.isfinite(P["side_sign"]), agree, np.nan)
        compl = P["lc_complete"]
        c = {}
        for nm, m in (("left", L), ("right", Rm), ("any", any_)):
            c[f"direction_agreement_pct_{nm}"] = mean_cell(bt, E("cap2.direction", agree), m, 100.0)
            c[f"completion_pct_{nm}"] = mean_cell(bt, E("cap2.completion", compl), m, 100.0)
        c["false_lane_change_pct_on_cap1"] = mean_cell(bt, E("cap2.false_lc", P["false_lc"]), d.lab["cap1"], 100.0)
        for sub in ("nc", "ttc"):
            v = _sub(d, arm, sub)
            c[f"{sub}_slice"] = mean_cell(bt, v, any_, 100.0)
            c[f"{sub}_all_tokens"] = mean_cell(bt, v, None, 100.0)
            c[f"{sub}_slice_minus_all"] = gap_cell(bt, v, any_, np.ones(d.N, bool), 100.0)
        out["arms"][arm] = c
    for arm in _arms(d):
        c = out["arms"][arm]
        c["bars_read"] = {"direction": bar(c["direction_agreement_pct_any"], "ge", 90.0), "completion": bar(c["completion_pct_any"], "ge", 70.0),
                          "false_lc": bar(c["false_lane_change_pct_on_cap1"], "le", 2.0), "nc_gap": bar(c["nc_slice_minus_all"], "ge", -3.0),
                          "ttc_gap": bar(c["ttc_slice_minus_all"], "ge", -3.0)}
    return out


def cap3(d: Data) -> dict:
    bt = d.bt
    turn, straight = np.abs(d.lab["cap3"]) == 1, d.lab["cap3"] == 2
    left, right = d.lab["cap3"] == 1, d.lab["cap3"] == -1
    out = {"capability": "CAP-3 turning in intersections", "family": "TACTICAL + STRATEGIC",
           "slice": "logged future on / entering a lane connector within 4 s with a >= 20 deg turn; control = straight through (<= 10 deg)",
           "slice_n": {"turn": int(turn.sum()), "turn_left": int(left.sum()), "turn_right": int(right.sum()), "straight_through": int(straight.sum()),
                       "between_neither": int(d.lab["cap3_between"].sum())},
           "arms": {}, "bars": BARS["cap3"]}
    hsign = np.sign(d.lab["hum_turn_rad"])
    nav = np.where(d.cmd == 0, 1.0, np.where(d.cmd == 2, -1.0, np.nan))
    nav_tok = turn & np.isfinite(nav)
    for arm in _arms(d) + ["human"]:
        P = d.paths[arm]
        dv_h = np.where(turn, (P["turn_dir"] == hsign).astype(float), np.nan)
        dv_n = np.where(nav_tok, (P["turn_dir"] == nav).astype(float), np.nan)
        c = {"direction_correct_vs_human_pct": mean_cell(bt, E("cap3.dir_human", dv_h), turn, 100.0),
             "direction_correct_vs_nav_pct": mean_cell(bt, E("cap3.dir_nav", dv_n), nav_tok, 100.0),
             "exit_match_pct": mean_cell(bt, E("cap3.exit", P["exit_match"]), turn, 100.0),
             "dac_turn": mean_cell(bt, _sub(d, arm, "dac"), turn, 100.0), "pdms_turn": mean_cell(bt, _sub(d, arm, "pdms"), turn, 100.0),
             "pdms_straight_through": mean_cell(bt, _sub(d, arm, "pdms"), straight, 100.0),
             "pdms_turn_minus_straight": gap_cell(bt, E("cap3.gap", _sub(d, arm, "pdms")), turn, straight, 100.0)}
        out["arms"][arm] = c
    for arm in _arms(d):
        c = out["arms"][arm]
        c["bars_read"] = {"direction_vs_human": bar(c["direction_correct_vs_human_pct"], "ge", 95.0), "direction_vs_nav": bar(c["direction_correct_vs_nav_pct"], "ge", 95.0),
                          "exit": bar(c["exit_match_pct"], "ge", 85.0), "dac": bar(c["dac_turn"], "ge", 95.0), "gap": bar(c["pdms_turn_minus_straight"], "ge", -3.0)}
    return out


def _slices(d: Data) -> dict:
    s = {"cap1": d.lab["cap1"], "cap2_any": d.lab["cap2_dir"] != 0, "cap3_turn": np.abs(d.lab["cap3"]) == 1, "cap3_straight_through": d.lab["cap3"] == 2,
         "cap6_red": d.lab["cap6_state"] == "red", "cap6_not_red": d.lab["cap6_state"] == "not_red", "cap9": d.lab["cap9"]}
    for x in SITS[:5]:
        s["cap5_" + x] = d.lab["sit"] == x
    return s


def cap4(d: Data) -> dict:
    bt = d.bt
    out = {"capability": "CAP-4 stay in road", "family": "LATERAL", "slice": "all tokens, plus each CAP slice", "n_tokens": d.N, "arms": {}, "bars": BARS["cap4"]}
    sl = _slices(d)
    for arm in _arms(d) + ["human"]:
        dac = _sub(d, arm, "dac")
        c = {"dac_all": mean_cell(bt, E("cap4.dac", dac), None, 100.0), "off_road_rate_pct_all": mean_cell(bt, E("cap4.offroad", 1.0 - dac), None, 100.0),
             "max_dist_outside_drivable_m_mean_all": mean_cell(bt, d.paths[arm]["off_drive_max_m"]), "max_dist_outside_drivable_m_p95_all": q_cell(bt, d.paths[arm]["off_drive_max_m"], np.ones(d.N, bool)),
             "dac_by_slice": {k: mean_cell(bt, dac, m, 100.0) for k, m in sl.items()}}
        out["arms"][arm] = c
    for arm in _arms(d):
        c = out["arms"][arm]
        c["bars_read"] = {"dac_all": bar(c["dac_all"], "ge", 97.0), "slices_n_ge_50": {k: bar(v, "ge", 95.0) for k, v in c["dac_by_slice"].items() if v.get("n", 0) >= MIN_N}}
        c["bars_read"]["slices_failing"] = [k for k, v in c["bars_read"]["slices_n_ge_50"].items() if v["read"] == "bar not met"]
    return out


def cap5(d: Data) -> dict:
    bt = d.bt
    out = {"capability": "CAP-5 reacting on the leading vehicle, by situation", "family": "LONGITUDINAL", "tier": TIER_PRIMARY, "slice": "famext CAP-5 situation of the HUMAN path (arm independent)",
           "slice_n": {s: int((d.lab["sit"] == s).sum()) for s in SITS}, "n_lead": int(d.lab["lead_present"].sum()), "n_no_lead": int((~d.lab["lead_present"]).sum()),
           "arms": {}, "bars": BARS["cap5"]}
    for arm in _arms(d) + ["human"]:
        K = d.cap5[arm]
        per = {}
        for s in SITS:
            m = d.lab["sit"] == s
            nc_ = _sub(d, arm, "nc")
            cell = {"n": int(m.sum()), "underpowered": bool(m.sum() < MIN_N)}
            for met in ("headway_min_m", "time_gap_min_s", "min_ttc_s", "tg2_s"):
                cell[met] = mean_cell(bt, E("cap5." + met, K[met]), m)
            cell["collision_pct"] = mean_cell(bt, E("cap5.collision", (nc_ < 1.0).astype(float)), m, 100.0)
            cell["ttc_term"] = mean_cell(bt, _sub(d, arm, "ttc"), m, 100.0)
            cell["progress_ratio_vs_human"] = ratio_cell(bt, d.paths[arm]["len_m"], d.paths["human"]["len_m"], m)
            if s == "a_steady":
                v = K["tg2_s"]
                cell["tg2_ge_1s_fraction"] = mean_cell(bt, np.where(np.isfinite(v), (v >= 1.0).astype(float), np.nan), m)
            per[s] = cell
        out["arms"][arm] = per
    for arm in _arms(d):
        per, h = out["arms"][arm], out["arms"]["human"]
        for s in SITS:
            m = d.lab["sit"] == s
            per[s]["collision_pct_minus_human"] = delta_cell(bt, (_sub(d, arm, "nc") < 1.0).astype(float), (_sub(d, "human", "nc") < 1.0).astype(float), m, 100.0)
            per[s]["time_gap_min_s_minus_human"] = delta_cell(bt, d.cap5[arm]["time_gap_min_s"], d.cap5["human"]["time_gap_min_s"], m)
        per["bars_read"] = {
            "b_collision_not_above_human": _le_human(per["b_braking"]["collision_pct_minus_human"]), "c_collision_not_above_human": _le_human(per["c_stopped_queue"]["collision_pct_minus_human"]),
            "b_ttc": bar(per["b_braking"]["ttc_term"], "ge", 95.0), "c_ttc": bar(per["c_stopped_queue"]["ttc_term"], "ge", 95.0),
            "a_tg2_fraction": bar(per["a_steady"].get("tg2_ge_1s_fraction"), "ge", 0.90), "d_ttc": bar(per["d_cut_in"]["ttc_term"], "ge", 93.0),
            "e_progress_ratio": bar(per["e_leaving"]["progress_ratio_vs_human"], "ge", 0.85)}
    return out


def _le_human(c):
    if c.get("status") != "OK":
        return {"read": "n/a", "why": c.get("status")}
    return {"read": "bar met" if c["point"] <= 0 else "bar not met", "point": c["point"], "bar": "plan collision rate <= the human's on the slice"}


def cap6(d: Data) -> dict:
    bt = d.bt
    red, nred = d.lab["cap6_state"] == "red", d.lab["cap6_state"] == "not_red"
    out = {"capability": "CAP-6 reacting on traffic lights", "family": "TACTICAL + LONGITUDINAL", "tier": TIER_PRIMARY,
           "slice": "a light controls a lane connector on the ego path within 40 m ahead of the front at t0 (NAVSIM frame light states: red / not-red only)",
           "slice_n": {"red": int(red.sum()), "not_red": int(nred.sum()), "yellow": "UNAVAILABLE (frames carry is_red only)"},
           "secondary_physicalai_T1": {"status": "UNAVAILABLE", "reason": "no PhysicalAI T1 rollout of the v7.2 light-labelled clips is banked; this package runs no rollout (779 candidate clips by the label census)"},
           "arms": {}, "bars": BARS["cap6"]}
    hproc = np.where(nred, (d.paths["human"]["cross_line"] == 1.0).astype(float), np.nan)
    for arm in _arms(d) + ["human"]:
        P = d.paths[arm]
        fs = np.where(nred & (d.paths["human"]["cross_line"] == 1.0), (P["len_m"] < 0.5 * d.paths["human"]["len_m"]).astype(float), np.nan)
        c = {"red_violation_pct": mean_cell(bt, E("cap6.red_violation", P["red_cross"]), red, 100.0),
             "stopping_distance_m_mean": mean_cell(bt, E("cap6.stop_dist", P["stop_dist_m"]), red),
             "green_false_stop_pct": mean_cell(bt, E("cap6.false_stop", fs), nred & (d.paths["human"]["cross_line"] == 1.0), 100.0),
             "n_not_red_human_proceeds": int((nred & (d.paths["human"]["cross_line"] == 1.0)).sum())}
        out["arms"][arm] = c
    for arm in _arms(d):
        c = out["arms"][arm]
        c["red_violation_pct_minus_human"] = delta_cell(bt, d.paths[arm]["red_cross"], d.paths["human"]["red_cross"], red, 100.0)
        c["bars_read"] = {"red_violation": bar(c["red_violation_pct"], "le", 1.0), "red_not_above_human": _le_human(c["red_violation_pct_minus_human"]),
                          "green_false_stop": bar(c["green_false_stop_pct"], "le", 5.0)}
    return out


def cap7_unavailable_navtest() -> dict:
    return {"capability": "CAP-7 content and quality of the trajectory fan", "family": "TACTICAL (selection)", "tier": TIER_PRIMARY, "status": "UNAVAILABLE", "n": 0,
            "reason": "the banked A1 fan (149 candidates per token, both inference seeds) covers only the 2,089-token navtrain log-held-out sample; no fan exists on navtest (12,146 tokens). "
                      "What would provide it: one A1 fan roll on navtest with --fan-dump on (GPU, ~2-3 h on the pod) and 2 x 12,146 x 149 candidate scorings (~1.17 cpu-s/token measured on the sample). "
                      "See AMENDMENTS_PROPOSED.md A2. The sample-tier reading is in cap7_sample_tier.",
            "bars": BARS["cap7"]}


def cap8(d: Data, ade: dict) -> dict:
    bt = d.bt
    sl = {"all": np.ones(d.N, bool), **_slices(d)}
    out = {"capability": "CAP-8 quality of the selected trajectory", "family": "all", "tier": TIER_PRIMARY, "slice": "all tokens plus each CAP slice", "arms": {}, "bars": BARS["cap8"],
           "unavailable": {"selection_regret_and_percentile": "no fan on navtest (see CAP-7); the sample tier carries them", "jerk": "AMENDMENTS_PROPOSED A3 (8 poses at 0.5 s)"}}
    for arm in _arms(d) + ["human"]:
        c = {}
        for k, m in sl.items():
            cell = {"n": int(m.sum()), "pdms": mean_cell(bt, E("cap8.pdms", _sub(d, arm, "pdms")), m, 100.0)}
            for sub in ("nc", "dac", "ep", "ttc", "c", "ddc"):
                cell[sub] = mean_cell(bt, _sub(d, arm, sub), m, 100.0)
            if arm != "human":
                cell["ade_m"] = mean_cell(bt, ade[arm]["ade"], m)
                cell["fde_m"] = mean_cell(bt, ade[arm]["fde"], m)
                cell["pdms_minus_human"] = delta_cell(bt, _sub(d, arm, "pdms"), _sub(d, "human", "pdms"), m, 100.0)
            c[k] = cell
        out["arms"][arm] = c
    for arm in _arms(d):
        a = out["arms"][arm]
        a["bars_read"] = {"C_is_100": bar(a["all"]["c"], "eq", 100.0), "pdms_ge_88_1_informational": bar(a["all"]["pdms"], "ge", 88.1)}
    return out


def cap9(d: Data) -> dict:
    bt, m = d.bt, d.lab["cap9"]
    out = {"capability": "CAP-9 driving in free space without road markings", "family": "LATERAL", "tier": TIER_PRIMARY,
           "slice": "ego footprint centre in a CARPARK_AREA, or no lane polygon within 2.0 m at t0", "slice_n": int(m.sum()), "n_carpark_or_off_graph": int(m.sum()), "arms": {}, "bars": BARS["cap9"],
           "power_note": ("UNDERPOWERED on navtest (n < 50): work item = a second source of marking-free scenes (navhard, or a held-out navtrain log set kept out of training by log id)"
                          if m.sum() < MIN_N else "")}
    for arm in _arms(d) + ["human"]:
        c = {s: mean_cell(bt, E("cap9." + s, _sub(d, arm, s)), m, 100.0) for s in ("nc", "dac", "ep", "pdms")}
        out["arms"][arm] = c
    for arm in _arms(d):
        c = out["arms"][arm]
        c["pdms_minus_human_slice"] = delta_cell(bt, _sub(d, arm, "pdms"), _sub(d, "human", "pdms"), m, 100.0)
        c["bars_read"] = {"dac": bar(c["dac"], "ge", 95.0), "nc": bar(c["nc"], "ge", 98.0), "pdms_vs_human": bar(c["pdms_minus_human_slice"], "ge", -8.0)}
    return out


# ---------------------------------------------------------------------------------------------------------------- sample tier (CAP-7, CAP-8 fan terms)
def cap7_cap8_sample(fan: dict, logs, slices: dict) -> dict:
    """fan = {seed: {'oracle','own','regret','pct','safe_share','good_any','minade_m','minfde_m','lat_spread_m','n_modes'} arrays aligned to ``logs``}"""
    bt = Boot(logs)
    out = {"tier": TIER_SAMPLE, "n_tokens": int(len(logs)), "n_logs": int(len(set(map(str, logs)))), "seeds": {}, "bars7": BARS["cap7"], "bars8": BARS["cap8"]}
    for sd, F in fan.items():
        per = {}
        for k, m in {"all": np.ones(len(logs), bool), **slices}.items():
            cell = {"n": int(np.asarray(m).sum())}
            cell["cap7"] = {"oracle_pdms": mean_cell(bt, E("cap7.oracle", F["oracle"]), m, 100.0), "safe_candidate_share_pct": mean_cell(bt, E("cap7.safe_share", F["safe_share"]), m, 100.0),
                            "minADE_4s_m": mean_cell(bt, E("cap7.minade", F["minade_m"]), m), "minFDE_4s_m": mean_cell(bt, F["minfde_m"], m),
                            "good_candidate_any_pct": mean_cell(bt, E("cap7.good_any", F["good_any"]), m, 100.0), "lateral_spread_m_mean": mean_cell(bt, F["lat_spread_m"], m),
                            "distinct_lateral_modes_mean": mean_cell(bt, E("cap7.modes", F["n_modes"]), m)}
            cell["cap8"] = {"selected_pdms": mean_cell(bt, F["own"], m, 100.0), "selection_regret": mean_cell(bt, E("cap8.regret", F["regret"]), m, 100.0),
                            "selected_percentile_median": q_cell(bt, E("cap8.pct", F["pct"]), m, 50.0), "selected_percentile_mean": mean_cell(bt, F["pct"], m)}
            per[k] = cell
        al = per["all"]
        per["bars_read"] = {"oracle": bar(al["cap7"]["oracle_pdms"], "ge", 97.0), "safe_share": bar(al["cap7"]["safe_candidate_share_pct"], "ge", 60.0),
                            "minade4": bar(al["cap7"]["minADE_4s_m"], "le", 1.0), "good_any": bar(al["cap7"]["good_candidate_any_pct"], "ge", 98.0),
                            "regret": bar(al["cap8"]["selection_regret"], "le", 5.0), "percentile_median": bar(al["cap8"]["selected_percentile_median"], "ge", 85.0)}
        out["seeds"][sd] = per
    return out


def ade_fde(plans: dict, human: np.ndarray) -> dict:
    """plans {arm: [N,8,3]}, human [N,8,3] -> ADE (mean over 8 poses) and FDE (4 s) in metres"""
    out = {}
    for arm, p in plans.items():
        dd = np.sqrt(((np.asarray(p)[:, :, :2] - human[:, :, :2]) ** 2).sum(2))
        out[arm] = {"ade": dd.mean(1), "fde": dd[:, -1]}
    return out


def run_navtest(d: Data, ade: dict) -> dict:
    return {"CAP-1": cap1(d), "CAP-2": cap2(d), "CAP-3": cap3(d), "CAP-4": cap4(d), "CAP-5": cap5(d), "CAP-6": cap6(d), "CAP-7": cap7_unavailable_navtest(), "CAP-8": cap8(d, ade),
            "CAP-9": cap9(d)}


def _j(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def dump_json(obj, path):
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, (float, np.floating)):
            return None if not math.isfinite(float(x)) else float(x)
        if isinstance(x, np.generic):
            return x.item()
        return x
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean(obj), f, indent=1, default=_j)
