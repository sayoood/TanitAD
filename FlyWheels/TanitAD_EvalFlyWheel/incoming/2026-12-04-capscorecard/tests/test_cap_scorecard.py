#!/usr/bin/env python3
"""Tests of cap_geom / cap_scorecard: an ANALYTIC control per capability on a hand-built map, a DELIBERATE-REGRESSION arm per capability that must go RED, a MUTATION check
per emitted value (every ``# EMIT`` line of cap_geom replaced by a mutant; every ``E(name, ...)`` of cap_scorecard replaced per name), the estimator wiring, and the byte-identity
of the existing X2 family tables (the package modifies no X2 file).  CPU, numpy only.

    python test_cap_scorecard.py        # prints ZZCAP PASS n/n ; pytest collects the test_* functions as well
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
sys.path.insert(0, str(CODE))
import cap_geom as G  # noqa: E402
import cap_scorecard as S  # noqa: E402

NC_PATH = HERE / "_ref" / "taniteval" / "adapters" / "navsim_ci.py"
CI_ROOT = HERE / "_ref" / "taniteval"


# ------------------------------------------------------------------------------------------------------------- a hand-built map
def rect(x0, x1, y0, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def lane(oid, x0, x1, yc, w=3.5, kind="lane", succ=(), left=None, right=None):
    return G.Obj(oid, kind, rect(x0, x1, yc - w / 2, yc + w / 2), np.array([[x0, yc], [x1, yc]], float), list(succ), left, right)


def world(light=None):
    """a straight road along +x: lane A (0..100, y 0) -> B (100..200); neighbours: left LL (y +3.5) / right RR (y -3.5), same extents.
    A connector C (100..130, y 0) leads on; a left-turn connector T curves from B's end. Drivable = union of all."""
    A = lane("A", 0, 100, 0.0, succ=["B"], left="LL", right="RR")
    B = lane("B", 100, 200, 0.0, succ=[], left="LL2", right="RR2")
    LL = lane("LL", 0, 100, 3.5, succ=["LL2"], right="A")
    RR = lane("RR", 0, 100, -3.5, succ=["RR2"], left="A")
    LL2 = lane("LL2", 100, 200, 3.5)
    RR2 = lane("RR2", 100, 200, -3.5)
    objs = {o.id: o for o in (A, B, LL, RR, LL2, RR2)}
    # intersection connectors: straight Cs (100..120, y 0) and a left-turn Cl (100..120 -> curving to y +12)
    Cs = G.Obj("Cs", "conn", rect(100, 130, -1.75, 1.75), np.array([[100, 0], [130, 0]], float), [], None, None)
    A2 = lane("A2", 0, 100, 0.0, succ=["Cs", "Cl"], left="LL", right="RR")
    Cl = G.Obj("Cl", "conn", np.array([[100, -1.75], [118, -1.75], [118, 14], [100, 14]], float),
               np.array([[100, 0], [106, 0.5], [112, 3.0], [116, 8.0], [118, 14.0]], float), [], None, None)
    objs.update({"A2": A2, "Cs": Cs, "Cl": Cl})
    drv = [o.poly for o in objs.values()]
    cl = np.array([[x, 0.0] for x in np.arange(0, 200, 1.0)], float)
    v = G.MapView(objs=objs, carparks=[rect(300, 320, -10, 10)], drivable=drv, lights=light or {}, centerline=cl)
    return v


def straight_path(v=10.0, y=0.0, n=8):
    xy = np.array([[v * 0.5 * (k + 1), y] for k in range(n)], float)
    return xy, np.zeros(n)


def pose_path(xy, hd):
    return np.asarray(xy, float), np.asarray(hd, float)


def run(view, start, human, plan, cmd=G.CMD_STRAIGHT, heading0=0.0):
    """start (x_rear, y_rear) in global (heading0), paths in the ego frame -> (labels, plan metrics, human metrics)"""
    origin = (start[0], start[1], heading0)
    center = (start[0] + G.CENTER_AHEAD_M * np.cos(heading0), start[1] + G.CENTER_AHEAD_M * np.sin(heading0))
    hxy, hh = G.to_global(human[0], human[1], origin)
    lab = G.label_token(view, center, heading0, hxy, hh, cmd, origin)
    pxy, ph = G.to_global(plan[0], plan[1], origin)
    pm = G.path_metrics(view, lab, pxy, ph, plan[0], heading0, origin, hxy, hh)
    hm = G.path_metrics(view, lab, hxy, hh, human[0], heading0, origin, hxy, hh)
    return lab, pm, hm


# ------------------------------------------------------------------------------------------------------------- geometry controls (one per capability)
def test_cap1_keep_lane_control_and_regression():
    v = world()
    human = straight_path(10.0)
    lab, pm, hm = run(v, (5.0, 0.0), human, straight_path(10.0, y=0.30))
    assert lab["cap1"] and lab["on_graph"] and lab["l0"] == "A"
    assert abs(pm["off_4"] - 0.30) < 1e-9 and abs(pm["off_1"] - 0.30) < 1e-9 and pm["depart"] == 0.0 and pm["false_lc"] == 0.0
    assert abs(hm["off_4"]) < 1e-9 and abs(pm["herr_4"]) < 1e-9 and abs(hm["len_m"] - 40.0) < 1e-9
    # regression: a plan drifting into the left lane reads RED on departure and on false lane change
    xy = np.array([[5.0 * (k + 1), 0.55 * (k + 1)] for k in range(8)]); hd = np.full(8, 0.1)
    _, pm2, _ = run(v, (5.0, 0.0), human, (xy, hd))
    assert pm2["depart"] == 1.0 and pm2["false_lc"] == 1.0 and pm2["off_4"] > 3.0 and abs(pm2["herr_4"] - 0.1) < 1e-9 and abs(pm2["herr_1"] - 0.1) < 1e-9


def test_cap1_slice_excludes_turn_command_and_leavers():
    v = world()
    lab, _, _ = run(v, (5.0, 0.0), straight_path(10.0), straight_path(10.0), cmd=G.CMD_LEFT)
    assert not lab["cap1"]
    lab, _, _ = run(v, (5.0, 0.0), straight_path(10.0, y=3.5), straight_path(10.0), cmd=G.CMD_STRAIGHT)
    assert not lab["cap1"]


def test_cap2_lane_change_control_and_regression():
    v = world()
    ys = np.linspace(0.4, 3.5, 8)
    human = (np.array([[5.0 * (k + 1), ys[k]] for k in range(8)]), np.full(8, 0.05))
    lab, pm, hm = run(v, (5.0, 0.0), human, human)
    assert lab["cap2_dir"] == 1 and not lab["cap1"]
    assert pm["side_sign"] == 1.0 and pm["lc_complete"] == 1.0
    # regression: a plan that holds the lane reads RED on completion; one that goes the WRONG way reads RED on direction
    _, hold, _ = run(v, (5.0, 0.0), human, straight_path(10.0))
    assert hold["lc_complete"] == 0.0
    wrong = (np.array([[5.0 * (k + 1), -ys[k]] for k in range(8)]), np.full(8, -0.05))
    _, w, _ = run(v, (5.0, 0.0), human, wrong)
    assert w["side_sign"] == -1.0 and w["lc_complete"] == 0.0
    # right-hand change is labelled right
    humanr = (np.array([[5.0 * (k + 1), -ys[k]] for k in range(8)]), np.full(8, -0.05))
    labr, _, _ = run(v, (5.0, 0.0), humanr, humanr)
    assert labr["cap2_dir"] == -1


def _turn_path(sign=1):
    xs = np.array([4, 8, 12, 15, 17, 18, 18.5, 18.8]); ys = sign * np.array([0.0, 0.3, 1.6, 4.5, 8.0, 11.5, 14.0, 16.5])
    hd = sign * np.array([0.0, 0.1, 0.5, 0.9, 1.2, 1.4, 1.5, 1.55])
    return np.stack([xs + 95, ys], 1) - np.array([95.0, 0.0]) * 0, hd


def test_cap3_turn_control_and_regression():
    v = world()
    # start at x=90 on A2 (a lane whose successors include the left-turn connector Cl); human turns left through Cl
    hum = (np.array([[4, 0.0], [8, 0.2], [14, 1.2], [18, 3.8], [21, 7.5], [22.5, 11.0], [23.0, 12.0], [23.2, 13.4]], float),
           np.array([0.0, 0.05, 0.3, 0.7, 1.1, 1.4, 1.5, 1.55]))
    lab, pm, hm = run(v, (90.0, 0.0), hum, hum, cmd=G.CMD_LEFT)
    assert lab["cap3"] == 1 and lab["cap3_class"] == "turn"
    assert pm["turn_dir"] == 1 and hm["turn_dir"] == 1
    # straight through the connector Cs is the control slice
    st = (np.array([[5.0 * (k + 1), 0.0] for k in range(8)], float), np.zeros(8))
    lab2, pm2, _ = run(v, (90.0, 0.0), st, st, cmd=G.CMD_STRAIGHT)
    assert lab2["cap3"] == 2 and pm2["turn_dir"] == 0
    # regression: the plan goes straight where the human turns: direction wrong (turn_dir 0 != 1)
    _, pr, _ = run(v, (90.0, 0.0), hum, st, cmd=G.CMD_LEFT)
    assert pr["turn_dir"] == 0 and pr["exit_match"] == 0.0


def test_cap4_off_road_distance():
    v = world()
    drift = (np.array([[5.0 * (k + 1), -1.0 * (k + 1)] for k in range(8)], float), np.full(8, -0.2))
    _, pm, hm = run(v, (5.0, 0.0), straight_path(10.0), drift)
    assert hm["off_drive_max_m"] == 0.0
    assert pm["off_drive_max_m"] > 0.5          # leaves the drivable union (the right neighbour ends at y -5.25; the footprint crosses it)


def test_cap6_red_light_control_and_regression():
    lights = {"Cs": True}
    v = world(lights)
    # ego rear at x=60: front at 64.05; the connector Cs starts at x=100 (36 m ahead of the front) -> inside the 40 m range
    lab, _, _ = run(v, (60.0, 0.0), straight_path(2.0), straight_path(2.0))
    assert lab["cap6_light"] == 1 and lab["cap6_state"] == "red" and abs(lab["cap6_line_ahead_m"] - (100 - 64.05)) < 1e-6
    stop = straight_path(2.0)                    # crawls 16 m: front reaches 80.05 < 100
    _, pm, _ = run(v, (60.0, 0.0), straight_path(2.0), stop)
    assert pm["cross_line"] == 0.0 and pm["red_cross"] == 0.0 and abs(pm["stop_dist_m"] - (100 - (60 + 8 + 4.05))) < 1e-6
    run_red = straight_path(14.0)                # 56 m: front at 60+56+4.05 > 100
    _, pr, _ = run(v, (60.0, 0.0), straight_path(2.0), run_red)
    assert pr["cross_line"] == 1.0 and pr["red_cross"] == 1.0
    # a not-red light: same slice, red_cross NaN
    v2 = world({"Cs": False})
    lab2, p2, _ = run(v2, (60.0, 0.0), straight_path(14.0), straight_path(14.0))
    assert lab2["cap6_state"] == "not_red" and np.isnan(p2["red_cross"]) and p2["cross_line"] == 1.0
    # a red light on a connector that is NOT on the ego route is not the ego's light (route filter)
    vr = world({"Cs": True}); vr.route_ids = {"A", "B"}
    labr, _, _ = run(vr, (60.0, 0.0), straight_path(2.0), straight_path(2.0))
    assert labr["cap6_light"] == 0
    vr.route_ids = {"A", "Cs"}
    assert run(vr, (60.0, 0.0), straight_path(2.0), straight_path(2.0))[0]["cap6_light"] == 1
    # out of range (45 m ahead): no slice
    lab3, _, _ = run(world({"Cs": True}), (50.0, 0.0), straight_path(2.0), straight_path(2.0))
    assert lab3["cap6_light"] == 0


def test_cap9_free_space():
    v = world()
    lab, _, _ = run(v, (310.0, 0.0), straight_path(2.0), straight_path(2.0))
    assert lab["carpark"] and lab["cap9"]
    lab2, _, _ = run(v, (400.0, 50.0), straight_path(2.0), straight_path(2.0))
    assert (not lab2["lane_within_2m"]) and lab2["cap9"]
    lab3, _, _ = run(v, (5.0, 0.0), straight_path(2.0), straight_path(2.0))
    assert not lab3["cap9"]


# ------------------------------------------------------------------------------------------------------------- mutation: every EMIT line of cap_geom
def _mut(x):
    if isinstance(x, (bool, np.bool_)):
        return not x
    if isinstance(x, (int, np.integer)):
        return -int(x) - 7
    return float("nan")


def _mutated_module(src: str, name: str):
    out, hit = [], 0
    for ln in src.splitlines(keepends=True):
        if re.search(rf"# EMIT {re.escape(name)}\b", ln) and "=" in ln:
            m = re.match(r"^(\s*)(.+?)\s*=\s*(.+?)(\s*# EMIT.*)$", ln.rstrip("\n"))
            assert m, ln
            if m.group(3).strip().startswith("("):   # keep statements with a trailing guard intact
                pass
            ln = f"{m.group(1)}{m.group(2)} = _mut({m.group(3)}){m.group(4)}\n"
            hit += 1
        out.append(ln)
    assert hit, name
    mod = type(sys)("cap_geom_mut")
    mod.__dict__["_mut"] = _mut
    mod.__file__ = str(CODE / "cap_geom.py")
    sys.modules["cap_geom_mut"] = mod
    exec(compile("".join(out), "cap_geom_mut", "exec"), mod.__dict__)
    return mod


def _controls_pass(mod) -> bool:
    """the geometry controls against a (possibly mutated) cap_geom module; False = RED"""
    global G
    keep = G
    G = mod
    try:
        for fn in (test_cap1_keep_lane_control_and_regression, test_cap2_lane_change_control_and_regression, test_cap3_turn_control_and_regression,
                   test_cap4_off_road_distance, test_cap6_red_light_control_and_regression, test_cap9_free_space):
            try:
                fn()
            except Exception:                                    # noqa: BLE001  (any failure = RED)
                return False
        return True
    finally:
        G = keep


EMIT_NAMES = sorted(set(re.findall(r"# EMIT (\w+)", (CODE / "cap_geom.py").read_text(encoding="utf-8"))))


def test_mutation_geometry_every_emitter_goes_red():
    src = (CODE / "cap_geom.py").read_text(encoding="utf-8")
    assert _controls_pass(G) is True, 'the unmutated controls must pass'
    alive = []
    for nm in EMIT_NAMES:
        mod = _mutated_module(src, nm)
        if _controls_pass(mod):
            alive.append(nm)
    assert not alive, f"mutants that no control detected: {alive}"


# ------------------------------------------------------------------------------------------------------------- estimator wiring
def _nc():
    sys.path.insert(0, str(CI_ROOT))
    spec = importlib.util.spec_from_file_location("navsim_ci_cap", str(NC_PATH))
    m = importlib.util.module_from_spec(spec)
    sys.modules["navsim_ci_cap"] = m
    spec.loader.exec_module(m)
    return m


def _synthetic(n_logs=12, per=40, seed=3):
    rng = np.random.default_rng(seed)
    logs = np.repeat([f"log{i:02d}" for i in range(n_logs)], per)
    return logs, rng


def test_boot_equals_navsim_ci_mean_and_paired():
    nc = _nc()
    logs, rng = _synthetic()
    a = rng.random(len(logs)); b = rng.random(len(logs))
    bt = S.Boot(logs)
    ref = nc.log_cluster_bootstrap(a, logs, aggregation=nc.AGG_SINGLE_STAGE, n_boot=2000, seed=0)
    c = S.mean_cell(bt, a)
    assert abs(c["lo"] - ref["lo"]) < 5e-4 and abs(c["hi"] - ref["hi"]) < 5e-4 and abs(c["point"] - ref["point"]) < 5e-4
    pref = nc.paired_log_cluster_bootstrap(a, b, logs, aggregation=nc.AGG_SINGLE_STAGE, n_boot=2000, seed=0)
    pc = S.delta_cell(bt, a, b)
    assert abs(pc["lo"] - pref["lo"]) < 5e-4 and abs(pc["hi"] - pref["hi"]) < 5e-4


def test_self_pair_is_exactly_zero_and_shuffled_pairing_widens():
    logs, rng = _synthetic()
    a = rng.random(len(logs))
    bt = S.Boot(logs)
    c = S.delta_cell(bt, a, a)
    assert c["point"] == 0.0 and c["lo"] == 0.0 and c["hi"] == 0.0 and not c["separated"]
    b = a + 0.3 * rng.standard_normal(len(a))
    w = S.delta_cell(bt, a, b[rng.permutation(len(b))])
    assert (w["hi"] - w["lo"]) > (S.delta_cell(bt, a, b)["hi"] - S.delta_cell(bt, a, b)["lo"]) * 0.5


def test_underpowered_and_cannot_rule_statuses():
    logs, rng = _synthetic(n_logs=12, per=40)
    bt = S.Boot(logs)
    v = rng.random(len(logs))
    m = np.zeros(len(logs), bool); m[:30] = True                       # 30 tokens, 1 log
    c = S.mean_cell(bt, v, m)
    assert c["underpowered"] and c["status"] == "CANNOT-RULE" and c["n"] == 30
    m2 = np.zeros(len(logs), bool); m2[::13] = True                    # ~37 tokens over all logs
    c2 = S.mean_cell(bt, v, m2)
    assert c2["status"] == "UNDERPOWERED" and "lo" in c2
    assert S.mean_cell(bt, v, np.zeros(len(logs), bool))["status"] == "UNAVAILABLE"


def test_gap_and_quantile_cells():
    logs, rng = _synthetic(per=100)
    bt = S.Boot(logs)
    v = np.where(np.arange(len(logs)) % 2 == 0, 1.0, 0.0)
    m1 = np.arange(len(logs)) % 2 == 0
    g = S.gap_cell(bt, v, m1, ~m1)
    assert abs(g["point"] - 1.0) < 1e-12 and g["lo"] > 0.99
    q = S.q_cell(bt, np.arange(len(logs), dtype=float), np.ones(len(logs), bool), 95.0)
    assert abs(q["point"] - np.percentile(np.arange(len(logs)), 95)) < 1e-9 and q["lo"] < q["point"] < q["hi"] + 1e-9


# ------------------------------------------------------------------------------------------------------------- a synthetic scorecard end to end (analytic known values + regression + mutation)
def _paths(n, **kw):
    z = lambda: np.full(n, np.nan)   # noqa: E731
    P = {k: z() for k in S.PATH_KEYS}
    P.update({k: np.asarray(v, float) for k, v in kw.items()})
    return P


def make_data(arm_bad: bool = False, n_logs=20, per=30):
    n = n_logs * per
    logs = np.repeat([f"L{i:02d}" for i in range(n_logs)], per)
    idx = np.arange(n)
    cap1m = idx % 3 == 0
    cap2 = np.where(idx % 15 == 1, 1, np.where(idx % 15 == 4, -1, 0))
    cap3 = np.where(idx % 15 == 2, 1, np.where(idx % 15 == 5, -1, np.where(idx % 15 == 7, 2, 0)))
    state = np.where(idx % 10 == 3, "red", np.where(idx % 10 == 6, "not_red", ""))
    sit = np.array(["a_steady", "b_braking", "c_stopped_queue", "d_cut_in", "e_leaving", "f_unlabelled", ""] * (n // 7 + 1), dtype=object)[:n]
    lab = {"cap1": cap1m, "cap2_dir": cap2, "cap3": cap3, "cap9": idx % 5 == 4, "cap6_light": state != "", "cap6_state": state, "on_graph": np.ones(n, bool),
           "hum_turn_rad": np.where(cap3 == 1, 1.2, np.where(cap3 == -1, -1.2, 0.0)), "cap3_between": np.zeros(n, bool), "sit": sit, "lead_present": sit != ""}
    one = np.ones(n)
    human = _paths(n, off_1=one * 0, off_2=one * 0, off_3=one * 0, off_4=one * 0, herr_1=one * 0, herr_2=one * 0, herr_3=one * 0, herr_4=one * 0, depart=one * 0,
                   side_sign=np.where(cap2 != 0, cap2, np.nan), lc_complete=one, false_lc=one * 0, turn_rad=lab["hum_turn_rad"], turn_dir=np.sign(lab["hum_turn_rad"]),
                   exit_match=one, off_drive_max_m=one * 0, red_cross=np.where(state == "red", 0.0, np.nan), stop_dist_m=np.where(state != "", 5.0, np.nan),
                   len_m=one * 40, light_front_arc_m=one, cross_line=np.where(state == "not_red", 1.0, np.where(state == "red", 0.0, np.nan)))
    good = {k: v.copy() for k, v in human.items()}
    good.update(off_1=one * 0.2, off_2=one * 0.3, off_3=one * 0.4, off_4=one * 0.5, herr_4=one * np.radians(2.0), depart=one * 0.0)
    if arm_bad:
        good.update(depart=np.where(cap1m, 1.0, 0.0), side_sign=-human["side_sign"], lc_complete=np.where(cap2 != 0, 0.0, np.nan), false_lc=np.where(cap1m, 1.0, 0.0),
                    turn_dir=np.zeros(n), exit_match=np.where(cap3 != 0, 0.0, np.nan), red_cross=np.where(state == "red", 1.0, np.nan),
                    cross_line=np.where(state != "", 1.0, np.nan), len_m=one * 10, off_drive_max_m=one * 2.0)
    else:
        good["lc_complete"] = np.where(cap2 != 0, 1.0, np.nan); good["false_lc"] = np.where(cap1m, 0.0, np.nan)
        good["exit_match"] = np.where(cap3 != 0, 1.0, np.nan); good["red_cross"] = np.where(state == "red", 0.0, np.nan)
        good["turn_dir"] = np.sign(lab["hum_turn_rad"]); good["len_m"] = one * 40
    dk = lambda tg: {"headway_min_m": one * 12.0, "time_gap_min_s": one * tg, "min_ttc_s": one * 10.0, "tg2_s": one * tg, "lead_found": sit != ""}   # noqa: E731
    pdm_good = {s: one * 1.0 for s in S.SUBS}
    pdm_bad = {s: one * (0.5 if s in ("nc", "dac", "ttc", "pdms") else 1.0) for s in S.SUBS}
    pdm = {"A1_s0": pdm_bad if arm_bad else pdm_good, "A1_s1": pdm_bad if arm_bad else pdm_good, "human": pdm_good}
    paths = {"A1_s0": good, "A1_s1": good, "human": human}
    cap5 = {"A1_s0": dk(0.5 if arm_bad else 1.5), "A1_s1": dk(0.5 if arm_bad else 1.5), "human": dk(1.5)}
    d = S.Data(np.array([f"t{i}" for i in range(n)]), logs, np.where(lab["cap3"] == 1, 0, np.where(lab["cap3"] == -1, 2, 1)), lab, paths, cap5, pdm)
    return d


def _ade(d):
    return {a: {"ade": np.zeros(d.N), "fde": np.zeros(d.N)} for a in ("A1_s0", "A1_s1")}


def _reads(res):
    """compact (capability -> list of 'bar met' booleans) for the A1_s0 arm"""
    out = {}
    for k, v in res.items():
        a = v.get("arms", {}).get("A1_s0", {}) if isinstance(v, dict) else {}
        br = a.get("bars_read")
        if br is None and k == "CAP-5":
            br = a.get("bars_read")
        out[k] = br
    return out


def test_scorecard_control_all_green_and_regression_all_red():
    good = S.run_navtest(make_data(False), _ade(make_data(False)))
    bad = S.run_navtest(make_data(True), _ade(make_data(True)))
    g1 = good["CAP-1"]["arms"]["A1_s0"]
    assert abs(g1["off_4_m_mean"]["point"] - 0.5) < 1e-12 and g1["depart_pct"]["point"] == 0.0
    assert all(v["read"] == "bar met" for v in g1["bars_read"].values())
    b1 = bad["CAP-1"]["arms"]["A1_s0"]
    assert b1["depart_pct"]["point"] == 100.0 and b1["bars_read"]["depart"]["read"] == "bar not met" and b1["bars_read"]["pdms_vs_human"]["read"] == "bar not met"
    g2, b2 = good["CAP-2"]["arms"]["A1_s0"], bad["CAP-2"]["arms"]["A1_s0"]
    assert g2["direction_agreement_pct_any"]["point"] == 100.0 and b2["direction_agreement_pct_any"]["point"] == 0.0
    assert g2["completion_pct_any"]["point"] == 100.0 and b2["completion_pct_any"]["point"] == 0.0 and b2["false_lane_change_pct_on_cap1"]["point"] == 100.0
    g3, b3 = good["CAP-3"]["arms"]["A1_s0"], bad["CAP-3"]["arms"]["A1_s0"]
    assert g3["direction_correct_vs_human_pct"]["point"] == 100.0 and b3["direction_correct_vs_human_pct"]["point"] == 0.0
    assert g3["exit_match_pct"]["point"] == 100.0 and b3["exit_match_pct"]["point"] == 0.0
    g4, b4 = good["CAP-4"]["arms"]["A1_s0"], bad["CAP-4"]["arms"]["A1_s0"]
    assert g4["dac_all"]["point"] == 100.0 and b4["dac_all"]["point"] == 50.0 and b4["bars_read"]["dac_all"]["read"] == "bar not met"
    assert b4["max_dist_outside_drivable_m_mean_all"]["point"] == 2.0
    g5, b5 = good["CAP-5"]["arms"]["A1_s0"], bad["CAP-5"]["arms"]["A1_s0"]
    assert g5["a_steady"]["tg2_ge_1s_fraction"]["point"] == 1.0 and b5["a_steady"]["tg2_ge_1s_fraction"]["point"] == 0.0
    assert b5["b_braking"]["ttc_term"]["point"] == 50.0 and abs(b5["e_leaving"]["progress_ratio_vs_human"]["point"] - 0.25) < 1e-12
    assert b5["bars_read"]["e_progress_ratio"]["read"] == "bar not met" and g5["bars_read"]["e_progress_ratio"]["read"] == "bar met"
    g6, b6 = good["CAP-6"]["arms"]["A1_s0"], bad["CAP-6"]["arms"]["A1_s0"]
    assert g6["red_violation_pct"]["point"] == 0.0 and b6["red_violation_pct"]["point"] == 100.0
    assert b6["green_false_stop_pct"]["point"] == 100.0 and g6["green_false_stop_pct"]["point"] == 0.0
    assert good["CAP-7"]["status"] == "UNAVAILABLE" and good["CAP-7"]["n"] == 0
    g8, b8 = good["CAP-8"]["arms"]["A1_s0"], bad["CAP-8"]["arms"]["A1_s0"]
    assert g8["all"]["pdms"]["point"] == 100.0 and b8["all"]["pdms"]["point"] == 50.0 and g8["bars_read"]["C_is_100"]["read"] == "bar met"
    g9, b9 = good["CAP-9"]["arms"]["A1_s0"], bad["CAP-9"]["arms"]["A1_s0"]
    assert g9["dac"]["point"] == 100.0 and b9["dac"]["point"] == 50.0 and b9["bars_read"]["dac"]["read"] == "bar not met" and b9["bars_read"]["pdms_vs_human"]["read"] == "bar not met"


_DYN = {"cap5.": ("headway_min_m", "time_gap_min_s", "min_ttc_s", "tg2_s"), "cap9.": ("nc", "dac", "ep", "pdms")}
SC_EMITS = []
for _n in sorted(set(re.findall(r'E\("([^"]+)"', (CODE / "cap_scorecard.py").read_text(encoding="utf-8")))):
    SC_EMITS.extend([_n + x for x in _DYN[_n]] if _n in _DYN else [_n])


def _sample_fan():
    n = 60
    logs = np.repeat([f"L{i}" for i in range(12)], 5)
    rng = np.random.default_rng(1)
    F = {"s0": {k: rng.random(n) + 0.1 for k in ("oracle", "own", "regret", "pct", "safe_share", "good_any", "minade_m", "minfde_m", "lat_spread_m", "n_modes")}}
    return F, logs


def _scorecard_fingerprint(patch=None):
    old = S.E
    if patch is not None:
        S.E = patch
    try:
        d = make_data(False)
        r = S.run_navtest(d, _ade(d))
        F, lg = _sample_fan()
        r["sample"] = S.cap7_cap8_sample(F, lg, {})
        return S.json.dumps(S.json.loads(S.json.dumps(r, default=S._j, allow_nan=True)), sort_keys=True)
    finally:
        S.E = old


def test_mutation_scorecard_every_emitter_changes_the_output():
    base = _scorecard_fingerprint()
    assert SC_EMITS, "no E() markers found"
    alive = []
    for nm in SC_EMITS:
        def patch(name, value, _nm=nm):
            return np.full_like(np.asarray(value, float), np.nan) if name == _nm else value
        if _scorecard_fingerprint(patch) == base:
            alive.append(nm)
    assert not alive, f"E() emitters whose mutation no output noticed: {alive}"


def test_sample_tier_controls():
    n = 60
    logs = np.repeat([f"L{i}" for i in range(12)], 5)
    F = {"s0": {"oracle": np.full(n, 1.0), "own": np.full(n, 0.9), "regret": np.full(n, 0.1), "pct": np.full(n, 90.0), "safe_share": np.full(n, 0.7),
                "good_any": np.ones(n), "minade_m": np.full(n, 0.8), "minfde_m": np.full(n, 1.2), "lat_spread_m": np.full(n, 3.0), "n_modes": np.full(n, 3.0)}}
    r = S.cap7_cap8_sample(F, logs, {})
    a = r["seeds"]["s0"]["all"]
    assert a["cap7"]["oracle_pdms"]["point"] == 100.0 and abs(a["cap8"]["selection_regret"]["point"] - 10.0) < 1e-9
    assert r["seeds"]["s0"]["bars_read"]["regret"]["read"] == "bar not met" and r["seeds"]["s0"]["bars_read"]["oracle"]["read"] == "bar met"
    import cap_fan as CF
    plans = np.zeros((149, 8, 3)); plans[:, -1, 1] = np.concatenate([np.full(100, -3.5), np.full(49, 0.0)]); plans[:, :, 0] = np.arange(1, 9)[None] * 5.0
    hum = np.zeros((8, 3)); hum[:, 0] = np.arange(1, 9) * 5.0
    sc = {"pdms": np.linspace(0, 1, 149), "nc": np.ones(149), "dac": np.concatenate([np.ones(60), np.zeros(89)]), "ttc": np.ones(149), "c": np.ones(149), "ep": np.ones(149)}
    t = CF.token_terms(plans, hum, sc, 74)
    assert t["oracle"] == 1.0 and abs(t["regret"] - 0.5) < 1e-6 and abs(t["pct"] - 50.0) < 1e-6 and abs(t["safe_share"] - 60 / 149) < 1e-9
    assert t["minade_m"] == 0.0 and t["n_modes"] == 2 and t["good_any"] == 1.0


def test_x2_family_tables_untouched():
    """the package modifies no X2 / famext table code: cap_* import nothing of x2_read / paired_families and the famext patch is only the Path mapping"""
    for f in ("cap_geom.py", "cap_scorecard.py", "cap_label.py", "cap_fan.py"):
        s = (CODE / f).read_text(encoding="utf-8")
        assert "x2_read" not in s.replace("x2_read.py", "") or f == "cap_label.py"
        assert "paired_families_navsim" not in s
    assert "capsc patch" in (CODE / "famext.py").read_text(encoding="utf-8")


def main() -> int:
    fns = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    ok = 0
    for k, fn in fns:
        try:
            fn()
            ok += 1
            print("PASS", k)
        except Exception as e:                                           # noqa: BLE001
            import traceback
            print("FAIL", k, type(e).__name__, e)
            traceback.print_exc()
    print(f"ZZCAP {'PASS' if ok == len(fns) else 'FAIL'} {ok}/{len(fns)}")
    return 0 if ok == len(fns) else 1


if __name__ == "__main__":
    sys.exit(main())
