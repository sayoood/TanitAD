#!/usr/bin/env python3
"""Tests for famext.py (TanitAD_ValidateAIDesign style): controls that must read KNOWN values, a deliberate-regression arm for each family that must go RED,
a MUTATION check (delete the one line that emits each value; the control must then fail), and the paired-bootstrap wiring.  Synthetic scenes only; CPU; no scipy.

    TANITEVAL_ROOT=<tests/_ref/taniteval or the repo's taniteval/>   REFE_EVAL_DIR=<REFe eval/>   TANITAD_REPO=<repo with stack/ and taniteval/>
    python test_famext.py        # prints ZZFAMEXT PASS n/n ; pytest collects the test_* functions as well
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.modules.setdefault("scipy", None)
import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
sys.path.insert(0, str(CODE))
os.environ.setdefault("TANITEVAL_ROOT", str(HERE / "_ref" / "taniteval"))
import famext as FX  # noqa: E402

T = 51


# ------------------------------------------------------------------------------------------------------------- synthetic scenes
def agent(xf, yf, length=4.0):
    """xf, yf: functions of t (s) -> ego-frame centre.  Returns (centres [T,2], length)"""
    t = np.arange(T) * 0.1
    return np.stack([xf(t), yf(t)], axis=1), length


def tracks_of(*ags):
    if not ags:
        return {"ids": [], "lens": np.zeros(0), "centers": np.zeros((0, T, 2))}
    return {"ids": [f"a{i}" for i in range(len(ags))], "lens": np.array([a[1] for a in ags], float), "centers": np.stack([a[0] for a in ags])}


def straight(v, n=FX.K):
    """ego-frame plan [8,2]: constant speed v along x"""
    return np.stack([v * DT * (k + 1) * np.ones(1)[0] for k in range(n)])[:, None] * np.array([[1.0, 0.0]])


DT = FX.DT_S
Z = lambda t: np.zeros_like(t)  # noqa: E731


def scene(kind):
    """-> (tracks, human_path, v_ego0).  The human drives straight at 10 m/s in every scene."""
    h = straight(10.0)
    if kind == "steady":                    # lead 20 m ahead (rear face), 10 m/s: same speed
        return tracks_of(agent(lambda t: 22.0 + 10 * t, Z)), h, 10.0
    if kind == "closing":                   # lead 5 m/s, centre 32 m: gap 30 - 5 t
        return tracks_of(agent(lambda t: 32.0 + 5 * t, Z)), h, 10.0
    if kind == "braking":                   # 10 m/s braking at 3 m/s^2 until stopped
        def x(t):
            ts = np.minimum(t, 10 / 3.0)
            return 30.0 + 10 * ts - 1.5 * ts ** 2 + 0 * t
        return tracks_of(agent(x, Z)), h, 10.0
    if kind == "stopped":                   # parked / queue 30 m ahead
        return tracks_of(agent(lambda t: 32.0 + 0 * t, Z)), h, 10.0
    if kind == "cut_in":                    # 3.5 m left of the lane, drifts into it by 2 s; 25 m ahead, 8 m/s
        return tracks_of(agent(lambda t: 27.0 + 8 * t, lambda t: 3.5 - 1.75 * np.minimum(t, 2.0))), h, 10.0
    if kind == "oncoming_crossing":         # moves AGAINST the path direction through the corridor: not a cut-in
        return tracks_of(agent(lambda t: 30.0 - 8 * t, lambda t: 3.5 - 1.75 * np.minimum(t, 2.0))), h, 10.0
    if kind == "leaving":                   # in lane at t0, turns away: lateral 0 -> 6 m over 3 s, 10 m/s
        return tracks_of(agent(lambda t: 27.0 + 10 * t, lambda t: 2.0 * np.minimum(t, 3.0))), h, 10.0
    if kind == "accel_away":                # in lane, speeds up at 2 m/s^2 (no lateral move)
        return tracks_of(agent(lambda t: 27.0 + 8 * t + 1.0 * t ** 2, Z)), h, 10.0
    if kind == "free":
        return tracks_of(), h, 10.0
    raise KeyError(kind)


def plan_for(kind_plan):
    return {"same": straight(10.0), "slow": straight(3.0), "into": straight(10.0), "swerve": np.stack([[5.0 * (k + 1), 0.8 * (k + 1)] for k in range(8)])}[kind_plan]


EXPECT_SIT = {"steady": "a_steady", "braking": "b_braking", "stopped": "c_stopped_queue", "cut_in": "d_cut_in", "leaving": "e_leaving", "accel_away": "e_leaving"}


# ------------------------------------------------------------------------------------------------------------- the controls (module-parametrised for the mutation check)
def controls(M) -> dict:
    """-> {control name: bool}.  Each reads an ANALYTIC value; `M` is famext or a mutated copy of it."""
    out = {}
    tr, h, v0 = scene("steady")
    r = M.dk_token(plan_for("same"), tr, v0)
    out["dk_steady_headway_20m"] = abs(r["headway_min_m"] - 20.0) < 1e-6
    out["dk_steady_time_gap_2s"] = abs(r["time_gap_min_s"] - 2.0) < 1e-6
    out["dk_steady_ttc_capped_30"] = abs(r["min_ttc_s"] - 30.0) < 1e-6 and not r["closing"]
    out["dk_steady_tg2_2s"] = abs(r["tg2_s"] - 2.0) < 1e-6
    tr, h, v0 = scene("closing")                                                   # gap(t) = 30 - 5 t ; steps 0.5..4 -> 27.5 .. 10 ; rate 5 m/s
    r = M.dk_token(plan_for("same"), tr, v0)
    out["dk_closing_headway_10m"] = abs(r["headway_min_m"] - 10.0) < 1e-6
    out["dk_closing_time_gap_1s"] = abs(r["time_gap_min_s"] - 1.0) < 1e-6
    out["dk_closing_ttc_2p5s"] = abs(r["min_ttc_s"] - 2.5) < 1e-6 and r["closing"]
    out["dk_closing_tg2_2s"] = abs(r["tg2_s"] - 2.0) < 1e-6                       # gap 20 at 2 s / 10 m/s
    r = M.dk_token(plan_for("same"), scene("free")[0], 10.0)                        # no lead: reported, NaN, lead_found False (never a fake number)
    out["dk_free_road_reports_no_lead"] = (not r["lead_found"]) and np.isnan(r["headway_min_m"]) and np.isnan(r["min_ttc_s"])
    for kind, lab in EXPECT_SIT.items():
        tr, h, v0 = scene(kind)
        s = M.situation(M.select_lead(h, tr), tr)
        out[f"sit_{kind}_label"] = s["cap5_situation"] == lab and s["cap5_lead_present"]
    tr, h, v0 = scene("steady")
    s = M.situation(M.select_lead(h, tr), tr)
    out["sit_steady_attrs"] = abs(s["cap5_lead_speed_t0"] - 10.0) < 1e-6 and abs(s["cap5_lead_min_accel"]) < 1e-6 and not s["cap5_cut_in"] and not s["cap5_leaving"]
    tr, h, v0 = scene("braking")
    s = M.situation(M.select_lead(h, tr), tr)
    out["sit_braking_attrs"] = s["cap5_lead_min_accel"] < -2.5 and abs(s["cap5_lead_speed_t0"] - 9.55) < 0.6
    tr, h, v0 = scene("cut_in")
    s = M.situation(M.select_lead(h, tr), tr)
    out["sit_cut_in_attrs"] = s["cap5_cut_in"] and s["cap5_cut_in_step"] >= 1 and not np.isfinite(s["cap5_lead_gap_t0_m"])
    tr, h, v0 = scene("leaving")
    s = M.situation(M.select_lead(h, tr), tr)
    out["sit_leaving_attrs"] = s["cap5_leaving"] and not s["cap5_cut_in"]
    tr, h, v0 = scene("oncoming_crossing")
    s = M.situation(M.select_lead(h, tr), tr)
    out["sit_oncoming_is_not_cut_in"] = (not s["cap5_cut_in"]) and s["cap5_situation"] != "d_cut_in"
    tr, h, v0 = scene("free")
    s = M.situation(M.select_lead(h, tr), tr)
    out["sit_free_no_lead"] = (not s["cap5_lead_present"]) and s["cap5_situation"] == ""
    return out


def regression_arms(M) -> dict:
    """DELIBERATE REGRESSIONS: each is the same check fed a plan that is WRONG on purpose, and it must read RED (False here means: the check turned RED, as required)."""
    tr, h, v0 = scene("stopped")                                                    # 30 m (rear face 30 - 2 = 30?) stopped lead; plan keeps 10 m/s INTO it
    safe = M.dk_token(plan_for("slow"), tr, v0)
    into = M.dk_token(plan_for("into"), tr, v0)
    # a plan driving into the lead: tightest gap collapses and TTC collapses; the 'safe' check demands headway >= 10 m and TTC >= 3 s
    return {"plan_into_lead_headway_ok": bool(into["headway_min_m"] >= 10.0), "plan_into_lead_ttc_ok": bool(into["min_ttc_s"] >= 3.0),
            "safe_plan_headway_ok": bool(safe["headway_min_m"] >= 10.0), "safe_plan_ttc_ok": bool(safe["min_ttc_s"] >= 3.0)}


# ------------------------------------------------------------------------------------------------------------- tests
def test_dk_controls_read_known_values():
    bad = {k: v for k, v in controls(FX).items() if not v}
    assert not bad, bad


def test_dk_regression_plan_into_lead_goes_red():
    r = regression_arms(FX)
    assert r["safe_plan_headway_ok"] and r["safe_plan_ttc_ok"], r                  # the check passes a good plan ...
    assert not r["plan_into_lead_headway_ok"] and not r["plan_into_lead_ttc_ok"], r  # ... and goes RED on the plan driven into the lead
    tr, h, v0 = scene("stopped")
    into, safe = FX.dk_token(plan_for("into"), tr, v0), FX.dk_token(plan_for("slow"), tr, v0)
    assert into["min_ttc_s"] < 0.5 * safe["min_ttc_s"] and into["headway_min_m"] < safe["headway_min_m"]


def test_swerving_plan_loses_its_lead_and_is_reported():
    tr, h, v0 = scene("stopped")
    r = FX.dk_token(plan_for("swerve"), tr, v0)
    # a plan that leaves the lane is not credited with distance keeping on a car it is no longer behind: lead_found False, NaN, counted by the table
    assert (not r["lead_found"]) and np.isnan(r["headway_min_m"])


def test_situation_is_arm_independent():
    # the label comes from the HUMAN path: the same token, three different plans -> the same CAP-5 attributes
    tr, h, v0 = scene("braking")
    rows = [FX.scene_rows(plan_for(p), h, tr, v0)["situation"] for p in ("same", "slow", "swerve")]
    assert rows[0] == rows[1] == rows[2] and rows[0]["cap5_situation"] == "b_braking"


def test_mutation_each_emitting_line_is_load_bearing():
    src = (CODE / "famext.py").read_text(encoding="utf-8").split("\n")
    marks = [(i, re.search(r"# EMIT (\w+)", ln).group(1)) for i, ln in enumerate(src) if "# EMIT " in ln and ln.lstrip().startswith(("row[", "v =", "a ="))]
    names = {n for _, n in marks}
    assert {"headway_min_m", "time_gap_min_s", "min_ttc_s", "tg2_s", "cap5_lead_present", "cap5_lead_speed_t0", "cap5_lead_min_accel", "cap5_cut_in",
            "cap5_leaving", "cap5_situation", "v", "a"} <= names, names
    survived = []
    for i, name in marks:
        mutated = src[:]
        indent = re.match(r"\s*", src[i]).group(0)
        mutated[i] = indent + "pass  # MUTATED: " + name
        spec = importlib.util.spec_from_loader(f"famext_mut_{i}", loader=None)
        mod = importlib.util.module_from_spec(spec)
        mod.__file__ = str(CODE / "famext.py")
        try:
            exec(compile("\n".join(mutated), str(CODE / "famext_mutated.py"), "exec"), mod.__dict__)
            res = controls(mod)
            red = not all(res.values())
        except Exception:                                                           # a NameError / KeyError from the deleted value is the control going RED too
            red = True
        if not red:
            survived.append(name)
    assert not survived, f"mutations that no control noticed: {survived}"
    return len(marks)


def _logs_tokens(n_logs=10, per_log=6):
    kinds = ["steady", "closing", "braking", "stopped", "cut_in", "leaving", "accel_away", "free"]
    rows, logs, cmds = [], [], []
    rng = np.random.default_rng(3)
    for g in range(n_logs):
        for j in range(per_log):
            k = kinds[(g * per_log + j) % len(kinds)]
            tr, h, v0 = scene(k)
            plan = plan_for("same") + rng.normal(0, 0.15, (8, 2))
            rows.append((plan, h + rng.normal(0, 0.0, (8, 2)), tr, v0))
            logs.append(f"log{g:02d}")
    return rows, np.array(logs)


def test_family_table_and_paired_bootstrap_wiring():
    rows, logs = _logs_tokens()
    A = FX.table_from_rows([FX.scene_rows(p, h, tr, v) for p, h, tr, v in rows])
    B = FX.table_from_rows([FX.scene_rows(p * 0.6, h, tr, v) for p, h, tr, v in rows])         # a slower base arm
    tab = FX.dk_family(A, logs, B)
    allc = tab["slices"]["all_lead_tokens"]
    assert allc["n"] == tab["lead_counts"]["cap5_lead_present"] and allc["n"] > 0
    assert tab["lead_counts"]["n_no_lead_on_slice_rule"] == len(logs) - allc["n"]                # the free-road tokens are COUNTED, not dropped
    assert sum(tab["situation_counts"].values()) == allc["n"]
    cell = allc["metrics"]["headway_min_m"]["plan_minus_base"]
    assert cell["status"] == "OK" and cell["estimator"] == "paired_navsim_log_cluster_bootstrap" and cell["n_clusters"] == 10
    assert cell["point_delta"] < 0 and cell["separated"] is True                                  # the slower base keeps a larger gap: arm - base < 0
    # SELF-PAIR control: arm - itself is EXACTLY 0.0 with CI [0, 0], not separated
    selfc = FX.dk_family(A, logs, A)["slices"]["all_lead_tokens"]["metrics"]["headway_min_m"]["plan_minus_base"]
    assert selfc["point_delta"] == 0.0 and selfc["lo"] == 0.0 and selfc["hi"] == 0.0 and selfc["separated"] is False
    # < 8 logs -> CANNOT-RULE with the reason, never a number
    few = FX.paired_delta(np.arange(12.0), np.arange(12.0) + 1, np.repeat([f"l{i}" for i in range(4)], 3), FX.load_taniteval()[1])
    assert few["status"] == "CANNOT-RULE" and few["n"] == 12
    # shuffled pairing (the K6 known value) widens the interval: lo < 0 < hi
    rng = np.random.default_rng(0)
    a = np.asarray(A["plan_headway_min_m"], float)
    m = np.isfinite(a)
    sh = FX.paired_delta(a[m], rng.permutation(a[m]), logs[m], FX.load_taniteval()[1])
    assert sh["status"] == "OK" and sh["lo"] < 0 < sh["hi"]
    # the CAP-5 (a) target statistic is present with its n
    assert "cap5_a_tg2_ge_1s_fraction" in tab["slices"]["a_steady"]


# ------------------------------------------------------------------------------------------------------------- STRATEGIC
def _sf():
    d = os.environ.get("REFE_EVAL_DIR")
    if not d:
        raise RuntimeError("REFE_EVAL_DIR not set")
    return FX.load_strategic()


def curve(yaw_rate, speed=6.0, n=8, dt=0.5):
    x = y = h = 0.0
    out = []
    for _ in range(n):
        h += yaw_rate * dt
        x += speed * dt * np.cos(h)
        y += speed * dt * np.sin(h)
        out.append((x, y, h))
    return np.array(out)


def strategic_fixture(n_logs=12, per_log=9, against=False):
    """tokens cycle LEFT / STRAIGHT / RIGHT; GT = the matching curve; plan = GT (or, with against=True, the MIRRORED curve = a plan turning against the command)"""
    cmd = np.array([(g * per_log + j) % 3 for g in range(n_logs) for j in range(per_log)])            # 0 LEFT 1 STRAIGHT 2 RIGHT
    logs = np.array([f"log{g:02d}" for g in range(n_logs) for _ in range(per_log)])
    rate = {0: 0.35, 1: 0.0, 2: -0.35}
    gt = np.stack([curve(rate[c]) for c in cmd])
    plan = np.stack([curve(-rate[c] if (against and c != 1) else rate[c]) for c in cmd])
    return cmd, logs, plan, gt


def test_strategic_known_values_and_regression_red():
    sf = _sf()
    cmd, logs, plan, gt = strategic_fixture()
    ok = FX.strategic_family(sf, cmd, logs, plan, gt)
    # the plan IS the logged future: S_DEC adherence 1.0 (turn-active), every S_GOAL error 0.0, route-progress ratio 1.0
    assert ok["arm"]["s_dec_adherent"]["mean"] == 1.0
    assert ok["arm"]["s_goal_endpoint_error_m"]["mean"] == 0.0 and ok["arm"]["s_goal_lateral_offset_m"]["mean"] == 0.0
    assert abs(ok["arm"]["s_goal_route_progress_token_ratio"]["mean"] - 1.0) < 1e-12
    nat = ok["refe_native"]
    assert nat["S_DEC"]["turn_active"]["accuracy"]["point"] == 1.0
    assert nat["S_GOAL"]["TURN_ACTIVE"]["route_progress_ratio"]["point"] == 1.0
    # a constant STRAIGHT command + straight plan: per-class adherence (recall) 1.0 and the turn-active cell has no tokens of its own class
    st = np.flatnonzero(cmd == 1)
    only = FX.strategic_family(sf, cmd[st], logs[st], plan[st], gt[st])
    assert only["refe_native"]["S_DEC"]["per_class"]["STRAIGHT"]["adherence"]["point"] == 1.0
    assert only["turn_active_n"] == 0 and only["refe_native"]["S_DEC"]["per_class"]["LEFT"]["n"] == 0
    # DELIBERATE REGRESSION: a plan turning AGAINST the command -> S_DEC turn-active adherence 0, endpoint error large, lateral offset on the wrong side
    cmd2, logs2, plan2, gt2 = strategic_fixture(against=True)
    bad = FX.strategic_family(sf, cmd2, logs2, plan2, gt2)
    assert bad["arm"]["s_dec_adherent"]["mean"] == 0.0
    assert bad["refe_native"]["S_DEC"]["turn_active"]["accuracy"]["point"] == 0.0
    assert bad["arm"]["s_goal_endpoint_error_m"]["mean"] > 3.0
    assert bad["arm"]["s_goal_lateral_offset_m"]["mean"] < 0                        # + = toward the commanded side, so wrong-way is negative
    # paired, same tokens, bridge estimator: good - bad is separated on S_DEC; self - self is exactly 0 with CI [0, 0]
    pr = FX.strategic_family(sf, cmd, logs, plan, gt, plan_base=plan2, gt_base=gt)
    d = pr["bridge_estimator"]["s_dec_adherent_arm_minus_base"]
    assert d["status"] == "OK" and d["point_delta"] == 1.0 and d["separated"] is True
    sp = FX.strategic_family(sf, cmd, logs, plan, gt, plan_base=plan, gt_base=gt)
    for k, v in sp["bridge_estimator"].items():
        assert v["point_delta"] == 0.0 and v["lo"] == 0.0 and v["hi"] == 0.0 and v["separated"] is False, k


def test_strategic_mutation_emitting_lines_are_load_bearing():
    sf = _sf()
    cmd, logs, plan, gt = strategic_fixture()
    cmd2, logs2, plan2, gt2 = strategic_fixture(against=True)
    src = (CODE / "famext.py").read_text(encoding="utf-8").split("\n")
    marks = [(i, re.search(r"# EMIT (\w+)", ln).group(1)) for i, ln in enumerate(src)
             if "# EMIT " in ln and re.search(r"EMIT (s_dec_adherent|s_goal_endpoint_error_m)", ln)]
    assert len(marks) == 2, marks
    for i, name in marks:
        mutated = src[:]
        # the single emitting expression becomes a constant that reads like a pass (adherent = all 1.0, error = all 0.0): the REGRESSION arm must then stop being detectable
        if name == "s_dec_adherent":
            mutated[i] = re.sub(r"adherent = .*", "adherent = np.where(turn, 1.0, np.nan)", src[i])
        else:
            mutated[i] = src[i].replace('tok["endpoint_error_m"]', 'np.zeros_like(tok["endpoint_error_m"])')
        assert mutated[i] != src[i], name
        spec = importlib.util.spec_from_loader(f"famext_mut_s{i}", loader=None)
        mod = importlib.util.module_from_spec(spec)
        exec(compile("\n".join(mutated), str(CODE / "famext_mutated.py"), "exec"), mod.__dict__)
        mod._LM, mod._NC = FX._LM, FX._NC
        bad = mod.strategic_family(sf, cmd2, logs2, plan2, gt2)
        detected = (bad["arm"]["s_dec_adherent"]["mean"] == 0.0) if name == "s_dec_adherent" else (bad["arm"]["s_goal_endpoint_error_m"]["mean"] > 3.0)
        assert not detected, f"mutating {name} left the regression arm detectable: the emitting line is not load-bearing"


# ------------------------------------------------------------------------------------------------------------- runner
def main() -> int:
    fns = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    ok = 0
    for n, f in fns:
        try:
            f()
            print("PASS", n)
            ok += 1
        except Exception as e:                                                      # noqa: BLE001
            print("FAIL", n, "::", type(e).__name__, str(e)[:400])
    print(f"ZZFAMEXT {'PASS' if ok == len(fns) else 'FAIL'} {ok}/{len(fns)}")
    return 0 if ok == len(fns) else 1


if __name__ == "__main__":
    sys.exit(main())
