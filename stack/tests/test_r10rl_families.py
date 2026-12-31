"""R10-RL stage-2 reader: the STRATEGIC and distance-keeping cells (`tanitad/eval/r10rl_families.py`) and the probe's `--family-inputs` / `sel_idx` columns.

What is pinned, and how:
  * the ported DISTANCE-KEEPING formulas read the instrument's own ANALYTIC controls (famext `tests/test_famext.py`: steady lead 20 m / 2 s, closing lead 10 m / 2.5 s,
    free road, the CAP-5 labels, an oncoming agent is not a cut-in), and a deliberate regression (a plan driven into the lead) reads RED; MUTATION: delete each line that
    emits a value (`# EMIT`) and a control must go RED;
  * the ported STRATEGIC columns read the instrument's known values (plan == logged future -> adherence 1, errors 0, ratio 1; a plan turning against the command -> adherence 0),
    and REPRODUCE s3fam's own banked record (`2026-12-11-s3fam/dryrun/DRYRUN_RECORD.json`, part 2) on the same inputs: the two real banked seams are in the repo,
    the synthetic reference is rebuilt exactly as `dryrun.py` builds it, and the point deltas, n and n_dropped must equal the record (skipped, loudly, when the
    seam files are not in `R10RL_FAMILIES_FIXTURES`; the famext 30-token fixture needs real NAVSIM metric caches that are not in the repo, see the report);
  * the reader fills both cells from a dump that carries the inputs, and reports UNAVAILABLE with the reason and n when it does not;
  * the probe writes the inputs (`--full-fan --family-inputs`) and `sel_idx`; `sel_idx` round-trips into `selection_overlap`; MUTATION: remove the line that writes it.
Synthetic tokens and logs only.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

import test_r10rl_probe as TP
import test_r10rl_probe_fullfan as TF
from tanitad.eval import r10rl_families as RF

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
MODULE = Path(RF.__file__)
TEV = str(Path(__file__).resolve().parent.parent.parent / "taniteval")
T = 51
DT = RF.DT_S
FIXTURES = os.environ.get("R10RL_FAMILIES_FIXTURES", "")


def _load_script(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / fname)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RR = _load_script("r10rl_read_families_under_test", "r10rl_read.py")


# ------------------------------------------------------------------------------------------------------------- synthetic scenes (famext test_famext.py:25-90)
def agent(xf, yf, length=4.0):
    t = np.arange(T) * 0.1
    return np.stack([xf(t), yf(t)], axis=1), length


def tracks_of(*ags):
    if not ags:
        return {"ids": [], "lens": np.zeros(0), "centers": np.zeros((0, T, 2))}
    return {"ids": [f"a{i}" for i in range(len(ags))], "lens": np.array([a[1] for a in ags], float), "centers": np.stack([a[0] for a in ags])}


def straight(v, n=RF.K):
    return np.stack([v * DT * (k + 1) * np.ones(1)[0] for k in range(n)])[:, None] * np.array([[1.0, 0.0]])


Z = lambda t: np.zeros_like(t)  # noqa: E731


def scene(kind):
    """-> (tracks, human_path, v_ego0).  The human drives straight at 10 m/s in every scene."""
    h = straight(10.0)
    if kind == "steady":
        return tracks_of(agent(lambda t: 22.0 + 10 * t, Z)), h, 10.0
    if kind == "closing":
        return tracks_of(agent(lambda t: 32.0 + 5 * t, Z)), h, 10.0
    if kind == "braking":
        def x(t):
            ts = np.minimum(t, 10 / 3.0)
            return 30.0 + 10 * ts - 1.5 * ts ** 2 + 0 * t
        return tracks_of(agent(x, Z)), h, 10.0
    if kind == "stopped":
        return tracks_of(agent(lambda t: 32.0 + 0 * t, Z)), h, 10.0
    if kind == "cut_in":
        return tracks_of(agent(lambda t: 27.0 + 8 * t, lambda t: 3.5 - 1.75 * np.minimum(t, 2.0))), h, 10.0
    if kind == "oncoming_crossing":
        return tracks_of(agent(lambda t: 30.0 - 8 * t, lambda t: 3.5 - 1.75 * np.minimum(t, 2.0))), h, 10.0
    if kind == "leaving":
        return tracks_of(agent(lambda t: 27.0 + 10 * t, lambda t: 2.0 * np.minimum(t, 3.0))), h, 10.0
    if kind == "accel_away":
        return tracks_of(agent(lambda t: 27.0 + 8 * t + 1.0 * t ** 2, Z)), h, 10.0
    if kind == "free":
        return tracks_of(), h, 10.0
    raise KeyError(kind)


def plan_for(kind_plan):
    return {"same": straight(10.0), "slow": straight(3.0), "into": straight(10.0), "swerve": np.stack([[5.0 * (k + 1), 0.8 * (k + 1)] for k in range(8)])}[kind_plan]


EXPECT_SIT = {"steady": "a_steady", "braking": "b_braking", "stopped": "c_stopped_queue", "cut_in": "d_cut_in", "leaving": "e_leaving", "accel_away": "e_leaving"}


def controls(M) -> dict:
    """{control: bool}; each reads an ANALYTIC value.  `M` is the module or a mutated copy of it (famext test_famext.py:93-124)."""
    out = {}
    tr, h, v0 = scene("steady")
    r = M.dk_token(plan_for("same"), tr, v0)
    out["dk_steady_headway_20m"] = abs(r["headway_min_m"] - 20.0) < 1e-6
    out["dk_steady_time_gap_2s"] = abs(r["time_gap_min_s"] - 2.0) < 1e-6
    out["dk_steady_ttc_capped_30"] = abs(r["min_ttc_s"] - 30.0) < 1e-6 and not r["closing"]
    out["dk_steady_tg2_2s"] = abs(r["tg2_s"] - 2.0) < 1e-6
    tr, h, v0 = scene("closing")
    r = M.dk_token(plan_for("same"), tr, v0)
    out["dk_closing_headway_10m"] = abs(r["headway_min_m"] - 10.0) < 1e-6
    out["dk_closing_time_gap_1s"] = abs(r["time_gap_min_s"] - 1.0) < 1e-6
    out["dk_closing_ttc_2p5s"] = abs(r["min_ttc_s"] - 2.5) < 1e-6 and r["closing"]
    out["dk_closing_tg2_2s"] = abs(r["tg2_s"] - 2.0) < 1e-6
    r = M.dk_token(plan_for("same"), scene("free")[0], 10.0)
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


def test_dk_controls_read_the_instruments_known_values():
    bad = {k: v for k, v in controls(RF).items() if not v}
    assert not bad, bad


def test_dk_regression_plan_into_the_lead_goes_red():
    tr, _h, v0 = scene("stopped")
    safe, into = RF.dk_token(plan_for("slow"), tr, v0), RF.dk_token(plan_for("into"), tr, v0)
    assert safe["headway_min_m"] >= 10.0 and safe["min_ttc_s"] >= 3.0
    assert not (into["headway_min_m"] >= 10.0) and not (into["min_ttc_s"] >= 3.0)
    swerve = RF.dk_token(plan_for("swerve"), tr, v0)                              # a plan that leaves the lane loses its lead and is REPORTED, not credited
    assert (not swerve["lead_found"]) and np.isnan(swerve["headway_min_m"])


def test_grid9_is_exactly_what_the_instrument_cuts_from_the_51_samples():
    for kind in ("steady", "closing", "cut_in", "leaving"):
        tr, h, v0 = scene(kind)
        grid = RF._grid(tr)
        small = {"grid9": grid, "lens": tr["lens"]}
        assert np.array_equal(RF._grid(small), grid)
        a, b = RF.dk_token(plan_for("same"), tr, v0), RF.dk_token(plan_for("same"), small, v0)
        assert {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in a.items()} == {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in b.items()}
        c = RF.compact_tracks(tr)                                                  # what the probe dumps, float32: the same lead, the same label
        k = int(c["lead_n"])
        back = {"grid9": c["lead_grid"][:k].astype(np.float64), "lens": c["lead_len"][:k].astype(np.float64)}
        assert RF.situation(RF.select_lead(h, back), back)["cap5_situation"] == RF.situation(RF.select_lead(h, tr), tr)["cap5_situation"]


def _mutate(path: Path, marks_pred, controls_fn, name_prefix: str):
    src = path.read_text(encoding="utf-8").split("\n")
    marks = [(i, re.search(r"# EMIT (\w+)", ln).group(1)) for i, ln in enumerate(src) if "# EMIT " in ln and marks_pred(ln)]
    survived = []
    for i, name in marks:
        mutated = src[:]
        mutated[i] = re.match(r"\s*", src[i]).group(0) + "pass  # MUTATED: " + name
        spec = importlib.util.spec_from_loader(f"{name_prefix}_{i}", loader=None)
        mod = importlib.util.module_from_spec(spec)
        mod.__file__ = str(path)
        try:
            exec(compile("\n".join(mutated), str(path.with_name("mutated.py")), "exec"), mod.__dict__)
            red = not all(controls_fn(mod).values())
        except Exception:                                                          # the deleted value missing is the control going RED as well
            red = True
        if not red:
            survived.append(name)
    return marks, survived


def test_mutation_each_dk_emitting_line_is_load_bearing():
    marks, survived = _mutate(MODULE, lambda ln: ln.lstrip().startswith(("row[", "v =", "a =")), controls, "rf_mut")
    names = {n for _, n in marks}
    assert {"headway_min_m", "time_gap_min_s", "min_ttc_s", "tg2_s", "cap5_lead_present", "cap5_lead_speed_t0", "cap5_lead_min_accel", "cap5_cut_in",
            "cap5_leaving", "cap5_situation", "v", "a"} <= names, names
    assert not survived, f"mutations that no control noticed: {survived}"


# ------------------------------------------------------------------------------------------------------------- STRATEGIC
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
    cmd = np.array([(g * per_log + j) % 3 for g in range(n_logs) for j in range(per_log)])            # 0 LEFT 1 STRAIGHT 2 RIGHT
    logs = np.array([f"log{g:02d}" for g in range(n_logs) for _ in range(per_log)])
    rate = {0: 0.35, 1: 0.0, 2: -0.35}
    gt = np.stack([curve(rate[c]) for c in cmd])
    plan = np.stack([curve(-rate[c] if (against and c != 1) else rate[c]) for c in cmd])
    return cmd, logs, plan, gt


def strategic_controls(M) -> dict:
    cmd, logs, plan, gt = strategic_fixture()
    ok = M.strategic_columns(cmd, plan, gt, TEV)
    cmd2, _l2, plan2, gt2 = strategic_fixture(against=True)
    bad = M.strategic_columns(cmd2, plan2, gt2, TEV)
    turn = cmd != 1
    out = {"plan_is_the_future_adherence_1": bool(np.nanmean(ok["s_dec_adherent"]) == 1.0) and int(np.isfinite(ok["s_dec_adherent"]).sum()) == int(turn.sum()),
           "plan_is_the_future_error_0": bool(np.all(ok["s_goal_endpoint_error_m"] == 0.0) and np.all(ok["s_goal_lateral_offset_m"] == 0.0)),
           "plan_is_the_future_heading_0": bool(np.all(ok["s_goal_heading_err_rad"] == 0.0)),
           "plan_is_the_future_ratio_1": bool(np.nanmax(np.abs(ok["s_goal_route_progress_token_ratio"] - 1.0)) < 1e-12),
           "against_the_command_adherence_0": bool(np.nanmean(bad["s_dec_adherent"]) == 0.0),
           "against_the_command_error_large": bool(bad["s_goal_endpoint_error_m"][turn].min() > 3.0),
           "against_the_command_offset_wrong_side": bool(bad["s_goal_lateral_offset_m"][turn].max() < 0.0)}   # + = toward the commanded side
    return out


def test_strategic_columns_read_the_instruments_known_values():
    bad = {k: v for k, v in strategic_controls(RF).items() if not v}
    assert not bad, bad
    cmd, _logs, plan, gt = strategic_fixture()
    xy = RF.strategic_columns(cmd, plan[..., :2], gt[..., :2], TEV)                  # the stage-2 dump's plan has no heading: the heading column is NaN, the rest unchanged
    full = RF.strategic_columns(cmd, plan, gt, TEV)
    assert np.isnan(xy["s_goal_heading_err_rad"]).all()
    for k in ("s_dec_adherent", "s_goal_endpoint_error_m", "s_goal_lateral_offset_m", "s_goal_route_progress_token_ratio"):
        assert np.array_equal(xy[k], full[k], equal_nan=True), k


def test_mutation_each_strategic_emitting_line_is_load_bearing():
    marks, survived = _mutate(MODULE, lambda ln: ln.lstrip().startswith(("adherent =",)), strategic_controls, "rf_smut")
    assert [n for _, n in marks] == ["s_dec_adherent"]
    assert not survived, survived


def test_parse_command_is_strict():
    assert RF.parse_command([0, 1, 0, 0]) == 1 and RF.parse_command([1.0, 0, 0, 0]) == 0
    for bad in (None, [0, 0, 0, 0], [1, 1, 0, 0], [0.5, 0.5, 0, 0], [1, 0, 0], [np.nan, 0, 0, 1]):
        assert RF.parse_command(bad) == -1, bad


@pytest.mark.skipif(not (FIXTURES and Path(FIXTURES, "seam_s0.npz").is_file()), reason="R10RL_FAMILIES_FIXTURES does not hold the two banked A1X-C navtest seams (seam_s0.npz, seam_s1.npz)")
def test_reproduces_the_s3fam_banked_dryrun_record_on_its_own_inputs():
    """DRYRUN_RECORD.json part 2 (the SYNTHETIC reference built from the real seams, sha256 c70ffc42... / 601815bd...): the point deltas, the n and the n dropped must equal the record."""
    import hashlib
    sa, sb = Path(FIXTURES, "seam_s0.npz"), Path(FIXTURES, "seam_s1.npz")
    assert hashlib.sha256(sa.read_bytes()).hexdigest() == "c70ffc42a69ab8064e6095980a9f88fd2c3300940d01a2792fb39df18e7b0446"
    assert hashlib.sha256(sb.read_bytes()).hexdigest() == "601815bdd4a2a6bc00bde681012df0a37d34d70d31d412a6a36df31157f5b121"
    za, zb = np.load(sa, allow_pickle=False), np.load(sb, allow_pickle=False)
    ta, tb = [str(t) for t in za["token"]], [str(t) for t in zb["token"]]
    toks = sorted(set(ta) & set(tb))
    ia = {t: i for i, t in enumerate(ta)}
    ib = {t: i for i, t in enumerate(tb)}
    pa = np.asarray(za["poses"], np.float64)[[ia[t] for t in toks]]
    pb = np.asarray(zb["poses"], np.float64)[[ib[t] for t in toks]]
    human = pa
    import hashlib as hl
    logs = np.array([f"synlog{int(hl.sha1(t.encode()).hexdigest(), 16) % 300:03d}" for t in toks])        # dryrun.py:50
    cmd = RF.plan_classes(human, TEV)                                                                      # command := the labeller's class of the human path (dryrun.py:48-50)
    ca = RF.strategic_columns(cmd, pa, human, TEV)
    cb = RF.strategic_columns(cmd, pb, human, TEV)
    assert len(toks) == 12146 and len(set(logs.tolist())) == 300
    expect = {"s_dec_adherent": (-0.0196, 4501, 7645), "s_goal_endpoint_error_m": (0.4437, 12146, 0), "s_goal_heading_err_rad": (0.0201, 12146, 0),
              "s_goal_lateral_offset_m": (-0.0124, 12146, 0), "s_goal_route_progress_token_ratio": (0.0007, 11991, 155)}
    for m, (delta, n, dropped) in expect.items():
        a, b = ca[m], cb[m]
        keep = np.isfinite(a) & np.isfinite(b)
        assert int(keep.sum()) == n and int((~keep).sum()) == dropped, (m, int(keep.sum()), int((~keep).sum()))
        assert round(float((b[keep] - a[keep]).mean()), 4) == delta, (m, float((b[keep] - a[keep]).mean()))             # B - A, as the record's direction "R8_LEGAL_s1 - R8_LEGAL"


# ------------------------------------------------------------------------------------------------------------- the reader's cells on a synthetic dump
def make_dump(n_logs=12, per_log=6, plan_scale=1.0, against=False, with_inputs=True, seed=3):
    """one arm's dump columns for the reader (clusters = logs); tokens cycle the scene kinds and the commands."""
    kinds = ["steady", "closing", "braking", "stopped", "cut_in", "leaving", "accel_away", "free"]
    rng = np.random.default_rng(seed)
    n = n_logs * per_log
    cmd = np.array([i % 3 for i in range(n)])
    logs = np.array([f"log{i // per_log:02d}" for i in range(n)])
    rate = {0: 0.35, 1: 0.0, 2: -0.35}
    gt = np.stack([curve(rate[c]) for c in cmd])
    plan = np.stack([curve(-rate[c] if (against and c != 1) else rate[c]) for c in cmd])[..., :2] * plan_scale
    d = {"token": np.array([f"tok{i:03d}" for i in range(n)]), "log_name": logs, "pick": np.zeros(n, np.int64), "fan_terms": np.ones((n, 12, 5), np.float32) * 0.5,
         "feat_plan": plan.reshape(n, -1).astype(np.float32) + rng.normal(0, 0.0, (n, 16)).astype(np.float32),
         "plan_times_s": np.tile(np.arange(1, 9) * 0.5, (n, 1))}        # `curve` is on the 0.5 s grid; a real dump (no such column) is on the model's knots
    if with_inputs:
        grid, ln, ns, v0 = [], [], [], []
        for i in range(n):
            tr, _h, v = scene(kinds[i % len(kinds)])
            c = RF.compact_tracks(tr)
            grid.append(c["lead_grid"]), ln.append(c["lead_len"]), ns.append(c["lead_n"]), v0.append(v)
        d.update({"drive_cmd": cmd.astype(np.int8), "gt_future": gt.astype(np.float32), "gt_future_present": np.ones(n, bool), "ego_speed0": np.array(v0, np.float32),
                  "lead_grid": np.stack(grid), "lead_len": np.stack(ln), "lead_n": np.array(ns, np.int16), "lead_truncated": np.zeros(n, bool)})
    return d, logs


def _fam(base, rl, logs, n_boot=100):
    return RR.families(base, rl, list(logs), n_boot, TEV)


def test_reader_fills_strategic_and_distance_keeping_from_a_dump_that_carries_the_inputs():
    base, logs = make_dump(plan_scale=1.0)
    rl, _ = make_dump(plan_scale=1.0, against=True)
    f = _fam(base, rl, logs)
    s = f["STRATEGIC"]
    assert s["status"] == "PARTIAL" and s["paused"] is False and s["n_scored"] == len(logs) and s["n_logs"] == 12
    ad = s["metrics"]["s_dec_adherent_turn_active"]
    assert ad["status"] == "OK" and ad["base_mean"] == 1.0 and ad["rl_mean"] == 0.0 and ad["delta"] == -1.0 and ad["separated_worse"] is True and ad["n"] == s["n_turn_active"]
    er = s["metrics"]["s_goal_endpoint_error_m"]
    assert er["status"] == "OK" and er["base_mean_error"] == 0.0 and er["rl_mean_error"] > 0 and er["delta"] < 0 and er["separated_worse"] is True       # the RL arm's error is LARGER
    assert "separated_worse" not in s["descriptive"]["s_goal_lateral_offset_m"] and "separated" in s["descriptive"]["s_goal_lateral_offset_m"]
    assert s["s_goal_heading_err_rad"]["status"] == "UNAVAILABLE" and "heading" in s["s_goal_heading_err_rad"]["reason"]
    assert abs(s["human_ceiling"]["s_dec_turn_active_adherence"] - 1.0) < 1e-12
    dk = f["LONGITUDINAL"]["distance_keeping"] if "LONGITUDINAL" in f else None
    assert dk is not None and dk["status"] == "COMPUTED" and dk["n_scored"] == len(logs) and dk["n_cache_read"] == len(logs)
    allc = dk["slices"]["all_lead_tokens"]
    assert allc["n"] == dk["lead_counts"]["slice_has_lead"] > 0 and dk["lead_counts"]["n_no_lead_on_slice_rule"] == len(logs) - allc["n"]
    hw = allc["metrics"]["headway_min_m"]
    assert hw["status"] == "OK" and hw["delta"] == 0.0 and hw["human_mean"] is not None and 0 < hw["n_human"] <= allc["n"]      # identical picks in both arms: no difference


def test_reader_reads_a_slower_rl_pick_as_a_larger_gap_and_a_self_pair_as_exactly_zero():
    base, logs = make_dump(plan_scale=1.0)
    rl, _ = make_dump(plan_scale=0.6)
    dk = _fam(base, rl, logs)["LONGITUDINAL"]["distance_keeping"]
    hw = dk["slices"]["all_lead_tokens"]["metrics"]["headway_min_m"]
    assert hw["status"] == "OK" and hw["delta"] > 0 and hw["separated"] is True and hw["rl_mean"] > hw["base_mean"]          # the slower plan keeps the larger gap
    self_ = _fam(base, base, logs)
    for fam in (self_["STRATEGIC"]["metrics"].values(), self_["LONGITUDINAL"]["distance_keeping"]["slices"]["all_lead_tokens"]["metrics"].values()):
        for r in fam:
            if r.get("status") == "OK":
                assert r["delta"] == 0.0 and r["lo"] == 0.0 and r["hi"] == 0.0, r


def test_reader_says_unavailable_with_reason_and_n_when_the_dump_lacks_the_inputs():
    base, logs = make_dump(with_inputs=False)
    rl, _ = make_dump(with_inputs=False)
    f = _fam(base, rl, logs)
    for cell in (f["STRATEGIC"], f["LONGITUDINAL"]["distance_keeping"] if "LONGITUDINAL" in f else f["distance_keeping"]):
        assert cell["status"] == "UNAVAILABLE" and cell["n"] == len(logs) and "--family-inputs" in cell["reason"], cell
    # inputs present but the metric cache was never read (probe ran without it): distance keeping names exactly that, STRATEGIC is unaffected
    base2, _ = make_dump()
    rl2, _ = make_dump()
    for d in (base2, rl2):
        d["lead_n"] = np.full(len(logs), -1, np.int16)
    f2 = _fam(base2, rl2, logs)
    dk = f2["LONGITUDINAL"]["distance_keeping"]
    assert dk["status"] == "UNAVAILABLE" and "metric cache was not read" in dk["reason"] and dk["n"] == len(logs)
    assert f2["STRATEGIC"]["status"] == "PARTIAL"
    # a token property that differs between the arms' dumps is refused, not averaged
    base3, _ = make_dump()
    rl3, _ = make_dump()
    rl3["drive_cmd"] = (rl3["drive_cmd"] + 1) % 3
    assert "differs between the base and the RL dump" in _fam(base3, rl3, logs)["STRATEGIC"]["reason"]
    # no command on any token: the family is not scored, with n
    base4, _ = make_dump()
    rl4, _ = make_dump()
    for d in (base4, rl4):
        d["drive_cmd"] = np.full(len(logs), -1, np.int8)
    s4 = _fam(base4, rl4, logs)["STRATEGIC"]
    assert s4["status"] == "UNAVAILABLE" and s4["n_no_command"] == len(logs)


def test_a_separated_worse_strategic_row_reaches_the_reports_failing_rows():
    """the new scored rows use the reader's `metrics` convention, so `separated_worse_rows` lists them (PI: report every failing row)"""
    base, logs = make_dump()
    rl, _ = make_dump(against=True)
    cell = {"families": _fam(base, rl, logs), "paired": {}, "GS": {"G": {}, "S": {}}}
    res = {"sets": {"sample": {"seeds": {0: {"paired": {}, "GS": {"G": {"status": "X"}, "S": {"status": "X"}}, "families": cell["families"]}}}}}
    rows = RR.separated_worse_rows(res)
    assert {r["score"] for r in rows if r["aggregate"] == "STRATEGIC"} == {"s_dec_adherent_turn_active", "s_goal_endpoint_error_m"}


# ------------------------------------------------------------------------------------------------------------- the probe: family inputs and sel_idx
class DocSource(TF.FanSource):
    """FanSource with the navtest inputs `BridgeSource.doc` would hold, so the probe can read the command / logged future / ego speed."""

    def __init__(self, a):
        super().__init__(a)
        self.doc = {t: {"human_future_poses": [[5.0 * (k + 1), 0.0, 0.0] for k in range(8)],
                        "ego_statuses": [{"ego_velocity": [10.0, 0.0], "driving_command": [0, 1, 0, 0]}]} for t in self.tokens}
        self.doc["tok001"]["ego_statuses"][-1]["driving_command"] = [1, 0, 0, 0]
        self.doc["tok002"]["human_future_poses"] = None                                   # a token with no logged future


def make_source(a):
    return DocSource(a)


KINDS = ["steady", "closing", "braking", "stopped", "cut_in", "leaving", "accel_away", "free"]


def fake_scene_for(path):
    """stands in for `load_scene` (the real one needs a NAVSIM pickle): the scene kind follows the token folder name"""
    i = int(Path(path).parent.name[3:])
    tr, _h, _v = scene(KINDS[i % len(KINDS)])
    cen = tr["centers"]
    return {"ego": (0.0, 0.0, 0.0), "ids": tr["ids"], "lens": tr["lens"], "centers_global": cen}


def _argv(out, *extra, limit=3, arm="R8_LEGAL"):
    return ["--out", str(out), "--arm", arm, "--source-factory", "test_r10rl_families:make_source", "--label-backend", "synthetic", "--label-workers", "2",
            "--limit", str(limit), "--parity-n", "0", "--part-every", "2", *extra]


def test_family_inputs_without_full_fan_is_refused(tmp_path, capsys):
    mod = TP._load_probe()
    assert mod.main(_argv(tmp_path / "o", "--family-inputs")) == 15 and "full-fan" in capsys.readouterr().out


def test_family_inputs_off_leaves_the_full_fan_rows_unchanged_and_adds_only_sel_idx(tmp_path):
    mod = TP._load_probe()
    assert mod.main(_argv(tmp_path / "ff", "--full-fan")) == 0
    rows = TP._rows(tmp_path / "ff")
    assert "sel_idx" in rows and rows["sel_idx"].shape == (3, 20) and rows["sel_idx"].dtype == np.int64
    assert set(RF.FAMILY_COLS).isdisjoint(rows)
    off = TP._rows(_run(mod, tmp_path / "off", ()))                                       # stage-0 mode: no sel_idx either
    assert "sel_idx" not in off


def _run(mod, out, extra):
    assert mod.main(_argv(out, *extra)) == 0
    return out


def test_probe_writes_the_family_inputs_and_they_match_the_instrument_input_by_input(tmp_path, monkeypatch):
    monkeypatch.setattr(RF, "load_scene", fake_scene_for)
    mod = TP._load_probe()
    cache = TF._cache(tmp_path / "mc", 16)
    out = _run(mod, tmp_path / "fi", ("--full-fan", "--chains", "off", "--family-inputs", "--metric-cache", cache))
    rows = TP._rows(out)
    n = len(rows["token"])
    assert set(RF.FAMILY_COLS) <= set(rows) and n == 3
    assert rows["drive_cmd"].tolist() == [1, 0, 1]                                              # [0,1,0,0] STRAIGHT, [1,0,0,0] LEFT, STRAIGHT
    assert rows["gt_future_present"].tolist() == [True, True, False] and np.isnan(rows["gt_future"][2]).all()
    assert np.allclose(rows["gt_future"][0], [[5.0 * (k + 1), 0.0, 0.0] for k in range(8)]) and np.allclose(rows["ego_speed0"], 10.0)
    for i in range(n):
        tr, _h, _v = scene(KINDS[i % len(KINDS)])
        want = RF.compact_tracks(tr)
        assert int(rows["lead_n"][i]) == int(want["lead_n"]) and np.array_equal(rows["lead_grid"][i], want["lead_grid"], equal_nan=True)
        assert np.array_equal(rows["lead_len"][i], want["lead_len"], equal_nan=True)
    meta = __import__("json").loads((out / "meta_R8_LEGAL.json").read_text(encoding="utf-8"))
    assert meta["family_inputs"] is True and meta["full_fan"] is True
    # a resume with the inputs switched off is refused: parts of two modes never mix
    assert mod.main(_argv(out, "--full-fan", "--chains", "off", "--metric-cache", cache, limit=4)) == 13


def test_a_token_without_a_cache_is_dumped_as_not_read_never_as_no_lead(tmp_path):
    mod = TP._load_probe()
    out = _run(mod, tmp_path / "nc", ("--full-fan", "--chains", "off", "--family-inputs"))       # no --metric-cache: the synthetic labeller gives no path
    rows = TP._rows(out)
    assert (rows["lead_n"] == -1).all() and np.isnan(rows["lead_grid"]).all()
    base = {k: v for k, v in rows.items()}
    f = RR.families(base, base, [str(c) for c in rows["log_name"]], 50, TEV)
    assert f["LONGITUDINAL"]["distance_keeping"]["status"] == "UNAVAILABLE" and "metric cache was not read" in f["LONGITUDINAL"]["distance_keeping"]["reason"]


def _two_arm_rows(mod, tmp, extra=()):
    cache = TF._cache(tmp / "mc", 16)
    res = {}
    for arm_name, arm_off in (("base", 0), ("rl", 1)):
        TF.CFG["arm_off"], TF.CFG["seed_off"] = arm_off, 0
        out = tmp / f"two_{arm_name}"
        assert mod.main(_argv(out, "--full-fan", "--chains", "off", "--metric-cache", cache, "--part-every", "4", *extra, limit=16, arm=f"ARM_{arm_name.upper()}")) == 0
        res[arm_name] = TP._rows(out)
    TF.CFG["arm_off"] = TF.CFG["seed_off"] = 0
    return res


def _overlap_is_read(mod, tmp):
    import r10rl_inrun_probe as IP
    rows = _two_arm_rows(mod, tmp)
    ov = IP.selection_overlap(rows["base"].get("sel_idx"), rows["rl"].get("sel_idx"))
    return rows, ov


def test_sel_idx_round_trips_into_selection_overlap(tmp_path):
    import r10rl_inrun_probe as IP
    rows, ov = _overlap_is_read(TP._load_probe(), tmp_path)
    assert rows["base"]["sel_idx"].shape == (16, 20) and rows["rl"]["sel_idx"].shape == (16, 20)
    assert ov is not None and 0.0 < ov <= 1.0
    want = float(np.mean([len(set(b.tolist()) & set(r.tolist())) / 20 for b, r in zip(rows["base"]["sel_idx"], rows["rl"]["sel_idx"])]))
    assert ov == want
    # the selected set of an arm is a set of distinct fan indices that contains the arm's own pick when the pick is among its top 16 (it is, by construction)
    assert all(len(set(r.tolist())) == 20 for r in rows["base"]["sel_idx"])
    assert (IP.selection_overlap(rows["base"]["sel_idx"], rows["base"]["sel_idx"]) == 1.0)
    # the in-run read of the same two dumps carries the overlap (was None on every real dump: the column did not exist)
    got = IP.read_probe(rows["base"], rows["rl"], expect_k=None, n_boot=50, taniteval_dir=TEV)
    assert got["selection_overlap"] == ov


def test_mutation_without_the_sel_idx_line_the_overlap_reads_none(tmp_path):
    old = "        row[\"sel_idx\"] = cand.astype(np.int64)"
    txt = (SCRIPTS / "r10rl_probe.py").read_text(encoding="utf-8")
    assert txt.count(old) == 1
    mutated = txt.replace(old, "        pass  # MUTATED: the sel_idx line is gone\n        _ = cand.astype(np.int64)")
    rows, ov = _overlap_is_read(TP._load_probe(mutated), tmp_path)
    assert "sel_idx" not in rows["base"] and ov is None                                         # the overlap check goes RED: it reads None again


def test_probe_to_reader_end_to_end_fills_both_cells(tmp_path, monkeypatch):
    monkeypatch.setattr(RF, "load_scene", fake_scene_for)
    mod = TP._load_probe()
    cache = TF._cache(tmp_path / "mc", 16)
    dumps = {}
    for arm_name, arm_off in (("base", 0), ("rl", 1)):
        for seed in (0, 1):
            TF.CFG["arm_off"], TF.CFG["seed_off"] = arm_off, seed
            out = tmp_path / f"e2e_{arm_name}_s{seed}"
            assert mod.main(_argv(out, "--full-fan", "--chains", "off", "--family-inputs", "--metric-cache", cache, "--part-every", "4", limit=16, arm=f"ARM_{arm_name.upper()}")) == 0
            for st in ("sample", "hold"):
                dumps[(st, arm_name, seed)] = TP._rows(out)
    TF.CFG["arm_off"] = TF.CFG["seed_off"] = 0
    res = RR.read_all(dumps, None, None, n_boot=60, taniteval_dir=TEV)
    assert res["inputs"]["defects"] == [] and res["inputs"]["missing"] == []      # the reader controls on this near-degenerate fake fan are not what is under test
    for st in ("sample", "hold"):
        for seed, cell in res["sets"][st]["seeds"].items():
            fam = cell["families"]
            assert fam["STRATEGIC"]["status"] in ("PARTIAL", "COMPUTED") and fam["STRATEGIC"]["n_scored"] >= 1, (st, seed, fam["STRATEGIC"])
            dk = fam["LONGITUDINAL"]["distance_keeping"] if "LONGITUDINAL" in fam else fam.get("distance_keeping")
            assert dk is not None and dk["status"] == "COMPUTED" and dk["n_cache_read"] == 16, (st, seed, dk)


# ------------------------------------------------------------------------------------------------ the plan's time grid (D-R10RL-PLANGRID-1, MM 2026-12-23)
def test_the_knot_times_are_the_models():
    from tanitad.rl import ddv2_refcv10 as V
    assert tuple(RF.KNOT_T) == tuple(V.KNOT_T) and RF.HALF_T == (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)


def test_the_spline_operator_reproduces_every_cubic_and_the_shared_knots():
    W = RF.spline_operator()
    kt, ht = np.array(RF.KNOT_T), np.array(RF.HALF_T)
    for c in ((3.0, 0.0, 0.0), (5.0, -0.7, 0.0), (8.0, 0.4, -0.05)):             # a not-a-knot cubic spline is exact on cubics through the origin
        poly = lambda s: c[0] * s + c[1] * s ** 2 + c[2] * s ** 3                # noqa: E731
        assert np.abs(W @ poly(kt) - poly(ht)).max() < 1e-10
    y = np.random.default_rng(0).normal(size=8)
    out = W @ y
    assert np.allclose(out[[0, 1, 2, 3, 5, 7]], y[[0, 1, 2, 3, 4, 5]], atol=1e-12)      # 0.5 1 1.5 2 3 4 s are knots: reproduced; 2.5 and 3.5 s are interpolated


def test_the_spline_operator_equals_the_bridges_scipy_spline():
    ip = pytest.importorskip("scipy.interpolate")
    p = np.random.default_rng(1).normal(size=(8, 2)).cumsum(0)
    ref = ip.CubicSpline(np.concatenate([[0.0], RF.KNOT_T]), np.vstack([[0.0, 0.0], p]), axis=0, bc_type="not-a-knot")(np.array(RF.HALF_T))
    assert np.abs(RF.spline_operator() @ p - ref).max() < 1e-10


def test_half_second_plans_converts_once_keeps_a_marked_grid_and_refuses_an_unknown_one():
    p = np.stack([np.array(RF.KNOT_T) * 10.0, np.zeros(8)], -1).reshape(1, 16).astype(np.float32)
    a = RF.half_second_plans({"feat_plan": p})
    assert np.allclose(a["feat_plan"].reshape(8, 2)[:, 0], np.array(RF.HALF_T) * 10.0, atol=1e-5) and np.allclose(a["plan_times_s"], [RF.HALF_T])
    assert RF.half_second_plans(a) is a                                         # idempotent: a second call changes nothing
    marked = {"feat_plan": p, "plan_times_s": np.array([RF.HALF_T])}
    assert RF.half_second_plans(marked)["feat_plan"] is p
    with pytest.raises(RF.PlanFormatError):
        RF.half_second_plans({"feat_plan": p, "plan_times_s": np.arange(1.0, 9.0)[None]})
    assert RF.half_second_plans({"token": np.array(["a"])}) == {"token": np.array(["a"])}
