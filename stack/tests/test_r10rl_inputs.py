"""R10-RL stage 0 inputs: the human plan, the pool token list, the v2ep frame source, control 10, and their reach into the probe and the reader.

CPU only.  Real-data tests run when the dev box holds the L7-NS-2 inputs (they skip otherwise).  Every `test_mut_*` plants one defect into the
PRODUCTION function (its source re-compiled with one edit) and requires the matching check to go RED.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import inspect
import json
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

SCR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCR))


def _load(name, alias=None):
    spec = importlib.util.spec_from_file_location(alias or name, SCR / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[alias or name] = m
    spec.loader.exec_module(m)
    return m


RI = _load("r10rl_inputs")
RD = _load("r10rl_probe_read")
HD = _load("r10rl_hold")
RB = _load("refb_labels")
from tanitad.rl import ddv2_refcv10 as VT  # noqa: E402
H, W = 416, 1024
REAL = Path("C:/Users/Admin/l7ns2_work")
LOGS = REAL / "openscene" / "navsim_logs" / "trainval"
VENDOR = Path(__file__).resolve().parents[2] / "FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-02-nt-a1-navtest-read/l7ns2/vendor_r8ns_navtrain"


def mutate(monkeypatch, name, old, new):
    """Re-compile production function `name` with ONE source edit and install it."""
    src = inspect.getsource(getattr(RI, name))
    assert old in src, f"mutation anchor {old!r} not in {name}"
    ns = dict(RI.__dict__)
    exec(compile(src.replace(old, new, 1), RI.__file__ if hasattr(RI, "__file__") else "r10rl_inputs", "exec"), ns)
    monkeypatch.setattr(RI, name, ns[name])


# ------------------------------------------------------------------------------------------------ a synthetic log with a closed form
def arc_pose(t, g0=(1234.5, -987.0, 0.7), v0=6.0, a=0.4, kappa=0.03):
    """Global (x, y, yaw) at time t of a constant-curvature arc with constant acceleration, started at pose g0, and its ego-frame closed form."""
    s = v0 * t + 0.5 * a * t * t
    th = g0[2] + kappa * s
    x = g0[0] + (math.sin(th) - math.sin(g0[2])) / kappa
    y = g0[1] - (math.cos(th) - math.cos(g0[2])) / kappa
    lx, ly = math.sin(kappa * s) / kappa, (1 - math.cos(kappa * s)) / kappa
    return (x, y, th), (lx, ly)


def quat(yaw):
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])      # (w, x, y, z)


def make_frames(n=40, t_first=-1.5, gap_at=None):
    frames, t = [], t_first
    for i in range(n):
        (x, y, th), _ = arc_pose(t)
        ts = int(round((t + 100.0) * 1e6)) + (500000 if (gap_at is not None and i >= gap_at) else 0)
        frames.append({"token": f"f{i:03d}", "timestamp": ts, "ego2global_translation": np.array([x, y, 0.0]), "ego2global_rotation": quat(th)})
        t += 0.5
    return frames


POS = 3                                                   # the token's frame: t = 0


def closed_form_knots():
    return np.array([arc_pose(tk)[1] for tk in RI.KNOT_T])


def trainer_target(frames=None):
    """The trainer's OWN target on a 10 Hz episode in the world frame: `refb_labels.waypoint_targets(pose_last, future_poses_ext, horizons)`, NOW = raw row 9."""
    rows = []
    for r in range(70):
        (x, y, th), _ = arc_pose((r - 9) * 0.1)
        rows.append([x, y, th, 0.0])
    p = torch.tensor(rows, dtype=torch.float64)
    return RB.waypoint_targets(p[9][None], p[10:70][None], (5, 10, 15, 20, 30, 40, 50, 60))[0].numpy()


def check_frame(frames=None, tol=1e-6):
    """The log knots equal the closed form AND the trainer's own target (frame, reference point, knot times)."""
    frames = make_frames() if frames is None else frames
    knots, valid = RI.human_knots_from_frames(frames, POS)
    assert valid.all()
    np.testing.assert_allclose(knots, closed_form_knots(), atol=tol)
    np.testing.assert_allclose(knots, trainer_target(), atol=tol)


def test_knots_equal_the_closed_form_and_the_trainer_target():
    check_frame()
    knots, _ = RI.human_knots_from_frames(make_frames(), POS)
    assert knots[0, 0] > 0 and abs(knots[0, 1]) < 0.5 and knots[-1, 1] > 0        # x forward, a left-hand arc has y > 0
    assert RI.KNOT_T == (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0) and len(RI.KNOT_K) == 8


def test_trainer_target_itself_is_the_ego_frame_closed_form():
    np.testing.assert_allclose(trainer_target(), closed_form_knots(), atol=1e-6)


def test_gap_ends_the_usable_future_and_the_tail_is_filled_at_constant_velocity():
    frames = make_frames(gap_at=POS + 9)                  # a 1.0 s gap before step 9: steps 1..8 usable -> knots 0.5..4 s real, 5 and 6 s not
    knots, valid = RI.human_knots_from_frames(frames, POS)
    assert valid.tolist() == [True] * 6 + [False, False]
    f = RI.fill_tail(knots, valid)
    v = (knots[5] - knots[4]) / 1.0
    np.testing.assert_allclose(f[6], knots[5] + v * 1.0)
    np.testing.assert_allclose(f[7], knots[5] + v * 2.0)
    np.testing.assert_array_equal(f[:6], knots[:6])
    with pytest.raises(SystemExit):
        RI.fill_tail(np.full((8, 2), np.nan), np.array([True, False] + [False] * 6))


def _recs_for(frames, shift=0.0):
    k, _ = RI.human_knots_from_frames(frames, POS)
    hp = np.zeros((8, 3))
    # the devkit's eight poses at 0.5 .. 4 s: only the six that are knots are compared (the other two are 2.5 s and 3.5 s)
    hp[list(RI.DEVKIT_IDX), :2] = k[:6] + shift
    return {"tk": {"log_name": "L", "frame_tokens": ["a", "b", "c", frames[POS]["token"]], "human_future_poses": hp.tolist()}}


def test_build_human_crosschecks_the_devkit_on_every_token():
    frames = make_frames()
    out, rep = RI.build_human(["tk"], _recs_for(frames), lambda ln: frames)
    assert np.asarray(out["tk"]).shape == (8, 2) and rep["n_tokens_with_filled_tail"] == 0 and rep["max_dev_vs_devkit_m_at_six_knots"] < 1e-9
    assert rep["n_real_knot"]["6.0"] == 1
    with pytest.raises(SystemExit, match="devkit_xcheck"):
        RI.build_human(["tk"], _recs_for(frames, shift=0.01), lambda ln: frames)


def test_a_log_gap_inside_four_seconds_uses_the_devkits_human_pose_and_is_counted():
    frames = make_frames(gap_at=POS + 3)                  # a 1 s gap before step 3: the devkit (index based) still has poses
    good = make_frames()
    recs = _recs_for(good)                                # the devkit's poses are the gap-free closed form
    out, rep = RI.build_human(["tk"], recs, lambda ln: frames)
    assert rep["n_tokens_gap_before_4s_devkit_knots_used"] == 1 and rep["n_tokens_with_filled_tail"] == 1
    hp = np.asarray(recs["tk"]["human_future_poses"])
    np.testing.assert_allclose(np.asarray(out["tk"])[:6], hp[list(RI.DEVKIT_IDX), :2])


# ------------------------------------------------------------------------------------------------ mutations of the human plan (each must go red)
def test_mut_no_rotation(monkeypatch):
    mutate(monkeypatch, "rel_xy", "return c * dx + s * dy, -s * dx + c * dy", "return dx, dy")
    with pytest.raises(AssertionError):
        check_frame()


def test_mut_left_right_flipped(monkeypatch):
    mutate(monkeypatch, "rel_xy", "-s * dx + c * dy", "s * dx + c * dy")
    with pytest.raises(AssertionError):
        check_frame()


def test_mut_quaternion_order(monkeypatch):
    mutate(monkeypatch, "quat_yaw", "w, x, y, z = (float(v) for v in q)", "x, y, z, w = (float(v) for v in q)")
    with pytest.raises(AssertionError):
        check_frame()


def test_mut_half_second_shift(monkeypatch):
    mutate(monkeypatch, "human_knots_from_frames", "frame_pose(frames[pos + k])", "frame_pose(frames[pos + k + 1])")
    with pytest.raises(AssertionError):
        check_frame()


def test_mut_reference_point_one_step_late(monkeypatch):
    mutate(monkeypatch, "human_knots_from_frames", "p0 = frame_pose(frames[pos])", "p0 = frame_pose(frames[pos + 1])")
    with pytest.raises(AssertionError):
        check_frame()


def test_mut_uniform_knot_times(monkeypatch):
    monkeypatch.setattr(RI, "KNOT_K", (1, 2, 3, 4, 5, 6, 7, 8))
    with pytest.raises(AssertionError):
        check_frame()


def test_mut_devkit_crosscheck_removed_lets_a_shifted_plan_through(monkeypatch):
    frames = make_frames()
    with pytest.raises(SystemExit):
        RI.build_human(["tk"], _recs_for(frames, shift=0.05), lambda ln: frames)
    monkeypatch.setattr(RI, "crosscheck_devkit", lambda *a, **k: 0.0)
    out, _ = RI.build_human(["tk"], _recs_for(frames, shift=0.05), lambda ln: frames)           # the mutant accepts it: the real check is what refuses
    assert out["tk"]


def test_mut_gap_rule_removed(monkeypatch):
    mutate(monkeypatch, "human_knots_from_frames", "if abs(dt - 0.5) > GAP_S:", "if False:")
    _, valid = RI.human_knots_from_frames(make_frames(gap_at=POS + 9), POS)
    assert valid.all()                                     # the mutant trusts a 1 s gap as 0.5 s ...
    monkeypatch.undo()
    _, valid = RI.human_knots_from_frames(make_frames(gap_at=POS + 9), POS)
    assert not valid.all()                                 # ... the real rule does not


def test_mut_tail_fill_not_constant_velocity(monkeypatch):
    frames = make_frames(gap_at=POS + 9)
    knots, valid = RI.human_knots_from_frames(frames, POS)
    good = RI.fill_tail(knots, valid)
    mutate(monkeypatch, "fill_tail", "knots[n - 1] + v *", "v *")
    assert not np.allclose(RI.fill_tail(knots, valid)[6:], good[6:])


def test_quaternion_yaw_is_the_devkits_form_not_the_textbook_one():
    """With a tilted body (roll, pitch) the textbook `+ xy` form and the devkit's `- xy` form differ; the devkit's is what scores."""
    r, p, y = 0.02, -0.03, 1.1                           # roll, pitch, yaw (rad)
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)
    q = (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)    # (w, x, y, z), ZYX
    w, x, yy, z = q
    devkit = math.atan2(2 * (w * z - x * yy), 1 - 2 * (yy * yy + z * z))
    textbook = math.atan2(2 * (w * z + x * yy), 1 - 2 * (yy * yy + z * z))
    assert RI.quat_yaw(q) == pytest.approx(devkit, abs=1e-15) and abs(devkit - textbook) > 1e-4
    try:
        from pyquaternion import Quaternion
    except ImportError:
        return
    assert RI.quat_yaw(q) == pytest.approx(Quaternion(*q).yaw_pitch_roll[0], abs=1e-12)


def test_mut_textbook_yaw_formula(monkeypatch):
    w, x, y, z = (0.9, 0.01, 0.02, 0.4)
    good = RI.quat_yaw((w, x, y, z))
    mutate(monkeypatch, "quat_yaw", "2.0 * (w * z - x * y)", "2.0 * (w * z + x * y)")
    assert abs(RI.quat_yaw((w, x, y, z)) - good) > 1e-4


# ------------------------------------------------------------------------------------------------ real data: the devkit's own human poses
def _real_ready():
    return (REAL / "inputs/bank_inputs.json.gz").is_file() and LOGS.is_dir() and (VENDOR / "navtrain_common.py").is_file()


@pytest.mark.skipif(not _real_ready(), reason="L7-NS-2 real inputs / log pickles not on this box")
def test_real_log_knots_equal_the_devkit_human_poses_and_a_shift_is_caught(monkeypatch):
    doc = json.load(gzip.open(REAL / "inputs/bank_inputs.json.gz", "rt", encoding="utf-8"))["tokens"]
    have = {p.stem for p in LOGS.glob("*.pkl")}
    toks = sorted(t for t, r in doc.items() if r["log_name"] in have)[:60]
    if len(toks) < 10:
        pytest.skip("no bank token in the available log pickles")
    load = lambda ln: RI.load_pickle(str(VENDOR), str(LOGS / f"{ln}.pkl"))      # noqa: E731
    out, rep = RI.build_human(toks, doc, load)
    assert rep["max_dev_vs_devkit_m_at_six_knots"] < RI.XCHECK_M and len(out) == len(toks)
    assert all(np.asarray(v).shape == (8, 2) and np.isfinite(v).all() for v in out.values())
    assert rep["n_real_knot"]["6.0"] >= 0.9 * len(toks)
    mutate(monkeypatch, "human_knots_from_frames", "frame_pose(frames[pos + k])", "frame_pose(frames[pos + k + 1])")
    with pytest.raises(SystemExit, match="devkit_xcheck"):
        RI.build_human(toks, doc, load)


# ------------------------------------------------------------------------------------------------ the pool
def fake_manifest(n_logs=40, per_log=30):
    rows = {}
    for li in range(n_logs):
        for k in range(per_log):
            t = hashlib.sha256(f"{li}-{k}".encode()).hexdigest()[:16]
            rows[t] = {"token": t, "log_name": f"log{li:03d}", "T_raw": 70, "n_future_ticks": 60, "rig_key": "r0", "mean_px": 80.0, "t0_frame_sha16": "0" * 16}
    return rows


def test_pool_order_prefixes_exclusions_and_no_cache_reported():
    man = fake_manifest()
    toks = sorted(man)
    no_cache = set(toks[:25])
    cache = {t: man[t]["log_name"] for t in toks if t not in no_cache}
    sample_logs, hold = {"log000", "log001"}, {"log002", "log003", "log004"}
    lists, rep = RI.pool_select(man, cache, sample_logs, hold, (100, 300, 600))
    elig = [t for t in lists[600]]
    assert len(elig) == 600 and lists[100] == lists[300][:100] and lists[300] == lists[600][:300]
    assert not any(man[t]["log_name"] in sample_logs | hold for t in elig)
    assert not any(t in no_cache for t in elig) and rep["n_no_metric_cache"] == 25
    assert rep["n_in_sample_logs"] == 60 and rep["n_in_hold_logs"] == 90
    allel = [t for t in toks if t in cache and man[t]["log_name"] not in sample_logs | hold]
    assert rep["n_eligible"] == len(allel)
    # the READER's own order over the same rows gives the same prefix (r10rl_probe_read.pool_order)
    rows = {"token": np.array(allel)}
    assert [allel[i] for i in RD.pool_order(rows)[:300]] == lists[300]
    # a short pool says so
    _, rep2 = RI.pool_select(man, cache, sample_logs, hold, (100, 5000))
    assert rep2["short"] == [5000]


def test_a_cache_dir_under_another_log_is_not_eligible():
    man = fake_manifest(3, 10)
    t0 = sorted(man)[0]
    cache = {t: man[t]["log_name"] for t in man}
    cache[t0] = "other_log"
    lists, rep = RI.pool_select(man, cache, set(), set(), (30,))
    assert t0 not in lists[30] and rep["n_cache_log_disagrees"] == 1


def test_mut_order_by_token(monkeypatch):
    man = fake_manifest()
    cache = {t: r["log_name"] for t, r in man.items()}
    good, _ = RI.pool_select(man, cache, set(), set(), (200,))
    monkeypatch.setattr(RI, "order_key", lambda t: t)
    bad, _ = RI.pool_select(man, cache, set(), set(), (200,))
    rows = {"token": np.array(sorted(man))}
    reader = [sorted(man)[i] for i in RD.pool_order(rows)[:200]]
    assert good[200] == reader and bad[200] != reader


@pytest.mark.parametrize("which", ["hold", "sample"])
def test_mut_exclusion_removed(monkeypatch, which):
    man = fake_manifest()
    cache = {t: r["log_name"] for t, r in man.items()}
    sample_logs, hold = {"log000", "log001"}, {"log002", "log003"}
    new = "set(sample_logs)" if which == "hold" else "set(hold_logs)"
    mutate(monkeypatch, "excluded_logs", "return set(sample_logs) | set(hold_logs)", f"return {new}")
    lists, _ = RI.pool_select(man, cache, sample_logs, hold, (1200,))
    bad = {man[t]["log_name"] for t in lists[1200]} & (hold if which == "hold" else sample_logs)
    assert bad                                            # the mutant leaks the logs ... the real function (previous test) does not


def test_mut_cacheless_token_silently_included(monkeypatch):
    man = fake_manifest(3, 10)
    cache = {t: r["log_name"] for t, r in man.items() if t != sorted(man)[0]}
    lists, _ = RI.pool_select(man, cache, set(), set(), (30,))
    assert len(lists[30]) == 29
    mutate(monkeypatch, "pool_select", "if t in cache and cache[t] == manifest[t][\"log_name\"] and manifest[t][\"log_name\"] not in bad]", "if manifest[t][\"log_name\"] not in bad]")
    lists2, _ = RI.pool_select(man, cache, set(), set(), (30,))
    assert len(lists2[30]) == 30


def test_mut_cache_log_disagreement_ignored(monkeypatch):
    man = fake_manifest(3, 10)
    cache = {t: r["log_name"] for t, r in man.items()}
    cache[sorted(man)[0]] = "other"
    mutate(monkeypatch, "pool_select", "t in cache and cache[t] == manifest[t][\"log_name\"] and", "t in cache and")
    lists, _ = RI.pool_select(man, cache, set(), set(), (30,))
    assert len(lists[30]) == 30                           # the mutant admits the mismatched token; the real one gives 29 (previous test)


def test_pool_logs_exclude_sample_logs_and_logs_without_any_cached_token():
    man = fake_manifest(5, 4)
    cache = {t: r["log_name"] for t, r in man.items() if r["log_name"] != "log004"}
    logs = RI.pool_logs(man, cache, {"log000"})
    assert logs == ["log001", "log002", "log003"]


@pytest.mark.skipif(not (REAL / "thor_meta/MANIFEST_A1.jsonl").is_file(), reason="real manifest not on this box")
def test_real_manifest_gives_nested_20000_in_the_readers_order():
    man = RI.read_manifest(str(REAL / "thor_meta/MANIFEST_A1.jsonl"))
    assert len(man) == 99400 and len({r["log_name"] for r in man.values()}) == 1154
    cache = {t: r["log_name"] for t, r in man.items() if int(t[:2], 16) % 97 != 0}     # ~1 % without a cache
    sample_logs = set(sorted({r["log_name"] for r in man.values()})[:3])
    pl = RI.pool_logs(man, cache, sample_logs)
    hold = set(HD.draw_hold(pl, 100))
    lists, rep = RI.pool_select(man, cache, sample_logs, hold)
    assert [len(lists[n]) for n in RI.SIZES] == list(RI.SIZES)
    assert lists[5000] == lists[20000][:5000] and lists[10000] == lists[20000][:10000]
    assert not ({man[t]["log_name"] for t in lists[20000]} & (hold | sample_logs)) and rep["n_no_metric_cache"] > 0
    allel = sorted(t for t in man if t in cache and man[t]["log_name"] not in hold | sample_logs)
    rows = {"token": np.array(allel)}
    assert [allel[i] for i in RD.pool_order(rows)[:20000]] == lists[20000]


# ------------------------------------------------------------------------------------------------ the CLI and the probe's / reader's own loaders
def test_cli_pool_two_steps_then_the_probe_and_reader_loaders(tmp_path):
    man = fake_manifest(12, 20)
    name = {f"log{i:03d}": f"2021.05.12.0{i // 2}.00.00_veh-3_{i:05d}_{i + 1:05d}" for i in range(12)}      # real form: 6 drives of 2 logs
    man = {t: {**v, "log_name": name[v["log_name"]]} for t, v in man.items()}
    mpath = tmp_path / "MANIFEST.jsonl"
    mpath.write_text("\n".join(json.dumps(r) for r in man.values()) + "\n", encoding="utf-8")
    root = tmp_path / "cache"
    cached = sorted(man)[7:]                               # the first 7 have no metric cache
    for t in cached:
        d = root / man[t]["log_name"] / "scen" / t
        d.mkdir(parents=True)
        (d / "metric_cache.pkl").write_bytes(b"x")
    sample = {"tokens": ["s1"], "token_log": {"s1": name["log000"]}}
    spath = tmp_path / "SAMPLE.json"
    spath.write_text(json.dumps(sample), encoding="utf-8")
    out = tmp_path / "pool"
    base = ["pool", "--manifest", str(mpath), "--metric-cache", str(root), "--cache-index", str(tmp_path / "ci.json"), "--sample-tokens", str(spath), "--out-dir", str(out)]
    assert RI.main(base) == 0
    logs = (out / "POOL_LOGS.txt").read_text(encoding="utf-8").split()
    assert name["log000"] not in logs and len(logs) == 11
    with pytest.raises(SystemExit):
        RI.main(base)                                      # never overwrites
    assert HD.main(["--pool-logs", str(out / "POOL_LOGS.txt"), "--out-dir", str(tmp_path / "hold"), "--n", "3"]) == 0
    hold_path = tmp_path / "hold" / "RL_HOLD_LOGS.txt"
    held = hold_path.read_text(encoding="utf-8").split()
    n_hold = len(held)
    assert n_hold in (3, 4)                                # whole drives: 2 + 2, or 2 + the one whose other log is the sample
    assert RI.main(base + ["--hold-file", str(hold_path), "--expect-hold", str(n_hold), "--sizes", "20,60,120"]) == 0
    rep = json.loads((out / "POOL_REPORT.json").read_text(encoding="utf-8"))
    assert rep["n_no_metric_cache"] == 7 and rep["n_in_sample_logs"] == 20 and rep["sizes"] == {"20": 20, "60": 60, "120": 120}
    # reader's own hold loader (count + sha sidecar), the probe's own cache index and ask_tokens
    hold = RD.read_hold(str(hold_path), n_hold)
    probe = _load_probe()
    t120 = json.loads((out / "POOL_TOKENS_120.json").read_text(encoding="utf-8"))
    t20 = json.loads((out / "POOL_TOKENS_20.json").read_text(encoding="utf-8"))
    assert t120["tokens"][:20] == t20["tokens"] and t120["count"] == 120
    idx = probe.index_metric_cache(str(root), set(t120["tokens"]))
    assert set(idx) == set(t120["tokens"]) and not ({lg for lg, _ in idx.values()} & (hold | {name["log000"]}))
    assert not {HD.drive_of(lg) for lg, _ in idx.values()} & {HD.drive_of(x) for x in hold}      # no drive on both sides
    assert probe.ask_tokens({t: 1 for t in man}, set(t120["tokens"])) == sorted(t120["tokens"])
    ci = json.loads((tmp_path / "ci.json").read_text(encoding="utf-8"))
    assert len(ci) == len(cached)
    with pytest.raises(SystemExit):                        # a hold list of the wrong size is refused
        RI.main(base[:-2] + ["--out-dir", str(tmp_path / "p2"), "--hold-file", str(hold_path), "--expect-hold", "100"])


def test_subset_inputs_keeps_records_bit_equal_and_refuses_unknown_tokens(tmp_path, monkeypatch):
    doc = {"split": "navtrain", "n_tokens": 3, "tokens_per_log": {"a": 3}, "fingerprint_collisions": {}, "tokens": {"t1": {"log_name": "a", "x": [1.0, 2.0]},
           "t2": {"log_name": "a", "x": [3.0]}, "t3": {"log_name": "a"}}}
    out = RI.subset_inputs(doc, ["t3", "t1"])
    assert sorted(out["tokens"]) == ["t1", "t3"] and out["tokens"]["t1"] == doc["tokens"]["t1"] and out["n_tokens"] == 2
    with pytest.raises(SystemExit, match="tokens_not_in_inputs"):
        RI.subset_inputs(doc, ["t1", "zz"])
    mutate(monkeypatch, "subset_inputs", "for t in sorted(tokens)}", "for t in sorted(tokens)[:-1]}")
    assert len(RI.subset_inputs(doc, ["t3", "t1"])["tokens"]) == 1       # the mutant drops a token; the real one keeps 2 (above)


# ------------------------------------------------------------------------------------------------ the v2ep frame source
def synth_frame(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W]
    base = np.stack([(x * 255 // W), (y * 255 // H), ((x + y) * 255 // (W + H))], -1).astype(np.int16)
    return np.clip(base + rng.integers(-6, 7, size=(H, W, 3), dtype=np.int16) + seed, 0, 255).astype(np.uint8)


def write_v2ep(d, token, log, frame, rig="rigA", sha=None):
    from torchvision.io import encode_png
    png = encode_png(torch.from_numpy(frame).permute(2, 0, 1).contiguous())
    obj = {"jpeg_buf": png.to(torch.uint8), "jpeg_len": torch.tensor([png.numel()], dtype=torch.int64), "poses": torch.zeros(70, 4), "clip_id": f"navtrain-{token}",
           "image_h": H, "image_w": W, "codec": "png", "frame_index": torch.zeros(30, dtype=torch.int64),
           "nt": {"token": token, "log_name": log, "t0_frame_sha16": sha or RI.sha16(frame), "rig_key": rig}}
    torch.save(obj, os.path.join(d, f"navtrain-{token}.v2ep.pt"))


@pytest.fixture()
def bank_set(tmp_path):
    d = tmp_path / "v2ep"
    d.mkdir()
    toks, rows = [f"{i:016x}" for i in range(1, 7)], {}
    frames = {}
    for i, t in enumerate(toks):
        frames[t] = synth_frame(i)
        write_v2ep(str(d), t, f"log{i % 2}", frames[t])
        rows[t] = {"token": t, "log_name": f"log{i % 2}", "rig_key": "rigA", "mean_px": float(frames[t].mean()), "t0_frame_sha16": RI.sha16(frames[t])}
    (tmp_path / "M.jsonl").write_text("\n".join(json.dumps(r) for r in rows.values()) + "\n", encoding="utf-8")
    (tmp_path / "R.json").write_text(json.dumps({"rigA": {"rig_key": "rigA", "f0_sensor2lidar_translation": [1.0, 0.0, 1.5]}}), encoding="utf-8")
    return d, tmp_path / "M.jsonl", tmp_path / "R.json", toks, frames


def test_v2ep_bank_round_trip_prefetch_and_interface(bank_set):
    d, m, r, toks, frames = bank_set
    bank = RI.V2epBank(str(d), str(m), str(r), tokens=toks, lookahead=3, threads=2)
    bank.set_order(toks)
    assert set(bank.prov) == set(toks) and hasattr(bank, "rigs") and bank.mean_px > 0
    for t in toks:
        fr, rk, sha = bank.load(t)
        assert fr.shape == (4, H, W, 3) and fr.dtype == np.uint8 and rk == "rigA"
        assert all(np.array_equal(fr[k], frames[t]) for k in range(4)) and sha == hashlib.sha256(fr.tobytes()).hexdigest()[:16]
    assert not bank.futs                                   # every prefetched frame was consumed
    nb = RI.V2epBank(str(d), str(m), "", tokens=toks, threads=0)
    assert not hasattr(nb, "rigs")                         # no rig table -> BridgeSource rebuilds the rigs from the log pickles
    out_of_order = RI.V2epBank(str(d), str(m), str(r), tokens=toks)
    out_of_order.set_order(toks)
    assert np.array_equal(out_of_order.load(toks[4])[0][0], frames[toks[4]]) and np.array_equal(out_of_order.load(toks[1])[0][0], frames[toks[1]])


def test_v2ep_bank_refuses_wrong_pixels_identity_and_unknown_rig(bank_set, tmp_path):
    d, m, r, toks, frames = bank_set
    bad = frames[toks[0]].copy()
    bad[200, 500, 1] ^= 1
    write_v2ep(str(d), toks[0], "log0", bad, sha=RI.sha16(frames[toks[0]]))            # pixels no longer match the sha the writer recorded
    bank = RI.V2epBank(str(d), str(m), str(r), tokens=toks, threads=0)
    with pytest.raises(RuntimeError, match="frame_sha"):
        bank.load(toks[0])
    write_v2ep(str(d), toks[1], "other_log", frames[toks[1]])
    with pytest.raises(SystemExit, match="v2ep_identity"):
        bank.load(toks[1])
    r2 = tmp_path / "R2.json"
    r2.write_text(json.dumps({"zzz": {"rig_key": "zzz"}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="rig_missing"):
        RI.V2epBank(str(d), str(m), str(r2), tokens=toks)
    with pytest.raises(SystemExit, match="tokens_not_in_manifest"):
        RI.V2epBank(str(d), str(m), str(r), tokens=toks + ["ffffffffffffffff"])


def test_mut_sha_check_removed(bank_set, monkeypatch):
    d, m, r, toks, frames = bank_set
    bad = frames[toks[0]].copy()
    bad[10, 10, 0] ^= 1
    write_v2ep(str(d), toks[0], "log0", bad, sha=RI.sha16(frames[toks[0]]))
    bank = RI.V2epBank(str(d), str(m), str(r), tokens=toks, threads=0)
    with pytest.raises(RuntimeError):
        bank.load(toks[0])
    monkeypatch.setattr(RI, "check_sha", lambda *a, **k: None)
    fr, _, _ = bank.load(toks[0])
    assert not np.array_equal(fr[0], frames[toks[0]])      # the mutant serves the corrupted pixels


def test_mut_frame_sha_function_changed(bank_set, monkeypatch):
    d, m, r, toks, _ = bank_set
    mutate(monkeypatch, "sha16", "return hashlib.sha256(a.tobytes()).hexdigest()[:16]", "return hashlib.sha256(a.tobytes()).hexdigest()[:15]")
    bank = RI.V2epBank(str(d), str(m), str(r), tokens=toks, threads=0)
    with pytest.raises(RuntimeError):
        bank.load(toks[0])                                 # a sha that does not equal the record is refused, whatever the cause


# ------------------------------------------------------------------------------------------------ the probe reaches the new source
def _load_probe():
    return _load("r10rl_probe")


def _stubs(monkeypatch, frames_kind="ST"):
    calls = {"pack": [], "lift": [], "stage1": 0}
    B = types.SimpleNamespace()
    B.ARMS8 = {"R8_LEGAL": {"frames": frames_kind, "seed": 0}}
    B.load_refcv8 = lambda ck, cfg, dev, prec: (types.SimpleNamespace(core=types.SimpleNamespace(decoder=object(), encoder=object()), _lift_bank_hires=object(), forward=lambda *a, **k: None),
                                                {}, {}, {"decoder_steps": 2}, {})
    B.r8_nav_row = lambda: "nav"
    B.declare8 = lambda es, arm: es
    B.nav_input8 = lambda decl, arm: "nav"
    B.speed_input8 = lambda x, arm: "v"
    B.ego_history_poses = lambda decl, times: "hist"
    B.slot_sources8 = lambda times, frames: [3] * 10
    B.scene_seed = lambda s, t: 1

    def lift(rig, road, bank):
        calls["lift"].append(rig)
        return "g", "v", None
    B.hires_lift_for_rig = lift

    def pack(fr, src, grey):
        calls["pack"].append(fr)
        return torch.zeros(1)
    B.pack_rows = pack
    RB8 = types.SimpleNamespace()

    def stage1(need, doc, logs_root):
        calls["stage1"] += len(need)
        return {t: {"rig_key": "x"} for t in need}
    RB8.stage1_rigs = stage1
    for name, mod in (("refcv8_bridge", B), ("run_bridge8", RB8), ("run_bridge7", types.SimpleNamespace(times_rel_t0=lambda r: [0.0]))):
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


def _probe_args(probe, tmp, bank_set, rigs=True, kind="v2ep"):
    d, m, r, toks, frames = bank_set
    inp = tmp / "inp.json.gz"
    with gzip.open(inp, "wt", encoding="utf-8") as fh:
        json.dump({"tokens": {t: {"ego_statuses": [], "log_name": f"log{i % 2}", "frame_tokens": ["f"]} for i, t in enumerate(toks)}}, fh)
    plane = tmp / "road.json"
    plane.write_text(json.dumps({"summary": {"median": 0.1}}), encoding="utf-8")
    tf = tmp / "toks.json"
    tf.write_text(json.dumps({"tokens": toks[:4]}), encoding="utf-8")
    argv = ["--out", str(tmp / "o"), "--bridge-code", str(tmp), "--inputs", str(inp), "--road-plane", str(plane), "--tokens-file", str(tf), "--bank1", str(d),
            "--bank1-kind", kind, "--v2ep-manifest", str(m), "--logs-root", str(tmp)] + (["--v2ep-rigs", str(r)] if rigs else [])
    return probe.parse(argv), toks, frames


def test_probe_reaches_the_v2ep_bank_and_feeds_the_model_its_frames(tmp_path, monkeypatch, bank_set):
    probe = _load_probe()
    calls = _stubs(monkeypatch)
    a, toks, frames = _probe_args(probe, tmp_path, bank_set)
    src = probe.BridgeSource(a)
    assert type(src.bank1).__name__ == "V2epBank" and src.tokens == sorted(toks[:4]) and calls["stage1"] == 0 and src.s1_rigs == {}
    src.scene(src.tokens[1])
    assert np.array_equal(calls["pack"][0][0], frames[src.tokens[1]]) and calls["pack"][0].shape == (4, H, W, 3)
    assert calls["lift"][0]["rig_key"] == "rigA"           # the rig came from RIGS, not from a log pickle
    # without a rig table the rigs are rebuilt from the logs: stage1_rigs is asked for every token
    calls2 = _stubs(monkeypatch)
    a2, _, _ = _probe_args(probe, tmp_path, bank_set, rigs=False)
    probe.BridgeSource(a2)
    assert calls2["stage1"] == 4
    # a navtest kind still builds the old bank (the new branch changes nothing there)
    sys.modules["refcv8_bridge"].BankNavtest416 = lambda root: types.SimpleNamespace(prov={}, mean_px=1.0)
    a3, _, _ = _probe_args(probe, tmp_path, bank_set, kind="navtest")
    assert type(probe.BridgeSource(a3).bank1).__name__ == "SimpleNamespace" and probe.parse(["--out", "x"]).bank1_kind == "navtest"


def test_probe_refuses_the_v2ep_bank_for_a_non_st_arm(tmp_path, monkeypatch, bank_set):
    probe = _load_probe()
    _stubs(monkeypatch, frames_kind="NT")
    a, _, _ = _probe_args(probe, tmp_path, bank_set)
    with pytest.raises(SystemExit, match="not ST"):
        probe.BridgeSource(a)


def test_probe_main_refuses_a_v2ep_run_without_a_manifest():
    probe = _load_probe()
    assert probe.main(["--out", "x", "--bank1-kind", "v2ep", "--go-file", __file__, "--label-backend", "pdm"]) == 14


def test_mut_probe_never_builds_the_v2ep_bank(tmp_path, monkeypatch, bank_set):
    text = (SCR / "r10rl_probe.py").read_text(encoding="utf-8")
    old = 'if a.bank1 and a.bank1_kind == "v2ep":'
    assert old in text
    spec = importlib.util.spec_from_file_location("r10rl_probe_mut", SCR / "r10rl_probe.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["r10rl_probe_mut"] = mod
    exec(compile(text.replace(old, "if False:"), str(SCR / "r10rl_probe.py"), "exec"), mod.__dict__)
    _stubs(monkeypatch)
    sys.modules["refcv8_bridge"].BankNavtest416 = lambda root: types.SimpleNamespace(prov={}, mean_px=1.0)
    sys.modules["refcv8_bridge"].Bank416 = lambda root: types.SimpleNamespace(prov={}, mean_px=1.0)
    a, _, _ = _probe_args(mod, tmp_path, bank_set, kind="navtest")
    a.bank1_kind = "v2ep"
    src = mod.BridgeSource(a)
    assert type(src.bank1).__name__ != "V2epBank"          # the reachability check of the test above would go RED on this source


# ------------------------------------------------------------------------------------------------ control 10 and the human file through the probe's row layout
def _rows(n, nc, dac, present=None, dup=False):
    lab = np.zeros((n, 5), np.float32)
    lab[:, 0], lab[:, 1] = nc, dac
    toks = np.array([f"t{i}" for i in range(n)])
    r = {"token": toks, "lab_human": lab, "human_present": np.ones(n, bool) if present is None else present}
    if dup:
        r = {k: np.concatenate([v, v]) for k, v in r.items()}
    return r


def test_human_control_reads_the_bar_and_counts_distinct_clips():
    n = 100
    nc, dac = np.ones(n), np.ones(n)
    assert RI.human_control(_rows(n, nc, dac))["verdict"] == "PASS"
    dac2 = dac.copy()
    dac2[:6] = 0.0
    out = RI.human_control(_rows(n, nc, dac2))
    assert out["verdict"] == "FAIL" and abs(out["share_dac1"] - 0.94) < 1e-9 and abs(out["share_nc1"] - 1.0) < 1e-9
    nc3 = nc.copy()
    nc3[:3] = 0.5
    dac3 = dac.copy()
    dac3[3:8] = 0.0
    assert RI.human_control(_rows(n, nc3, dac3))["verdict"] == "FAIL"           # 3 + 5 clips fail one term each: joint 92 %
    assert RI.human_control(_rows(n, nc, dac, dup=True))["n_clips"] == n          # the two inference seeds do not double the clips
    assert RI.human_control(_rows(n, nc, dac, present=np.zeros(n, bool)))["verdict"] == "NO VERDICT"
    assert RI.human_control(None)["verdict"] == "NO VERDICT"


def test_mut_control_reads_only_nc(monkeypatch):
    n = 100
    rows = _rows(n, np.ones(n), np.r_[np.zeros(10), np.ones(90)])
    assert RI.human_control(rows)["verdict"] == "FAIL"
    mutate(monkeypatch, "human_control", "both = nc & dac", "both = nc")
    assert RI.human_control(rows)["verdict"] == "PASS"


def test_human_file_has_the_probe_plan_shape_and_the_probe_marks_it_present():
    frames = make_frames()
    out, _ = RI.build_human(["tk"], _recs_for(frames), lambda ln: frames)
    hp = np.asarray(out["tk"], np.float64)
    fan = np.zeros((8, 2), np.float32)
    assert hp.shape == fan.shape                           # `plans.append(np.asarray(hp, np.float64))` must stack with fan0[pick]
    json.loads(json.dumps(out))
    probe = _load_probe()
    lay = probe.plan_layout(True, 3)
    assert lay["human"][1] - lay["human"][0] == 1


# --------------------------------------------------------------------------- #
# MM 2026-12-13: the decode-ahead on a resumed run
# --------------------------------------------------------------------------- #
def _bank_stub(order, done=()):
    import concurrent.futures as cf
    b = object.__new__(RI.V2epBank)
    b.prov = {t: {"rig_key": "r"} for t in order}
    b.lookahead, b.futs, b.pool, b.calls = 8, {}, cf.ThreadPoolExecutor(1), []

    def dec(t):
        b.calls.append(t)
        return np.zeros((2, 2, 3), np.uint8)
    b._decode = dec
    b.set_order([t for t in order if t not in done])
    return b


def test_skipped_tokens_do_not_pile_up_in_memory():
    """The runbook resumes 5k -> 10k -> 20k in one folder: half of the tokens ahead are already done and are never loaded."""
    order = [f"t{i:04d}" for i in range(400)]
    b = _bank_stub(order)                                        # the caller did not narrow the order: the purge alone must hold the bound
    held = 0
    for t in order[::2]:
        b.load(t)
        held = max(held, len(b.futs))
    assert held <= b.lookahead + 1, held
    b.pool.shutdown()


def test_a_narrowed_order_decodes_each_open_token_once_and_no_done_token():
    order = [f"t{i:04d}" for i in range(60)]
    done = set(order[::2])
    b = _bank_stub(order, done)
    for t in order:
        if t not in done:
            b.load(t)
    b.pool.shutdown()
    assert sorted(b.calls) == sorted(set(order) - done)


def test_the_probe_narrows_the_order_to_the_open_tokens(tmp_path, monkeypatch):
    import test_r10rl_probe as TP
    seen = []

    class Bank:
        def set_order(self, toks):
            seen.append(list(toks))
    real = TP.TinySource.__init__

    def init(self, a):
        real(self, a)
        self.bank1 = Bank()
    monkeypatch.setattr(TP.TinySource, "__init__", init)
    mod = TP._load_probe()
    assert mod.main(TP._argv(tmp_path / "o", limit=2)) == 0 and mod.main(TP._argv(tmp_path / "o", limit=4)) == 0
    assert seen == [["tok000", "tok001"], ["tok002", "tok003"]]


# --------------------------------------------------------------------------- #
# MM 2026-12-13: the known-value control on the deployed pick
# --------------------------------------------------------------------------- #
def _pick_world(tmp_path, n=400, flip=12):
    """Banked csvs at two seeds (they differ on `flip` tokens) and a dump that reproduces seed 0 except for small noise."""
    rng = np.random.default_rng(3)
    toks = [f"t{i:05d}" for i in rng.permutation(n)]
    ep = np.round(rng.uniform(0.2, 1.0, n), 6)
    terms = np.stack([np.ones(n), np.ones(n), ep, np.ones(n), np.ones(n)], 1)                  # NC, DAC, EP, TTC, comfort
    terms[:40, 1] = 0.0
    score = VT.pdms_from_terms(terms)

    def write(name, sc):
        q = tmp_path / name
        with open(q, "w", encoding="utf-8", newline="") as fh:
            fh.write(",token,valid,score\n" + "".join(f"{i},{t},True,{float(v)!r}\n" for i, (t, v) in enumerate(zip(toks, sc))) + f"{n},average,True,{float(sc.mean())!r}\n")
        return str(q)
    s1 = score.copy()
    s1[-flip:] = 0.0
    cand = np.stack([rng.permutation(149)[:20] for _ in range(n)])
    where = rng.integers(0, 20, n)
    lab = rng.uniform(0, 1, (n, 20, 5))
    lab[np.arange(n), where] = terms
    rows = {"token": np.array(toks), "cand_idx": cand, "pick": cand[np.arange(n), where], "lab_cand": lab.astype(np.float32), "lab_moves": np.repeat(terms[:, None], 9, 1).astype(np.float32)}
    return rows, write("s0.csv", score), write("s1.csv", s1), score


def test_pick_control_passes_on_known_values_and_literals(tmp_path):
    rows, f0, f1, score = _pick_world(tmp_path)
    b0, b1 = RI.read_scores(f0), RI.read_scores(f1)
    assert len(b0) == 400 and "average" not in b0
    r = RI.pick_control(rows, b0, b1)
    assert r["verdict"] == "PASS" and r["n"] == 400 and abs(r["diff_of_means"]) < 1e-4 and r["share_within_0.05"] == 1.0
    assert r["mean_banked"] == pytest.approx(100 * score.mean()) and r["bar_mean_abs_is_seed_floor"] == pytest.approx(100 * score[-12:].sum() / 400)


def test_pick_control_fails_on_swapped_tokens_a_wrong_pick_and_a_shifted_mean(tmp_path):
    rows, f0, f1, _ = _pick_world(tmp_path)
    b0, b1 = RI.read_scores(f0), RI.read_scores(f1)
    swapped = dict(rows, token=np.roll(rows["token"], 1))                                       # same multiset of scores: the mean cannot see it
    r = RI.pick_control(swapped, b0, b1)
    assert abs(r["diff_of_means"]) < 1e-3 and r["verdict"] == "FAIL"
    wrong = dict(rows, pick=np.where(rows["pick"] == rows["cand_idx"][:, 0], rows["cand_idx"][:, 1], rows["cand_idx"][:, 0]))
    assert RI.pick_control(wrong, b0, b1)["verdict"] == "FAIL"
    two = dict(rows, lab_moves=np.roll(rows["lab_moves"], 1, axis=0))                            # the same pick scored twice must give one number
    assert RI.pick_control(two, b0, b1)["verdict"] == "FAIL"
    off = {t: v + 0.5 for t, v in b0.items()}                                                   # half a point on every token, below the per-token floor
    r = RI.pick_control(rows, off, b1)
    assert r["mean_abs_per_token"] < r["bar_mean_abs_is_seed_floor"] and r["verdict"] == "FAIL"


def test_pick_control_gives_no_verdict_on_missing_tokens_or_a_pick_outside_its_candidates(tmp_path):
    rows, f0, f1, _ = _pick_world(tmp_path)
    b0, b1 = RI.read_scores(f0), RI.read_scores(f1)
    assert RI.pick_control(None, b0, b1)["verdict"] == "NO VERDICT"
    assert RI.pick_control({k: v[:-1] for k, v in rows.items()}, b0, b1)["verdict"] == "NO VERDICT"
    assert RI.pick_control(dict(rows, pick=np.full(400, 999)), b0, b1)["verdict"] == "NO VERDICT"
    bad = tmp_path / "bad.csv"
    bad.write_text(open(f0, encoding="utf-8").read().replace(",True,", ",False,", 1), encoding="utf-8")
    with pytest.raises(SystemExit, match="banked_invalid"):
        RI.read_scores(str(bad))


def test_check_pick_cli_reads_the_dump_and_exits_by_verdict(tmp_path, capsys):
    rows, f0, f1, _ = _pick_world(tmp_path)
    d = tmp_path / "dump"
    d.mkdir()
    np.savez(d / "part_R8_LEGAL_0000.npz", **{k: v[:150] for k, v in rows.items()})
    np.savez(d / "part_R8_LEGAL_0001.npz", **{k: v[150:] for k, v in rows.items()})
    assert RI.main(["check-pick", "--dump", str(d), "--banked", f0, "--banked-other-seed", f1]) == 0 and "ZZR10RL_PICK_CONTROL" in capsys.readouterr().out
    assert RI.main(["check-pick", "--dump", str(tmp_path / "none"), "--banked", f0, "--banked-other-seed", f1]) == 1
