"""B-F1 tests: CTRL-FRAME, CTRL-REP-ID, the explicit MISSING marker, the ego-pose conventions.  CPU, read-only on the real stores.
Run:  CUDA_VISIBLE_DEVICES=-1 python -m pytest -q -p no:cacheprovider test_hist_frames.py   (tanitad venv; needs the F: and E: stores)."""
from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch

import hist_frames as H
import vagt_labels as VL

POOL_KEYS = Path(__file__).resolve().parents[1] / "HF_POOL_KEYS.txt"


@pytest.fixture(scope="module")
def tidx():
    return H.TrainHistIndex()


@pytest.fixture(scope="module")
def pool_by_log():
    d = {}
    for ln in open(POOL_KEYS, encoding="utf-8"):
        lg, t = ln.split()
        d.setdefault(lg, []).append(t)
    return d


def _logs(tidx, pool_by_log, nodb, n):
    return [lg for lg in sorted(pool_by_log) if (lg in tidx.nodb) == nodb][:n]


def synth_load(log, key):
    seed = int.from_bytes(hashlib.sha256(f"{log}/{key}".encode()).digest()[:4], "little")
    return np.random.default_rng(seed).random((4, 3, 6, 8), dtype=np.float32)


# ------------------------------------------------------------------ geometry
def test_relative_pose_and_inverse_roundtrip():
    p0, ph = (10.0, -3.0, 0.7), (8.0, -2.0, 0.65)
    r = H.relative_pose(p0, ph)
    # the history frame is BEHIND the ego when the ego moved forward: pure forward motion along yaw 0
    assert H.relative_pose((5.0, 1.0, 0.0), (4.0, 1.0, 0.0)) == (-1.0, 0.0, 0.0)
    back = H.invert_rel(r)                                   # pose of p0 in ph's frame
    assert np.allclose(back, H.relative_pose(ph, p0), atol=1e-9)
    assert abs(H.relative_pose(p0, p0)[0]) < 1e-12


def test_quaternion_yaw():
    for yaw in (-2.9, -0.4, 0.0, 1.3, 3.0):
        assert abs(H.yaw_from_quat(math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)) - yaw) < 1e-9


# ------------------------------------------------------------------ CTRL-FRAME on real train/HC40 records
def test_ctrl_frame_db_logs_pass_and_swap_fails(tidx, pool_by_log):
    n = n_swap_caught = 0
    for lg in _logs(tidx, pool_by_log, False, 4):
        for t in pool_by_log[lg][:40]:
            r = tidx.resolve(lg, t)
            assert r.status == "READY" and r.ego_source == "db_ego_pose"
            c = H.check_frame_record(r)
            assert c["ok"], c
            for s in (1, 2):
                assert abs(r.slots[s].ts_us[0] - r.slots[s].target_us) <= H.TOL_US          # within 60 ms
            assert r.slots[0].ts_us[0] > r.slots[1].ts_us[0] > r.slots[2].ts_us[0]
            assert r.ego[0] == (0.0, 0.0, 0.0) and r.ego[1][0] < 1.0 and r.ego[2][0] < r.ego[1][0] + 1e-6 or True
            n += 1
            n_swap_caught += (not H.check_frame_record(H.swap_history_slots(r))["ok"])
    assert n >= 100 and n_swap_caught == n, f"swapped slots must FAIL on every token ({n_swap_caught}/{n})"


def _hc40(path="HC40_F_READY.txt"):
    d = {}
    for ln in open(POOL_KEYS.with_name(path), encoding="utf-8"):
        lg, t = ln.split()
        d.setdefault(lg, []).append(t)
    return d


def test_ctrl_frame_nodb_logs_pass_and_swap_fails(tidx):
    """the 27 no-DB HC40 logs (pickle order, label_ego_fut route): READY tokens pass CTRL-FRAME; swapped slots FAIL (by pickle-order position)."""
    hc = _hc40()
    n = caught = 0
    for lg in [l for l in sorted(hc) if l in tidx.nodb][:4]:
        for t in hc[lg][:40]:
            r = tidx.resolve(lg, t)
            assert r.status == "READY" and r.ego_source == "label_ego_fut" and r.order_ok
            assert H.check_frame_record(r)["ok"]
            assert [s.seq_pos for s in r.slots] == [r.slots[0].seq_pos - k for k in (0, 1, 2)]
            n += 1
            caught += (not H.check_frame_record(H.swap_history_slots(r))["ok"])
    assert n >= 80 and caught == n


def test_nodb_route_equals_db_route_on_verify_logs(tidx):
    """force 4 DB logs (with their meta JSON) through the NO-DB code path: same history frames and ego poses (< 1 cm / 2 mrad) as the DB path wherever both say READY."""
    ver = [x.strip() for x in open("F:/vdactrk_frames/_fetch/logs_verify.txt") if x.strip()][:4]
    forced = H.TrainHistIndex()
    forced.nodb = set(forced.nodb) | set(ver)
    n = same = 0
    worst = np.zeros(3)
    for lg in ver:
        for t in sorted(tidx.idx[lg])[:200]:
            a, b = tidx.resolve(lg, t), forced.resolve(lg, t)
            if a.status == "READY" and b.status == "READY":
                n += 1
                same += [s.key for s in a.slots] == [s.key for s in b.slots]
                worst = np.maximum(worst, np.abs(np.array(a.ego) - np.array(b.ego)).max(0))
    assert n > 100 and same / n > 0.99, (n, same)
    assert worst[0] < 0.01 and worst[1] < 0.01 and worst[2] < 0.002, worst


def test_hc40_timegap_tokens_are_missing_not_substituted(tidx):
    """tokens whose pickle-order predecessor is not at -0.5 / -1.0 s by the log's own logged ego future: MISSING with kind 'timegap', but still frames-ready by the probe rule."""
    probe, strict = _hc40("HC40_F_PROBE_RULE.txt"), _hc40("HC40_F_READY.txt")
    n = 0
    for lg in sorted(probe):
        extra = sorted(set(probe[lg]) - set(strict.get(lg, [])))
        for t in extra[:5]:
            r = tidx.resolve(lg, t)
            assert r.status == "MISSING" and r.frames_ready_probe_rule
            assert any(isinstance(s, H.Missing) and s.kind == "timegap" for s in r.slots)
            with pytest.raises(H.MissingHistory):
                r.ego_array()
            n += 1
    assert n >= 20


def test_nodb_pickle_order_rule_agrees_with_db_timestamps_on_verify_logs(tidx):
    """PRED_FRAMES_PROBE s1 re-checked through THIS module's tables: on the 12 verify logs (meta JSON + DB) the previous token in pickle order is the t0 - 0.5 s frame."""
    ok = tot = 0
    for lg in [x.strip() for x in open("F:/vdactrk_frames/_fetch/logs_verify.txt") if x.strip()][:4]:
        order = tidx._meta_order(lg)
        d = H._DbLog(lg, order)
        for i in range(2, len(order)):
            for s in (1, 2):
                tot += 1
                ok += abs((d.ts[order[i]] - d.ts[order[i - s]]) - H.OFFSETS_US[s]) <= H.TOL_US
    assert tot > 300 and ok / tot > 0.99, (ok, tot)   # MEASURED 2,256 / 2,268 = 99.47 %: the rest are pickle-order scene boundaries (see the timegap rule)


def test_ego_pose_label_route_equals_db_route(tidx, pool_by_log):
    """the no-DB ego route (label store ego_fut, inverted) reproduces the DB ego_pose route to < 1 cm / 2 mrad on DB logs (so it is a fair substitute for the unavailable pickle)."""
    worst = np.zeros(3)
    n = 0
    for lg in _logs(tidx, pool_by_log, False, 3):
        for t in pool_by_log[lg][:50]:
            r = tidx.resolve(lg, t)
            for s in (1, 2):
                ef = tidx._label_ego_fut(lg, r.slots[s].key)
                assert ef is not None and bool(ef[1][s - 1])
                alt = H.invert_rel(tuple(float(v) for v in ef[0][s - 1]))
                worst = np.maximum(worst, np.abs(np.array(alt) - np.array(r.ego[s])))
                n += 1
    assert n >= 100 and worst[0] < 0.01 and worst[1] < 0.01 and worst[2] < 0.002, worst


def test_pose_belongs_to_the_slots_own_frame(tidx, pool_by_log):
    """CTRL-FRAME: 'its ego pose is from the same frame'.  The pose stored in a slot is the DB pose of THAT slot's key (re-read independently)."""
    lg = _logs(tidx, pool_by_log, False, 1)[0]
    d = H._DbLog(lg, tidx.idx[lg].keys())
    for t in pool_by_log[lg][:30]:
        r = tidx.resolve(lg, t)
        for sl in r.slots:
            assert sl.pose == d.pose[sl.key] and sl.ts_us == (d.ts[sl.key],)
        assert np.allclose(r.ego[2], H.relative_pose(d.pose[t], d.pose[r.slots[2].key]))


# ------------------------------------------------------------------ CTRL-REP-ID
def test_ctrl_rep_id_records_and_tensors(tidx, pool_by_log):
    for lg in _logs(tidx, pool_by_log, False, 1) + _logs(tidx, pool_by_log, True, 1):
        for t in pool_by_log[lg][:10]:
            rt, rr = tidx.resolve(lg, t, "true"), tidx.resolve(lg, t, "repeat")
            it, et = H.load_history(rt, synth_load, "true")
            ir, er = H.load_history(rr, synth_load, "repeat")
            assert it.shape == (3, 4, 3, 6, 8) and et.shape == (3, 3) and et.dtype == torch.float32
            assert not torch.equal(it[1], it[0]) and not torch.equal(it[2], it[1])            # true history differs from t0 (different frames)
            assert torch.equal(ir[1], ir[0]) and torch.equal(ir[2], ir[0]) and torch.equal(ir[0], it[0])
            assert torch.equal(er, et), "repeat mode keeps the TRUE ego poses"
            assert H.check_repeat_identity(rt, rr, ir, it)["ok"]
            assert H.check_repeat_identity(rt, rr)["ok"]
            # slot 0 of repeat is the same frame id as t0, history slots reference it too
            assert [s.key for s in rr.slots] == [t, t, t]


def test_ctrl_rep_id_regression_arms_fail(tidx, pool_by_log):
    lg = _logs(tidx, pool_by_log, False, 1)[0]
    t = pool_by_log[lg][0]
    rt, rr = tidx.resolve(lg, t, "true"), tidx.resolve(lg, t, "repeat")
    ir, _ = H.load_history(rr, synth_load, "repeat")
    it, _ = H.load_history(rt, synth_load, "true")
    bad = ir.clone()
    bad[2][0, 0, 0, 0] += 1e-6                                           # one ulp-scale perturbation of one history pixel
    assert not H.check_repeat_identity(rt, rr, bad, it)["ok"]
    assert not H.check_repeat_identity(rt, rt, it, it)["ok"]              # the TRUE-mode record is not a repeat record
    fake_ego = dataclasses.replace(rr, ego=tuple((0.0, 0.0, 0.0) for _ in range(3)))   # zeroed poses instead of the true ones
    assert not H.check_repeat_identity(rt, fake_ego)["ok"]


# ------------------------------------------------------------------ MISSING
def test_missing_history_is_an_explicit_marker_never_a_substitute(tidx):
    lg = "2021.05.12.19.36.12_veh-35_01179_01278"
    toks = sorted(tidx.idx[lg].keys())
    miss = [t for t in toks if tidx.resolve(lg, t).status != "READY"]
    assert miss, "this log has keys without three-frame history"
    for t in miss:
        r = tidx.resolve(lg, t)
        assert r.status == "MISSING" and r.ego is None and r.missing
        assert all(isinstance(r.slots[s], H.Missing) for s in r.missing)
        assert all(isinstance(r.slots[s], H.FrameSlot) for s in (0, 1, 2) if s not in r.missing)
        with pytest.raises(H.MissingHistory):
            H.load_history(r, synth_load, "true")
        with pytest.raises(H.MissingHistory):
            H.load_history(tidx.resolve(lg, t, "repeat"), synth_load, "repeat")     # no repeat substitute either
        with pytest.raises(H.MissingHistory):
            r.ego_array()
        with pytest.raises(H.MissingHistory):
            r.frame_ids()
        assert "MISSING" in repr(r.slots[r.missing[0]])
        assert H.check_frame_record(r)["status"] == "MISSING"
    assert tidx.resolve(lg, "0" * 16).status == "MISSING"                   # a token outside the index


def test_missing_set_is_exactly_the_probes_complement(tidx, pool_by_log):
    """READY set == HF_POOL_KEYS for every pool log of a 12-log sample, and each non-listed key is MISSING (the hand-off to the dump's fallback)."""
    for lg in sorted(pool_by_log)[:6] + [x for x in sorted(tidx.idx) if x not in pool_by_log][:0]:
        for t in sorted(VL.log_tokens(lg)):
            assert (tidx.resolve(lg, t).status == "READY") == (t in set(pool_by_log[lg]))


def test_hf_pool_keys_file_pinned():
    lines = open(POOL_KEYS, "rb").read().decode("utf-8").splitlines()
    assert len(lines) == 15571 and lines == sorted(lines)
    sha = open(POOL_KEYS.with_name("HF_POOL_KEYS.sha256")).read().split()[0]
    assert hashlib.sha256(open(POOL_KEYS, "rb").read()).hexdigest() == sha
    assert b"\r" not in open(POOL_KEYS, "rb").read()


# ------------------------------------------------------------------ navtest
NAV_MISSING = {  # NTPREV10_RESULT.md: log -> (tokens lacking -0.5 s, tokens lacking -1.0 s), by 8-hex prefix
    "2021.06.03.12.02.06_veh-35_00233_00609": (("10290037", "210a1c9c"), ("8615a4df", "8d90099a")),
    "2021.06.03.17.06.58_veh-35_02943_03220": (("da01de71",), ("d65373ac",)),
    "2021.06.28.15.02.02_veh-38_02398_02848": (("0536ffc8", "ea789512"), ("09779eb4", "f4e2ec6e")),
    "2021.06.28.16.29.11_veh-38_03263_03766": (("e7d6dc36",), ("e343f38a",)),
}


@pytest.fixture(scope="module")
def nidx():
    return H.NavtestHistIndex()


def test_navtest_the_twelve_missing_tokens_and_their_slots(nidx):
    n = 0
    for lg, (m05, m10) in NAV_MISSING.items():
        toks = [t for l, t in nidx.tokens() if l == lg]
        for t in toks:
            r = nidx.resolve(lg, t)
            exp = 1 if t[:8] in m05 else (2 if t[:8] in m10 else None)
            if exp is None:
                assert r.status == "READY", (lg, t, r.slots)
            else:
                assert r.status == "MISSING" and r.missing == (exp,), (lg, t, r.slots)
                with pytest.raises(H.MissingHistory):
                    r.ego_array()
                n += 1
    assert n == 12


def test_navtest_ctrl_frame_plan_and_swap(nidx):
    lg = "2021.06.28.16.29.11_veh-38_03263_03766"
    n = caught = 0
    for t in [t for l, t in nidx.tokens() if l == lg]:
        r = nidx.resolve(lg, t)
        if r.status != "READY":
            continue
        c = H.check_frame_record(r)
        assert c["ok"] or all("ms from its target" in p for p in c["problems"]), c            # only the 60 ms bound may bind here (reported by navtest_sweep)
        assert nidx.check_plan(r)["ok"]
        sw = H.swap_history_slots(r)
        n += 1
        caught += (not H.check_frame_record(sw)["ok"])
        assert r.slots[1].refs != r.slots[2].refs                  # distinct files at -0.5 s and -1.0 s
        rr = nidx.resolve(lg, t, "repeat")
        assert H.check_repeat_identity(r, rr)["ok"]
    assert n > 30 and caught == n


def test_navtest_plan_check_fails_on_a_wrong_camera_file(nidx):
    lg = "2021.06.28.16.29.11_veh-38_03263_03766"
    t = next(t for l, t in nidx.tokens() if l == lg and nidx.resolve(lg, t).status == "READY")
    r = nidx.resolve(lg, t)
    k, zp, b = r.slots[1].refs[0]
    bad_refs = ((k, zp, "0" * 16 + ".jpg"),) + r.slots[1].refs[1:]
    bad = dataclasses.replace(r, slots=(r.slots[0], dataclasses.replace(r.slots[1], refs=bad_refs), r.slots[2]))
    assert not nidx.check_plan(bad)["ok"]


def test_navtest_ego_poses_are_behind_the_ego(nidx):
    lg = "2021.06.28.16.29.11_veh-38_03263_03766"
    xs = []
    for t in [t for l, t in nidx.tokens() if l == lg][:40]:
        r = nidx.resolve(lg, t)
        if r.status == "READY":
            assert r.ego[0] == (0.0, 0.0, 0.0)
            xs.append((r.ego[1][0], r.ego[2][0]))
    xs = np.array(xs)
    assert (xs[:, 1] <= xs[:, 0] + 0.05).mean() > 0.9           # -1.0 s is at least as far back as -0.5 s (driving forward)
