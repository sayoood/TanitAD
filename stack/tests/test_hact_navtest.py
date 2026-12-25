"""The navtest path of HAct's data and reader (``PREREG_HACT_NAVTEST.md``) on small synthetic files (CPU)."""
import csv
import gzip
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "scripts"), os.path.dirname(HERE)]
import hact_data as D  # noqa: E402
import hact_read as R  # noqa: E402

TOK = ["a0", "b1", "c2", "d3", "e4", "f5"]


def site(tmp_path, at=(0, 1, 2, 3)):
    """Six scenes, four frames each, in a bank of two files; the car turns by another angle in every half second. ``at``: the half seconds after t0 - 1.5 s the frames really show."""
    w, b = tmp_path / "w", tmp_path / "bank"
    for d in (w, b, tmp_path / "logs"):
        d.mkdir()
    g = np.random.default_rng(3)
    wide = np.repeat(g.uniform(0, 255, (416, 512)), 8, 1)                  # a panorama, 4,096 columns
    wide = (wide + np.roll(wide, 3, 1)) / 2
    turn = np.array([[.05, .10, .15, .05, -.10, .08], [-.05, .02, -.12, -.03, .1, .02], [.1, .1, .08, -.08, .02, .1], [.02, -.1, .16, .06, .1, -.1], [.06, .0, -.15, .05, .1, .1],
                     [.1, .1, .11, -.11, .0, .1]])                         # turns in [-1.5,-1] ... [1,1.5] s
    yaw = np.cumsum(np.concatenate([np.zeros((6, 1)), turn], 1), 1)
    yaw = yaw - yaw[:, 3:4]                                                # 0 at t0; columns -1.5 ... 1.5 s
    look = lambda a: np.stack([np.roll(wide, int(round(a * D.F_COLUMNS)), 1)[:, 1000:2024]] * 3, -1).astype(np.uint8)
    T, fr = {}, {"x.npy": [], "y.npy": []}
    for i, t in enumerate(TOK):
        f = "xy"[i % 2] + ".npy"
        T[t] = {"file": f, "rows": list(range(len(fr[f]), len(fr[f]) + 4)), "rig_key": f"r{i % 2}", "log_name": "l"}
        fr[f] += [look(yaw[i, j]) for j in at]
    for f, v in fr.items():
        np.save(b / f, np.stack(v))
    json.dump({"tokens": T}, open(b / "index.json", "w", encoding="utf-8"))
    rigs = {f"r{k}": {"virtual_R_cam_to_lidar": (np.eye(3) + k).tolist(), "f0_sensor2lidar_translation": [1.0 + k, 2.0, 3.0]} for k in (0, 1)}
    json.dump(rigs, open(tmp_path / "rigs.json", "w", encoding="utf-8"))
    doc = {t: {"ego_statuses": [{"ego_pose": [0, 0, yaw[i, j]]} for j in range(4)]} for i, t in enumerate(TOK)}
    with gzip.open(tmp_path / "in.json.gz", "wt", encoding="utf-8") as h:
        json.dump({"tokens": doc}, h)
    json.dump({"tokens": TOK}, open(w / "tokens_nt.json", "w", encoding="utf-8"))
    ly = np.zeros((6, 16))
    ly[:, :3] = yaw[:, 4:]
    np.savez(w / "pack_nts0.npz", token=np.array(TOK), log=np.array(["l"] * 6), log_yaw=ly, log_ok=np.ones((6, 16), bool))
    s = {"inputs": str(tmp_path / "in.json.gz"), "bank": str(b), "logs": str(tmp_path / "logs"), "rigs": str(tmp_path / "rigs.json")}
    json.dump(s, open(tmp_path / "site.json", "w", encoding="utf-8"))
    return SimpleNamespace(w=str(w), f=str(tmp_path / "site.json"), d=s, frames=fr, T=T)


def test_every_frame_and_camera_belongs_to_its_scene(tmp_path):
    s = site(tmp_path)
    it = D.frame_list(s.w, D.site_of(s.f))
    assert [k for k, _ in it] == sorted(("nt:" + t, j) for t in TOK for j in (-1, 0)) and len(it) == 12
    F, rig = D.Frames(it, s.d["bank"]), D.rig_rows(it, s.d)
    for n, ((k, j), (kind, t, w)) in enumerate(it):
        i, im, ts = F[n]
        r = s.T[t]
        assert k == "nt:" + t and w == j + 3 and i == n and ts == -1 and np.array_equal(im.numpy(), s.frames[r["file"]][r["rows"][w]])
        assert rig[n].tolist() == [*np.ravel(np.eye(3) + int(r["rig_key"][1])), 1.0 + int(r["rig_key"][1]), 2.0, 3.0]


def test_a_site_names_all_four_places(tmp_path):
    s = site(tmp_path)
    assert D.site_of("") is None and D.site_of(s.f) == s.d
    for bad in ({k: v for k, v in s.d.items() if k != "rigs"}, {**s.d, "bank": s.d["bank"] + "_gone"}, {**s.d, "more": s.f}):
        json.dump(bad, open(s.f, "w", encoding="utf-8"))
        with pytest.raises(SystemExit):
            D.site_of(s.f)
    assert [D.token_set(n) for n in ("nts0", "nts1", "r1s0", "r1s1", "r2", "train")] == ["nt", "nt", "r1", "r1", "r2", "train"]


def test_features_of_a_new_set_never_compute_their_own_directions(tmp_path):
    s = site(tmp_path)
    np.savez(tmp_path / "basis.npz", mu=np.zeros(1024), v=np.zeros((1024, 96)), sd=np.ones(96))
    base = ["feats", "--work", s.w, "--weights", "none", "--grid", "4x10", "--out", str(tmp_path / "o"), "--patches", "96"]
    for more in (["--site", s.f], ["--basis", str(tmp_path / "basis.npz")], ["--site", s.f, "--basis", str(tmp_path / "basis.npz"), "--patches", "64"]):
        with pytest.raises(SystemExit, match="ZZREFUSE_feats"):
            D.main(base + more)


def test_packing_needs_the_places_exactly_for_the_new_set(tmp_path):
    s = site(tmp_path)
    for name, f in (("nts0", ""), ("r2", s.f)):
        with pytest.raises(SystemExit, match="ZZREFUSE_pack"):
            D.main(["pack", "--work", s.w, "--set", name, "--probe-dir", "x", "--taniteval", "x", "--metric-cache", "x", "--site", f])


def test_a_file_name_written_on_windows_is_read(monkeypatch):
    import pathlib
    import pickle
    raw = b"\x80\x04cpathlib\nWindowsPath\n(X\x01\x00\x00\x00aX\x05\x00\x00\x00b.pkltR."
    monkeypatch.setattr(pathlib, "WindowsPath", pathlib.WindowsPath)       # put back afterwards
    if os.name != "nt":
        with pytest.raises(Exception):
            pickle.loads(raw)
    D.read_windows_records()
    p = pickle.loads(raw)
    assert (p.name, p.parts) == ("b.pkl", ("a", "b.pkl"))


def test_a_place_is_near_only_within_its_city():
    xy, c = np.array([[0.0, 0], [10, 0], [0, 0], [5, 5]]), np.array(["A", "A", "B", "C"])
    d = D.nearest(xy, c, np.array([[3.0, 4], [10, 1], [0, 0]]), np.array(["A", "A", "C"]))
    assert d[:2].tolist() == [5.0, 1.0] and np.isinf(d[2]) and d[3] == pytest.approx(50 ** 0.5)


def test_images_are_dated_by_the_turn_and_a_late_image_is_seen(tmp_path):
    for n, at in enumerate(((0, 1, 2, 3), (0, 1, 2, 4), (1, 2, 3, 4))):      # right; only the last image late; both late
        (tmp_path / str(n)).mkdir()
        s, late = site(tmp_path / str(n), at), n > 0
        D.main(["dating", "--work", s.w, "--site", s.f])
        r = json.load(open(os.path.join(s.w, "dating.json"), encoding="utf-8"))
        e = r["last_two_images_median_error_rad"]
        assert r["scenes"] == 6 and r["pass"] is (not late) and (late or e["-0.5..0"] < 0.003 < e["0..0.5"])


def test_decision_table_of_navtest():
    c = {f"K{i}": True for i in range(1, 7)}
    b = lambda d, lo: {"delta": d, "lo": lo}
    assert R.decide_navtest(b(1.0, 0.1), [], c) == "NAVTEST-PASS" and R.decide_navtest(b(1.0, 0.1), ["EP"], c) == "NAVTEST-TRADE"
    assert {R.decide_navtest(b(0.99, 0.5), w, c) for w in ([], ["NC"])} == {"NAVTEST-SHORT"}
    assert {R.decide_navtest(b(d, lo), [], c) for d, lo in ((1.5, 0.0), (1.5, -0.1), (0.5, -0.1), (-2.0, -3.0))} == {"NAVTEST-NO-CARRY"}
    assert all(R.decide_navtest(b(3.0, 2.0), [], {**c, k: False}) == "NAVTEST-NO-VERDICT" for k in c)
    assert set(R.NAV_NEXT) == {"NAVTEST-PASS", "NAVTEST-TRADE", "NAVTEST-SHORT", "NAVTEST-NO-CARRY", "NAVTEST-NO-VERDICT"}


def rows(path, toks, val, bad=None):
    with open(path, "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["", "token", "valid", "no_at_fault_collisions", "drivable_area_compliance", "ego_progress", "time_to_collision_within_bound", "comfort", "driving_direction_compliance", "score"])
        for i, t in enumerate(toks):
            w.writerow([i, t, t != bad, .1 * val[t], .2 * val[t], .3 * val[t], .4 * val[t], .5 * val[t], .6 * val[t], .7 * val[t]])
        w.writerow([len(toks), "average", True, *([9.0] * 7)])


def test_official_rows_follow_the_scenes_and_must_be_complete(tmp_path):
    f, tok = str(tmp_path / "o.csv"), np.array(["x", "y", "z"])
    v = {"x": 1.0, "y": 0.5, "z": 0.0}
    rows(f, ["z", "x", "y"], v)
    o = R.official(f, tok)
    assert np.allclose(o, 100 * np.array([[.1, .2, .4, .5, .3, .7]]) * np.array([[1.0], [.5], [0.0]]))      # NC, DAC, TTC, C, EP, PDMS
    for toks, bad in ((["z", "x"], None), (["z", "x", "y", "y"], None), (["z", "x", "y"], "y")):
        rows(f, toks, v, bad)
        with pytest.raises(SystemExit, match="ZZREFUSE_official"):
            R.official(f, tok)
    g = R.largest_gap(o, o + np.array([[0.0], [0.02], [0.009]]))
    assert g["scenes_off"] == 1 and g["largest"] == pytest.approx(0.02)


def test_picked_plans_reach_the_official_scorer_in_its_order(tmp_path, monkeypatch):
    import types
    br = types.ModuleType("taniteval.bench.navsim.bridge")
    br.knots_to_navsim = lambda k: np.concatenate([k, k.sum(-1, keepdims=True)], -1)
    for n in ("taniteval", "taniteval.bench", "taniteval.bench.navsim"):
        monkeypatch.setitem(sys.modules, n, types.ModuleType(n))
    monkeypatch.setitem(sys.modules, "taniteval.bench.navsim.bridge", br)
    g, n = np.random.default_rng(0), 4
    fan, key, tok = g.normal(size=(n, 149, 8, 2)).astype(np.float32), g.normal(size=(n, 149)), np.array(["a", "b", "c", "d"])
    pk = key.argmax(1)
    os.makedirs(tmp_path / "infer")
    np.savez(tmp_path / "pack_nts0.npz", token=tok, fan=fan, key=key, pick=pk)
    o = [2, 0, 3, 1]
    poses = lambda q: np.concatenate([q, q.sum(-1, keepdims=True)], -1)
    np.savez(tmp_path / "like.npz", token=tok[o], fingerprint=np.array(list("ptqr")), source=np.array(["precomputed"] * n), poses=poses(fan[o, pk[o]]), knots=fan[o, pk[o]], sampling=np.array([8, .5]), arm="R")
    res = np.zeros((n, 149, 3), np.float32)
    want = np.array([7, 8, 9, 10])
    res[np.arange(n), want, 1] = 99
    np.savez(tmp_path / "infer" / "PL0_nts0.npz", token=tok, res=res)
    arg = lambda run: ["seam", "--work", str(tmp_path), "--set", "nts0", "--run", run, "--like", str(tmp_path / "like.npz"), "--taniteval", str(tmp_path), "--out", str(tmp_path / f"{run}.npz")]
    for run, p in (("planner", pk), ("PL0", want)):
        R.main(arg(run))
        z = np.load(tmp_path / f"{run}.npz")
        assert z["token"].tolist() == tok[o].tolist() and z["fingerprint"].tolist() == list("ptqr") and np.array_equal(z["knots"], fan[o, p[o]]) and np.allclose(z["poses"], poses(fan[o, p[o]]), atol=1e-6)
    np.savez(tmp_path / "like.npz", **{**dict(np.load(tmp_path / "like.npz")), "token": np.array(["a", "b", "c", "e"])})
    with pytest.raises(SystemExit, match="ZZREFUSE_seam"):
        R.main(arg("PL0"))
