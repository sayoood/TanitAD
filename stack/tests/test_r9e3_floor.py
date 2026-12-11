"""test_r9e3_floor.py -- the EGO-ONLY FLOOR dump producer for the E3 judge's W5 (`stack/ops/r9e3_read/r9e3_floor.py`) on SYNTHETIC data.  CPU only, no model, no Thor.  E3-READ2, 2026-11-29.

  * table -> dump -> the W5 reader -> the judge's ``row_read``; the floor sits in the ``os`` slot, windows / GT / v0 come from the like-dump.
  * RED (a floor on different windows is REFUSED): a table with a window missing, an extra window, a shifted ``ws``, or a different GT clock => ``write_dump`` REFUSES and writes no manifest;
    a hand-made floor dump of other windows => the reader REFUSES (rc 2).
  * RED (not a free pass): a refcv9 arm equal to the floor reads delta 0, ``separated`` False, never separated better.
  * the floor is identical across inference seeds, each dump stamped with its own seed; the dump is the battery shape the E2 reader loads.
  * instrument pin: ``cmd_table`` calls the sealed anticheat functions (not a copy), and the sealed file still defines the ridge / lambda grid REF-1 used.
  * hold_r9_w5_floorclock (2026-11-30): the POSE CLOCK.  ``clock_window`` / ``clock_arrays`` (the per-window pose-sync shift applied to the cached track) are pinned on synthetic tracks, and a table built on the
    UNSHIFTED clock is REFUSED against a like-dump on the corrected clock (the failure this hold fixes), while the corrected-clock table is accepted.  The roll pins the NEW table and builds the dump at read time.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "ops" / "r9e3_read"
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests"), str(ROOT / "ops" / "r9e2_read"), str(OPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import test_r9_e2_families as TF  # noqa: E402
import r9_e3_verdict as V  # noqa: E402
import r9e3_floor as FL  # noqa: E402
import r9e3_readers as RDR  # noqa: E402

CLIPS = TF.DEV_CLIPS + TF.HOLD_CLIPS
ANTICHEAT = ROOT.parent / "FlyWheels" / "TanitAD_EvalFlyWheel" / "incoming" / "2026-10-27-refcv9-anticheat" / "code" / "anticheat_score.py"


def _split(tmp_path):
    j = {"DEV": {"sha12": [TF.sha12(c) for c in TF.DEV_CLIPS], "n_windows_s2": len(TF.DEV_CLIPS) * TF.NW},
         "HOLD": {"sha12": [TF.sha12(c) for c in TF.HOLD_CLIPS], "n_windows_s2": len(TF.HOLD_CLIPS) * TF.NW}}
    p = tmp_path / "split.json"
    p.write_text(json.dumps(j), encoding="utf-8")
    return p


def _like(tmp_path):
    return TF.write_dump(tmp_path / "like", CLIPS, 0.0, 1, sparse=True)


def _table(tmp_path, like, *, drop=None, extra=False, ws_shift=0, g_shift=0.0, name="floor.npz"):
    """A floor table built the way cmd_table builds it (make_table), from the like-dump's own windows, with the floor's plan = GT + a fixed 0.3 m lateral bias."""
    man = json.loads((like / "manifest.json").read_text(encoding="utf-8"))
    clip, ws, g, v0 = [], [], [], []
    for e in man["episodes"]:
        z = np.load(like / f"ep{e['file_index']:03d}.npz")
        n = len(z["ws"])
        clip += [e["file_index"]] * n
        ws += list(np.asarray(z["ws"]) + ws_shift)
        g.append(z["g"])
        v0.append(z["v0"])
    g, v0, clip, ws = np.concatenate(g), np.concatenate(v0), np.asarray(clip), np.asarray(ws)
    pos = g + np.array([0.0, 0.3], np.float32)
    if drop is not None:
        k = np.ones(len(ws), bool)
        k[drop] = False
        pos, g, v0, clip, ws = pos[k], g[k], v0[k], clip[k], ws[k]
    if extra:
        pos, g, v0, clip, ws = (np.concatenate([a, a[:1]]) for a in (pos, g, v0, clip, ws))
        ws[-1] += 1000
    tab = FL.make_table(pos, clip, ws, g + g_shift, v0, man, {"param": "DIRECT", "lambda": 0.1, "n_train": 4211, "d": 10})
    p = tmp_path / name
    FL.save_table(p, tab)
    return p


def test_table_to_dump_to_reader_and_the_judge_reads_it(tmp_path):
    like = _like(tmp_path)
    tp = _table(tmp_path, like)
    docs = [FL.write_dump(tp, like, tmp_path / "fd" / f"s{s}", s, expect_n=None) for s in (0, 1)]
    assert [d["inference_seed"] for d in docs] == [0, 1] and all(d["n_windows"] == 11 * TF.NW for d in docs)
    z0, z1 = np.load(tmp_path / "fd" / "s0" / "ep000.npz"), np.load(tmp_path / "fd" / "s1" / "ep000.npz")
    assert np.array_equal(z0["os"], z1["os"]), "the floor has no sampler: identical across inference seeds"
    zl = np.load(like / "ep000.npz")
    assert np.array_equal(z0["g"], zl["g"]) and np.array_equal(z0["ws"], zl["ws"]) and np.allclose(z0["os"], zl["g"] + np.array([0.0, 0.3], np.float32))
    arm = TF.write_dump(tmp_path / "arm", CLIPS, 0.02, 3, sparse=True)                                       # a "refcv9" within 2 cm noise of the truth
    split = _split(tmp_path)
    out = tmp_path / "egofloor_s0.json"
    assert RDR.main(["egofloor", "--a-dump", str(arm), "--b-dump", str(tmp_path / "fd" / "s0"), "--seed", "0", "--split", str(split), "--out", str(out)]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["split"] == "all" and d["infer_seed"] == 0 and d["n_windows_paired"] == 11 * TF.NW and set(d["rows"]) == {"ade_m", "LONGITUDINAL", "LATERAL", "TACTICAL"}
    r = V.row_read(d["rows"]["ade_m"], None, "ade_m")
    assert r["ok"] and r["delta"] < 0 and r["separated_better"], r                                         # an arm closer to the truth than a 0.3 m-biased floor is separated better
    loaded, prov = V.load_doc(out, "egofloor", "all", "T1", seed=0)
    assert loaded["split"] == "all" and prov["tier"].startswith("T1")


def test_RED_an_arm_equal_to_the_floor_is_never_separated_better(tmp_path):
    like = _like(tmp_path)
    tp = _table(tmp_path, like)
    FL.write_dump(tp, like, tmp_path / "fd" / "s0", 0, expect_n=None)
    split = _split(tmp_path)
    out = tmp_path / "o.json"
    assert RDR.main(["egofloor", "--a-dump", str(tmp_path / "fd" / "s0"), "--b-dump", str(tmp_path / "fd" / "s0"), "--seed", "0", "--split", str(split), "--out", str(out)]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    r = V.row_read(d["rows"]["ade_m"], None, "ade_m")
    assert r["delta"] == 0.0 and not r["separated"] and not r["separated_better"]


@pytest.mark.parametrize("kw, why", [({"drop": 5}, "a window the like-dump holds is missing from the table"),
                                     ({"extra": True}, "the table holds a window the like-dump does not"),
                                     ({"ws_shift": 1}, "every ws shifted by one frame"),
                                     ({"g_shift": 0.5}, "another label clock: GT differs from the like-dump's")])
def test_RED_a_floor_table_on_different_windows_is_refused(tmp_path, kw, why):
    like = _like(tmp_path)
    tp = _table(tmp_path, like, **kw)
    with pytest.raises(SystemExit) as e:
        FL.write_dump(tp, like, tmp_path / "fd" / "s0", 0, expect_n=None)
    assert "REFUSED" in str(e.value), why
    assert not (tmp_path / "fd" / "s0" / "manifest.json").exists(), "a refused dump must not leave a manifest the roll could pick up"
    assert FL.main(["dump", "--table", str(tp), "--like-dump", str(like), "--out-root", str(tmp_path / "root")]) == 2


def test_RED_the_default_window_count_is_eval139_s2(tmp_path):
    like = _like(tmp_path)
    tp = _table(tmp_path, like)
    with pytest.raises(SystemExit) as e:
        FL.write_dump(tp, like, tmp_path / "fd" / "s0", 0)                                                    # default expect_n = 4,754
    assert "4754" in str(e.value)


def test_RED_the_reader_refuses_a_hand_made_floor_dump_of_other_windows(tmp_path):
    arm = TF.write_dump(tmp_path / "arm", CLIPS, 0.02, 3, sparse=True)
    bad = TF.write_dump(tmp_path / "badfloor", CLIPS, 0.3, 4, sparse=True, drop_last_of="clipH1")
    split = _split(tmp_path)
    assert RDR.main(["egofloor", "--a-dump", str(arm), "--b-dump", str(bad), "--seed", "0", "--split", str(split), "--out", str(tmp_path / "o.json")]) == 2
    assert not (tmp_path / "o.json").exists()


def test_make_table_refuses_a_clip_index_the_reference_manifest_does_not_know(tmp_path):
    like = _like(tmp_path)
    man = json.loads((like / "manifest.json").read_text(encoding="utf-8"))
    with pytest.raises(SystemExit):
        FL.make_table(np.zeros((1, 4, 2)), [999], [7], np.zeros((1, 4, 2)), [1.0], man, {})
    with pytest.raises(SystemExit):
        FL.make_table(np.zeros((2, 4, 2)), [0, 0], [7, 7], np.zeros((2, 4, 2)), [1.0, 1.0], man, {})         # duplicate window key


def test_the_wrong_grid_is_refused(tmp_path):
    like = TF.write_dump(tmp_path / "dense", CLIPS, 0.0, 1, sparse=False)                                      # dt 0.1, K 20: not the 0.5 s x 4 grid the floor's slots sit on
    man = json.loads((like / "manifest.json").read_text(encoding="utf-8"))
    tab = FL.make_table(np.zeros((1, 4, 2)), [0], [7], np.zeros((1, 4, 2)), [1.0], man, {})
    p = tmp_path / "t.npz"
    FL.save_table(p, tab)
    with pytest.raises(SystemExit) as e:
        FL.write_dump(p, like, tmp_path / "fd", 0, expect_n=None)
    assert "0.5 s" in str(e.value)


def test_instrument_is_the_sealed_anticheat_code_not_a_copy():
    src = (OPS / "r9e3_floor.py").read_text(encoding="utf-8")
    for call in ("A.build_data(", "A.fit_floor(", "A.floor_predict(", "A.floor_known_value_controls("):
        assert call in src, call
    assert "def ridge_fit" not in src and "def fit_floor" not in src, "the floor must be imported from anticheat_score.py, never re-implemented"
    assert FL.PUBLISHED_N_TRAIN_S2 == 4211 and FL.PUBLISHED_D == 10 and FL.SLOTS_S2 == (0, 1, 2, 3) and FL.EXPECT_N_WINDOWS == 4754


@pytest.mark.skipif(not ANTICHEAT.is_file(), reason="the sealed anticheat_score.py is not in this tree")
def test_the_sealed_floor_definition_is_what_ref1_used():
    t = ast.parse(ANTICHEAT.read_text(encoding="utf-8"))
    fns = {n.name for n in t.body if isinstance(n, ast.FunctionDef)}
    assert {"build_data", "fit_floor", "floor_predict", "floor_known_value_controls", "ridge_fit", "ridge_pred"} <= fns
    lam = [n.value for n in t.body if isinstance(n, ast.Assign) and any(getattr(x, "id", "") == "LAMBDAS" for x in n.targets)]
    assert lam and ast.literal_eval(lam[0]) == (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
    src = ANTICHEAT.read_text(encoding="utf-8")
    assert "min(lim,40)" in src and "[1, v0, a0, omega0, v0*omega0, v0^2, a0*v0" in src and "A6 train139" in src


def _src(name):
    return (OPS / name).read_text(encoding="utf-8")


OLD_TABLE_SHA = "99cabded866a73251c65a21bfdb90dcaea4d9ee1d28e6b35ebe16d3556117b9a"      # REF-1's unshifted table (hold_r9_e3read2): must no longer be pinned
NEW_TABLE_SHA = "d5bc28ed93c84c65cae474713fc08c08b92fe97273ae81e30652bb67b36eac78"      # FLOOR_S2_eval139_corrclock.npz (hold_r9_w5_floorclock)


def test_roll_pins_the_corrected_clock_table_and_refuses_before_the_lock():
    s = _src("r9e3_roll.sh")
    assert "FLOOR-MISSING" in s and "FLOOR-SHA" in s and "floor_table_sha256" in s and s.index("FLOOR-MISSING") < s.index('take_lock "$LOCK_MAX_S"'), "the table is a PRE-LOCK input"
    assert s.index("FLOOR-SHA") < s.index('take_lock "$LOCK_MAX_S"')
    assert NEW_TABLE_SHA in s and OLD_TABLE_SHA not in s, "the roll must pin the CORRECTED-clock table, never REF-1's unshifted one"
    assert "R9E3_FLOOR_TABLE" in s and "FLOOR_S2_eval139_corrclock.npz" in s


def test_roll_builds_the_floor_dump_at_read_time_from_its_own_R8_dump():
    s = _src("r9e3_roll.sh")
    i_r8, i_fd, i_cb = s.index('roll_arm R8 "$RUN8/$CK"'), s.index('"$OPS/r9e3_floor.py" dump'), s.index('CBD="$OUT/E3_R9_camblind"')
    assert i_r8 < i_fd < i_cb, "the floor dump comes right after the R8 roll and before the camera-blind roll (fail fast, numpy only)"
    assert '--like-dump "$OUT/E3_R8_pf/dump_s$S"' in s and '--table "$FLOOR_TABLE"' in s and '--seeds "$S"' in s
    assert "FLOOR-DUMP-FAILED" in s and "FLOOR-DUMP-DONE" in s
    assert 'FLOOR_ROOT="${R9E3_FLOOR_DUMP_ROOT:-$OUT/floor_dump}"' in s, "R9E3_FLOOR_DUMP_ROOT is an OUTPUT dir now"
    assert "EGOFLOOR-MISSING" not in s, "W5 is no longer optional: the dump is always built"
    assert '"$OPS/r9e3_readers.py" egofloor --a-dump "$OUT/E3_R9_pf/dump_s$S" --b-dump "$FLOOR_ROOT/s$S"' in s


def test_the_thor_env_names_the_corrected_table():
    e = _src("r9e3_read_env.thor.sh")
    assert "R9E3_FLOOR_TABLE" in e and "FLOOR_S2_eval139_corrclock.npz" in e and "floor_table" in e


def test_the_instrument_is_still_the_sealed_one_and_the_clock_builder_wraps_it():
    src = _src("r9e3_floor.py")
    for call in ("A.build_data(", "A.fit_floor(", "A.floor_predict(", "A.floor_known_value_controls(", "build_data_clock("):
        assert call in src, call
    assert "def build_data_clock" in src and 'shift=(clock == "corrected")' in src
    assert FL.CLOCKS == ("corrected", "unshifted", "unshifted-emulated") and FL.W_OBS == 8 and FL.G_HORIZONS == (5, 10, 15, 20) and FL.GT_MAX_ROWS == 60


# ---------------------------------------------------------------------------------------------------------------- the pose clock on synthetic tracks
def _track(T=60):
    """A smooth ego track (x, y, yaw, v) on a 0.1 s grid: accelerating along a gentle curve."""
    t = np.arange(T) * 0.1
    v = 8.0 + 0.8 * t + 0.3 * np.sin(t)
    yaw = 0.05 * t + 0.01 * t * t
    x = np.cumsum(v * np.cos(yaw) * 0.1)
    y = np.cumsum(v * np.sin(yaw) * 0.1)
    return np.stack([x, y, yaw, v], 1).astype(np.float32)


def test_clock_window_zero_shift_is_the_stored_track_and_a_shift_is_a_linear_resample():
    ep = _track()
    now = 12
    r0 = FL.clock_window(ep, now, 0.0)
    assert np.array_equal(r0["win"], ep[now - 7:now + 1]) and np.array_equal(r0["pose_last"], ep[now]), "an integer row position returns the stored rows bit-exactly"
    s = 0.3
    r1 = FL.clock_window(ep, now, s)
    want_last = ep[now].astype(np.float64) * (1 - s) + ep[now + 1].astype(np.float64) * s
    assert np.allclose(r1["pose_last"], want_last, atol=1e-5), "pose_last is the NOW row re-sampled s rows later"
    assert r1["win"].shape == (8, 4) and r1["g"].shape == (4, 2)
    assert np.abs(r1["g"] - r0["g"]).max() > 1e-3, "a 0.3-row shift moves g by centimetres at 10 m/s: the clock is not a no-op"
    assert r1["gt_max"] != r0["gt_max"]
    assert r0["gt_max"] == float(ep[now + 1:now + 61, 3].max())                                              # rows now+1..now+60 (valid rows only)
    with pytest.raises(SystemExit):
        FL.clock_window(ep, 3, 0.0)                                                                          # an observed window of 8 rows does not fit
    with pytest.raises(SystemExit):
        FL.clock_window(ep, len(ep) - 5, 0.0)                                                                # the 2 s GT horizon does not fit


def _sidecar_dump(tmp_path, n_eps=3, T=60, delta_us=20000):
    """A tiny banked-tree dump dir (manifest + decisions/ep_poses) and a pose-sync sidecar that covers it (raw_offset 2)."""
    from tanitad.data import pose_sync as PSY
    d = tmp_path / "dump"
    (d / "decisions").mkdir(parents=True)
    eps, rows = [], []
    for fi in range(n_eps):
        ep = _track(T) + np.array([fi, 0, 0, 0], np.float32)
        np.savez(d / "decisions" / f"ep{fi:03d}.npz", ep_poses=ep, ws=np.arange(7, 30))
        eps.append({"file_index": fi, "episode_index": fi, "clip_id": f"clip{fi}", "episode_id": 1000 + fi, "n_windows": 23})
        rows.append({"sid": 1000 + fi, "dt_s": 0.1, "delta_us": [int(delta_us * (1 + (k % 3) / 3)) for k in range(T + 2)]})
    (d / "manifest.json").write_text(json.dumps({"episodes": eps, "grid": {"dt_s": 0.5, "k": 4}}), encoding="utf-8")
    sc = tmp_path / "sidecar.jsonl"
    PSY.write_pose_sync_sidecar(str(sc), rows, {})
    return d, sc, rows


def test_clock_arrays_applies_the_sidecar_shift_per_window_and_refuses_an_uncovered_or_mismatched_episode(tmp_path):
    from tanitad.data import pose_sync as PSY
    d, sc, rows = _sidecar_dump(tmp_path)
    clip, ws = np.array([0, 0, 1, 2]), np.array([10, 11, 20, 15])
    a = FL.clock_arrays(d, clip, ws, sc, shift=True)
    b = FL.clock_arrays(d, clip, ws, sc, shift=False)
    assert np.all(b["s_rows"] == 0.0) and np.all(a["s_rows"] > 0.0)
    for i, (c, w) in enumerate(zip(clip, ws)):
        ep = np.load(d / "decisions" / f"ep{int(c):03d}.npz")["ep_poses"]
        s = rows[int(c)]["delta_us"][int(w) + 2] / 1e6 / 0.1                                                  # delta[now + raw_offset] / dt_s, raw_offset = len(sidecar) - len(track) = 2
        assert abs(a["s_rows"][i] - s) < 1e-9
        r = FL.clock_window(ep, int(w), s)
        assert np.array_equal(a["win"][i], r["win"]) and np.array_equal(a["g"][i], r["g"]) and a["gt_max"][i] == r["gt_max"]
        assert np.array_equal(b["win"][i], ep[int(w) - 7:int(w) + 1])
    assert np.abs(a["g"] - b["g"]).max() > 1e-3
    sc2 = tmp_path / "sidecar_partial.jsonl"
    PSY.write_pose_sync_sidecar(str(sc2), rows[:2], {})                                                       # episode 2 is not covered
    with pytest.raises(SystemExit) as e:
        FL.clock_arrays(d, clip, ws, sc2, shift=True)
    assert "not covered" in str(e.value)
    sc3 = tmp_path / "sidecar_short.jsonl"
    PSY.write_pose_sync_sidecar(str(sc3), [{"sid": r["sid"], "dt_s": 0.1, "delta_us": r["delta_us"][:30]} for r in rows], {})   # a sidecar built on another timeline (fewer rows than the track)
    with pytest.raises(SystemExit) as e:
        FL.clock_arrays(d, clip, ws, sc3, shift=True)
    assert "another timeline" in str(e.value)


def _like_from_clock(tmp_path, d, sc, shift, name):
    """A battery-format like-dump whose g / v0 come from the requested clock (what the loader writes for that clock)."""
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    out = tmp_path / name
    out.mkdir()
    for e in man["episodes"]:
        ws = np.arange(8, 25)
        a = FL.clock_arrays(d, np.full(len(ws), e["file_index"]), ws, sc, shift=shift)
        np.savez_compressed(out / f"ep{e['file_index']:03d}.npz", g=a["g"].astype(np.float32), os=a["g"].astype(np.float32), ws=ws, v0=a["pose_last"][:, 3].astype(np.float32),
                            eid=np.array([e["file_index"]]), clip_index=np.array([e["file_index"]]))
    (out / "manifest.json").write_text(json.dumps({"episodes": man["episodes"], "grid": {"dt_s": 0.5, "k": 4}}), encoding="utf-8")
    return out


def _table_from_like(tmp_path, like, name):
    man = json.loads((like / "manifest.json").read_text(encoding="utf-8"))
    clip, ws, g, v0 = [], [], [], []
    for e in man["episodes"]:
        z = np.load(like / f"ep{e['file_index']:03d}.npz")
        clip += [e["file_index"]] * len(z["ws"])
        ws += z["ws"].tolist()
        g.append(z["g"])
        v0.append(z["v0"])
    g, v0 = np.concatenate(g), np.concatenate(v0)
    tab = FL.make_table(g + np.array([0.0, 0.2], np.float32), clip, ws, g, v0, man, {"param": "DIRECT", "lambda": 0.1, "n_train": 4212, "d": 10})
    p = tmp_path / name
    FL.save_table(p, tab)
    return p


def test_RED_a_table_on_the_unshifted_clock_is_refused_against_a_corrected_clock_dump_and_the_corrected_table_is_accepted(tmp_path):
    d, sc, _ = _sidecar_dump(tmp_path, delta_us=30000)
    like_corr = _like_from_clock(tmp_path, d, sc, True, "like_corr")
    like_old = _like_from_clock(tmp_path, d, sc, False, "like_old")
    t_corr = _table_from_like(tmp_path, like_corr, "t_corr.npz")
    t_old = _table_from_like(tmp_path, like_old, "t_old.npz")
    gd = max(float(np.abs(np.load(like_corr / f"ep{i:03d}.npz")["g"] - np.load(like_old / f"ep{i:03d}.npz")["g"]).max()) for i in range(3))
    assert gd > FL.G_ATOL * 100, "the synthetic clocks must differ by far more than G_ATOL, as the real ones do (0.19 m)"
    doc = FL.write_dump(t_corr, like_corr, tmp_path / "ok" / "s0", 0, expect_n=None)
    assert doc["n_windows"] == 3 * 17 and (tmp_path / "ok" / "s0" / "manifest.json").exists()
    with pytest.raises(SystemExit) as e:                                                                       # the REF-1-style table against the E3-style dump: the failure this hold fixes
        FL.write_dump(t_old, like_corr, tmp_path / "bad" / "s0", 0, expect_n=None)
    assert "REFUSED" in str(e.value) and "GT disagreement" in str(e.value)
    assert not (tmp_path / "bad" / "s0" / "manifest.json").exists()
    with pytest.raises(SystemExit):                                                                            # and the other way round: the corrected table against an unshifted dump
        FL.write_dump(t_corr, like_old, tmp_path / "bad2" / "s0", 0, expect_n=None)
    assert FL.main(["dump", "--table", str(t_old), "--like-dump", str(like_corr), "--out-root", str(tmp_path / "root2"), "--seeds", "0"]) == 2
    assert not (tmp_path / "root2" / "s0" / "manifest.json").exists()


def test_dump_writes_only_the_requested_seeds(tmp_path):
    like = _like(tmp_path)
    tp = _table(tmp_path, like)
    docs = FL.write_root(tp, like, tmp_path / "fd", seeds=(1,), expect_n=None)
    assert [x["inference_seed"] for x in docs] == [1] and (tmp_path / "fd" / "s1" / "manifest.json").exists() and not (tmp_path / "fd" / "s0").exists()
