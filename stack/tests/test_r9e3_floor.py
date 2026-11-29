"""test_r9e3_floor.py -- the EGO-ONLY FLOOR dump producer for the E3 judge's W5 (`stack/ops/r9e3_read/r9e3_floor.py`) on SYNTHETIC data.  CPU only, no model, no Thor.  E3-READ2, 2026-11-29.

  * table -> dump -> the W5 reader -> the judge's ``row_read``; the floor sits in the ``os`` slot, windows / GT / v0 come from the like-dump.
  * RED (a floor on different windows is REFUSED): a table with a window missing, an extra window, a shifted ``ws``, or a different GT clock => ``write_dump`` REFUSES and writes no manifest;
    a hand-made floor dump of other windows => the reader REFUSES (rc 2).
  * RED (not a free pass): a refcv9 arm equal to the floor reads delta 0, ``separated`` False, never separated better.
  * the floor is identical across inference seeds, each dump stamped with its own seed; the dump is the battery shape the E2 reader loads.
  * instrument pin: ``cmd_table`` calls the sealed anticheat functions (not a copy), and the sealed file still defines the ridge / lambda grid REF-1 used.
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


def test_roll_pins_the_floor_table_and_refuses_before_the_lock():
    s = (OPS / "r9e3_roll.sh").read_text(encoding="utf-8")
    assert "FLOOR-MISSING" in s and "floor_table_sha256" in s and s.index("FLOOR-MISSING") < s.index('take_lock "$LOCK_MAX_S"'), "the floor dump is a PRE-LOCK input"
    assert "99cabded866a73251c65a21bfdb90dcaea4d9ee1d28e6b35ebe16d3556117b9a" in s
