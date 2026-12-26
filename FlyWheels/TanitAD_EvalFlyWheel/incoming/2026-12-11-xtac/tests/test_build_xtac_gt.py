"""build_xtac_gt on synthetic NavSim agent inputs, with the REAL family tagger (needs ``stack/`` and ``taniteval/`` under the tree; skipped otherwise)."""
import gzip
import json
import math
import os

import numpy as np
import pytest

import conftest as CF
import tac_probe as TP

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(CF.ROOT, "taniteval", "taniteval")), reason="no taniteval under the tree")
import build_xtac_gt as G  # noqa: E402


def future(kind):
    t = np.arange(1, 9) * 0.5
    if kind == "steady":
        x, y = 10.0 * t, 0 * t
    elif kind == "accel":
        v = 6.0 + 4.0 * t
        x, y = np.cumsum(v * 0.5), 0 * t
    elif kind == "brake":
        v = np.clip(10.0 - 2.6 * t, 0.0, None)
        x, y = np.cumsum(v * 0.5), 0 * t
    elif kind == "left":
        th = np.cumsum(np.full(8, 0.28))
        x, y = np.cumsum(5.0 * np.cos(th)), np.cumsum(5.0 * np.sin(th))
    elif kind == "right":
        th = -np.cumsum(np.full(8, 0.28))
        x, y = np.cumsum(5.0 * np.cos(th)), np.cumsum(5.0 * np.sin(th))
    return np.stack([x, y, np.zeros(8)], 1).tolist()


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("gt"))
    kinds = ["steady", "accel", "brake", "left", "right", "steady"] * 4
    toks = {f"t{i:02d}": {"log_name": f"log{i // 2}", "human_future_poses": future(k)} for i, k in enumerate(kinds)}
    toks["t05"]["human_future_poses"] = None                            # an untagged token
    inp = os.path.join(d, "inputs.json.gz")
    json.dump({"tokens": toks}, gzip.open(inp, "wt", encoding="utf-8"))
    tf = os.path.join(d, "sample.json")
    json.dump({"tokens": sorted(toks)}, open(tf, "w"))
    assert G.main(["--inputs", inp, "--tokens-file", tf, "--out-dir", d, "--tree", CF.ROOT]) == 0
    return d, kinds


def test_goal2_is_row_3_and_the_tags_follow_the_geometry(built):
    d, kinds = built
    g = TP.GT(os.path.join(d, "xtac_gt.npz"))
    z = np.load(os.path.join(d, "xtac_gt.npz"))
    for i, t in enumerate(g.tokens):
        k = kinds[int(t[1:])]
        if t == "t05":
            assert g.lat3[i] == -1 and g.lon6[i] == -1 and np.isnan(g.goal2[i]).all()
            continue
        assert np.allclose(g.goal2[i], np.asarray(future(k))[3, :2])
        assert g.lat3[i] == {"left": 1, "right": 2}.get(k, 0), (t, k, g.lat3[i])
        assert g.lon6[i] == {"accel": 5, "brake": 2}.get(k, 1), (t, k, g.lon6[i])
    assert bool(z["six_s_available"]) is False and np.isnan(z["cons4"]).all()
    assert str(z["definition"]).startswith("O-HYP4")


def test_donor_derangement_self_subset_and_record(built):
    d, _ = built
    g = TP.GT(os.path.join(d, "xtac_gt.npz"))                              # the constructor re-checks C5
    rec = json.load(open(os.path.join(d, "GT_RECORD.json")))
    st = json.load(open(os.path.join(d, "tokens_self.json")))["tokens"]
    logs = sorted(set(g.logs))
    assert set(g.logs[g.row(t)] for t in st) == set(logs[::10]) and rec["n_untagged"] == 1 and rec["six_s_available"] is False
    assert rec["C5_derangement"]["fixed_points"] == 0 and len(json.load(open(os.path.join(d, "tokens_sample.json")))["tokens"]) == 24


def test_a_sample_token_missing_from_the_inputs_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        G.build({"a": {"log_name": "l", "human_future_poses": future("steady")}}, ["a", "b"])


def _still():
    k = np.arange(1, 9)
    return np.stack([0.0375 * k, 0 * k, np.zeros(8)], 1).tolist()      # 0.3 m in 4 s, constant speed


def test_a_standing_ego_tagged_steady_keeps_lat_but_its_lon_is_not_forced(monkeypatch):
    """MM 2026-12-10 (PREREG_XTAC Q3). RED arm: with the rule switched off (STILL_M = 0) the standing ego is forced to CRUISE."""
    G._add_tree(CF.ROOT)
    doc = {"a": {"log_name": "l1", "human_future_poses": _still()}, "b": {"log_name": "l2", "human_future_poses": future("steady")}}
    g = G.build(doc, ["a", "b"])
    assert int(g["kin3_lon"][0]) == G.KIN3_STEADY, "the fixture must exercise the STEADY branch"
    assert bool(g["still"][0]) and not bool(g["still"][1])
    assert int(g["lon6"][0]) == -1 and int(g["lat3"][0]) == 0
    assert int(g["lon6"][1]) == G.LON6.index("CRUISE")
    monkeypatch.setattr(G, "STILL_M", 0.0)
    g0 = G.build(doc, ["a", "b"])
    assert int(g0["lon6"][0]) == G.LON6.index("CRUISE")


def test_path_len_prepends_the_origin():
    xy = np.array([[[3.0, 4.0]] + [[3.0, 4.0]] * 7])
    assert np.allclose(G.path_len(xy), [5.0])
