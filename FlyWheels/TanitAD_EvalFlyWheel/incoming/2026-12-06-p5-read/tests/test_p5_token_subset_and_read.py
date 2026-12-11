"""CPU tests: corridor geometry on synthetic frames (known values + a mutation control) and the reader's refusals/plumbing."""
import gzip, hashlib, json, os, sys
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import p5_token_subset as S  # noqa: E402
import p5_read as R  # noqa: E402


def frame(tok, x, names_boxes):
    return {"token": tok, "ego2global_translation": [x, 0.0, 0.0], "ego2global_rotation": [1, 0, 0, 0],
            "anns": {"gt_names": [n for n, _ in names_boxes],
                     "gt_boxes": np.array([b for _, b in names_boxes], float).reshape(-1, 7)}}


def box(x, y, l=1.0, w=1.0):  # gt_boxes layout used by the script: x, y, z, l, w, h, yaw
    return [x, y, 0, l, w, 1, 0.0]


def log(static_y, name="traffic_cone", dx=0.0):
    ann0 = [(name, box(10 + dx, static_y))]
    return [frame("t0", 0.0, ann0)] + [frame(f"t{k}", 2.0 * k, []) for k in range(1, 9)]


def test_cone_on_path_is_in_2m_and_1m():
    d2, d1, n, sk = S.scan_log(log(0.0), ["t0"])
    assert (d2, d1, n) == (["t0"], ["t0"], 1)


def test_cone_1p5m_beside_is_2m_only():
    d2, d1, _, _ = S.scan_log(log(2.0), ["t0"])  # box half-width .5 -> 1.5 m from path
    assert d2 == ["t0"] and d1 == []


def test_cone_far_and_vehicle_on_path_are_out():
    assert S.scan_log(log(6.0), ["t0"])[0] == []
    assert S.scan_log(log(0.0, name="vehicle"), ["t0"])[0] == []  # MUTATION CONTROL: same geometry, non-static class


def test_ego_footprint_object_dropped():
    assert S.scan_log(log(0.0, dx=-9.0), ["t0"])[0] == []  # centre at x=1 inside (-1,4),|y|<1


def test_sha_is_order_free():
    assert S.sha_of(["b", "a"]) == hashlib.sha256(b"a\nb").hexdigest()


class FakeCI:
    AGG_SINGLE_STAGE = "single"
    def paired_log_cluster_bootstrap(self, a, b, cl, **k):
        return {"delta": float(np.mean(np.array(a) - np.array(b))), "n": len(a), "clusters": len(set(cl))}


def _csv(vals):
    return {t: {m: v for m in R.COLS} for t, v in vals.items()}


def test_read_plumbing_and_refusals(tmp_path):
    toks = [f"{i:016x}" for i in range(6)]
    sub = sorted(toks[:2])
    sj = {"corridor_2m": {"tokens": sub, "count": 2, "sha256": hashlib.sha256("\n".join(sub).encode()).hexdigest()}}
    sp = tmp_path / "s.json"; sp.write_text(json.dumps(sj))
    ip = tmp_path / "i.json.gz"
    with gzip.open(ip, "wt") as f:
        json.dump({"tokens": {t: {"log_name": f"L{i % 3}"} for i, t in enumerate(toks)}}, f)
    ctl = _csv({t: 1.0 for t in toks}); arm = _csv({t: (0.5 if t == toks[0] else 1.0) for t in toks})
    out = R.read(FakeCI(), str(ip), str(sp), (ctl, ctl), {"A": (arm, arm)}, metrics=("NC",))
    assert out["n_corridor"] == 2 and out["n_complement"] == 4
    assert out["arms"]["A"]["s0"]["corridor"]["NC"]["delta"] == pytest.approx(-0.25)
    assert out["arms"]["A"]["s0"]["complement"]["NC"]["delta"] == 0.0
    assert out["headroom_gate_A1XC_corridor_NC_lt_1"] == {"s0": 0, "s1": 0, "rule": out["headroom_gate_A1XC_corridor_NC_lt_1"]["rule"]}
    bad = _csv({t: 1.0 for t in toks[:5]})
    with pytest.raises(SystemExit):
        R.read(FakeCI(), str(ip), str(sp), (ctl, ctl), {"A": (bad, bad)}, metrics=("NC",))
    sj["corridor_2m"]["sha256"] = "0" * 64; sp.write_text(json.dumps(sj))
    with pytest.raises(SystemExit):
        R.load_subset(str(sp))
