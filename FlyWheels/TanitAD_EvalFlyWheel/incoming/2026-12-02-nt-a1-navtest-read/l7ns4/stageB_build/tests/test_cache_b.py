"""Cache writer/reader, size per token, capture refusal."""
import numpy as np
import pytest
import torch

import l7ns4b_cache as C


def _rec(spec, seed):
    rng = np.random.default_rng(seed)
    return {k: (rng.integers(0, 2, s).astype(dt) if dt == "uint8" else rng.integers(0, 9, s).astype(dt) if dt == "int64" else rng.normal(size=s).astype("float32")) for k, (s, dt) in spec.items()}


def test_roundtrip_fp16_big_fields_and_exact_small_fields(tmp_path):
    shapes = {"kv": (4, 6), "cond": (6,), "agents": (3, 6), "agent_pad": (3,), "bev": (2, 4, 4), "phi32": (3, 5), "x32": (3, 4, 2), "idx32": (3,), "X32": (3, 9), "t": (1,)}
    spec = C.make_spec(shapes)
    assert spec["kv"][1] == spec["agents"][1] == spec["bev"][1] == "float16" and spec["cond"][1] == "float32" and spec["agent_pad"][1] == "uint8"
    w = C.CacheWriter(str(tmp_path), spec, ["a", "b", "c"])
    recs = [_rec(spec, i) for i in range(3)]
    for i, r in enumerate(recs):
        w.put(i, r)
    assert w.close()["n_done"] == 3
    rd = C.CacheReader(str(tmp_path))
    g = rd.get([2, 0])
    assert torch.equal(g["cond"][0], torch.as_tensor(recs[2]["cond"], dtype=torch.float32)) and g["agent_pad"].dtype == torch.bool
    assert torch.equal(g["kv"][0], torch.as_tensor(recs[2]["kv"].astype("float16")).float())
    assert rd.tokens == ["a", "b", "c"]


def test_unfinished_cache_is_never_read_and_non_finite_is_refused(tmp_path):
    spec = C.make_spec({"cond": (3,), "t": (1,)})
    w = C.CacheWriter(str(tmp_path), spec, ["a", "b"])
    w.put(0, {"cond": np.ones(3), "t": np.zeros(1)})
    w.close()
    with pytest.raises(ValueError, match="not written"):
        C.CacheReader(str(tmp_path))
    with pytest.raises(ValueError, match="non-finite"):
        w.put(1, {"cond": np.array([1, np.nan, 2]), "t": np.zeros(1)})
    with pytest.raises(ValueError, match="shape"):
        w.put(1, {"cond": np.ones(4), "t": np.zeros(1)})


def test_a1_bytes_per_token_matches_the_plan_estimate():
    b = C.bytes_per_token(C.make_spec(C.A1_SHAPES))
    assert 2.0e6 < b < 2.2e6, b                                    # ESTIMATED from key shapes: ~2.08 MB per token
    assert 40e9 < b * 20000 < 43e9 and 8e9 < b * 4178 < 9e9
    assert C.bytes_per_token(C.make_spec(C.A1_SHAPES, fp32_all=True, extra=C.STEP0_EXTRA)) > 3.9e6


def test_capture_refuses_an_incomplete_record():
    with pytest.raises(ValueError, match="lacks"):
        C.check_capture_complete({"kv": 1, "cond": 1, "x_path": 1, "t": 1, "agents": None, "agent_pad": 1, "bev": 1, "phi": 1, "q": 1})
