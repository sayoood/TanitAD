"""test_make_gate_ckpt.py -- CPU, tiny synthetic checkpoints. Arms: pass / deliberate regression (a mutated other tensor) / missing key /
control (the GL value round-trips) / plus refusals the brief implies (non-scalar target, wrong source value, existing out, dtype)."""
import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_gate_ckpt as M  # noqa: E402

KEY = "model.core.decoder.navc_gate"


def _ckpt():
    g = torch.Generator().manual_seed(0)
    return {"model": {"core.decoder.navc_gate": torch.tensor([0.183394]), "goal_gate": torch.tensor(0.28107),
                      "core.w": torch.randn(4, 3, generator=g), "core.b": torch.arange(5, dtype=torch.int64),
                      "core.h": torch.randn(2, generator=g).to(torch.bfloat16)},
            "step": 36000, "cfg": {"name": "d1", "lr": 1e-4}, "lst": [torch.ones(2), 7]}


@pytest.fixture
def src(tmp_path):
    p = tmp_path / "src.pt"
    torch.save(_ckpt(), p)
    return str(p)


def test_pass_overwrites_only_target(src, tmp_path):
    out, sc = str(tmp_path / "o.pt"), str(tmp_path / "o.json")
    s = M.make(src, out, KEY, 3.0, expect_old=0.183394, sidecar=sc)
    back = torch.load(out, weights_only=False)
    assert back["model"]["core.decoder.navc_gate"].item() == 3.0
    assert back["model"]["core.decoder.navc_gate"].shape == (1,)
    ref = _ckpt()
    for k in ("goal_gate", "core.w", "core.b", "core.h"):
        assert torch.equal(back["model"][k], ref["model"][k]) and back["model"][k].dtype == ref["model"][k].dtype
    assert back["step"] == 36000 and back["cfg"] == ref["cfg"] and back["lst"][1] == 7
    assert s["n_tensors_checked_equal"] == 5          # goal_gate, w, b, h, lst[0]; the target is excluded
    j = json.load(open(sc))
    assert j["src_sha256"] == M.sha256_file(src) and j["out_sha256"] == M.sha256_file(out) and j["key"] == KEY
    assert abs(j["old_value"] - 0.183394) < 1e-7 and j["new_value"] == 3.0


def test_main_exit_codes(src, tmp_path):
    assert M.main(["--src", src, "--out", str(tmp_path / "a.pt"), "--key", KEY, "--value", "10"]) == 0
    assert M.main(["--src", src, "--out", str(tmp_path / "b.pt"), "--key", "model.nope", "--value", "10"]) == 3


def test_regression_mutated_other_tensor_is_refused(src, tmp_path, monkeypatch):
    """Deliberate regression: make the written file differ in ANOTHER tensor (a shared-storage / buggy-writer stand-in). Must be REFUSED, nothing left."""
    real_save = torch.save

    def bad_save(obj, f, *a, **k):
        obj["model"]["core.w"] = obj["model"]["core.w"] + 1e-6
        return real_save(obj, f, *a, **k)
    monkeypatch.setattr(torch, "save", bad_save)
    out = str(tmp_path / "bad.pt")
    with pytest.raises(M.Refused, match="core.w"):
        M.make(src, out, KEY, 3.0)
    assert not os.path.exists(out) and not os.path.exists(out + ".part")


def test_regression_dtype_change_and_extra_key_refused(src, tmp_path, monkeypatch):
    real_save = torch.save

    def bad_save(obj, f, *a, **k):
        obj["model"]["core.h"] = obj["model"]["core.h"].float()
        return real_save(obj, f, *a, **k)
    monkeypatch.setattr(torch, "save", bad_save)
    with pytest.raises(M.Refused, match="dtype"):
        M.make(src, str(tmp_path / "d.pt"), KEY, 3.0)

    def extra_save(obj, f, *a, **k):
        obj["model"]["extra"] = torch.zeros(1)
        return real_save(obj, f, *a, **k)
    monkeypatch.setattr(torch, "save", extra_save)
    with pytest.raises(M.Refused, match="key set"):
        M.make(src, str(tmp_path / "e.pt"), KEY, 3.0)


def test_missing_key_refused(src, tmp_path):
    with pytest.raises(M.Refused, match="does not exist"):
        M.make(src, str(tmp_path / "m.pt"), "model.core.decoder.navc_gat", 3.0)
    assert not os.path.exists(str(tmp_path / "m.pt"))


def test_non_scalar_and_non_tensor_target_refused(src, tmp_path):
    with pytest.raises(M.Refused, match="numel"):
        M.make(src, str(tmp_path / "n.pt"), "model.core.w", 1.0)
    with pytest.raises(M.Refused, match="not a tensor"):
        M.make(src, str(tmp_path / "n2.pt"), "step", 1.0)


def test_control_gl_roundtrips_bit_identical(src, tmp_path):
    """CONTROL: --value keep (the GL arm) writes the source scalar back; every tensor, target included, is torch.equal to the source."""
    out = str(tmp_path / "gl.pt")
    s = M.make(src, out, KEY, "keep", expect_old=0.183394)
    a, b = torch.load(src, weights_only=False), torch.load(out, weights_only=False)
    assert torch.equal(a["model"]["core.decoder.navc_gate"], b["model"]["core.decoder.navc_gate"])
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    assert s["old_value"] == s["new_value"] and s["n_tensors_checked_equal"] == 5


def test_zero_and_float_value_exact_in_dtype(src, tmp_path):
    for v in (0.0, 1.0, 10.0, 0.183394):
        out = str(tmp_path / f"v{v}.pt")
        s = M.make(src, out, KEY, v)
        assert s["new_value"] == float(torch.tensor(v, dtype=torch.float32).item())


def test_wrong_source_value_and_existing_out_refused(src, tmp_path):
    with pytest.raises(M.Refused, match="wrong checkpoint"):
        M.make(src, str(tmp_path / "w.pt"), KEY, 3.0, expect_old=0.5)
    out = tmp_path / "ex.pt"
    out.write_bytes(b"x")
    with pytest.raises(M.Refused, match="exists"):
        M.make(src, str(out), KEY, 3.0)
    assert out.read_bytes() == b"x"
    with pytest.raises(M.Refused, match="is the source"):
        M.make(src, src, KEY, 3.0)


class _Cfg:                     # module-level: picklable; no __eq__ (identity equality), like a plain config object
    def __init__(self, lr):
        self.lr, self.t = lr, torch.ones(2)


def test_plain_object_leaf_compared_by_fields(tmp_path):
    c = _ckpt()
    c["cfgobj"] = _Cfg(0.5)
    p = str(tmp_path / "o.pt")
    torch.save(c, p)
    s = M.make(p, str(tmp_path / "oo.pt"), KEY, 1.0)
    assert s["n_tensors_checked_equal"] == 6          # the object's tensor field counts
