"""Milestone archiving must be atomic.

The trainers guard archiving with ``if not arch.exists()``. So if an
interrupted copy ever leaves a TRUNCATED file at the final name, that guard
treats the milestone as permanently done and the gate protocol silently loads
a corrupt checkpoint later. These tests pin the property that makes that
impossible.
"""

import shutil
from pathlib import Path

import pytest

from tanitad.train.ckpt_io import atomic_archive


def test_archive_copies_content_and_leaves_no_temp(tmp_path: Path):
    src = tmp_path / "ckpt.pt"
    src.write_bytes(b"weights" * 4096)
    dst = tmp_path / "ckpt_step5000.pt"

    atomic_archive(src, dst)

    assert dst.exists()
    assert dst.read_bytes() == src.read_bytes()
    assert not dst.with_name(dst.name + ".tmp").exists()


def test_interrupted_copy_never_creates_the_final_name(tmp_path, monkeypatch):
    """The actual regression: quota-exceeded mid-copy (how it bit us on pod2)."""
    src = tmp_path / "ckpt.pt"
    src.write_bytes(b"x" * 4096)
    dst = tmp_path / "ckpt_step5000.pt"

    def partial_then_fail(s, d, *a, **k):
        Path(d).write_bytes(b"x" * 10)          # partial write ...
        raise OSError("Disk quota exceeded")     # ... then die

    monkeypatch.setattr(shutil, "copy2", partial_then_fail)

    with pytest.raises(OSError):
        atomic_archive(src, dst)

    # Both must hold for the milestone to self-heal on the next save:
    assert not dst.exists(), "partial archive appeared under the FINAL name"
    assert not dst.with_name(dst.name + ".tmp").exists(), "multi-GB temp leaked"


def test_archive_is_reattempted_after_failure(tmp_path, monkeypatch):
    """After a failed attempt the trainer's `not arch.exists()` guard is still
    True, so the next save archives successfully."""
    src = tmp_path / "ckpt.pt"
    src.write_bytes(b"payload" * 1024)
    dst = tmp_path / "ckpt_step5000.pt"

    real_copy2 = shutil.copy2
    calls = {"n": 0}

    def fail_once(s, d, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            Path(d).write_bytes(b"partial")
            raise OSError("Disk quota exceeded")
        return real_copy2(s, d, *a, **k)

    monkeypatch.setattr(shutil, "copy2", fail_once)

    with pytest.raises(OSError):
        atomic_archive(src, dst)
    assert not dst.exists()          # guard still lets us retry

    atomic_archive(src, dst)         # the next save
    assert dst.read_bytes() == src.read_bytes()


# --------------------------------------------------------------------------------------
# atomic_torch_save: a SIGKILL / disk-full mid-write must never leave a truncated ckpt.pt
# --------------------------------------------------------------------------------------

def _payload(n: int = 8) -> dict:
    import torch
    return {"model": {"w": torch.arange(n, dtype=torch.float32)}, "step": 7}


def _partial_then_die(obj, f, *a, **k):
    """Stand-in for torch.save killed mid-write: some bytes reach the file, then the process dies."""
    if hasattr(f, "write"):
        f.write(b"PARTIAL-BYTES")
        f.flush()
    else:
        Path(f).write_bytes(b"PARTIAL-BYTES")
    raise OSError("simulated kill mid-write")


def test_atomic_torch_save_round_trip(tmp_path: Path):
    import torch
    from tanitad.train.ckpt_io import atomic_torch_save

    dst = tmp_path / "ckpt.pt"
    assert atomic_torch_save(_payload(), dst) == dst
    got = torch.load(dst, map_location="cpu", weights_only=False)
    assert got["step"] == 7 and torch.equal(got["model"]["w"], _payload()["model"]["w"])
    assert not dst.with_name("ckpt.pt.tmp").exists()
    # overwrite in place of a previous complete save
    new = _payload(16)
    new["step"] = 8
    atomic_torch_save(new, dst)
    assert torch.load(dst, map_location="cpu", weights_only=False)["step"] == 8


def test_interrupted_atomic_save_leaves_previous_ckpt_byte_identical(tmp_path, monkeypatch):
    import torch
    from tanitad.train.ckpt_io import atomic_torch_save

    dst = tmp_path / "ckpt.pt"
    atomic_torch_save(_payload(), dst)
    before = dst.read_bytes()
    monkeypatch.setattr(torch, "save", _partial_then_die)
    with pytest.raises(OSError):
        atomic_torch_save(_payload(32), dst)
    assert dst.read_bytes() == before, "the previous complete ckpt was damaged by an interrupted save"
    assert not dst.with_name("ckpt.pt.tmp").exists(), "multi-GB temp leaked"


def test_interrupted_atomic_save_with_no_previous_ckpt_creates_nothing(tmp_path, monkeypatch):
    import torch
    from tanitad.train.ckpt_io import atomic_torch_save

    dst = tmp_path / "ckpt.pt"
    monkeypatch.setattr(torch, "save", _partial_then_die)
    with pytest.raises(OSError):
        atomic_torch_save(_payload(), dst)
    assert not dst.exists() and not dst.with_name("ckpt.pt.tmp").exists()


def test_regression_arm_plain_in_place_save_is_corrupted_by_the_same_fault(tmp_path, monkeypatch):
    """DELIBERATE-REGRESSION ARM. The old trainer wrote ``torch.save(obj, path)`` straight to the final name.
    The SAME fault through that route destroys the previous good file, which proves the byte-identity test
    above can detect the defect (if this arm stopped corrupting, the test above would prove nothing)."""
    import torch

    dst = tmp_path / "ckpt.pt"
    torch.save(_payload(), dst)
    before = dst.read_bytes()
    monkeypatch.setattr(torch, "save", _partial_then_die)
    with pytest.raises(OSError):
        torch.save(_payload(32), dst)          # the in-place route; the fault writes through the final name
    assert dst.read_bytes() != before
    assert dst.read_bytes() == b"PARTIAL-BYTES"
