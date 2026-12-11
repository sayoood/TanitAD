"""MM 2026-11-30: the trainer's collate must be picklable, because DataLoader workers on Windows are SPAWNED and receive the collate by pickle.
MINT s0 (2026-11-30) failed G-LIVE / G-CKPT with "Can't pickle local object 'make_collate.<locals>.collate'" at --vagt-workers > 0.
The control (a closure) must fail to pickle, or this probe proves nothing."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vagt_train as T  # noqa: E402


def test_collate_pickles_and_keeps_fut_steps():
    c = T.make_collate(8)
    c2 = pickle.loads(pickle.dumps(c))
    assert isinstance(c2, T.Collate) and c2.fut_steps == 8


def test_control_a_closure_does_not_pickle():
    def make(fut_steps):
        def collate(items):
            return fut_steps
        return collate
    with pytest.raises((AttributeError, pickle.PicklingError)):
        pickle.dumps(make(8))


class _DS:
    def __len__(self):
        return 4

    def __getitem__(self, i):
        return i


def test_dataloader_with_spawned_workers_runs_the_collate():
    import torch
    dl = torch.utils.data.DataLoader(_DS(), batch_size=2, num_workers=1, collate_fn=_Probe(), multiprocessing_context="spawn")
    assert [b for b in dl] == [[0, 1], [2, 3]]


class _Probe(T.Collate):
    """Collate's pickling path with a trivial body (the real body needs label targets)."""

    def __init__(self):
        super().__init__(8)

    def __call__(self, items):
        return list(items)
