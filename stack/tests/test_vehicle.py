"""The car that follows a plan (``tanitad.models.vehicle``) is NAVSIM's: held against drives written down by its own ``PDMSimulator`` (12 plans in each of 24 scenes of navtrain, fixture ``vehicle_navsim.npz``)."""
import os
import sys

import numpy as np
import torch

STACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if STACK not in sys.path:
    sys.path.insert(0, STACK)
from tanitad.models import hact  # noqa: E402
from tanitad.models import vehicle as V  # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "vehicle_navsim.npz")


def cases():
    z = np.load(FIX)
    n, k = z["knots"].shape[:2]
    return torch.from_numpy(z["knots"]).reshape(-1, 8, 2), torch.from_numpy(z["v0"]).repeat_interleave(k), torch.from_numpy(z["a0"]).repeat_interleave(k), z["drive"].reshape(-1, 8, 4), z["yaw"].reshape(-1, 8)


def test_the_drive_is_the_one_navsim_scores():
    knots, v, a, want, yaw = cases()
    got = V.drive(knots, v, a).numpy()
    turn = lambda q: np.abs(np.angle(np.exp(1j * q)))
    assert np.abs(got[..., :2] - want[..., :2]).max() < 1e-3 and turn(got[..., 2] - want[..., 2]).max() < 1e-4 and np.abs(got[..., 3] - want[..., 3]).max() < 1e-3
    assert turn(V.plan_poses(knots)[..., 2].numpy() - yaw).max() < 1e-6
    drawn = hact.resample_knots(knots)[:, :8].numpy()
    assert np.quantile(np.linalg.norm(want[:, -1, :2] - drawn[:, -1], axis=-1), 0.9) > 0.5       # and it is not the plan as drawn: the fixture can tell the two apart
    assert np.abs(V.drive(knots, v + 1.0, a).numpy() - want)[..., :2].max() > 0.05 and np.abs(V.drive(knots, v, a * 0).numpy() - want)[..., :2].max() > 1e-3        # both measured values matter


def test_a_plan_is_driven_alone():
    knots, v, a, _, _ = cases()
    all_, o = V.drive(knots, v, a), torch.randperm(len(knots), generator=torch.Generator().manual_seed(0))
    assert torch.allclose(V.drive(knots[o], v[o], a[o]), all_[o], atol=1e-9) and torch.allclose(V.drive(knots[:1], v[:1], a[:1]), all_[:1], atol=1e-9)


def test_simple_plans():
    t = torch.tensor(V.KNOT_T)
    straight = torch.stack([10 * t, 0 * t], -1)[None]
    x = V.drive(straight, torch.tensor([10.0]), torch.tensor([0.0]))[0]
    assert torch.allclose(x[:, 0], torch.arange(1, 9, dtype=torch.float64) * 5, atol=0.05) and x[:, 1:3].abs().max() < 1e-9 and (x[:, 3] - 10).abs().max() < 0.05
    y = V.drive(torch.zeros(1, 8, 2), torch.tensor([0.0]), torch.tensor([0.0]))[0]
    assert y.abs().max() < 1e-6
    turn = torch.stack([10 * torch.sin(t * 0.4) / 0.4, 10 * (1 - torch.cos(t * 0.4)) / 0.4], -1)[None]
    z = V.drive(turn, torch.tensor([10.0]), torch.tensor([0.0]))[0]
    m = V.drive(turn * torch.tensor([1.0, -1.0]), torch.tensor([10.0]), torch.tensor([0.0]))[0]
    assert z[-1, 2] > 1.2 and torch.allclose(z * torch.tensor([1.0, -1.0, -1.0, 1.0]), m, atol=1e-6)      # left and right alike


def test_after_four_seconds_the_plan_goes_on_from_where_the_car_is():
    knots, v, a, _, _ = cases()
    c = hact.resample_knots(knots).reshape(24, 12, 12, 2)
    q = V.driven(c, v.reshape(24, 12)[:, 0], a.reshape(24, 12)[:, 0])
    assert q.shape == (24, 12, 12, 4) and q.dtype == c.dtype and torch.isfinite(q).all()
    assert torch.allclose(q[:, :, :8].reshape(-1, 8, 4), V.drive(knots, v, a).float(), atol=2e-3)          # the points come back from the 0.5 s grid
    assert torch.allclose(torch.diff(q[:, :, 7:, :2], dim=2), torch.diff(c[:, :, 7:], dim=2), atol=1e-3)
