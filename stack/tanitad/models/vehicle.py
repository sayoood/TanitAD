"""How the car follows a plan: from a plan's points and the measured speed and acceleration to the drive that really happens.

NAVSIM does not score a plan as drawn. It hands the plan to a tracker (LQR on speed and steering, 0.1 s clock, looking 1 s ahead) and a bicycle model with lag, and scores that drive (``PDMSimulator``). On real
scenes the drive lies 0.3 m further along at the median and over 1 m off in a tenth of the plans, its heading several degrees off the plan's tangent: enough to touch what the drawn plan passes.

This is the same arithmetic in torch, for many plans at once. It reads the plan, the speed and the acceleration at t0 and nothing else: no map, no road user, no label. Two shortcuts, both exact:

* the speed fit (least squares, penalised acceleration) has a matrix that does not depend on the plan, because cos^2 + sin^2 = 1;
* the curvature fit (least squares, penalised curvature rate), written in the curvatures themselves, is a three-band system.
"""
from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor

KNOT_T = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)        # when a plan's points are due
AT = (0, 1, 2, 3, 5, 7, 9, 11)                           # the same points on a 0.5 s grid
DT, STEPS, LOOK = 0.1, 40, 10                            # clock of tracker and car, 4 s, steps the tracker looks ahead
WHEEL_BASE, MAX_STEER = 3.089, torch.pi / 3
Q_SPEED, Q_ASIDE, Q_HEADING = 10.0, 1.0, 10.0            # tracker weights; every effort weighs 1
JERK, CURV_RATE, CURV_0 = 1e-4, 1e-2, 1e-10
STOP_V, STOP_GAIN = 0.2, 0.5
LAG_A, LAG_S = 0.2, 0.05                                 # seconds until acceleration and steering follow
HOLD_V = 1.0                                             # below this speed a plan's tangent is no heading


@lru_cache(maxsize=None)
def _spline(src: tuple = KNOT_T, n: int = 8, dt: float = 0.5) -> tuple[Tensor, Tensor]:
    """Cubic spline through (0, 0) and the points, not-a-knot ends (scipy's default): value and slope at ``dt .. n dt`` as [n, len(src)] matrices."""
    t = torch.tensor((0.0,) + tuple(src), dtype=torch.float64)
    m, h = len(t), torch.diff(torch.tensor((0.0,) + tuple(src), dtype=torch.float64))
    y = torch.eye(m, dtype=torch.float64)
    a, r = torch.zeros(m, m, dtype=torch.float64), torch.zeros(m, m, dtype=torch.float64)      # unknown: second derivatives at the points
    for i in range(1, m - 1):
        a[i, i - 1], a[i, i], a[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        r[i] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    a[0, 0], a[0, 1], a[0, 2] = h[1], -(h[0] + h[1]), h[0]                   # the third derivative does not jump at the second and the last but one point
    a[-1, -3], a[-1, -2], a[-1, -1] = h[-1], -(h[-2] + h[-1]), h[-2]
    m2 = torch.linalg.solve(a, r)
    q = torch.arange(1, n + 1, dtype=torch.float64) * dt
    j = (torch.searchsorted(t, q, right=False) - 1).clamp(0, m - 2)
    A, B, H = (t[j + 1] - q)[:, None], (q - t[j])[:, None], h[j][:, None]
    val = (A ** 3 / (6 * H) - A * H / 6) * m2[j] + (B ** 3 / (6 * H) - B * H / 6) * m2[j + 1] + A / H * y[j] + B / H * y[j + 1]
    slope = (H / 6 - A ** 2 / (2 * H)) * m2[j] + (B ** 2 / (2 * H) - H / 6) * m2[j + 1] + (y[j + 1] - y[j]) / H
    return val[:, 1:], slope[:, 1:]


@lru_cache(maxsize=None)
def _speed_fit() -> Tensor:
    """[40, 40]: distance covered along the heading in each step -> speed at the start of each step."""
    n = STEPS
    T = torch.tril(torch.full((n, n), DT * DT, dtype=torch.float64))
    T[:, 0] = DT
    R = torch.zeros(n - 2, n, dtype=torch.float64)
    i = torch.arange(n - 2)
    R[i, i + 1] = -1.0                                                       # NAVSIM means the change of acceleration, but its second assignment wipes the first (batch_lqr_utils.py, _make_banded_difference_matrix):
    R[-1, -1] = 1.0                                                          # what it penalises is acceleration itself, and only at the end its change. Copied as it is, because that car is the one that is scored
    return T / DT @ torch.linalg.solve(T.T @ T + JERK * R.T @ R, T.T)        # T / DT turns first speed and accelerations into speeds


def _wrap(a: Tensor) -> Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def plan_poses(knots: Tensor) -> Tensor:
    """A plan's points [N, 8, 2] -> the poses NAVSIM is given, [N, 8, 3] every 0.5 s: the spline and its tangent; the tangent is held where the plan is slower than :data:`HOLD_V`."""
    val, slope = (x.to(knots.device) for x in _spline())
    k = knots.double()
    xy, d = val @ k, slope @ k
    ang, go = torch.atan2(d[..., 1], d[..., 0]), torch.hypot(d[..., 0], d[..., 1]) >= HOLD_V
    head, prev = [], torch.zeros_like(ang[:, 0])
    for i in range(ang.shape[1]):
        prev = torch.where(go[:, i], prev + torch.remainder(ang[:, i] - prev + torch.pi, 2 * torch.pi) - torch.pi, prev)
        head.append(prev)
    return torch.cat([xy, torch.stack(head, 1)[..., None]], -1).float().double()                 # handed over in single precision


def _curvature(turn: Tensor, v: Tensor) -> Tensor:
    """Curvature in every step from the change of heading ``turn`` and the speed ``v``, both [N, 40]: three-band system, solved front to back and back."""
    w = CURV_RATE / DT ** 2
    diag = (v * DT) ** 2 + 2 * w
    diag[:, 0], diag[:, -1] = (v[:, 0] * DT) ** 2 + w + CURV_0, (v[:, -1] * DT) ** 2 + w
    rhs = v * DT * turn
    c, r = [], []
    for i in range(STEPS):
        den = diag[:, i] + (w * c[-1] if i else 0.0)
        c.append(-w / den)
        r.append((rhs[:, i] + (w * r[-1] if i else 0.0)) / den)
    x = [r[-1]]
    for i in range(STEPS - 2, -1, -1):
        x.append(r[i] - c[i] * x[-1])
    return torch.stack(x[::-1], 1)


@torch.no_grad()
def drive(knots: Tensor, v0: Tensor, a0: Tensor, every: int = 5) -> Tensor:
    """``knots`` [N, 8, 2] metres in the car's frame at t0, ``v0`` m/s and ``a0`` m/s^2 [N], measured -> where the car really goes: x, y, heading, speed every ``every`` tenths of a second up to 4 s, [N, 40 / every, 4]."""
    p = plan_poses(knots)
    n, dev = len(p), p.device
    p = torch.cat([p.new_zeros(n, 1, 3), p], 1)
    f = (torch.arange(STEPS + 1, device=dev, dtype=torch.float64) * DT / 0.5)
    i = f.floor().long().clamp_max(7)
    ref = p[:, i] + (f - i)[None, :, None] * (p[:, i + 1] - p[:, i])          # straight between the poses; headings are already taken as the nearest turn
    d, h = torch.diff(ref[..., :2], dim=1), ref[..., 2]
    v_ref = (d * torch.stack([h[:, :-1].cos(), h[:, :-1].sin()], -1)).sum(-1) @ _speed_fit().to(dev).T
    k_ref = _curvature(_wrap(torch.diff(h, dim=1)), v_ref)
    k_ref = torch.cat([k_ref, k_ref[:, -1:].expand(-1, LOOK)], 1)
    v, a = v0.double().clone(), a0.double().clone()
    x, y, psi, steer = (torch.zeros(n, dtype=torch.float64, device=dev) for _ in range(4))
    j, out = torch.arange(LOOK, device=dev, dtype=torch.float64), []
    bd = j * DT                                                              # steering after j steps per unit of steering rate
    for s in range(STEPS):
        want = v_ref[:, min(s + LOOK, STEPS - 1)]
        stop = (want <= STOP_V) & (v <= STOP_V)
        acc = torch.where(stop, -STOP_GAIN * (v - want), -(LOOK * DT * Q_SPEED) / ((LOOK * DT) ** 2 * Q_SPEED + 1.0) * (v - want))
        ex, ey, eh = x - ref[:, s, 0], y - ref[:, s, 1], _wrap(psi - h[:, s])
        aside = -ex * h[:, s].sin() + ey * h[:, s].cos()
        g = (v[:, None] + acc[:, None] * j * DT) * DT                        # metres per step while looking ahead
        cum = lambda q: torch.cat([q.new_zeros(n, 1), q.cumsum(1)], 1)
        ph, bh = cum(g * (steer[:, None] / WHEEL_BASE - k_ref[:, s:s + LOOK])) + eh[:, None], cum(g * bd / WHEEL_BASE)      # heading error without steering, and per unit of steering rate
        pe, be = aside + (g * ph[:, :-1]).sum(1), (g * bh[:, :-1]).sum(1)
        rate = -(be * Q_ASIDE * pe + bh[:, -1] * Q_HEADING * _wrap(ph[:, -1])) / (be * Q_ASIDE * be + bh[:, -1] * Q_HEADING * bh[:, -1] + 1.0)
        rate = torch.where(stop, torch.zeros_like(rate), rate)
        a = a + DT / (DT + LAG_A) * (acc - a)
        x, y, psi = x + v * psi.cos() * DT, y + v * psi.sin() * DT, _wrap(psi + v * steer.tan() / WHEEL_BASE * DT)
        v, steer = v + a * DT, (steer + DT / (DT + LAG_S) * (DT * rate)).clamp(-MAX_STEER, MAX_STEER)
        if (s + 1) % every == 0:
            out.append(torch.stack([x, y, psi, v], -1))
    return torch.stack(out, 1)


@torch.no_grad()
def driven(cand: Tensor, v0: Tensor, a0: Tensor) -> Tensor:
    """Plans ``cand`` [B, K, 12, 2] every 0.5 s to 6 s (their points lie on that grid), ``v0``, ``a0`` [B] -> [B, K, 12, 4] x, y, heading, speed as driven. After 4 s, where NAVSIM ends, the plan's own steps are carried on from the place reached."""
    b, k = cand.shape[:2]
    q = drive(cand[:, :, list(AT)].reshape(b * k, 8, 2), v0[:, None].expand(b, k).reshape(-1), a0[:, None].expand(b, k).reshape(-1)).reshape(b, k, 8, 4).to(cand)
    xy = q[:, :, 7:8, :2] + cand[:, :, 8:] - cand[:, :, 7:8]
    d = torch.diff(cand[:, :, 7:], dim=2)
    r, prev, head = d.norm(dim=-1), q[:, :, 7, 2], []
    for i in range(4):
        prev = torch.where(r[:, :, i] > 0.1, torch.atan2(d[:, :, i, 1], d[:, :, i, 0]), prev)
        head.append(prev)
    return torch.cat([q, torch.cat([xy, torch.stack(head, 2)[..., None], r[..., None] / 0.5], -1)], 2)
