"""HAct 2 -- a hierarchical world model on the ground plane that scores candidate plans (strategic -> tactical -> operative).

What changed against ``hact.py`` (PL, navtest 89.7) and why (diagnosis of 2026-12-25, ``DIAGNOSIS_HACT_WEAKNESS.md``):

* PL imagined pooled image cells and no plan could look at ITS place in them. Here the state is a map of the ground in the car's frame at t0, the world model rolls that map forward, and every plan reads
  the imagined map where and WHEN it gets there. NAVSIM's traffic replays its log, so one imagined future serves all plans; the plan enters by where and when it reads.
* All collisions and near misses of the picks happen after 2 s: the tactical level (1 s clock, 2 to 6 s) answers for them, step by step.
* All lost progress is one unknown: how far the reference driver gets in 4 s. The strategic level states a belief over that distance; the progress score of every plan follows from it by arithmetic.
* The turn command, the traffic direction and closeness to the human were never taught. They are now part of what a good pick is, at a small price in points.

Levels (PI definition): O operative, 0.5 s clock, up to 2 s. T tactical, 1 s clock, up to 6 s. S strategic, 2 s clock, up to 8 s, route and goal. Upper levels hand a goal down (detached, v8F), states and
verdicts go up. From v8F: multi-step rollouts, SIGReg against collapse, inverse dynamics, typed goals. From H-JEPA: a level is a clock on the same latent. From ActWorld-JEPA: a bounded residual on the planner's key.

Against learning scenes by heart (``mirror``, ``turn``, ``shift``, ``drop``; training only): on scenes it was trained on, the first model kept its distance in 99.1 % of its picks, on new drives in 95.0 %.

Inference reads: two image frames, the camera, the turn command, measured ego motion, the plans and the planner's key. Labels, later frames and boxes are read by :meth:`HAct2.loss` only.

Three options for a car with cameras all around (off by default, and then nothing here differs): ``back`` rows of the ground map behind the car (``nx`` stays the rows ahead); ``hide``, the share of training
scenes whose own motion is replaced by learned "not given" numbers; ``around``, the share of training steps that see side and rear pictures as further tiles.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tanitad.models.hact import F_REF, FRONT, HALF, IMG_H, IMG_W, ROAD_Z, HAct, _heading, _mlp, plan_actions
from tanitad.models.hjepa import SIGReg
from tanitad.models.vehicle import driven

LEVELS = ("O", "T", "S")
FUTURE_MODES = ("imagined", "copy")
SAY_MODES = ("free", "factors")
AHEAD_MODES = ("middle", "corners")
PATH_MODES = ("drawn", "driven")
SAY_SCALE, SAY_KEY = 4.5, 0.05                                                 # "factors": sharpness as the first run learned it; weight of the planner's standardised ranking
CLOCK = (0.5, 1.0, 2.0)                                  # seconds per step of O, T, S
ROLL = (4, 6, 4)                                         # steps rolled: O to 2 s, T to 6 s, S to 8 s
READ_T = ((0.5, 1.0, 1.5, 2.0), (2.5, 3.0, 3.5, 4.0, 5.0, 6.0), (4.0, 6.0))      # when each level reads a plan; NAVSIM scores up to 4 s
HAZ = ("DAC", "NC", "TTC", "DDC")                        # what can go wrong at a step
HEIGHTS = (0.0, 0.9, 1.8)                                # metres above the road at which a ground cell looks into the image
FRAME_T = (-0.5, 0.0, 1.0, 2.0, 4.0, 6.0)                # the frames a training scene brings; inference has the first two
OLDER_T = (-1.0, -1.5)                                   # the pictures before those (``older``); inference has them, too
OLDER = ("cells_old", "rig_old", "pose_old", "has_old")  # how a batch calls them
BINS, BIN_M = 40, 2.0                                    # belief over the reference driver's distance: 0 .. 80 m
#: points of the car a plan looks at, in its own frame (ahead of the rear axle, left): front corners and middle, sides, rear; the others lie ahead by 0.5 s and 1 s of its speed
CAR = ((FRONT, HALF), (FRONT, 0.0), (FRONT, -HALF), (1.5, HALF), (1.5, -HALF), (-1.1, 0.0))
AHEAD = {"middle": ((0.5, 0.0), (1.0, 0.0)), "corners": ((0.5, 0.0), (1.0, 0.0), (0.5, HALF), (0.5, -HALF), (1.0, HALF), (1.0, -HALF))}      # seconds, metres left
#: the room around a plan (``w_gap``): NAVSIM's distance check carries the car straight on for 0, 0.3, 0.6 and 0.9 s and asks whether it meets a road user there
REAR, SWEEP, ROOM_M = -1.13, (0.0, 0.3, 0.6, 0.9), 3.0
T_BOX = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)               # when road users are recorded
#: what the upper two levels say beyond a place (``w_far``: strategic, 6 to 30 s; ``w_man``: tactical, 2 to 6 s); the order of the classes is the label files'
FAR_T = (10.0, 15.0, 20.0, 30.0)
NEXT = ("follow", "turn left", "turn right", "stop")
LIGHT = ("none", "red", "green", "yellow")
LAT = ("keep", "turn left", "turn right", "change left", "change right")
LON = ("HOLD", "CREEP", "STOP", "FOLLOW", "DECELERATE", "ACCELERATE", "KEEP")
#: ``w_spread``: numbers per place of the latent space each level predicts in, fewer the farther it looks; and which later picture (place in :data:`FRAME_T`) is held against which step of O, T, S
OWN_D = (96, 64, 32)
SEEN_AT = (((2, 1), (3, 3)), ((2, 0), (3, 1), (4, 3), (5, 5)), ((3, 0), (4, 1), (5, 2)))
IN_BOX = tuple(T_BOX.index(max(t, 0.0)) for t in FRAME_T)                    # where a picture's time stands in :data:`T_BOX`
GRID = (26, 64)                                                              # patches of a picture tile: 120 degrees across at 16 / F_REF per patch; a smaller camera fills a part of it
FREE = (1.0, 0.1)                                                            # ``p_goal``: a plan may end this far from the tactical goal at no price (metres, share of the way there): what the goal itself is off by


@dataclass(slots=True)
class HAct2Config:
    d_cell: int = 96                 # numbers per image patch
    d: int = 160                     # width of the ground state
    dp: int = 256                    # width of a plan
    nx: int = 40                     # ground cells ahead (2 to 94 m, finer near the car)
    ny: int = 24                     # ground cells across (23 m to each side)
    enc_depth: int = 4
    wm_depth: int = 2
    n_nav: int = 4
    n_ego: int = 3
    future: str = "imagined"         # "copy" = the matched control: every imagined map is the present map
    ahead: str = "middle"            # where a plan looks ahead of the car: along its middle line, or also where its two sides will be
    path: str = "drawn"              # where a plan takes the car: along its own points, or where the car really goes when it follows them (``vehicle.py``; that drive is what NAVSIM scores)
    say: str = "free"                # how the levels speak: "free" = learned weights and a free correction per level on top of the predicted score; "factors" = only through what they predict (O, T: what goes wrong when; S: progress), at the target's own prices
    tau: float = 0.25                # selection temperature
    p_cmd: float = 0.05              # price of a pick that does not follow the turn command, in points of the score / 100
    p_dir: float = 0.05              # price of driving against the traffic direction
    p_hum: float = 0.01              # price per metre away from the human's place after 4 s (at most 10 m)
    base_drop: float = 0.5           # share of TRAINING scenes whose planner ranking is hidden: the planner trained on these scenes, so its ranking is too good there; on new streets PL is as good without it
    w_sel: float = 1.0
    w_haz: float = 0.2
    w_occ: float = 0.5
    w_jepa: float = 0.1
    w_goal: float = 0.1
    w_ref: float = 0.05
    w_sig: float = 0.0005            # the spread term is a sum over 2048 samples; with these two weights both pull on the shared layers with a few percent of planning's pull (measured before the first run)
    w_idm: float = 1.0
    mirror: float = 0.0              # share of TRAINING scenes seen in a mirror along the car's middle line: picture, camera, road users, plans, driven path and turn command
    turn: float = 0.0                # degrees, metres: TRAINING scenes are laid on a ground map turned and moved by up to this much; picture and scores stay, places move with the map
    shift: float = 0.0
    drop: float = 0.0                # share of values left out inside the attention blocks, the goals and the plan reading; TRAINING only
    eye_rank: int = 0                # how much of the picture encoder learns: small corrections of this rank to its last ``eye_blocks`` blocks (:class:`Eyes`); 0 = it stays as published
    eye_blocks: int = 0
    older: int = 0                   # how many pictures before the one of 0.5 s ago are read: none, or those of 1.0 and 1.5 s ago
    truth: int = 0                   # 1 = a TEACHER: the ground map is told where every road user stands, how it is turned and how fast it moves (:func:`known`). A measuring stick and a source of labels, never a car: the reader refuses it unless asked
    soft: float = 0.0                # share of the two kinds of labels that only say how it ended (when a plan fails, how far the reference gets) replaced by a teacher's beliefs about the same scene
    cams: float = 0.0                # above 0: the pictures come as a SET of cameras (any number, any mounting, :meth:`HAct2.from_cams`); the value is the share of TRAINING steps whose pictures are cut into another set of cameras
    w_far: float = 0.0               # strategic, 6 to 30 s: places at :data:`FAR_T`, what comes next on the route, the light ahead
    w_man: float = 0.0               # tactical, 2 to 6 s: the named manoeuvre across and along, the place after 6 s
    p_goal: float = 0.0              # price per metre by which a plan ends farther from the tactical goal than :data:`FREE`, in points of the score / 100; a rule of the pick, never of the labels
    w_spread: float = 0.0            # above 0: every level predicts in a latent space of its OWN, as H-JEPA does, not in the one space of picture features: what it makes of the later picture is its target, both sides learn; the value is the weight of the term that keeps each space spread out
    w_gap: float = 0.0               # how many metres a plan leaves to the nearest road user at every step (a label from the recorded boxes; at inference it is only predicted)
    back: int = 0                    # rows of the ground map behind the car, a multiple of 4; the ``nx`` rows ahead stay where they are, after these
    hide: float = 0.0                # share of TRAINING scenes whose own motion is hidden: in all of them acceleration and yaw rate, in half of them the speed too
    around: float = 0.0              # share of TRAINING steps that look around: further tiles of side and rear cameras in the set (needs ``cams``)

    def __post_init__(self):
        if self.future not in FUTURE_MODES:
            raise ValueError(f"future {self.future!r}, expected one of {FUTURE_MODES}")
        if self.say not in SAY_MODES:
            raise ValueError(f"say {self.say!r}, expected one of {SAY_MODES}")
        if self.path not in PATH_MODES:
            raise ValueError(f"path {self.path!r}, expected one of {PATH_MODES}")
        if self.ahead not in AHEAD_MODES:
            raise ValueError(f"ahead {self.ahead!r}, expected one of {AHEAD_MODES}")
        if not (0 <= self.mirror <= 1 and 0 <= self.turn <= 45 and 0 <= self.shift <= 10 and 0 <= self.drop < 1):
            raise ValueError("mirror is a share, turn in degrees (at most 45), shift in metres (at most 10), drop a share below 1")
        if self.older not in (0, len(OLDER_T)):
            raise ValueError(f"older {self.older}: none, or the {len(OLDER_T)} pictures of {OLDER_T} s")
        if (self.eye_rank > 0) != (self.eye_blocks > 0) or self.eye_rank < 0 or self.eye_blocks < 0:
            raise ValueError("eye_rank and eye_blocks go together: both 0, or both above 0")
        if self.truth not in (0, 1) or self.truth and (self.mirror or self.turn or self.shift or self.older):
            raise ValueError("truth is 0 or 1, and the map of a teacher lies in the car's own frame, without older pictures")
        if not 0 <= self.soft <= 1 or self.soft and (self.mirror or self.turn or self.shift):
            raise ValueError("soft is a share, and a teacher judged the scene as it is, not turned or mirrored")
        if not 0 <= self.cams <= 1 or self.cams and (self.mirror or self.older or self.truth):
            raise ValueError("cams is a share; a set of cameras is not mirrored, brings no older pictures and is no teacher's")
        if self.w_spread < 0 or self.w_spread and self.future == "copy":
            raise ValueError("w_spread is a weight, and without imagination there is nothing a level could predict in its own space")
        if self.p_goal and self.say != "factors":
            raise ValueError("p_goal is a price beside the predicted factors")
        if self.nx % 2 or self.ny % 2 or self.d % 32:
            raise ValueError("the strategic map halves nx and ny; d is a multiple of 32 (attention heads)")
        if self.back < 0 or self.back % 4 or self.back and self.truth:
            raise ValueError("back is a multiple of 4 rows, and a teacher's map has no rows behind the car")
        if not 0 <= self.hide <= 1 or self.hide and (self.path == "driven" or self.older):
            raise ValueError("hide is a share; a hidden motion cannot drive a plan and is given away by the places of older pictures")
        if not 0 <= self.around <= 1 or self.around and not self.cams:
            raise ValueError("around is a share of the steps, and side pictures join a set of cameras (cams)")


# ---- the ground map: rows ahead with growing spacing, columns across; u in [0, nx], w in [-ny/2, ny/2]
X0, AX, BX, AY, BY = 2.0, 1.2, 0.0275, 1.2, 0.06


def ground_cells(nx: int, ny: int, back: int = 0) -> Tensor:
    """[back + nx, ny, 2]: the place (metres ahead, left) of every cell centre. Row ``back`` is the nearest row ahead; the ``back`` rows before it lie behind, the farthest first, spaced as those ahead."""
    u, w = torch.arange(nx) + 0.5, torch.arange(ny) + 0.5 - ny / 2
    x, y = X0 + AX * u + BX * u * u, torch.sign(w) * (AY * w.abs() + BY * w * w)
    if back:
        a = torch.arange(back - 1, -1, -1) + 0.5
        x = torch.cat([X0 - (AX * a + BX * a * a), x])
    return torch.stack(torch.meshgrid(x, y, indexing="ij"), -1)


def ground_uv(p: Tensor, nx: int, ny: int, back: int = 0) -> tuple[Tensor, Tensor]:
    """Places ``p`` [..., 2] (metres) -> where ``grid_sample`` finds them in the map (column, row in -1 .. 1) and whether they lie on it. ``back``: the map has that many rows behind, before its ``nx`` rows ahead."""
    x, y = p[..., 0] - X0, p[..., 1]
    if back:
        u = torch.sign(x) * (-AX + (AX * AX + 4 * BX * x.abs()).sqrt()) / (2 * BX)
    else:
        u = (-AX + (AX * AX + 4 * BX * x.clamp_min(-AX * AX / (4 * BX) + 1e-3)).sqrt()) / (2 * BX)
    w = torch.sign(y) * (-AY + (AY * AY + 4 * BY * y.abs()).sqrt()) / (2 * BY)
    g = torch.stack([w / (ny / 2), (u + back) / (nx + back) * 2 - 1 if back else u / nx * 2 - 1], -1)
    return g.clamp(-1, 1), (g.abs() <= 1).all(-1)


def motion_hidden(no_ego_of: Tensor) -> Tensor:
    """[B, 2] (speed hidden, acceleration and yaw rate hidden) -> [B, 3] which of the three numbers of ``ego`` are hidden."""
    return torch.stack([no_ego_of[:, 0], no_ego_of[:, 1], no_ego_of[:, 1]], 1).bool()


def motion_for_places(ego: Tensor, no_ego_of: Tensor | None) -> Tensor:
    """What geometry may know of the car's own motion: a hidden number is 0, never the true value."""
    return ego if no_ego_of is None else torch.where(motion_hidden(no_ego_of), torch.zeros_like(ego), ego)


def project(p: Tensor, z: Tensor, rig: Tensor) -> tuple[Tensor, Tensor]:
    """Points ``p`` [B, N, 2] at height ``z`` [N] above the road, through ``rig`` [B, 12], into the cylindrical image -> (column, row in -1 .. 1) [B, N, 2], seen [B, N]."""
    b, n = p.shape[:2]
    q = torch.cat([p, (z + ROAD_Z).expand(b, n)[..., None]], -1) - rig[:, None, 9:]
    c = q @ rig[:, :9].reshape(b, 3, 3)
    rho = c[..., [0, 2]].norm(dim=-1).clamp_min(1e-3)
    u, v = (IMG_W - 1) / 2 + F_REF * torch.atan2(c[..., 0], c[..., 2]), (IMG_H - 1) / 2 + F_REF * c[..., 1] / rho
    ok = (c[..., 2] > 0) & (u >= 0) & (u <= IMG_W - 1) & (v >= 0) & (v <= IMG_H - 1)
    return torch.stack([(u + 0.5) / IMG_W * 2 - 1, (v + 0.5) / IMG_H * 2 - 1], -1).clamp(-1, 1), ok


def rays(rig: Tensor) -> Tensor:
    """[P, 12] -> where every patch of a tile looks, in the car's frame [P, 26, 64, 3] (ahead, left, up; not normalised)."""
    az, dn = (torch.arange(GRID[1], device=rig.device) - (GRID[1] - 1) / 2) * 16 / F_REF, (torch.arange(GRID[0], device=rig.device) - (GRID[0] - 1) / 2) * 16 / F_REF
    c = torch.stack([torch.sin(az).expand(GRID), dn[:, None].expand(GRID), torch.cos(az).expand(GRID)], -1)
    return torch.einsum("pij,hwj->phwi", rig[:, :9].reshape(-1, 3, 3), c)


def cut(rig: Tensor, col: float, width: float) -> Tensor:
    """The camera ``rig`` [P, 12] turned so that its axis runs through the middle of the patches ``col`` .. ``col + width`` of its tile: on a cylinder that is a turn about its upright axis, the picture stays as it is."""
    a = torch.tensor((col + width / 2 - GRID[1] / 2) * 16 / F_REF, dtype=torch.float64)
    m = torch.tensor([[a.cos(), 0, a.sin()], [0, 1, 0], [-a.sin(), 0, a.cos()]]).to(rig)
    return torch.cat([(rig[:, :9].reshape(-1, 3, 3) @ m).flatten(1), rig[:, 9:]], 1)


def into(pose: Tensor, p: Tensor) -> Tensor:
    """Places ``p`` [N, 2] or [B, N, 2] of the t0 frame as seen from a car standing at ``pose`` [B, 3] (x, y, heading in the t0 frame)."""
    d = p - pose[:, None, :2]
    c, s = torch.cos(pose[:, None, 2]), torch.sin(pose[:, None, 2])
    return torch.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)


def placed(f: Tensor, p: Tensor) -> Tensor:
    """The other way round: places ``p`` [B, ..., 2] of the t0 frame on the ground map that lies at ``f`` [B, 3] (metres ahead, left, turn). ``into(f, placed(f, p)) == p``."""
    f = f.view(-1, *[1] * (p.dim() - 2), 3)
    c, s = torch.cos(f[..., 2]), torch.sin(f[..., 2])
    return torch.stack([c * p[..., 0] - s * p[..., 1] + f[..., 0], s * p[..., 0] + c * p[..., 1] + f[..., 1]], -1)


def mirrored(b: dict, w: Tensor) -> dict:
    """A training batch with the scenes ``w`` [B] seen in a mirror that stands along the car's middle line: left becomes right in the picture (its patches change places), the camera, the road users, the plans, the
    driven path, the car's own motion and the turn command. What a plan is worth does not change. The patches keep what the encoder saw in them: a model can tell that a scene is a mirrored one."""
    def pick(x, y):
        return torch.where(w.view(-1, *[1] * (x.dim() - 1)), y, x)

    def neg(x, *i):
        v = torch.ones(x.shape[-1], dtype=x.dtype, device=x.device)
        v[list(i)] = -1
        return pick(x, x * v)
    return {**b, "cells": pick(b["cells"], b["cells"].flip(-1)), "rig": neg(b["rig"], 0, 4, 5, 6, 10), "pose": neg(b["pose"], 1, 2), "ego": neg(b["ego"], 2), "nav": pick(b["nav"], b["nav"][:, [2, 1, 0, 3]]),
            "cand": neg(b["cand"], 1), "log_xy": neg(b["log_xy"], 1), "box": neg(b["box"], 1, 2), **({"rear": {**b["rear"], "box": neg(b["rear"]["box"], 1, 2)}} if "rear" in b else {}),
            **({"cells_old": pick(b["cells_old"], b["cells_old"].flip(-1)), "rig_old": neg(b["rig_old"], 0, 4, 5, 6, 10), "pose_old": neg(b["pose_old"], 1, 2)} if "cells_old" in b else {})}


def past_pose(ego: Tensor, dt: float = 0.5) -> Tensor:
    """[B, 3] ego = (v0 / 10, a0 / 3, yaw rate / 0.3), all measured -> where the car stood ``dt`` seconds ago, in the t0 frame (constant turn rate and acceleration)."""
    v, a, r = ego[:, 0] * 10, ego[:, 1] * 3, ego[:, 2] * 0.3
    s = (v * dt - 0.5 * a * dt * dt).clamp_min(0)
    h = -r * dt
    return torch.stack([-s * torch.cos(h / 2), -s * torch.sin(h / 2), h], -1)


def occupancy(box: Tensor, ok: Tensor, kind: Tensor, cells: Tensor, grow: float = 0.3) -> Tensor:
    """Road users as a map: ``box`` [B, A, H, 5] (x, y, heading, length, width), ``ok`` [B, A, H], ``kind`` [B, A] in 0 vehicle, 1 person or bicycle, 2 other -> [B, H, 3, nx, ny] in {0, 1}.
    A cell is taken when its centre lies in the box widened by ``grow`` plus half the cell."""
    nx, ny = cells.shape[:2]
    b, a, h, _ = box.shape
    half_x = torch.diff(cells[:, 0, 0], append=2 * cells[-1:, 0, 0] - cells[-2:-1, 0, 0]) / 2
    half_y = torch.gradient(cells[0, :, 1])[0].abs() / 2
    slack = grow + torch.minimum(half_x[:, None].expand(nx, ny), half_y[None].expand(nx, ny)).reshape(-1)
    d = cells.reshape(1, 1, 1, -1, 2) - box[..., None, :2]                  # [B, A, H, N, 2]
    c, s = torch.cos(box[..., 2])[..., None], torch.sin(box[..., 2])[..., None]
    lon, lat = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]
    hit = (lon.abs() <= box[..., 3:4] / 2 + slack) & (lat.abs() <= box[..., 4:5] / 2 + slack) & ok[..., None].bool()
    k = F.one_hot(kind.long().clamp(0, 2), 3).to(torch.bool)                 # [B, A, 3]
    return torch.stack([(hit & k[:, :, None, None, i, None].reshape(b, a, 1, 1)).any(1) for i in range(3)], 2).reshape(b, h, 3, nx, ny)


N_KNOWN = 14


@torch.no_grad()
def known(box: Tensor, ok: Tensor, kind: Tensor, cells: Tensor) -> Tensor:
    """What a teacher is told, for every ground cell about the road user nearest to it: ``box`` [B, A, 2, 5] now and 0.5 s later (x, y, heading, length, width), ``ok`` [B, A, 2], ``kind`` [B, A] -> [B, 14, nx, ny]:
    its centre from the cell (tens of metres, 2), heading (cos, sin), length / 5, width / 2, speed ahead and left (tens of m/s; from the two places), kind (3), 1 when the cell lies in it, exp(-metres to it / 5),
    1 when its speed is known. All 0 where nobody is there."""
    nx, ny = cells.shape[:2]
    p, now = cells.reshape(1, 1, -1, 2), box[:, :, 0]
    d = now[:, :, None, :2] - p                                              # [B, A, N, 2]
    c, s = torch.cos(now[..., 2])[..., None], torch.sin(now[..., 2])[..., None]
    lon, lat = (c * d[..., 0] + s * d[..., 1]).abs() - now[..., 3:4] / 2, (-s * d[..., 0] + c * d[..., 1]).abs() - now[..., 4:5] / 2
    gap = torch.hypot(lon.clamp_min(0), lat.clamp_min(0)).masked_fill(~ok[:, :, :1].bool(), 1e4)
    g, i = gap.min(1)                                                        # [B, N]
    moves = (ok[:, :, 0] & ok[:, :, 1]).float()
    v = (box[:, :, 1, :2] - now[..., :2]) / 0.5 * moves[..., None]
    per = torch.cat([torch.cos(now[..., 2:3]), torch.sin(now[..., 2:3]), now[..., 3:4] / 5, now[..., 4:5] / 2, v / 10, F.one_hot(kind.long().clamp(0, 2), 3).to(now), moves[..., None]], -1)      # [B, A, 10]
    at = per.gather(1, i[..., None].expand(-1, -1, per.shape[-1]))
    to = d.gather(1, i[:, None, :, None].expand(-1, 1, -1, 2))[:, 0] / 10
    x = torch.cat([to, at[..., :9], (g <= 0).to(now)[..., None], torch.exp(-g / 5)[..., None], at[..., 9:]], -1) * (g < 1e3)[..., None]
    return x.transpose(1, 2).reshape(len(box), N_KNOWN, nx, ny)


def rect_gap(ca: Tensor, ha: Tensor, sa: Tensor, cb: Tensor, hb: Tensor, sb: Tensor) -> Tensor:
    """Metres between two rectangles (centres [..., 2], headings [...], half length and half width [..., 2]; shapes broadcast); 0 when a corner or a side's middle of one lies in the other."""
    unit = ca.new_tensor([[1, 1], [1, 0], [1, -1], [0, -1], [-1, -1], [-1, 0], [-1, 1], [0, 1]])

    def one(c1, h1, s1, c2, h2, s2):
        dc, p = c1 - c2, unit * s1[..., None, :]
        c, s, c0, s0 = torch.cos(h1 - h2)[..., None], torch.sin(h1 - h2)[..., None], torch.cos(h2), torch.sin(h2)
        x = (c0 * dc[..., 0] + s0 * dc[..., 1])[..., None] + c * p[..., 0] - s * p[..., 1]
        y = (-s0 * dc[..., 0] + c0 * dc[..., 1])[..., None] + s * p[..., 0] + c * p[..., 1]
        return torch.hypot((x.abs() - s2[..., 0:1]).clamp_min(0), (y.abs() - s2[..., 1:2]).clamp_min(0)).amin(-1)
    return torch.minimum(one(ca, ha, sa, cb, hb, sb), one(cb, hb, sb, ca, ha, sa))


@torch.no_grad()
def room(pose: Tensor, box: Tensor, ok: Tensor) -> Tensor:
    """``pose`` [B, K, S, 4] x, y, heading, speed of a plan every 0.5 s from 0.5 s; ``box`` [B, A, 11, 5], ``ok`` [B, A, 11] at :data:`T_BOX` -> [B, K, S] metres to the nearest road user, at most :data:`ROOM_M`,
    while the car is carried straight on for :data:`SWEEP` and the others are where they really were at that moment."""
    grid, st = pose.new_tensor(T_BOX), (torch.arange(pose.shape[2], device=pose.device) + 1) * 0.5
    size = pose.new_tensor([(FRONT - REAR) / 2, HALF])
    e, out = torch.stack([torch.cos(pose[..., 2]), torch.sin(pose[..., 2])], -1), torch.full_like(pose[..., 0], ROOM_M)
    for q in SWEEP:
        t = st + q
        hi = torch.searchsorted(grid, t - 1e-4).clamp(1, len(T_BOX) - 1)
        w = ((t - grid[hi - 1]) / (grid[hi] - grid[hi - 1])).expand(*ok.shape[:2], -1)
        a, b, oa, ob = box[:, :, hi - 1], box[:, :, hi], ok[:, :, hi - 1], ok[:, :, hi]
        w = torch.where(oa & ob, w, ob.to(w))                                # seen at one end only: taken from there
        xy, near = (1 - w[..., None]) * a[..., :2] + w[..., None] * b[..., :2], torch.where((w > 0.5)[..., None], b, a)
        c = pose[..., :2] + e * ((FRONT + REAR) / 2 + pose[..., 3] * q)[..., None]
        d = rect_gap(c[:, :, None], pose[:, :, None, :, 2], size, xy[:, None], near[:, None, ..., 2], near[:, None, ..., 3:5] / 2)
        out = torch.minimum(out, d.masked_fill(~(oa | ob)[:, None], ROOM_M).amin(2))
    return out


def ref_belief_ep(p_ref: Tensor, prog: Tensor) -> Tensor:
    """NAVSIM's progress score as an expectation: belief ``p_ref`` [B, BINS] over the reference distance, plan progress ``prog`` [B, K] metres -> [B, K].
    The rule of ``pdm_score``: progress over the larger of both; 1 when neither exceeds 5 m."""
    r = ((torch.arange(BINS, device=prog.device, dtype=prog.dtype) + 0.5) * BIN_M)[None, None]
    q = prog[..., None].clamp_min(0)
    m = torch.maximum(q, r)
    return (torch.where(m > 5.0, q / m, torch.ones_like(m)) * p_ref[:, None]).sum(-1)


def metric_code(cells: Tensor, d_head: int) -> Tensor:
    """Rotary code of the cells' places in METRES, [N, d_head / 2, 2] (cos, sin): attention between two cells then depends on how far apart they lie on the road, not on their index in an uneven grid."""
    f = 2 * torch.pi / (4.0 * 1.9 ** torch.arange(d_head // 4))              # waves of 4 m to about 90 m (d_head 32: 8 per direction)
    a = torch.cat([cells.reshape(-1, 2)[:, :1] * f, cells.reshape(-1, 2)[:, 1:] * f], -1)
    return torch.stack([a.cos(), a.sin()], -1)


def turn(x: Tensor, code: Tensor) -> Tensor:
    """Rotates the pairs of ``x`` [..., N, d_head] by ``code``."""
    u, v = x.unflatten(-1, (-1, 2)).unbind(-1)
    c, s = code.to(x.dtype).unbind(-1)
    return torch.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)


class Block(nn.Module):
    """Every cell of a map looks at every other (attention over metric places: what drives here now was there before), layer norms shifted and scaled by the condition, then channel mixing."""

    def __init__(self, d: int, d_c: int, drop: float = 0.0):
        super().__init__()
        self.h, self.do = d // 32, nn.Dropout(drop)
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.qkv, self.out, self.up, self.down = nn.Linear(d, 3 * d), nn.Linear(d, d), nn.Linear(d, 3 * d), nn.Linear(3 * d, d)
        self.film = nn.Linear(d_c, 6 * d)
        nn.init.normal_(self.film.weight, std=0.02)
        with torch.no_grad():
            self.film.bias.zero_()
            self.film.bias[2 * d:3 * d] = 1.0
            self.film.bias[5 * d:] = 1.0

    def forward(self, x: Tensor, c: Tensor, code: Tensor) -> Tensor:         # x [B, N, d], c [B, d_c], code of the N places
        s1, m1, g1, s2, m2, g2 = self.film(c)[:, None].chunk(6, -1)
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x) * (1 + m1) + s1).reshape(b, n, 3, self.h, 32).permute(2, 0, 3, 1, 4)
        x = x + g1 * self.do(self.out(F.scaled_dot_product_attention(turn(q, code), turn(k, code), v).transpose(1, 2).reshape(b, n, d)))
        return x + g2 * self.do(self.down(F.gelu(self.up(self.n2(x) * (1 + m2) + s2))))


class LevelWM(nn.Module):
    """The dynamics of one level: the next map from this map, the level's goal and the measured ego motion."""

    def __init__(self, c: HAct2Config, d_c: int):
        super().__init__()
        self.blocks, self.n, self.out = nn.ModuleList(Block(c.d, d_c, c.drop) for _ in range(c.wm_depth)), nn.LayerNorm(c.d), nn.Linear(c.d, c.d)

    def rollout(self, z: Tensor, c: Tensor, steps: int, code: Tensor) -> Tensor:           # z [B, d, h, w] -> [B, steps, d, h, w]
        out, hw, z = [], z.shape[-2:], z.flatten(2).transpose(1, 2)
        for _ in range(steps):
            y = z
            for b in self.blocks:
                y = b(y, c, code)
            z = z + self.out(self.n(y))
            out.append(z)
        return torch.stack(out, 1).transpose(2, 3).unflatten(-1, hw)


class Goal(nn.Module):
    """A level's goal: queries (upper goal, turn command, ego motion) read the present map AND the present picture (lights and signs hang above the road, the ground map cannot hold them) -> latent goal
    and, in plain units, where the driver will be (metres), how fast (m/s), and stop or not."""

    def __init__(self, c: HAct2Config, d_up: int):
        super().__init__()
        self.q, self.k, self.v = _mlp(d_up + c.n_nav + c.n_ego, c.dp, 8 * 64), nn.Conv2d(c.d, 64, 1), nn.Conv2d(c.d, c.d, 1)
        self.ki, self.vi, self.at = nn.Conv2d(c.d_cell, 64, 1), nn.Conv2d(c.d_cell, c.d, 1), nn.Parameter(torch.randn(64, 26, 64) * 0.3)
        self.g, self.typed, self.do = _mlp(8 * c.d + d_up + c.n_nav + c.n_ego, c.dp, c.dp), _mlp(c.dp, c.dp, 4), nn.Dropout(c.drop)

    def all_cams(self, q: Tensor, t: dict) -> Tensor:
        """The same look at a picture, over the patches of every camera of the scene at once: ``q`` [B, 4, 64]. Where a patch looks is told by its direction in the car's frame, not by its place in a picture."""
        pic, of = t["cells"], t["scene"]
        k = (self.ki(pic) + F.grid_sample(self.at[None].expand(len(pic), -1, -1, -1).float(), t["ray_at"], mode="bilinear", padding_mode="border", align_corners=False).to(pic) + t["ray"].to(pic)).flatten(2)
        a = (q[of] @ k / 8.0).float().masked_fill(~t["ok"].flatten(1)[:, None].bool(), float("-inf"))      # [P, 4, 1664]
        top = a.new_full((len(q), 4), float("-inf")).scatter_reduce(0, of[:, None].expand(-1, 4), a.detach().amax(-1), "amax")
        w = torch.exp(a - top[of][..., None])
        den = w.new_zeros(len(q), 4).index_add(0, of, w.sum(-1))
        return (w.new_zeros(len(q), 4, self.vi.out_channels).index_add(0, of, (w @ self.vi(pic).flatten(2).transpose(1, 2)).float()) / den[..., None].clamp_min(1e-9)).flatten(1)

    def forward(self, z: Tensor, pos: Tensor, picture, up: Tensor):
        b = len(z)
        x, q = z + pos, self.q(up).reshape(b, 2, 4, 64)
        look = lambda q, k, v: (torch.softmax(q @ k.flatten(2) / 8.0, -1) @ v.flatten(2).transpose(1, 2)).flatten(1)
        g = self.g(torch.cat([self.do(look(q[:, 0], self.k(x), self.v(x))), self.do(self.all_cams(q[:, 1], picture).to(x) if isinstance(picture, dict) else look(q[:, 1], self.ki(picture) + self.at, self.vi(picture))), up], -1))
        t = self.typed(g)
        return g, torch.cat([t[:, :3] * 10.0, t[:, 3:]], -1)


class PlanRead(nn.Module):
    """One level looks at every plan: at each of its times the map imagined for that time and the present image, both at the points of the car; then across its times. -> verdict per step, one summary per plan."""

    def __init__(self, c: HAct2Config, lv: int):
        super().__init__()
        self.t = READ_T[lv]
        self.nx, self.ny, self.back = c.nx, c.ny, c.back
        self.ahead = AHEAD[c.ahead]
        self.n_pt = len(CAR) + len(self.ahead)
        d_pt = c.d + c.d_cell + self.n_pt + 2 + 2 + 1 + 6 + c.n_ego
        self.p = nn.Sequential(nn.Linear(d_pt, 192), nn.GELU(), nn.Linear(192, 192), nn.GELU())
        self.s = nn.Linear(2 * 192, c.dp)
        self.q = nn.Linear(c.dp + 8 + (c.dp if lv else 0), c.dp)             # goal, plan against typed goal, summary of the level below
        self.tf = nn.TransformerEncoderLayer(c.dp, 4, 2 * c.dp, c.drop, batch_first=True, norm_first=True)
        self.haz = nn.Linear(c.dp, len(HAZ)) if lv < 2 else None              # NAVSIM scores 4 s: O and T answer for what goes wrong, S for progress and route
        if lv < 2:
            nn.init.constant_(self.haz.bias, -4.0)
        self.room = nn.Linear(c.dp, 1) if lv < 2 and c.w_gap > 0 else None   # metres to the nearest road user at every step
        if self.room is not None:
            nn.init.constant_(self.room.bias, 2.0)

    def forward(self, maps: Tensor, cells: Tensor, rig: Tensor, pose: Tensor, act: Tensor, ego: Tensor, g: Tensor, rel: Tensor, below: Tensor | None, f: Tensor | None = None) -> tuple:
        """maps [B, S, d, h, w] at this level's times; cells [B, d_cell, 26, 64]; pose [B, K, S, 4] x, y, heading, speed; act [B, K, S, 6]; g [B, dp]; rel [B, K, 8]; below [B, K, dp] or None;
        ``f`` [B, 3] = where the ground map lies when it is not the car's own frame (training only): the picture is still looked up from where the camera stood.
        -> what goes wrong per step, the room per step (or None), one summary per plan"""
        b, k, s, _ = pose.shape
        N_PT = self.n_pt
        with torch.autocast(pose.device.type, enabled=False):
            pose = pose.float()
            car = pose.new_tensor(CAR)
            sec, left = pose.new_tensor(self.ahead).unbind(-1)
            ahead = torch.stack([FRONT + pose[..., 3:4] * sec, left.expand(b, k, s, -1)], -1)
            loc = torch.cat([car.expand(b, k, s, len(CAR), 2), ahead], -2)   # [B, K, S, P, 2] in the car's frame
            co, si = torch.cos(pose[..., 2])[..., None], torch.sin(pose[..., 2])[..., None]
            pt = torch.stack([pose[..., 0:1] + co * loc[..., 0] - si * loc[..., 1], pose[..., 1:2] + si * loc[..., 0] + co * loc[..., 1]], -1)
            g1, on = ground_uv(pt, self.nx, self.ny, self.back)
            m = F.grid_sample(maps.float().flatten(0, 1), g1.transpose(1, 2).reshape(b * s, k, N_PT, 2), mode="bilinear", padding_mode="border", align_corners=False)
            m = m.reshape(b, s, -1, k, N_PT).permute(0, 3, 1, 4, 2) * on[..., None]
            at = pt.reshape(b, -1, 2) if f is None else into(f, pt.reshape(b, -1, 2))
            if isinstance(cells, dict):
                im, vis = cells["read"](cells, b, at[cells["scene"]], pt.new_zeros(k * s * N_PT))
                im = im.transpose(1, 2).reshape(b, k, s, N_PT, -1)
            else:
                g2, vis = project(at, pt.new_zeros(k * s * N_PT), rig.float())
                im = F.grid_sample(cells.float(), g2.reshape(b, k * s, N_PT, 2), mode="bilinear", padding_mode="border", align_corners=False).permute(0, 2, 3, 1).reshape(b, k, s, N_PT, -1)
            vis = vis.reshape(b, k, s, N_PT, 1).float()
            tt = pose.new_tensor(self.t).view(1, 1, s, 1, 1).expand(b, k, s, N_PT, 1) / 6
            x = torch.cat([m, im * vis, torch.eye(N_PT, device=pose.device).expand(b, k, s, N_PT, N_PT), pt / 20, vis, on[..., None].float(), tt,
                           act.float()[..., None, :].expand(b, k, s, N_PT, 6), ego.float()[:, None, None, None].expand(b, k, s, N_PT, ego.shape[-1])], -1)
        h = self.p(x)
        h = self.s(torch.cat([h.amax(3), h.mean(3)], -1))
        q = self.q(torch.cat([g[:, None].expand(b, k, -1), rel] + ([below] if below is not None else []), -1))
        y = self.tf(torch.cat([q[:, :, None], h], 2).reshape(b * k, s + 1, -1)).reshape(b, k, s + 1, -1)
        return self.haz(y[:, :, 1:]).float() if self.haz is not None else None, self.room(y[:, :, 1:]).float()[..., 0] if self.room is not None else None, y[:, :, 0]


def at_times(maps: Tensor, z0: Tensor, clock: float, times: tuple) -> Tensor:
    """Maps rolled at ``clock`` seconds [B, H, ...] (and the present one) read at ``times``: between two steps the neighbours are mixed. -> [B, len(times), ...]"""
    al = torch.cat([z0[:, None], maps], 1)
    out = []
    for t in times:
        i = min(int(t / clock + 1e-6), al.shape[1] - 1)
        f = t / clock - i
        out.append(al[:, i] if f < 1e-6 or i + 1 >= al.shape[1] else (1 - f) * al[:, i] + f * al[:, i + 1])
    return torch.stack(out, 1)


def x_t(x: Tensor) -> Tensor:
    return x.new_tensor(FAR_T)


class Eyes(nn.Module):
    """What the picture encoder learns on the road: for each of its last ``n`` blocks a correction of rank ``r`` to what a patch asks for (queries) and to what it hands on (values), nothing at the start; and how the
    encoder's ``d_enc`` numbers per patch become the ``d_cell`` the maps read, at the start the directions of the stored files. The encoder itself never changes, is no part of this module and comes with the call."""

    def __init__(self, r: int, n: int, d_cell: int, d_enc: int = 1024):
        super().__init__()
        self.a = nn.Parameter(torch.randn(n, d_enc, r) * 0.02)
        self.b = nn.Parameter(torch.zeros(n, r, 2 * d_enc))
        self.out = nn.Parameter(torch.zeros(d_enc, d_cell))
        self.register_buffer("mu", torch.zeros(d_enc))
        self.register_buffer("sd", torch.ones(d_cell))

    def begin(self, mu: Tensor, v: Tensor, sd: Tensor) -> None:
        with torch.no_grad():
            self.mu.copy_(mu)
            self.out.copy_(v)
            self.sd.copy_(sd)

    def corrected(self, i: int):
        def hook(mod, x, y):
            q, v = ((x[0] @ self.a[i].to(y.dtype)) @ self.b[i].to(y.dtype)).chunk(2, -1)
            return y + torch.cat([q, torch.zeros_like(q), v], -1)
        return hook

    def forward(self, encoder: nn.Module, x: Tensor, n_patch: int | None = None) -> Tensor:
        """Pictures ``x`` [M, 3, H, W], normalised, in the encoder's precision -> [M, n_patch, d_cell]; one row per patch of 16 x 16 unless told otherwise"""
        n, n_patch = len(self.a), n_patch or x.shape[-2] // 16 * (x.shape[-1] // 16)
        with torch.autocast(x.device.type, enabled=False):
            h = [k.attn.qkv.register_forward_hook(self.corrected(i)) for i, k in enumerate(encoder.blocks[len(encoder.blocks) - n:])]
            try:
                y = encoder.forward_features(x)[:, -n_patch:].float()
            finally:
                for k in h:
                    k.remove()
            return ((y - self.mu) @ self.out) / self.sd


class Cams(nn.Module):
    """What a set of cameras needs beside one: whom a place asks when several see it (all alike at the start), and where a patch looks when that lies outside the front view (nothing at the start)."""

    def __init__(self, d_cell: int):
        super().__init__()
        self.weigh, self.ray = nn.Linear(d_cell + 2, 1), _mlp(6, 64, 64)
        for w in (self.weigh, self.ray[-1]):
            nn.init.zeros_(w.weight)
            nn.init.zeros_(w.bias)


class HAct2(nn.Module):
    def __init__(self, cfg: HAct2Config):
        super().__init__()
        self.cfg = c = cfg
        d = c.d
        rows = c.back + c.nx                                                 # of the ground map: behind, then ahead
        self.register_buffer("cell_xy", ground_cells(c.nx, c.ny, c.back).float(), persistent=False)
        self.register_buffer("h_m", torch.tensor(HEIGHTS), persistent=False)
        self.emb = nn.Sequential(nn.Conv2d(len(HEIGHTS) * (c.d_cell + 1), 2 * d, 1), nn.GELU(), nn.Conv2d(2 * d, d, 1))
        self.no_prev = nn.Parameter(torch.zeros(d))
        self.pos = nn.Parameter(torch.randn(d, rows, c.ny) * 0.02)
        self.pos_s = nn.Parameter(torch.randn(d, rows // 2, c.ny // 2) * 0.02)
        d_e = c.n_ego + c.n_nav
        self.fuse = nn.Conv2d(3 * d, d, 1)
        self.enc = nn.ModuleList(Block(d, d_e, c.drop) for _ in range(c.enc_depth))
        self.lift_t, self.lift_s = Block(d, d_e, c.drop), Block(d, d_e, c.drop)
        self.register_buffer("code", metric_code(self.cell_xy, 32), persistent=False)
        self.register_buffer("code_s", metric_code(F.avg_pool2d(self.cell_xy.permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0), 32), persistent=False)
        self.goal = nn.ModuleList([Goal(c, c.dp), Goal(c, c.dp), Goal(c, 0)])
        self.wm = nn.ModuleList(LevelWM(c, c.dp + d_e) for _ in range(3))
        self.occ = nn.Conv2d(d, 3, 1)
        nn.init.constant_(self.occ.bias, -4.0)
        self.see = nn.ModuleList(nn.Conv2d(d, d, 1) for _ in range(3))       # imagined map -> what a later frame would show there
        self.sig = SIGReg(256)
        self.idm_in, self.idm = nn.Conv2d(d, 16, 1), _mlp(2 * 16 * (c.nx // 4) * (c.ny // 4), c.dp, 4)
        self.read = nn.ModuleList(PlanRead(c, i) for i in range(3))
        self.res = nn.ModuleList(nn.Linear(c.dp, 2) for _ in range(3))
        for r in self.res:
            nn.init.zeros_(r.weight)
            nn.init.zeros_(r.bias)
        self.comfort = nn.Linear(c.dp, 1)
        self.ref = _mlp(c.dp + c.n_ego, c.dp, BINS)                          # S: belief over how far the reference driver gets in 4 s
        self.along = nn.Linear(c.dp, 1)                                      # S: share of a plan's length that counts as progress along the route
        nn.init.normal_(self.along.weight, std=0.01)
        nn.init.constant_(self.along.bias, 3.0)
        self.w_cmd = nn.Linear(c.dp, 1)                                      # S: how much the turn command matters here
        nn.init.zeros_(self.w_cmd.weight)
        nn.init.constant_(self.w_cmd.bias, 0.0)
        self.mix = nn.Parameter(torch.tensor([1.0, 4.0, 0.5, 0.1]))          # weight of the planner's key, of the predicted score, of the traffic direction, of the distance to the typed goal
        if c.older:                                                          # drawn last: every other weight starts as it does without them
            self.no_older = nn.Parameter(torch.zeros(c.older, d))
            self.fuse_older = nn.Conv2d(c.older * d, d, 1)
        if c.eye_rank:
            self.eyes = Eyes(c.eye_rank, c.eye_blocks, c.d_cell)
        if c.truth:                                                          # drawn last, and says nothing at the start
            self.truth = nn.Sequential(nn.Conv2d(N_KNOWN, d, 1), nn.GELU(), nn.Conv2d(d, d, 1))
            nn.init.zeros_(self.truth[2].weight)
            nn.init.zeros_(self.truth[2].bias)
        if c.cams:
            self.cams = Cams(c.d_cell)
        if c.w_far:
            self.far = _mlp(c.dp + c.n_ego, c.dp, 4 * len(FAR_T) + len(NEXT) + 2 + len(LIGHT) + 1)
        if c.w_man:
            self.man = _mlp(c.dp + c.n_ego, c.dp, len(LAT) + len(LON) + 4)
        if c.w_spread:
            self.space = nn.ModuleList(nn.Conv2d(d, q, 1) for q in OWN_D)   # a level's map -> its own numbers per place; the same for what it imagines and for what it makes of the later picture
            self.keep = nn.ModuleList(nn.Conv2d(q, 3, 1) for q in OWN_D)     # those numbers must tell where road users are at that later time: a space that holds only what never changes in a scene (weather, buildings) cannot
            for k in self.keep:
                nn.init.constant_(k.bias, -4.0)
        if c.hide:                                                           # "not given", in the units of ``ego``: starts at numbers no drive has, 3 m/s backwards at 4.5 m/s2 (no draw, so every other weight starts as without it)
            self.no_ego = nn.Parameter(torch.tensor([-0.3, 1.5, 1.5]))

    def motion_as_said(self, ego: Tensor, no_ego_of: Tensor | None) -> Tensor:
        """What a network may read of the car's own motion: a hidden number is replaced by the learned "not given" one."""
        if no_ego_of is None:
            return ego
        if not hasattr(self, "no_ego"):
            raise ValueError("this model never learned to do without the car's own motion (hide is 0)")
        return torch.where(motion_hidden(no_ego_of), self.no_ego.to(ego), ego)

    def draw_hidden(self, n: int, device) -> Tensor | None:
        """Training: which of ``n`` scenes lose their motion, [n, 2] as :meth:`score` takes it. One draw r per scene: r < hide / 2 all three numbers, r < hide acceleration and yaw rate."""
        if not self.cfg.hide:
            return None
        r = torch.rand(n, device=device)
        return torch.stack([r < self.cfg.hide / 2, r < self.cfg.hide], 1)

    # -- states -------------------------------------------------------------------------------------------------------------------------------------
    def look(self, cells: Tensor, rig: Tensor, pose: Tensor, f: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Frames ``cells`` [M, d_cell, 26, 64] taken from ``pose`` [M, 3] (t0 frame) -> what each shows on the ground map of t0 [M, d, nx, ny], and where it sees the ground [M, 1, nx, ny].
        ``f`` [M, 3]: the ground map lies there instead (training only)."""
        c, m = self.cfg, len(cells)
        with torch.autocast(cells.device.type, enabled=False):
            p = into(pose.float(), self.cell_xy.reshape(-1, 2) if f is None else into(f, self.cell_xy.reshape(-1, 2)))
            n = p.shape[1]
            g, vis = project(p.repeat(1, len(HEIGHTS), 1), self.h_m.repeat_interleave(n), rig.float())
            x = F.grid_sample(cells.float(), g.reshape(m, len(HEIGHTS), n, 2), mode="bilinear", padding_mode="border", align_corners=False)     # [M, d_cell, 3, N]
            vis = vis.reshape(m, 1, len(HEIGHTS), n).float()
            x = torch.cat([x * vis, vis], 1).reshape(m, -1, c.back + c.nx, c.ny)
        return self.emb(x), vis.reshape(m, len(HEIGHTS), c.back + c.nx, c.ny)[:, :1]

    def from_cams(self, t: dict, b: int, p: Tensor, z: Tensor) -> tuple[Tensor, Tensor]:
        """Places ``p`` [P, N, 2] (each in the frame of the car when its camera looked) at heights ``z`` [N], asked of all cameras of their scene: ``t`` = tiles ``cells`` [P, d_cell, 26, 64], ``ok`` [P, 26, 64] = patches that
        carry a picture, ``rig`` [P, 12], ``scene`` [P] in 0 .. b - 1 -> what they show [B, d_cell, N], seen by at least one [B, N]. Any number of cameras, in any order; one that does not see a place has no say there."""
        with torch.autocast(p.device.type, enabled=False):
            g, vis = project(p, z, t["rig"].float())
            ok, at = t["ok"][:, None].float(), g[:, None]
            take = lambda x: F.grid_sample(x, at, mode="bilinear", padding_mode="border", align_corners=False)[:, :, 0]
            part = take(ok)[:, 0]
            x, vis = take(t["cells"].float() * ok) / part[:, None].clamp_min(1e-3), vis & (part >= 0.5)
            w = torch.exp(self.cams.weigh(torch.cat([x.transpose(1, 2), g.abs()], -1))[..., 0].clamp(-8, 8)) * vis
            s = w.new_zeros(b, w.shape[1]).index_add(0, t["scene"], w)
            return x.new_zeros(b, x.shape[1], x.shape[2]).index_add(0, t["scene"], x * w[:, None]) / s[:, None].clamp_min(1e-6), s > 0

    def look_set(self, t: dict, m: int, f: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """:meth:`look` for ``m`` views of the world, each by any number of cameras: ``t`` as in :meth:`from_cams` (``scene`` = which view) with ``pose`` [P, 3] = where the car stood when that camera looked."""
        c, xy = self.cfg, self.cell_xy.reshape(-1, 2)
        with torch.autocast(t["cells"].device.type, enabled=False):
            p = into(t["pose"].float(), xy if f is None else into(f[t["scene"]], xy))
            n = p.shape[1]
            x, vis = self.from_cams(t, m, p.repeat(1, len(HEIGHTS), 1), self.h_m.repeat_interleave(n))
            x, vis = x.reshape(m, -1, len(HEIGHTS), n), vis.reshape(m, 1, len(HEIGHTS), n).float()
            x = torch.cat([x * vis, vis], 1).reshape(m, -1, c.back + c.nx, c.ny)
        return self.emb(x), vis.reshape(m, len(HEIGHTS), c.back + c.nx, c.ny)[:, :1]

    def at_present(self, t: dict) -> dict:
        """The cameras' present pictures as the goals and the plans read them: with the direction every patch looks in. ``ray_at`` = its place in the goals' table of directions (a front view of 120 degrees), ``ray`` = what lies beyond it."""
        now = t["frame"] == 1
        q = {k: t[k][now] for k in ("cells", "ok", "rig", "scene")}
        with torch.autocast(q["cells"].device.type, enabled=False):
            r = q["rig"].float()
            d = rays(r)
            flat = d[..., :2].norm(dim=-1).clamp_min(1e-3)
            az, el = torch.atan2(d[..., 1], d[..., 0]), d[..., 2] / flat
            ray = self.cams.ray(torch.cat([torch.stack([torch.sin(az), torch.cos(az), el], -1), (r[:, None, None, 9:] / 2).expand(*az.shape, 3)], -1)).permute(0, 3, 1, 2)
        return {**q, "ray_at": torch.stack([-az * F_REF / (8 * GRID[1]), -el * F_REF / (8 * GRID[0])], -1), "ray": ray, "read": self.from_cams}

    def tell(self, g: list, ego: Tensor) -> dict:
        """What strategic and tactical say beyond their typed goals, in plain units: read off the goals they hand down."""
        o, c = {}, self.cfg
        if c.w_far:
            x = self.far(torch.cat([g[2].float(), ego.float()], -1)).float()
            f, nx, ev, li, lm = x.split([4 * len(FAR_T), len(NEXT), 2, len(LIGHT), 1], -1)
            f, t = f.unflatten(-1, (len(FAR_T), 4)), f.new_tensor(FAR_T)
            o.update(far_xy=f[..., :2] * 10 * t[:, None], far_v=f[..., 2] * 10, far_s=f[..., 3].clamp(-4.6, 3), next=nx, next_t=ev[:, 0] * 10, next_m=ev[:, 1], light=li, light_m=lm[:, 0])      # the two distances as log(1 + metres)
        if c.w_man:
            x = self.man(torch.cat([g[1].float(), ego.float()], -1)).float()
            la, lo, six = x.split([len(LAT), len(LON), 4], -1)
            o.update(lat=la, lon=lo, six=torch.cat([six[:, :3] * 10, six[:, 3:]], -1))
        return o

    def before(self, cells: Tensor, rig: Tensor, pose: Tensor, has: Tensor, f: Tensor | None = None) -> Tensor:
        """The older pictures ``cells`` [B, n, d_cell, 26, 64] at :data:`OLDER_T`, laid on the ground map of t0 by the places ``pose`` [B, n, 3] the car recorded -> what they add to the fused map [B, d, nx, ny].
        One that is not there (``has`` [B, n]) is replaced by learned numbers."""
        b, n = has.shape
        e, _ = self.look(cells.flatten(0, 1), rig.flatten(0, 1), pose.flatten(0, 1), None if f is None else f.repeat_interleave(n, 0))
        e = e.reshape(b, n, *e.shape[1:])
        return self.fuse_older(torch.where(has.view(b, n, 1, 1, 1).bool(), e, self.no_older[None, :, :, None, None].to(e)).flatten(1, 2))

    def states(self, e: Tensor, has_prev: Tensor, cond: Tensor, more: Tensor | None = None) -> list:
        """Embedded frames ``e`` [B, 2, d, nx, ny] (0.5 s ago, now), both on the ground map of t0: what stands still coincides, what moves does not. -> maps of O, T, S"""
        a, b = e[:, 1], torch.where(has_prev[:, None, None, None].bool(), e[:, 0], self.no_prev[None, :, None, None].to(e))
        flat, hw = (lambda x: x.flatten(2).transpose(1, 2)), (self.cfg.back + self.cfg.nx, self.cfg.ny)
        z = self.fuse(torch.cat([a, b, a - b], 1)) + self.pos
        z = flat(z if more is None else z + more)
        for k in self.enc:
            z = k(z, cond, self.code)
        t = self.lift_t(z, cond, self.code).transpose(1, 2).unflatten(-1, hw)
        s = self.lift_s(flat(F.avg_pool2d(t, 2) + self.pos_s), cond, self.code_s)
        return [z.transpose(1, 2).unflatten(-1, hw), t, s.transpose(1, 2).unflatten(-1, (hw[0] // 2, hw[1] // 2))]

    def imagine(self, z: list, picture, cond: Tensor) -> tuple[list, list, list]:
        """Goals from the top down, then one future per level. -> maps per level [B, H, d, ...], latent goals, typed goals"""
        g, typed, up, fut = [None] * 3, [None] * 3, cond, [None] * 3
        for lv in (2, 1, 0):
            g[lv], typed[lv] = self.goal[lv](z[lv], self.pos_s if lv == 2 else self.pos, picture, up)
            c = torch.cat([g[lv], cond], -1)
            fut[lv] = self.wm[lv].rollout(z[lv], c, ROLL[lv], self.code_s if lv == 2 else self.code) if self.cfg.future == "imagined" else z[lv][:, None].expand(-1, ROLL[lv], -1, -1, -1)
            up = torch.cat([g[lv].detach(), cond], -1)                       # a lower level does not rewrite the goal it is given (v8F)
        return fut, g, typed

    # -- plans ----------------------------------------------------------------------------------------------------------------------------------------
    def score(self, cells: Tensor, rig: Tensor, has_prev: Tensor, nav: Tensor, ego: Tensor, cand: Tensor, base: Tensor, off_cmd: Tensor, *, older: tuple | None = None, truth: Tensor | None = None, cams: dict | None = None, off: tuple = (), swap: Tensor | None = None, no_ego_of: Tensor | None = None, _e=None, _f: Tensor | None = None) -> dict:
        """cells [B, 2, d_cell, 26, 64] (0.5 s ago, now), rig [B, 2, 12], cand [B, K, 12, 2] metres every 0.5 s, base [B, K] the planner's key standardised over all plans of the scene,
        off_cmd [B, K] 1 = the plan's own shape does not follow the turn command (a rule on plan and command, no label). ``off``: levels whose say is removed. ``swap`` [B]: scenes whose imagined future is read instead. ``older``: pictures, camera, car's places and what is there, as :meth:`before` takes them.
        ``cams``: the scene seen by a set of cameras in place of ``cells`` and ``rig`` (then None): tiles as in :meth:`from_cams` with ``frame`` [P] = 0 the picture of 0.5 s ago, 1 the present one.
        ``_f`` [B, 3]: the ground map lies there (metres ahead, left, turn) instead of in the car's frame; training lays scenes out anew with it, the reader looks at one scene in several layouts.
        ``no_ego_of`` [B, 2] bool = (speed hidden, acceleration and yaw rate hidden): every network reads the learned "not given" numbers in their place, geometry reads 0, and a plan whose speed is hidden starts at
        its own first speed. Only for a model that learned to (``hide``)."""
        c = self.cfg
        b, k = base.shape
        said, placing = self.motion_as_said(ego, no_ego_of), motion_for_places(ego, no_ego_of)
        cond = torch.cat([said, nav], -1)
        if (cams is None) != (c.cams == 0):
            raise ValueError("a model for sets of cameras gets its pictures as such a set, and no other model does")
        now = cells[:, 1] if cams is None else self.at_present(cams)
        if _e is None and cams is not None:
            pose = past_pose(placing)[cams["scene"]] * (cams["frame"] == 0)[:, None]
            _e = self.look_set({**cams, "scene": cams["scene"] * 2 + cams["frame"], "pose": pose}, 2 * b, None if _f is None else _f.repeat_interleave(2, 0))[0].unflatten(0, (b, 2))
        if _e is None:
            pose = torch.stack([past_pose(placing), torch.zeros_like(ego)], 1)
            _e, _ = self.look(cells.flatten(0, 1), rig.flatten(0, 1), pose.flatten(0, 1), None if _f is None else _f.repeat_interleave(2, 0))
            _e = _e.reshape(b, 2, *_e.shape[1:])
        if (older is None) != (c.older == 0):
            raise ValueError(f"the model reads {c.older} older pictures, the scene brings {'none' if older is None else older[3].shape[1]}")
        if (truth is None) != (c.truth == 0):
            raise ValueError("a teacher needs the map of road users, and nobody else may have it")
        z = self.states(_e, has_prev, cond, self.truth(truth) if truth is not None else None if older is None else self.before(*older, _f))
        fut, g, typed = self.imagine(z, now, cond)
        maps = [at_times(fut[lv] if swap is None else fut[lv][swap], z[lv] if swap is None else z[lv][swap], CLOCK[lv], READ_T[lv]) for lv in range(3)]
        q = None
        if c.path == "driven":                                               # from here on a plan IS the drive it leads to; the plan, the measured speed and acceleration are all that goes in
            with torch.autocast(cand.device.type, enabled=False):
                q = driven(cand.float(), ego[:, 0].float() * 10, ego[:, 1].float() * 3)
            cand = q[..., :2]
        d = torch.diff(cand, dim=-2, prepend=torch.zeros_like(cand[..., :1, :]))
        psi, v = (_heading(d), d.norm(dim=-1) / 0.5) if q is None else (q[..., 2], q[..., 3])
        v0 = (ego[:, :1] * 10.0).expand(b, k)
        if no_ego_of is not None:                                            # a hidden speed: every plan starts at the speed of its own first step
            v0 = torch.where(no_ego_of[:, :1].bool(), d[:, :, 0].norm(dim=-1).to(v0) / 0.5, v0)
        act = plan_actions(cand.reshape(b * k, -1, 2), v0.reshape(-1)).reshape(b, k, -1, 6)
        pose = torch.cat([cand, psi[..., None], v[..., None]], -1)
        length = d.norm(dim=-1)[:, :, :8].sum(-1)                            # metres in 4 s
        if _f is not None:                                                   # the plans on a map that lies turned and moved
            with torch.autocast(cand.device.type, enabled=False):
                cand = placed(_f, cand.float())
                pose = torch.cat([cand, psi.float()[..., None] + _f[:, None, None, 2:], v.float()[..., None]], -1)
        haz, gap, tok, below, s_res = [], [], [], None, 0.0
        for lv in range(3):
            i = [round(t * 2) - 1 for t in READ_T[lv]]
            at = {0: 3, 1: 7, 2: 11}[lv]                                     # the level's own horizon: 2, 4, 6 s
            t = typed[lv].detach()
            dg = into(torch.cat([t[:, :2], t.new_zeros(b, 1)], 1), cand[:, :, at]) / 10
            rel = torch.cat([dg, dg.norm(dim=-1, keepdim=True), (v[:, :, at:at + 1] - t[:, None, 2:3]) / 10, base[..., None].clamp(-4, 4), length[..., None] / 40, off_cmd[..., None], (cand[:, :, 7, 1:2] / 10)], -1)
            h, r, below = self.read[lv](maps[lv], now, rig[:, 1] if cams is None else None, pose[:, :, i], act[:, :, i], said, g[lv], rel, below, _f)
            haz.append(h)
            gap += [r] if r is not None else []
            tok.append(below)
            a, r = self.res[lv](below).float().unbind(-1)
            if LEVELS[lv] not in off:
                s_res = s_res + torch.sigmoid(r) * torch.tanh(a)
        with torch.autocast(cand.device.type, enabled=False):
            keep = [F.logsigmoid(-haz[0]), F.logsigmoid(-haz[1][:, :, :4])]    # steps NAVSIM scores: O 0.5 .. 2 s, T 2.5 .. 4 s
            if "O" in off:
                keep[0] = keep[0] * 0
            if "T" in off:
                keep[1] = keep[1] * 0
            ok = torch.exp(torch.cat(keep, 2).sum(2))                        # [B, K, 4]: chance that nothing of the kind happens
            p_ref = torch.softmax(self.ref(torch.cat([g[2].float(), said.float()], -1)), -1)
            prog = length.float() * torch.sigmoid(self.along(tok[2].float())[..., 0]) * 1.05
            ep = ref_belief_ep(p_ref, prog) if "S" not in off else torch.ones_like(prog)
            com = self.comfort(tok[0].float())[..., 0] + 4.0
            u = ok[..., 1] * ok[..., 0] * (5 * ep + 5 * ok[..., 2] + 2 * torch.sigmoid(com)) / 12
            dist = (cand[:, :, 7].float() - typed[1].detach()[:, None, :2].float()).norm(dim=-1)
            leave, dist = (dist - FREE[0] - FREE[1] * typed[1].detach()[:, None, :2].float().norm(dim=-1)).clamp(0, 10), dist.clamp_max(10)
            if c.say == "factors":                                           # the loss's own prices, on the model's own beliefs; the planner's ranking decides between near equals
                s = SAY_SCALE * (u - c.p_cmd * off_cmd.float() - c.p_dir * (1 - ok[..., 3]) - c.p_hum * dist + SAY_KEY * base.float())
                if c.p_goal:
                    s = s - SAY_SCALE * c.p_goal * leave
            else:
                m = F.softplus(self.mix.float() + 0.0)
                s = m[0] * base.float() + m[1] * u - m[2] * (1 - ok[..., 3]) - F.softplus(self.w_cmd(g[2].float())) * off_cmd.float() - m[3] * dist + s_res
        return {"score": s, "u": u, "ok": ok, "ep": ep, "com": com, "prog": prog, "length": length, "p_ref": p_ref, "haz": haz, "gap": torch.cat([gap[0], gap[1][:, :, :4]], 2) if gap else None, "pose": pose, "res": s_res, "goal": typed, "g": g, "z": z, "fut": fut, "cond": cond, "leave": leave, "levels": self.tell(g, said)}

    # -- training -------------------------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def hazard_loss(haz: list, t_fail: Tensor, m: Tensor) -> Tensor:
        """``t_fail`` [B, K, 4] tenths of a second at which each kind first happens (>= 41 = never within 4 s): a step before it is a 0, the step that reaches it a 1, later steps say nothing."""
        x = torch.cat([haz[0], haz[1][:, :, :4]], 2)                         # [B, K, 8, 4]
        end = (torch.arange(8, device=x.device) + 1).view(1, 1, 8, 1) * 5
        t = t_fail[:, :, None].float()
        y, w = (t <= end).float() * (t > end - 5), (t > end - 5).float() * m[:, :, None, None]
        y = torch.where(end == 5, (t <= end).float(), y)
        w = torch.where(end == 5, m[:, :, None, None].expand_as(w), w)
        l = F.binary_cross_entropy_with_logits(x, y, reduction="none") * w
        return l.sum((0, 1, 2)).sum() / m.sum().clamp_min(1) / len(HAZ)

    @staticmethod
    def hazard_soft(haz: list, soft: Tensor, m: Tensor) -> Tensor:
        """:meth:`hazard_loss` with a teacher's word in place of how it ended: ``soft`` [B, K, 8, 4] its logits for "fails in this step, if it has come so far". Each step counts as much as the teacher believes that the plan gets there;
        with a teacher that is sure of the true outcome both are the same number."""
        x, t = torch.cat([haz[0], haz[1][:, :, :4]], 2), soft.float()
        w = torch.exp(torch.cumsum(F.logsigmoid(-t), 2) - F.logsigmoid(-t)) * m[:, :, None, None]
        return (F.binary_cross_entropy_with_logits(x, torch.sigmoid(t), reduction="none") * w).sum() / m.sum().clamp_min(1) / len(HAZ)

    def _seen(self, b: dict, f_: Tensor | None, no_ego_of: Tensor | None = None) -> tuple:
        """The pictures of a training batch on the ground map of t0: what each frame shows [B, nf, d, nx, ny], where it sees the ground, which frames there are, and where the car stood."""
        c, n = self.cfg, len(b["ego"])
        nf = b["cells"].shape[1] if c.future == "imagined" else 2
        has = b["has"][:, :nf].bool()
        pose = b["pose"][:, :nf].clone()
        pose[:, 0] = past_pose(motion_for_places(b["ego"], no_ego_of))       # the past place comes from the measured motion, as at inference
        idx = has.flatten().nonzero()[:, 0]
        parts = []
        if c.cams:
            t = b["cams"]
            of = t["scene"] * 2 + t["frame"]
            parts.append(self.look_set({**t, "scene": of, "pose": pose[:, :2].flatten(0, 1)[of]}, 2 * n, None if f_ is None else f_.repeat_interleave(2, 0)) + ((torch.arange(2 * n, device=of.device) // 2 * nf + torch.arange(2 * n, device=of.device) % 2),))
        for f in (idx[idx % nf < 2] if not c.cams else idx[:0], idx[idx % nf >= 2]):                    # later frames are targets only: they teach the maps nothing directly, in either arm
            with torch.set_grad_enabled(torch.is_grad_enabled() and bool(len(f)) and int(f[0]) % nf < 2):
                parts.append(self.look(b["cells"][:, :nf].flatten(0, 1)[f], b["rig"][:, :nf].flatten(0, 1)[f], pose.flatten(0, 1)[f], None if f_ is None else f_[f // nf]) + (f,) if len(f) else None)
        put = lambda k: sum(q[k].new_zeros(n * nf, *q[k].shape[1:]).index_copy(0, q[2], q[k]) for q in parts if q is not None).reshape(n, nf, *parts[0][k].shape[1:])
        e, vis = put(0), put(1)
        return e, vis, has, pose, nf

    def _world(self, b: dict, o: dict, e: Tensor, vis: Tensor, has: Tensor, f_: Tensor | None, nf: int) -> dict:
        """What needs no plan: the goals of the three levels, where road users are now and later, what later pictures show, the car's own motion, and what strategic and tactical say beyond their goals."""
        c, lo, n, dev = self.cfg, {}, len(b["ego"]), b["ego"].device
        # goals in plain units: the driven place, speed and stop after 2, 4 and 6 s, the times at which `score` holds the plans against them
        for lv, j in ((0, 3), (1, 7), (2, 11)):
            w = b["log_ok"][:, :j + 1].all(1).float()
            lo[f"goal_{LEVELS[lv]}"] = (HAct.goal_loss(o["goal"][lv].float(), b["log_xy"], j) * w).sum() / w.sum().clamp_min(1)
        # the world model: where road users are, now and later, and what the later frame shows
        tb = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)
        occ = occupancy(b["box"].float(), b["box_ok"], b["kind"], self.cell_xy)
        occ_side = occ                                                       # beside and behind: with the road users farther back than the pack records (``rear``), per cell and kind the larger of both
        if (c.back or c.around) and "rear" in b:
            q = b["rear"]
            occ_side = torch.maximum(occ, occupancy(q["box"].float(), q["box_ok"], q["kind"], self.cell_xy))
        fan = (self.cell_xy[..., 1].abs() < 1.8 * self.cell_xy[..., 0]).float()       # inside the camera's 120 degrees
        ahead = (torch.arange(c.back + c.nx, device=dev) >= c.back).float()[:, None]  # the rows ahead of the car; the front part of the map loss is these alone
        fan = fan * ahead
        fan_ = fan
        if f_ is not None:
            q = into(f_, self.cell_xy.reshape(-1, 2)).reshape(n, 1, 1, c.back + c.nx, c.ny, 2)
            fan_ = (q[..., 1].abs() < 1.8 * q[..., 0]).float() * ahead
        z, fut = o["z"], o["fut"]
        side = None
        if c.back or c.around:                                               # beside and behind: cells a side picture looks towards, outside the front part
            side = self.side_cells(b.get("cams"), n, f_, dev) * (1 - (fan_.reshape(-1, c.back + c.nx, c.ny) > 0).float())

        def occ_loss(maps, times, cells=None):
            i = [tb.index(q) for q in times]
            t, v = (occ if cells is None else occ_side)[:, i].float(), b["box_t"][:, i].float()
            x = self.occ(maps.flatten(0, 1)).float().reshape(t.shape)
            l = F.binary_cross_entropy_with_logits(x, t, pos_weight=x.new_full((3, 1, 1), 3.0), reduction="none") * (fan_ if cells is None else cells[:, None, None])
            part = b["kinds"][0].to(l) if "kinds" in b else None            # a set of scenes that does not name every kind says nothing about the others
            per = l.sum((-1, -2)).mean(2) if part is None else (l.sum((-1, -2)) * part[None, None]).sum(2) / part.sum()
            if cells is None:
                return (per * v).sum() / v.sum().clamp_min(1) / fan.sum()
            return (per * v).sum() / (v * cells.sum((-1, -2))[:, None]).sum().clamp_min(1)      # a mean over the side cells of the scenes and times that count

        def both(name, maps, times):
            front = occ_loss(maps, times)
            if side is None:
                return front
            lo[f"m_side_{name}"] = occ_loss(maps, times, side)
            return front + 0.5 * lo[f"m_side_{name}"]
        lo["occ_now"] = 0.5 * (both("occ_now_0", z[0][:, None], (0.0,)) + both("occ_now_1", z[1][:, None], (0.0,)))
        if side is not None:
            lo["m_side_occ_now"] = 0.5 * (lo.pop("m_side_occ_now_0") + lo.pop("m_side_occ_now_1"))
        if c.future == "imagined":
            lo["occ_O"], lo["occ_T"] = both("occ_O", fut[0], (0.5, 1.0, 1.5, 2.0)), both("occ_T", fut[1], (1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
            with torch.no_grad():                                            # what "nothing moves" would score at the same times (logged, not trained)
                lo["m_occ_T_still"] = occ_loss(z[1][:, None].expand(-1, 6, -1, -1, -1), (1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
            if c.w_spread:
                lo.update(self._own_spaces(e, vis, has, fut, occ, b))
            else:
                sg = torch.cat([F.avg_pool2d(e[:, j], 2)[:, None] for j in range(nf)], 1)
                sv = torch.cat([F.avg_pool2d(vis[:, j], 2)[:, None] for j in range(nf)], 1)
                for lv, pairs in enumerate(SEEN_AT):                             # (frame, step of the level)
                    fr, st = [p[0] for p in pairs], [p[1] for p in pairs]
                    tgt, w = ((e, vis) if lv < 2 else (sg, sv))
                    tgt, w = tgt[:, fr].detach().float(), w[:, fr] * has[:, fr, None, None, None]
                    pr = self.see[lv](fut[lv][:, st].flatten(0, 1)).float().reshape(tgt.shape)
                    den = (w.sum() * tgt.shape[2]).clamp_min(1)
                    lo[f"see_{LEVELS[lv]}"] = ((pr - tgt).pow(2) * w).sum() / den
                    with torch.no_grad():
                        now = (e if lv < 2 else sg)[:, 1:2].float()
                        lo[f"m_see_skill_{LEVELS[lv]}"] = 1 - lo[f"see_{LEVELS[lv]}"] / (((now - tgt).pow(2) * w).sum() / den).clamp_min(1e-9)
        # against collapse, the same in both arms (the two frames of inference): spread of the embedded frames, and the car's own motion readable from the two pictures, each laid out from where it was taken
        # (on the common map of t0 what stands still coincides, there is no motion left to read)
        seen = has[:, :2] & (vis[:, :2].flatten(2).sum(-1) > 0)
        if c.back:                                                           # places are drawn from the rows ahead and from places a camera saw: rows nobody ever looks at would fill the sample
            where = vis[:, :2, 0] > 0
            where[:, :, c.back:] = True
            tok = e[:, :2].permute(0, 1, 3, 4, 2)[where & seen[..., None, None]]
        else:
            tok = e[:, :2].permute(0, 1, 3, 4, 2)[seen].flatten(0, 2)
        lo["sig"] = self.sig(tok[torch.randint(len(tok), (min(2048, len(tok)),), device=tok.device)].float())
        with torch.no_grad():
            lo["m_spread"] = tok.float().std(0).mean()                       # towards 0 = the maps collapse
        if c.cams:
            t = b["cams"]
            w = t["frame"] == 0
            own, _ = self.look_set({**{k: t[k][w] for k in ("cells", "ok", "rig", "scene")}, "pose": torch.zeros(int(w.sum()), 3, device=dev)}, n, f_)
        else:
            own, _ = self.look(b["cells"][:, 0], b["rig"][:, 0], torch.zeros(n, 3, device=dev), f_)
        p0, w = b["pose"][:, 0].float(), has[:, 0].float()
        o0 = into(p0, torch.zeros_like(p0[:, None, :2]))[:, 0]               # the origin of t0 as seen from the car half a second earlier
        if f_ is not None:                                                   # both maps lie at ``f_`` in their own car's frame: the motion between them, told in the maps' frame
            o0 = placed(f_, into(p0, into(f_, torch.zeros_like(p0[:, None, :2]))))[:, 0]
        t = torch.cat([o0 / 10, torch.sin(-p0[:, 2:]), torch.cos(p0[:, 2:]) - 1], -1)
        x = self.idm(torch.cat([F.avg_pool2d(self.idm_in(q[:, :, c.back:]), 4).flatten(1) for q in (own, e[:, 1])], -1)).float()      # the motion head reads the rows ahead only
        lo["idm"] = ((x - t).pow(2).mean(-1) * w).sum() / w.sum().clamp_min(1)
        lo.update(self._levels(b, o["levels"]))
        return lo

    @torch.no_grad()
    def side_cells(self, t: dict | None, n: int, f: Tensor | None, device) -> Tensor:
        """[n, rows, ny] 1 = the cell lies in the direction a side picture of the present looks: inside the columns of that tile that carry a picture, seen from the tile's own camera. ``t`` = the set of cameras, its
        side tiles marked ``side``; None, or no such mark, = no side picture. ``f``: the map lies there."""
        xy = self.cell_xy.reshape(-1, 2)
        out = torch.zeros(n, len(xy), device=device)
        if t is None or "side" not in t:
            return out.reshape(n, self.cfg.back + self.cfg.nx, self.cfg.ny)
        w = ((t["frame"] == 1) & t["side"].bool()).nonzero()[:, 0]
        if len(w):
            rig, scene = t["rig"][w].float(), t["scene"][w]
            p = xy.expand(len(w), -1, -1) if f is None else into(f, xy)[scene]
            q = torch.cat([p, p.new_full((len(w), len(xy), 1), ROAD_Z)], -1) - rig[:, None, 9:]
            q = q @ rig[:, :9].reshape(-1, 3, 3)
            col = torch.floor(((IMG_W - 1) / 2 + F_REF * torch.atan2(q[..., 0], q[..., 2]) + 0.5) / 16).long()
            there = t["ok"][w].any(1).gather(1, col.clamp(0, GRID[1] - 1)) & (col >= 0) & (col < GRID[1])
            out = (out.index_add(0, scene, there.float()) > 0).float()
        return out.reshape(n, self.cfg.back + self.cfg.nx, self.cfg.ny)

    def _own_spaces(self, e: Tensor, vis: Tensor, has: Tensor, fut: list, occ: Tensor, b: dict) -> dict:
        """Every level predicts in its own latent space (H-JEPA): its target is what the level itself makes of the later picture. That picture alone goes in, not the motion or the command, so nothing but the picture can be in the target; the
        gradient reaches both sides. Against collapse: the numbers of a place are spread out over the scenes of the batch (what a place always shows does not count), and they tell where road users are at that later time, wherever the later
        picture sees the ground."""
        c, lo, n = self.cfg, {}, len(e)
        s, j = has[:, 2:].nonzero(as_tuple=True)
        j = j + 2
        alone = lambda x: self.states(torch.stack([x, x], 1), x.new_zeros(len(x)), x.new_zeros(len(x), c.n_ego + c.n_nav))
        late = alone(e[s, j]) if len(s) else None
        with torch.no_grad():                                                # what "nothing changes" would score in the same space (logged, not trained)
            now = alone(e[:, 1])
        part = b["kinds"][0].to(occ) if "kinds" in b else occ.new_ones(3)
        for lv, pairs in enumerate(SEEN_AT):
            q, down = LEVELS[lv], (lambda x: F.avg_pool2d(x, 2)) if lv == 2 else (lambda x: x)
            step = torch.tensor([dict(pairs).get(f, -1) for f in range(len(FRAME_T))], device=s.device)
            i = (step[j] >= 0).nonzero()[:, 0]
            if not len(i):                                                   # no scene of this batch brings a picture this level is held against
                lo.update({k + q: fut[lv].float().sum() * 0 for k in ("see_", "spread_", "keep_", "m_see_skill_", "m_change_", "m_spread_")})
                continue
            si, ji = s[i], j[i]
            tgt, w = self.space[lv](late[lv][i]).float(), down(vis[si, ji].float())
            pr = self.space[lv](fut[lv][si, step[ji]]).float()
            den = (w.sum() * tgt.shape[1]).clamp_min(1)
            lo[f"see_{q}"] = ((pr - tgt).pow(2) * w).sum() / den
            on = (w > 0.5).float()                                           # [M, 1, h, w]
            k = on.sum(0)
            mid = (tgt * on).sum(0) / k.clamp_min(1)
            tok = ((tgt - mid) * (k / (k - 1).clamp_min(1)).sqrt()).permute(0, 2, 3, 1)[(on * (k > 1))[:, 0] > 0]
            lo[f"spread_{q}"] = self.sig(tok[torch.randint(len(tok), (min(2048, len(tok)),), device=tok.device)]) if len(tok) else tgt.sum() * 0
            tb = torch.tensor(IN_BOX, device=s.device)[ji]
            y, v = occ[si, tb].float(), b["box_t"][si, tb].float().view(-1, 1, 1, 1) * w
            l = F.binary_cross_entropy_with_logits(self.keep[lv](tgt), F.max_pool2d(y, 2) if lv == 2 else y, pos_weight=y.new_full((3, 1, 1), 3.0), reduction="none") * v
            lo[f"keep_{q}"] = (l.sum((0, 2, 3)) * part).sum() / part.sum() / v.sum().clamp_min(1)
            with torch.no_grad():
                still = ((self.space[lv](now[lv][si]).float() - tgt).pow(2) * w).sum() / den
                lo[f"m_see_skill_{q}"] = 1 - lo[f"see_{q}"] / still.clamp_min(1e-9)
                lo[f"m_change_{q}"] = still / 2 / ((tgt - mid).pow(2) * w).sum().div(den).clamp_min(1e-9)      # how much of the spread is change within a scene: towards 0 = the level holds only what never changes
                lo[f"m_spread_{q}"] = tok.std(0).mean() if len(tok) > 1 else tok.sum() * 0
        return lo

    def _levels(self, b: dict, q: dict) -> dict:
        """``far_xy`` [B, 4, 2], ``far_v``, ``far_ok`` [B, 4] at :data:`FAR_T`; ``next``, ``light``, ``lat``, ``lon`` [B] classes, -1 = not known; ``next_t`` s, ``next_m``, ``light_m`` metres; ``lat_lc`` [B] = lane changes could be told from keeping the lane."""
        c, lo = self.cfg, {}

        def named(x, y):
            return F.cross_entropy(x, y.long().clamp_min(0), reduction="none").mul(y >= 0).sum() / (y >= 0).sum().clamp_min(1)

        def right(x, y):
            return ((x.argmax(-1) == y) & (y >= 0)).sum() / (y >= 0).sum().clamp_min(1)
        if c.w_far:
            t, w, (x, y, v) = x_t(q["far_xy"]), b["far_ok"].float(), (q["far_xy"], b["far_xy"].float().nan_to_num(), b["far_v"].float().nan_to_num())
            per = ((x - y) / (10 * t[:, None])).abs().sum(-1)                # a share of the way at 10 m/s: 30 s weigh as much as 10 s
            lo["far"] = ((per * torch.exp(-q["far_s"]) + 2 * q["far_s"] + F.smooth_l1_loss(q["far_v"] / 10, v / 10, reduction="none")) * w).sum() / w.sum().clamp_min(1)
            ev, li = b["next"] > 0, b["light"] > 0
            lo["next"] = named(q["next"], b["next"]) + ((F.smooth_l1_loss(q["next_t"] / 10, b["next_t"].float().nan_to_num() / 10, reduction="none") + F.smooth_l1_loss(q["next_m"], torch.log1p(b["next_m"].float().nan_to_num().clamp_min(0)), reduction="none")) * ev).sum() / ev.sum().clamp_min(1)
            lo["light"] = named(q["light"], b["light"]) + (F.smooth_l1_loss(q["light_m"], torch.log1p(b["light_m"].float().nan_to_num().clamp_min(0)), reduction="none") * li).sum() / li.sum().clamp_min(1)
            with torch.no_grad():
                d = (x - y).norm(dim=-1) * w
                lo["m_far_10s_m"], lo["m_far_30s_m"] = d[:, 0].sum() / w[:, 0].sum().clamp_min(1), d[:, 3].sum() / w[:, 3].sum().clamp_min(1)
                lo["m_next_right"], lo["m_light_right"] = right(q["next"], b["next"]), right(q["light"], b["light"])
        if c.w_man:
            la = torch.cat([q["lat"][:, :3], q["lat"][:, 3:].masked_fill(~b["lat_lc"].bool()[:, None], -30.0)], -1)
            lo["lat"], lo["lon"] = named(la, b["lat"]), named(q["lon"], b["lon"])
            w = b["log_ok"][:, :12].all(1).float()
            lo["six"] = (HAct.goal_loss(q["six"], b["log_xy"], 11) * w).sum() / w.sum().clamp_min(1)
            with torch.no_grad():
                lo["m_lat_right"], lo["m_lon_right"] = right(la, b["lat"]), right(q["lon"], b["lon"])
        return lo

    def world_loss(self, b: dict, no_ego_of: Tensor | None = None) -> dict:
        """The losses of scenes without plans: pictures, camera, command, own motion, driven path, boxes and level labels as in :meth:`loss`; ``kinds`` [B, 3] = which kinds of road users its boxes name.
        ``no_ego_of`` as :meth:`score` takes it."""
        c = self.cfg
        e, vis, has, _, nf = self._seen(b, None, no_ego_of)
        said = self.motion_as_said(b["ego"], no_ego_of)
        cond = torch.cat([said, b["nav"]], -1)
        z = self.states(e[:, :2], has[:, 0], cond)
        fut, g, typed = self.imagine(z, self.at_present(b["cams"]) if c.cams else b["cells"][:, 1], cond)
        return self._world(b, {"z": z, "fut": fut, "goal": typed, "g": g, "levels": self.tell(g, said)}, e, vis, has, None, nf)

    def loss(self, b: dict) -> dict:
        """``b``: cells [B, 6, d_cell, 26, 64] at :data:`FRAME_T` with ``has`` [B, 6], ``rig`` [B, 6, 12], ``pose`` [B, 6, 3] of the car at those times (t0 frame); nav, ego, cand, base, off_cmd as in
        :meth:`score`; ``pdms``, ``ddc`` [B, K] true scores, ``t_fail`` [B, K, 4], ``prog`` [B, K], ``ref`` [B] metres, ``com`` [B, K], ``cand_ok`` [B, K]; ``log_xy`` [B, 16, 2] driven, ``log_ok``;
        ``box`` [B, A, 11, 5], ``box_ok``, ``kind`` at 0, 0.5 .. 4, 5, 6 s, ``box_t`` [B, 11] = the recording still runs at that time (an empty road and an ended recording are not the same)."""
        c, lo = self.cfg, {}
        n, dev, f_ = len(b["base"]), b["base"].device, None
        if c.mirror > 0:
            b = mirrored(b, torch.rand(n, device=dev) < c.mirror)
        if c.turn > 0 or c.shift > 0:
            f_ = (2 * torch.rand(n, 3, device=dev) - 1) * torch.tensor([c.shift, c.shift, math.radians(c.turn)], device=dev)
        hidden = self.draw_hidden(n, dev)                                    # no draw when ``hide`` is 0
        e, vis, has, pose, nf = self._seen(b, f_, hidden)
        base = b["base"] * (torch.rand(n, 1, device=b["base"].device) >= c.base_drop).to(b["base"])
        o = self.score(b["cells"][:, :2], b["rig"][:, :2], has[:, 0], b["nav"], b["ego"], b["cand"], base, b["off_cmd"], older=tuple(b[k] for k in OLDER) if c.older else None, truth=b["truth"] if c.truth else None, cams=b["cams"] if c.cams else None, no_ego_of=hidden, _e=e[:, :2], _f=f_)
        o["base"] = base
        if hidden is not None:
            o["hidden"] = hidden
        m = b["cand_ok"].float()
        d4 = (b["cand"][:, :, 7] - b["log_xy"][:, None, 7]).norm(dim=-1).clamp_max(10) * b["log_ok"][:, 7:8].float()
        y = b["pdms"] - c.p_cmd * b["off_cmd"] - c.p_dir * (1 - b["ddc"]) - c.p_hum * d4
        pi = torch.softmax((o["score"] / c.tau).masked_fill(m == 0, -1e4), -1)
        lo["sel"] = (y.masked_fill(m == 0, -9).amax(-1) - (pi * y).sum(-1)).mean()
        with torch.no_grad():
            lo["m_pdms_miss"] = (b["pdms"].masked_fill(m == 0, -9).amax(-1) - (pi * b["pdms"]).sum(-1)).mean()
        lo["haz"] = self.hazard_loss(o["haz"], b["t_fail"], m)
        if c.soft > 0:
            lo["m_haz_label"], lo["m_haz_teacher"] = lo["haz"].detach(), self.hazard_soft(o["haz"], b["soft_haz"], m)
            lo["haz"], lo["m_haz_teacher"] = (1 - c.soft) * lo["haz"] + c.soft * lo["m_haz_teacher"], lo["m_haz_teacher"].detach()
        if f_ is not None:                                                   # from here on the labels that are places lie on the moved map, too
            moved = lambda x: torch.cat([placed(f_, x[..., :2].float()), x[..., 2:3].float() + f_[:, None, None, 2:], x[..., 3:].float()], -1)
            b = {**b, "log_xy": placed(f_, b["log_xy"].float()), "box": moved(b["box"]), **({"rear": {**b["rear"], "box": moved(b["rear"]["box"])}} if "rear" in b else {})}
        if c.w_gap > 0:
            with torch.autocast(m.device.type, enabled=False):
                t = room(o["pose"][:, :, :8].float(), b["box"].float(), b["box_ok"].bool())
                w = m[:, :, None] * b["box_t"][:, [3, 4, 5, 6, 7, 8, 9, 9]].float()[:, None]     # the recording still runs one second later
                x = o["gap"].float()
                lo["gap"] = (F.smooth_l1_loss(x, t, reduction="none", beta=0.5) * w).sum() / w.sum().clamp_min(1)
                with torch.no_grad():
                    w = w * (t < 1)
                    lo["m_gap_err_m"] = ((x - t).abs() * w).sum() / w.sum().clamp_min(1)          # where it is tight
        lo["com"] = (F.binary_cross_entropy_with_logits(o["com"], b["com"], reduction="none") * m).sum() / m.sum().clamp_min(1)
        lo["prog"] = (F.smooth_l1_loss(o["prog"] / 10, b["prog"] / 10, reduction="none") * m).sum() / m.sum().clamp_min(1)
        r = (b["ref"].clamp(0, BINS * BIN_M - 1e-3) / BIN_M - 0.5).clamp(0, BINS - 1)
        i, f = r.floor().long(), r - r.floor()
        q = torch.log(o["p_ref"].clamp_min(1e-8))
        lo["ref"] = -((1 - f) * q.gather(1, i[:, None])[:, 0] + f * q.gather(1, (i + 1).clamp_max(BINS - 1)[:, None])[:, 0]).mean()
        if c.soft > 0:
            lo["ref"] = (1 - c.soft) * lo["ref"] - c.soft * (b["soft_ref"].float() * q).sum(-1).mean()
        with torch.no_grad():
            bins = (torch.arange(BINS, device=r.device) + 0.5) * BIN_M
            lo["m_ref_err_m"] = ((o["p_ref"] * bins).sum(-1) - b["ref"]).abs().mean()
        lo.update(self._world(b, o, e, vis, has, f_, nf))
        if "own" in b:                                                       # scenes that hold no plans: they teach what the levels say and what the world does next, nothing about plans
            lo.update({("m_own_" + k[2:] if k.startswith("m_") else "own_" + k): v for k, v in self.world_loss(b["own"], self.draw_hidden(len(b["own"]["ego"]), dev)).items()})
        lo["total"] = c.w_sel * lo["sel"] + c.w_haz * lo["haz"] + 0.05 * lo["com"] + 0.1 * lo["prog"] + c.w_ref * lo["ref"] + c.w_goal * sum(lo[f"goal_{q}"] for q in LEVELS) \
            + c.w_occ * (lo["occ_now"] + lo.get("occ_O", 0.0) + lo.get("occ_T", 0.0)) + c.w_jepa * sum(lo.get(f"see_{q}", 0.0) for q in LEVELS) + c.w_sig * lo["sig"] + c.w_idm * lo["idm"] + c.w_gap * lo.get("gap", 0.0)
        if c.w_spread:                                                       # the levels' own spaces: road users at the later time weigh as much as they do elsewhere
            lo["total"] = lo["total"] + sum(w * (c.w_spread * lo[f"{p}spread_{q}"] + c.w_occ * lo[f"{p}keep_{q}"]) for p, w in (("", 1.0), *((("own_", len(b["own"]["ego"]) / n),) if "own" in b else ())) for q in LEVELS)
        far, man = (lambda p: sum(lo.get(p + q, 0.0) for q in ("far", "next", "light"))), (lambda p: sum(lo.get(p + q, 0.0) for q in ("lat", "lon", "six")))
        if c.w_far or c.w_man:
            lo["total"] = lo["total"] + c.w_far * far("") + c.w_man * man("")
        if "own" in b:                                                       # a scene of theirs weighs as much as one of ours, at the same prices
            lo["total"] = lo["total"] + len(b["own"]["ego"]) / n * (c.w_goal * sum(lo[f"own_goal_{q}"] for q in LEVELS) + c.w_occ * (lo["own_occ_now"] + lo.get("own_occ_O", 0.0) + lo.get("own_occ_T", 0.0))
                                                                    + c.w_jepa * sum(lo.get(f"own_see_{q}", 0.0) for q in LEVELS) + c.w_sig * lo["own_sig"] + c.w_idm * lo["own_idm"] + c.w_far * far("own_") + c.w_man * man("own_"))
        lo["out"] = o
        return lo

    def built_levers(self) -> dict:
        c = self.cfg
        return {"future": c.future, "say": c.say, "path": c.path, "ahead": c.ahead, "n_points": self.read[0].n_pt, "d": self.pos.shape[0], "dp": self.read[0].s.out_features, "grid": tuple(self.pos.shape[1:]), "enc_depth": len(self.enc), "wm_depth": [len(w.blocks) for w in self.wm],
                "d_cell": self.emb[0].in_channels // len(HEIGHTS) - 1, "tau": c.tau, "p_cmd": c.p_cmd, "p_dir": c.p_dir, "p_hum": c.p_hum,
                **{k: getattr(c, k) for k in ("base_drop", "w_sel", "w_haz", "w_occ", "w_jepa", "w_goal", "w_ref", "w_sig", "w_idm", "w_gap", "mirror", "turn", "shift", "soft")}, "truth": int(hasattr(self, "truth")), "drop": sorted({q.p for q in self.modules() if isinstance(q, nn.Dropout)}), "older": self.fuse_older.in_channels // self.pos.shape[0] if hasattr(self, "fuse_older") else 0, "eye_rank": self.eyes.a.shape[2] if hasattr(self, "eyes") else 0, "eye_blocks": len(self.eyes.a) if hasattr(self, "eyes") else 0, "cams": c.cams if hasattr(self, "cams") else 0.0, "w_far": c.w_far if hasattr(self, "far") else 0.0, "w_man": c.w_man if hasattr(self, "man") else 0.0, "p_goal": c.p_goal, "w_spread": c.w_spread if hasattr(self, "space") else 0.0, "back": self.pos.shape[1] - c.nx, "hide": c.hide if hasattr(self, "no_ego") else 0.0, "around": c.around if hasattr(self, "cams") else 0.0, "params": sum(p.numel() for p in self.parameters())}
