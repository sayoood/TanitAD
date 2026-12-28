#!/usr/bin/env python3
"""Trains one arm of HAct 2 (``tanitad/models/hact2.py``). Every option must be named in the argv: no option has a default, so nothing can be on or off by silence. A real run starts only with a
launch-gate PASS for this commit, argv and data (``hact2_gate.py``); ``--probe-steps`` runs are the gate's own smoke.

Data: ``pack2_<set>.npz`` files (comma separated), ``cells.npy`` with ``rig.npy`` and ``state.json`` beside it; all from ``hact2_data.py``."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(HERE) not in sys.path:
    sys.path.insert(0, os.path.dirname(HERE))
from tanitad.models import hact as H1  # noqa: E402
from tanitad.models import hact2 as H  # noqa: E402

PATHS = ("packs", "cells", "out", "yield-file", "start-file", "weights", "soft-file", "levels", "own-pack", "around-files", "free-plans")      # the last six: "none", or the checkpoint a run goes on from, the folder of the encoder that learns with it, and a teacher's beliefs (``hact2_read.py soft``)
#: ``levels``: the files of ``hact2_levels.py``, one per pack, "-" for a pack without; ``own-pack``: the scenes of our augmented set (``hact2_own.py``); ``around-files``: the lists of side and rear pictures
#: (``hact2_around.py list``), one per pack; ``free-plans``: plans made without the planner and how each of them ends (``hact2_free.py``), one file per pack
MODEL = ("future", "say", "path", "ahead", "d", "wm_depth", "enc_depth", "p_cmd", "p_dir", "p_hum", "base_drop", "w_sel", "w_haz", "w_occ", "w_jepa", "w_goal", "w_ref", "w_sig", "w_idm", "mirror", "turn", "shift", "drop", "older", "eye_rank", "eye_blocks", "w_gap", "truth", "soft", "cams", "w_far", "w_man", "p_goal", "w_spread", "back", "hide", "around")


@dataclasses.dataclass(frozen=True, slots=True)
class FitConfig:
    """Every lever of a run. No defaults: a missing or unknown key is refused."""
    future: str                # imagined | copy
    say: str                   # free | factors: how the levels speak
    path: str                  # drawn | driven: a plan as its points, or as the drive the car makes of it
    ahead: str                 # middle | corners: where a plan looks ahead of the car
    d: int                     # width of the ground state
    wm_depth: int
    enc_depth: int
    p_cmd: float               # price of not following the turn command (score / 100)
    p_dir: float               # price of driving against the traffic direction
    p_hum: float               # price per metre from the human's place after 4 s
    base_drop: float           # share of training scenes whose planner ranking is hidden
    w_sel: float               # choosing the plan: points left on the table by the pick
    w_haz: float               # when and how a plan fails
    w_occ: float               # where road users are, now and imagined
    w_jepa: float              # imagined map against what the later frame shows
    w_goal: float              # typed goals of the three levels
    w_ref: float               # belief over the reference driver's distance
    w_sig: float
    w_idm: float
    mirror: float              # share of training scenes seen in a mirror
    turn: float                # degrees by which the ground map of a training scene may lie turned
    shift: float               # metres by which it may lie moved
    drop: float                # share of values left out while training
    older: int                 # 0 | 2: pictures of 1.0 and 1.5 s ago beside those of now and 0.5 s ago
    eye_rank: int              # 0 | rank of the corrections the picture encoder learns
    eye_blocks: int            # to how many of its last blocks
    eye_lr: float              # their learning rate at its highest
    start: str                 # none | the first 16 signs of the sha256 of the checkpoint whose averaged weights the run starts from
    truth: int                 # 1 = a teacher that is given where road users are; never a car
    soft: float                # share of the labels of how it ended that a teacher's beliefs replace
    w_gap: float               # metres a plan leaves to the nearest road user, per step
    cams: float                # above 0: the pictures come as a set of cameras; share of the training steps that cut them into another set
    w_far: float               # strategic, 6 to 30 s: places, what comes next, the light ahead
    w_man: float               # tactical, 2 to 6 s: named manoeuvres, the place after 6 s
    p_goal: float              # price per metre of ending off the tactical goal (score / 100)
    w_spread: float            # above 0: every level predicts in a latent space of its own; weight of the term that keeps each spread out
    own: int                   # scenes of our augmented set beside every batch
    back: int                  # rows of the ground map behind the car
    hide: float                # share of training scenes whose own motion is hidden
    around: float              # share of training steps that look around (side and rear pictures)
    tap: str                   # the encoder block the image cells come from; must be what the cell file holds
    seed: int
    passes: int
    batch: int
    k_top: int
    k_rand: int
    k_free: int                # plans of HAct 2's own making beside the planner's, per scene: a third of them those it liked best, the rest drawn
    lr: float
    wd: float
    warmup: int
    clip: float
    ema: float
    precision: str             # bf16 | fp32

    @classmethod
    def from_dict(cls, d: dict) -> "FitConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        if set(d) != names:
            raise ValueError(f"levers unknown {sorted(set(d) - names)}, missing {sorted(names - set(d))}")
        return cls(**d)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="HAct 2 trainer", allow_abbrev=False)
    for p in PATHS:
        ap.add_argument("--" + p, required=True)
    conv = {"str": str, "float": float, "int": int}
    for f in dataclasses.fields(FitConfig):
        ap.add_argument("--" + f.name.replace("_", "-"), required=True, type=conv[f.type])
    ap.add_argument("--device", required=True)
    ap.add_argument("--probe-steps", type=int, default=0, help="gate smoke only: stop after this many steps; never part of a launch argv")
    return ap


def fit_config(a) -> FitConfig:
    return FitConfig.from_dict({f.name: getattr(a, f.name) for f in dataclasses.fields(FitConfig)})


def model_config(c: FitConfig) -> H.HAct2Config:
    if c.precision not in ("bf16", "fp32"):
        raise ValueError(f"bad value in {c}")
    if (c.eye_rank > 0) != (c.eye_lr > 0):
        raise ValueError("an encoder that learns needs a learning rate, one that does not has none")
    return H.HAct2Config(**{k: getattr(c, k) for k in MODEL})


def cells_record(cells: str) -> dict:
    """What the cell files hold (one, or one per pack, comma separated), by the record their builder left beside them. An unfinished file is refused, and so are files of different encoder blocks or directions."""
    out = []
    for q in cells.split(","):
        st, b = json.load(open(os.path.join(os.path.dirname(q), "state.json"), encoding="utf-8")), os.path.join(os.path.dirname(q), "basis.npz")
        if st["done"] != st["n"] or st["patch_grid"] != "26x64" or not st.get("only_pictures") and len(np.load(q, mmap_mode="r")) != st["n"] or st.get("only_pictures") and os.path.exists(q):
            raise SystemExit(f"ZZREFUSE_cells: {st}")
        h = hashlib.sha256()
        if os.path.exists(b):
            with np.load(b) as z:
                for k in ("mu", "v", "sd"):
                    h.update(np.ascontiguousarray(z[k]).tobytes())
        out.append({**st, "directions": h.hexdigest()[:16]})
    if len({(r["tap"], r["directions"]) for r in out}) != 1:
        raise SystemExit(f"ZZREFUSE_cells: the files do not belong together: {out}")
    return {**out[0], "n": [r["n"] for r in out]}


class Scenes:
    """Packed sets on the device; ``cells`` = one cell file for all packs, or one per pack. ``batch(rows, cols)`` gives what ``HAct2.loss`` reads; ``cols`` [B, K] = which plans, None = all 149."""

    def __init__(self, packs: str, cells: str, device: str, limit: int = 0, older: int = 0, pictures: str = "none", stored: bool = True, truth: int = 0, soft: str = "none", levels: str = "none", cams: bool = False, around: str = "none", back: int = 0, free: str = "none"):
        """``pictures``: the folder of the encoder that looks at the pictures themselves while training (:func:`see`); the stored numbers are then needed only for comparison (``stored``)."""
        zs = [np.load(p) for p in packs.split(",")]
        if older and not all("older" in z.files and z["older"].shape[1] == older for z in zs):
            raise SystemExit(f"ZZREFUSE_older: {older} older pictures are asked for, a pack does not name them (hact2_data.py older)")
        cut = lambda v: v[:limit] if limit else v
        A = {k: cut(np.concatenate([z[k] for z in zs])) for k in ("token", "log", "fan", "key", "terms", "log_xy", "log_ok", "v0", "a0", "yr", "cmd", "box", "box_t", "box_ok", "kind", "pose", "off_cmd", "ddc", "t_fail", "prog", "ref", "frames")}
        n = len(A["token"])
        self.n, self.device, self.token, self.log = n, device, A["token"], A["log"]
        self.around, self.back = None, back                                 # ``back``: the model's map reaches behind the car, so a batch brings the road users farther back than the pack records
        if around != "none":
            from hact2_around import Around
            self.around = Around(around, A["token"], device)
        to = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x)).to(device, dt)
        key = torch.from_numpy(A["key"].astype(np.float64))
        ok = torch.isfinite(key)
        self.key, self.ok = key.to(device), ok.to(device)
        self.base = H1.HAct.standardise(key, ok).to(device, torch.float32)
        t = to(A["terms"])
        self.terms, self.pdms = t, t[..., 0] * t[..., 1] * (5 * t[..., 4] + 5 * t[..., 2] + 2 * t[..., 3]) / 12
        self.cand = H1.resample_knots(torch.from_numpy(A["fan"].astype(np.float32))).to(device)
        self.log_xy, self.log_ok = to(A["log_xy"]), to(A["log_ok"], torch.bool)
        self.ego = torch.stack([to(A["v0"]) / 10, to(A["a0"]) / 3, to(A["yr"]) / 0.3], -1)
        self.nav = torch.eye(4, device=device)[to(A["cmd"], torch.long)]
        self.box, self.box_t, self.box_ok, self.kind = to(A["box"], torch.float16), to(A["box_t"], torch.bool), to(A["box_ok"], torch.bool), to(A["kind"], torch.int8)
        self.pose, self.off_cmd, self.ddc = to(A["pose"]), to(A["off_cmd"]), to(A["ddc"])
        self.t_fail, self.prog, self.ref = to(A["t_fail"], torch.int16), to(A["prog"]), to(A["ref"])
        self.cams, self.own, self.lev = cams, None, None if levels == "none" else level_labels(levels.split(","), [cut_(z["token"], limit) if len(zs) == 1 else z["token"] for z in zs], limit, device)
        self.frames, self.older, self.truth, self.soft = to(A["frames"], torch.long), older, truth, None
        self.ground = H.ground_cells(H.HAct2Config().nx, H.HAct2Config().ny).float().to(device)
        if soft != "none":
            with np.load(soft) as q:
                if not np.array_equal(q["token"][:n], A["token"]) or not limit and len(q["token"]) != n:
                    raise SystemExit("ZZREFUSE_soft: the teacher's beliefs are about other scenes")
                self.soft = (to(q["haz"][:n], torch.float16), to(q["p_ref"][:n]))
        self.free = None if free == "none" else free_plans(free.split(","), [cut_(z["token"], limit) if len(zs) == 1 else z["token"] for z in zs], A["ref"], limit, device)
        rows = A["frames"]
        if older:                                                          # their rows stand behind the scene's own
            O = {k: cut(np.concatenate([z[k] for z in zs])) for k in ("older", "older_pose")}
            rows, self.older_pose = np.concatenate([rows, O["older"]], 1), to(O["older_pose"])
        self.rec, cf = cells_record(cells), cells.split(",")
        cf = cf * len(zs) if len(cf) == 1 else cf
        if len(cf) != len(zs):
            raise SystemExit("ZZREFUSE_cells: neither one cell file nor one per pack")
        for z, q in zip(zs, cf):
            if str(z["frames_sha"]) != json.load(open(os.path.join(os.path.dirname(q), "state.json"), encoding="utf-8"))["sha"]:
                raise SystemExit(f"ZZREFUSE_cells: a pack counts its frames in another list than {q}")
        pack = cut(np.repeat(np.arange(len(zs)), [len(z["token"]) for z in zs]))
        slot, rig, use, at = np.full(rows.shape, -1, np.int64), [], [], 0
        for q in sorted(set(cf)):                                          # only the rows these scenes need, read front to back
            w = np.isin(pack, [i for i, x in enumerate(cf) if x == q])
            fr = rows[w]
            u = np.unique(fr[fr >= 0])
            slot[w] = np.where(fr >= 0, at + np.searchsorted(u, fr), -1)
            use.append((q, u))
            rig.append(np.load(os.path.join(os.path.dirname(q), "rig.npy"))[u])
            at += len(u)
        self.pictures, self.items, self.basis = pictures, [], os.path.join(os.path.dirname(cf[0]), "basis.npz")
        if pictures != "none":
            for q, u in use:
                it = json.load(open(os.path.join(os.path.dirname(q), "frames.json"), encoding="utf-8"))["items"]
                if hashlib.sha256(json.dumps([[*k] for k, _ in it]).encode()).hexdigest() != json.load(open(os.path.join(os.path.dirname(q), "state.json"), encoding="utf-8"))["sha"]:
                    raise SystemExit(f"ZZREFUSE_pictures: the list of pictures beside {q} is not the one its rows were made from")
                self.items += [(tuple(it[i][0]), tuple(it[i][1])) for i in u]
        self.where = np.where(self.frames.cpu().numpy() >= 0, slot[:, :self.frames.shape[1]], -1)      # the picture of a scene's frame in ``items``
        self.cell, at = torch.empty((at if stored else 0, 26 * 64, H.HAct2Config().d_cell), dtype=torch.float16, device=device), 0
        for q, u in use if stored else []:
            if not len(u):
                continue
            if not os.path.exists(q):
                raise SystemExit(f"ZZREFUSE_cells: {os.path.dirname(q)} holds pictures only, and this run does not look at pictures")
            f = np.load(q, mmap_mode="r")
            for i in range(0, len(u), 2048):
                x = torch.from_numpy(np.asarray(f[u[i:i + 2048]]))
                self.cell[at + i:at + i + len(x)] = x.to(device)
            at += len(u)
        self.slot, self.rig = to(slot, torch.long), to(np.concatenate(rig))

    def choose(self, rows: torch.Tensor, k_top: int, k_rand: int, g: torch.Generator) -> torch.Tensor:
        """The ``k_top`` best plans by the planner's own key plus ``k_rand`` drawn from the rest it keeps."""
        return best_and_drawn(self.key[rows], self.ok[rows], k_top, k_rand, g)

    def choose_free(self, rows: torch.Tensor, k: int, g: torch.Generator) -> torch.Tensor:
        """``k`` plans of HAct 2's own making: a third of them the best by its own score at the time they were made, the rest drawn."""
        key = self.free["key"][rows]
        return best_and_drawn(key, torch.ones_like(key, dtype=torch.bool), k // 3, k - k // 3, g)

    def batch(self, rows: torch.Tensor, cols: torch.Tensor | None = None, frames: int = len(H.FRAME_T), free: torch.Tensor | None = None) -> dict:
        """``free`` [B, K]: which plans of its own making stand behind the planner's. They have no planner's ranking: theirs is 0, what a hidden ranking is, and what every plan has when HAct 2 drives without the planner."""
        take = lambda x: x[rows] if cols is None else x[rows].gather(1, cols.view(*cols.shape, *[1] * (x.dim() - 2)).expand(*cols.shape, *x.shape[2:]))
        has = self.frames[rows][:, :frames] >= 0
        sl = self.slot[rows][:, :frames].clamp_min(0)
        c = self.cell[sl].float().transpose(-1, -2).reshape(len(rows), frames, -1, 26, 64) * has[..., None, None, None] if len(self.cell) else torch.zeros(len(rows), frames, H.HAct2Config().d_cell, 26, 64, device=self.device)
        rig = torch.where(has[..., None], self.rig[sl], self.rig[sl[:, 1:2]])
        t = take(self.terms)
        old = {}
        if self.older:
            so = self.slot[rows][:, self.frames.shape[1]:]
            there, so = so >= 0, so.clamp_min(0)
            old = dict(cells_old=self.cell[so].float().transpose(-1, -2).reshape(len(rows), self.older, -1, 26, 64) * there[..., None, None, None], has_old=there,
                       rig_old=torch.where(there[..., None], self.rig[so], self.rig[sl[:, 1:2]]), pose_old=self.older_pose[rows])
        if self.truth:
            old["truth"] = H.known(self.box[rows][:, :, :2].float(), self.box_ok[rows][:, :, :2], self.kind[rows], self.ground)
        if self.soft is not None:
            old.update(soft_haz=take(self.soft[0]).float(), soft_ref=self.soft[1][rows])
        if self.lev is not None:
            old.update({k: v[rows] for k, v in self.lev.items()})
        if self.cams and len(self.cell):
            old["cams"] = one_camera(c, rig, has)
        if self.around is not None and self.back:
            old["rear"] = self.around.rear(rows)
        plans = dict(cand=take(self.cand), base=take(self.base), off_cmd=take(self.off_cmd), pdms=take(self.pdms), ddc=take(self.ddc), t_fail=take(self.t_fail), prog=take(self.prog), com=t[..., 3], cand_ok=take(self.ok).float(), terms=t)
        if free is not None:
            f = {k: v[rows].gather(1, free.view(*free.shape, *[1] * (v.dim() - 2)).expand(*free.shape, *v.shape[2:])) for k, v in self.free.items() if k != "key"}
            f.update(com=f["terms"][..., 3], base=torch.zeros_like(f["pdms"]), cand_ok=torch.ones_like(f["pdms"]))
            plans = {k: torch.cat([v, f[k].to(v)], 1) for k, v in plans.items()}
        return dict(**old, cells=c, has=has, rig=rig, pose=self.pose[rows], nav=self.nav[rows], ego=self.ego[rows], **plans, ref=self.ref[rows], log_xy=self.log_xy[rows], log_ok=self.log_ok[rows],
                    box=self.box[rows], box_t=self.box_t[rows], box_ok=self.box_ok[rows], kind=self.kind[rows])


def cut_(x, limit: int):
    return x[:limit] if limit else x


def best_and_drawn(key: torch.Tensor, ok: torch.Tensor, best: int, drawn: int, g: torch.Generator) -> torch.Tensor:
    """[B, best + drawn]: the plans with the highest ``key``, then plans drawn from the others that are ``ok``."""
    top = key.topk(best, -1).indices
    r = torch.rand(key.shape, generator=g, device=key.device, dtype=torch.float64).masked_fill(~ok, -1.0).scatter(1, top, -2.0)
    return torch.cat([top, r.topk(drawn, -1).indices], 1)


def free_plans(files: list, tokens: list, ref: np.ndarray, limit: int, device: str) -> dict:
    """The plans of ``hact2_free.py`` and their labels, one file per pack; refused when they are about other scenes, or when the reference driver of their scores drove another distance than the pack's."""
    if len(files) != len(tokens):
        raise SystemExit("ZZREFUSE_free: one file of free plans per pack")
    out = []
    for f, tok in zip(files, tokens):
        with np.load(f) as z:
            if not np.array_equal(z["token"][:len(tok)], tok) or not limit and len(z["token"]) != len(tok):
                raise SystemExit(f"ZZREFUSE_free: {f} is about other scenes")
            out.append({k: z[k][:len(tok)] for k in ("fan", "key", "terms", "t_fail", "ddc", "prog", "ref", "off_cmd")})
    A = {k: cut_(np.concatenate([q[k] for q in out]), limit) for k in out[0]}
    if float(np.abs(A.pop("ref") - ref).max()) > 1e-3:
        raise SystemExit("ZZREFUSE_free: scored against another reference driver than the pack's")
    to = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x)).to(device, dt)
    t = to(A["terms"])
    cand = torch.cat([H1.resample_knots(torch.from_numpy(A["fan"][i:i + 4096].astype(np.float32))).to(device) for i in range(0, len(t), 4096)])
    return dict(cand=cand, key=to(A["key"]), terms=t, pdms=t[..., 0] * t[..., 1] * (5 * t[..., 4] + 5 * t[..., 2] + 2 * t[..., 3]) / 12, t_fail=to(A["t_fail"], torch.int16), ddc=to(A["ddc"]), prog=to(A["prog"]), off_cmd=to(A["off_cmd"]))


LEV = {"far_xy": torch.float32, "far_v": torch.float32, "far_ok": torch.bool, "next_id": torch.long, "next_t": torch.float32, "next_m": torch.float32, "light": torch.long, "light_m": torch.float32, "lat": torch.long, "lat_lc": torch.bool, "lon": torch.long}


def level_rows(z, device: str) -> dict:
    """The labels of the levels as the loss names them; the order of the classes along the road is the model's or the file is refused."""
    if tuple(z["lon_names"].tolist()) != H.LON:
        raise SystemExit(f"ZZREFUSE_levels: the classes stand in another order {z['lon_names'].tolist()}")
    return {{"next_id": "next"}.get(k, k): torch.as_tensor(z[k]).to(device, t) for k, t in LEV.items()}


def level_labels(files: list, tokens: list, limit: int, device: str) -> dict:
    """One file per pack, told apart by the scenes it names; "-" = this pack has none (everything not known)."""
    if len(files) != len(tokens):
        raise SystemExit("ZZREFUSE_levels: one file per pack, or - for none")
    out = []
    for f, tok in zip(files, tokens):
        n = len(tok)
        if f == "-":
            none = {"far_xy": (n, 4, 2), "far_v": (n, 4), "far_ok": (n, 4)}
            out.append({{"next_id": "next"}.get(k, k): torch.full(none.get(k, (n,)), -1 if t == torch.long else 0, dtype=t, device=device) for k, t in LEV.items()})
            continue
        with np.load(f) as z:
            if not np.array_equal(z["token"][:n], tok) or not limit and len(z["token"]) != n:
                raise SystemExit(f"ZZREFUSE_levels: {f} is about other scenes")
            out.append({k: v[:n] for k, v in level_rows(z, device).items()})
    A = {k: torch.cat([q[k] for q in out]) for k in out[0]}
    return {k: cut_(v, limit) for k, v in A.items()}


def one_camera(cells: torch.Tensor, rig: torch.Tensor, has: torch.Tensor) -> dict:
    """The two pictures of inference as a set of cameras: one per time, the whole tile."""
    at = has[:, :2].nonzero()
    return dict(cells=cells[at[:, 0], at[:, 1]], rig=rig[at[:, 0], at[:, 1]], ok=torch.ones(len(at), *H.GRID, dtype=torch.bool, device=cells.device), scene=at[:, 0], frame=at[:, 1])


def own_list(pack: str) -> str:
    """The list of pictures beside a pack of our own scenes; ``rig.npy`` beside it holds their cameras."""
    return os.path.join(os.path.dirname(pack), "frames.json")


class Own:
    """The scenes of our augmented set (``hact2_own.py``): pictures, camera, command, motion, what happened, road users, labels of the levels; no plans and no scores. Its pictures are always looked at while training."""

    def __init__(self, pack: str, device: str, limit: int = 0):
        z = np.load(pack)
        cut = lambda k: cut_(z[k], limit)
        to = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x)).to(device, dt)
        it = json.load(open(own_list(pack), encoding="utf-8"))["items"]
        self.items, self.where, self.token, self.log, self.n, self.device = [(tuple(k), tuple(v)) for k, v in it], cut("frames"), cut("token"), cut("log"), len(cut("token")), device
        self.rig, self.frames, self.pose = to(np.load(os.path.join(os.path.dirname(pack), "rig.npy"))), to(self.where, torch.long), to(cut("pose"))
        self.ego, self.nav = torch.stack([to(cut("v0")) / 10, to(cut("a0")) / 3, to(cut("yr")) / 0.3], -1), torch.eye(4, device=device)[to(cut("cmd"), torch.long)]
        self.log_xy, self.log_ok = to(np.nan_to_num(cut("log_xy"))), to(cut("log_ok"), torch.bool)
        self.box, self.box_t, self.box_ok, self.kind = to(np.nan_to_num(cut("box")), torch.float16), to(cut("box_t"), torch.bool), to(cut("box_ok"), torch.bool), to(cut("kind"), torch.int8)
        self.lev = {k: cut_(v, limit) for k, v in level_rows(z, device).items()}

    def rows(self, step: int, n: int, seed: int) -> np.ndarray:
        """The scenes of a step: one shuffled round after the other."""
        ep, i = divmod(step * n, self.n // n * n)
        return torch.randperm(self.n, generator=torch.Generator().manual_seed(2_000_003 * (seed + 1) + ep))[i:i + n].numpy()

    def batch(self, rows) -> dict:
        r = torch.as_tensor(rows, device=self.device)
        fr = self.frames[r]
        has = fr >= 0
        rig = self.rig[fr.clamp_min(0)]
        return dict(cells=torch.zeros(len(r), fr.shape[1], H.HAct2Config().d_cell, *H.GRID, device=self.device), has=has, rig=torch.where(has[..., None], rig, rig[:, 1:2]), pose=self.pose[r], nav=self.nav[r], ego=self.ego[r],
                    log_xy=self.log_xy[r], log_ok=self.log_ok[r], box=self.box[r], box_t=self.box_t[r], box_ok=self.box_ok[r], kind=self.kind[r], kinds=torch.tensor([[1.0, 1.0, 0.0]], device=self.device).expand(len(r), 3),
                    **{k: v[r] for k, v in self.lev.items()})


INPUTS = ("cells", "rig", "nav", "ego", "cand", "base", "off_cmd")


def score_inputs(b: dict) -> dict:
    """What inference may see of a batch: two frames (with ``older`` two more, and where the car stood then), camera, command, measured motion, plans, key, and the command rule on the plans."""
    if "cams" in b:
        return dict(cells=None, rig=None, cams=b["cams"], has_prev=b["has"][:, 0], **{k: b[k] for k in INPUTS[2:]})
    return dict(cells=b["cells"][:, :2], rig=b["rig"][:, :2], has_prev=b["has"][:, 0], **{k: b[k] for k in INPUTS[2:]}, **({"older": tuple(b[k] for k in H.OLDER)} if "cells_old" in b else {}), **({"truth": b["truth"]} if "truth" in b else {}))


# ------------------------------------------------------------------------------------------------ building
def dead_by_design(name: str, c: FitConfig) -> bool:
    """Parameters an arm does not use at all: without imagination there are no dynamics and nothing to compare with later frames; levels with spaces of their own do not say what a later frame shows in the common one;
    without the free say its weights have no use. They are frozen, not trained on nothing."""
    return (c.future == "copy" and name.startswith(("wm.", "see."))) or (c.w_spread > 0 and name.startswith("see.")) or (c.say == "factors" and name.startswith(("res.", "w_cmd.", "mix")))


def sha16(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while x := f.read(1 << 24):
            h.update(x)
    return h.hexdigest()[:16]


def grown(parent: dict, own: dict, rows: int) -> dict:
    """The weights ``parent`` as a model reads them whose ground map has ``rows`` more rows behind the car: ``pos`` and ``pos_s`` of the parent go into the rows that lie where its own did (the last ones), the new
    rows stay as ``own`` drew them; every other weight is the parent's as it is."""
    if not rows:
        return parent
    out = dict(parent)
    for name, at in (("pos", rows), ("pos_s", rows // 2)):
        x, y = own[name].detach().cpu().clone(), parent[name].detach().cpu()
        if x.shape[1] != y.shape[1] + at or x.shape[2:] != y.shape[2:] or x.shape[0] != y.shape[0]:
            raise SystemExit(f"ZZREFUSE_start: {name} of the parent {tuple(y.shape)} does not lie in {tuple(x.shape)}")
        x[:, at:] = y
        out[name] = x
    return out


def go_on_from(m, c: FitConfig, start_file: str) -> None:
    """The averaged weights of an earlier run's checkpoint become the start. The model must be the same; only the encoder's corrections and a teacher's knowledge may be new, and rows behind the car."""
    if c.start == "none" or sha16(start_file) != c.start:
        raise SystemExit(f"ZZREFUSE_start: the run declares {c.start}, the file is {start_file if start_file == 'none' else sha16(start_file)}")
    k = torch.load(start_file, map_location="cpu", weights_only=False)
    own, new = {f.name: f.default for f in dataclasses.fields(H.HAct2Config)}, dataclasses.asdict(m.cfg)
    diff = [n for n, v in {**own, **k["hact2"]}.items() if v != new[n] and not n.startswith("eye_") and n not in ("truth", "soft", "cams", "w_far", "w_man", "p_goal", "w_spread", "back", "hide", "around")]
    rows = new["back"] - k["hact2"].get("back", 0)
    if diff or rows < 0:
        raise SystemExit(f"ZZREFUSE_start: another model ({diff or 'fewer rows behind the car than the parent'})")
    r = m.load_state_dict(grown(k["ema"], m.state_dict(), rows), strict=False)
    new = {q: {n for n in m.state_dict() if n.startswith(q)} for q in ("eyes.", "truth.", "cams.", "far.", "man.", "space.", "keep.", "no_ego")}      # each of these the parent has as a whole or not at all
    if r.unexpected_keys or any(n not in set().union(*new.values()) for n in r.missing_keys) or any(0 < len(v & set(r.missing_keys)) < len(v) for v in new.values()):
        raise SystemExit(f"ZZREFUSE_start: {r}")


def build(c: FitConfig, device: str, start_file: str = "none", basis: str | None = None):
    """``basis``: the directions the stored numbers were made with; an encoder that learns starts from them."""
    torch.manual_seed(c.seed)
    m = H.HAct2(model_config(c))
    if c.eye_rank:
        with np.load(basis) as z:
            m.eyes.begin(*(torch.from_numpy(z[k]) for k in ("mu", "v", "sd")))
    if c.start != "none" or start_file != "none":
        go_on_from(m, c, start_file)
    m = m.to(device)
    for n, p in m.named_parameters():
        p.requires_grad_(not dead_by_design(n, c))
    plain = [p for n, p in m.named_parameters() if p.requires_grad and p.dim() >= 2 and not n.startswith(("pos", "eyes.")) and not n.endswith(".at")]
    eyes = [p for n, p in m.named_parameters() if n.startswith("eyes.")]
    ids = {id(p) for p in plain + eyes}
    rest = [p for p in m.parameters() if p.requires_grad and id(p) not in ids]
    opt = torch.optim.AdamW([{"params": plain, "weight_decay": c.wd}, {"params": rest, "weight_decay": 0.0}] + ([{"params": eyes, "weight_decay": 0.0, "scale": c.eye_lr / c.lr}] if eyes else []), lr=c.lr, fused=device.startswith("cuda"))
    ema = {n: p.detach().clone() for n, p in m.state_dict().items()}
    return m, opt, ema


def lr_at(step: int, total: int, c: FitConfig) -> float:
    """Linear warm-up, then a half cosine down to a twentieth."""
    w = max(c.warmup, 1)
    return c.lr * (step + 1) / w if step < w else c.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - w) / max(total - w, 1)))))


@torch.no_grad()
def ema_update(ema: dict, m, decay: float, step: int) -> None:
    d = min(decay, (step + 1) / (step + 10))
    s = m.state_dict()
    fl = [n for n in s if s[n].dtype.is_floating_point]
    torch._foreach_lerp_([ema[n] for n in fl], [s[n] for n in fl], 1 - d)


def steps_total(n: int, c: FitConfig) -> int:
    return n // c.batch * c.passes


def order(n: int, c: FitConfig, ep: int) -> torch.Tensor:
    return torch.randperm(n, generator=torch.Generator().manual_seed(1_000_003 * (c.seed + 1) + ep))[: n // c.batch * c.batch]


def looked_at(where: np.ndarray, rows, c: FitConfig, step: int) -> np.ndarray:
    """Which pictures a step looks at, [P, 2] = (scene of the batch, frame): the present one of every scene first (the encoder learns from these), then those of 0.5 s ago, then one later picture per scene, drawn anew each step."""
    there = where[np.asarray(rows)] >= 0
    if not there[:, 1].all():
        raise SystemExit("ZZREFUSE_pictures: a scene without its present picture")
    r = torch.rand(there[:, 2:].shape, generator=torch.Generator().manual_seed(15_485_863 * (step + 1) + c.seed)).numpy() * there[:, 2:]
    s = np.arange(len(there))
    at = [np.stack([s, s * 0 + 1], 1), np.stack([s, s * 0], 1)[there[:, 0]]]
    if c.future == "imagined":
        at.append(np.stack([s, r.argmax(1) + 2], 1)[there[:, 2:].any(1)])
    return np.concatenate(at)


FULL = ((0, 64, 0, 26),)


def layout(c: FitConfig, step: int) -> tuple:
    """How a step's pictures are cut into cameras: (first column, columns, first row, rows) in patches of the 120 degree picture. The whole picture, or one narrow camera, or two to five that overlap, or some of them missing or lower than others."""
    g = np.random.default_rng([c.seed, step, 77])
    if g.random() >= c.cams:
        return FULL
    n = int(g.integers(1, 6))                                              # cameras
    if n == 1:
        w = int(g.integers(12, 27)) * 2
        parts = [(int(np.clip(32 - w // 2 + g.integers(-6, 7), 0, 64 - w)), w)]
    else:
        edge = np.sort(np.round(np.linspace(0, 64, n + 1)[1:-1] + g.integers(-2, 3, n - 1))).astype(int)
        lap = int(g.integers(0, 5))
        parts = []
        for a, b in zip([0, *edge], [*edge, 64]):
            a, b = max(0, a - lap), min(64, b + lap)
            b -= (b - a) % 2                                               # an even number of columns: the tile's middle lies between two patches, as the whole picture's does
            parts.append((int(a), int(b - a)))
        if n > 2 and g.random() < 0.3:                                     # one of the outer cameras is not there
            parts.pop(0 if g.random() < 0.5 else -1)
    out = []
    for a, w in parts:
        h = 26 if g.random() < 0.6 else int(g.integers(17, 26))
        out.append((a, w, int(g.integers(0, 26 - h + 1)), h))
    return tuple(out)


#: the cameras of a car that looks around: the three that make the 120 degree picture, with the columns of that picture each of them shows, and the side tiles (``hact2_around.CAMS``, in its order)
RING = ("F0", "L0", "R0", "L1", "R1", "B0")
FRONT_COLS = {"F0": (15, 49), "L0": (0, 20), "R0": (44, 64)}
SIDE = ("L0", "R0", "L1", "R1", "B0")
PART = 0.3                                                                 # share of the steps that see a random part of the cameras; what ``around`` holds beyond it sees all six


def pieces(kept) -> tuple:
    """The parts of the 120 degree picture that the cameras ``kept`` show, as :func:`layout` writes them: columns that touch or overlap are one piece. A piece of an odd number of columns loses one where another
    camera's part ends (a tile's middle lies between two patches)."""
    out = []
    for a, b in sorted(FRONT_COLS[n] for n in kept if n in FRONT_COLS):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    for p in out:
        if (p[1] - p[0]) % 2:
            p[0], p[1] = (p[0], p[1] - 1) if p[0] == 0 else (p[0] + 1, p[1])
    return tuple((a, b - a, 0, 26) for a, b in out)


def ring(kept) -> tuple[tuple, tuple]:
    """A set of cameras of the car -> (the pieces of the 120 degree picture, the side tiles by their number in :data:`SIDE`). An outer part needs its camera."""
    return pieces(kept), tuple(i for i, n in enumerate(SIDE) if n in kept)


def cameras(c: FitConfig, step: int) -> tuple:
    """What a step sees -> (kind, pieces of the 120 degree picture, side tiles), a function of seed and step; all scenes of a step share it. A share ``around`` - :data:`PART` sees all six cameras, :data:`PART` a
    random part of them (each with a chance of 0.6, at least one of F0, L0, R0), the rest today's picture through :func:`layout`."""
    if c.around > 0:
        g = np.random.default_rng([c.seed, step, 88])
        u = g.random()
        if u < c.around - PART:
            return ("six", *ring(RING))
        if u < c.around:
            keep = g.random(len(RING)) < 0.6
            while not keep[:3].any():
                keep = g.random(len(RING)) < 0.6
            return ("part", *ring([n for n, k in zip(RING, keep) if k]))
    return "today", layout(c, step), ()


def side_pictures(around, rows, sides) -> tuple:
    """The side pictures of the scenes ``rows``, present and 0.5 s ago, camera by camera -> ((camera, uint8 [M, 306, w, 3], pictures [M], [M, 2] scene of the batch and frame), ...). A scene without one lacks it."""
    out = []
    for cam in sides:
        w = around.where[np.asarray(rows), :, cam]                          # [B, 2]
        at = [(s, f) for f in (1, 0) for s in range(len(w)) if w[s, f] >= 0]
        if at:
            pics = [int(w[s, f]) for s, f in at]
            out.append((int(cam), torch.stack([around.picture(i) for i in pics]), torch.tensor(pics), torch.tensor(at)))
    return tuple(out)


def clip_picture(path: str, k: int) -> torch.Tensor:
    """Picture ``k`` of a clip file of our own set; the file is mapped, not read."""
    from torchvision.io import decode_image
    d = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    n = d["jpeg_len"].long()
    a = int(n[:k].sum())
    return decode_image(d["jpeg_buf"][a:a + int(n[k])].clone()).permute(1, 2, 0)


class Steps:
    """The pictures of step ``k``, decoded: (k, uint8 [P, 416, 1024, 3], [P, 2] scene of the batch and frame), and with ``around`` the side pictures of the step (:func:`side_pictures`) as a fourth part.
    A function of (seed, step) alone, so that a resumed run looks at the same ones."""

    def __init__(self, data: Scenes, c: FitConfig):
        import hact2_data as D2
        self.where, self.n, self.c, self.o, self.own = data.where, data.n, c, (None, None), data.own
        self.around = getattr(data, "around", None)
        if (c.around > 0 or c.back > 0) != (self.around is not None):
            raise SystemExit("ZZREFUSE_around: --around-files names the side pictures and the road users far behind, and only a run that looks around or has rows behind has them")
        if (c.own > 0) != (data.own is not None):
            raise SystemExit("ZZREFUSE_own: --own-pack names the scenes of our own set, and only a run that learns from them has it")
        self.fr = D2.frames(data.items)

    def __getitem__(self, k: int):
        ep, i = divmod(k, self.n // self.c.batch)
        if self.o[0] != ep:
            self.o = (ep, order(self.n, self.c, ep).numpy())
        rows = self.o[1][i * self.c.batch:(i + 1) * self.c.batch]
        at = looked_at(self.where, rows, self.c, k)
        im = [self.fr[int(self.where[rows[s], f])] for s, f in at]
        if any(t == -2 for _, _, t in im):
            raise SystemExit("ZZREFUSE_pictures: a file does not hold the picture its row names")
        im = [x for _, x, _ in im]
        if self.c.own:                                                     # the pictures of the other set behind them, then all present ones first
            r2 = self.own.rows(k, self.c.own, self.c.seed)
            a2 = looked_at(self.own.where, r2, self.c, k + 500_000_000)
            im += [clip_picture(*self.own.items[int(self.own.where[r2[s], f])][1][1:]) for s, f in a2]
            at = np.concatenate([at, a2 + [self.c.batch, 0]])
            first = np.argsort(at[:, 1] != 1, kind="stable")
            im, at = [im[i] for i in first], at[first]
        if self.c.around:
            return k, torch.stack(im), torch.from_numpy(at), side_pictures(self.around, rows, cameras(self.c, k)[2])
        return k, torch.stack(im), torch.from_numpy(at)

    def stream(self, first: int, last: int, workers: int = 6):
        """The same for every step from ``first`` on, decoded ahead of time in other processes."""
        return iter(torch.utils.data.DataLoader(self, batch_size=None, sampler=range(first, last), num_workers=workers, prefetch_factor=2, multiprocessing_context="fork"))


_VIT = {}


def encoder(weights: str, tap: str, device: str):
    """The published picture encoder, cut after block ``tap``; it takes no gradient and is never saved."""
    import hact2_data as D2
    k = (weights, tap, device)
    if k not in _VIT:
        _VIT[k] = D2.encoder(weights, tap).to(device, torch.bfloat16 if device.startswith("cuda") else torch.float32).eval().requires_grad_(False)
    return _VIT[k]


def look(eyes, vit, im: torch.Tensor) -> torch.Tensor:
    """Pictures [M, 416, 1024, 3], uint8 -> the numbers per patch [M, 1664, 96] the learned encoder gives. Training and the stored files of a finished run both come from here."""
    import hact_data as D
    p = next(vit.parameters())
    mean, std = torch.tensor(D.MEAN, device=p.device).view(1, 3, 1, 1), torch.tensor(D.STD, device=p.device).view(1, 3, 1, 1)
    return eyes(vit, ((im.to(p.device, non_blocking=True).permute(0, 3, 1, 2).float() / 255 - mean) / std).to(p.dtype))


def eyes_of(final: str, device: str):
    """What a finished run's encoder learned (averaged weights) and the sign of the file."""
    return load_model(final, device)[0].eyes, sha16(final)


def same_eyes(m, rec: dict, final: str) -> None:
    """A model reads the numbers per patch of the encoder it learned with, and of no other."""
    want = sha16(final) if m.cfg.eye_rank else None
    if rec.get("eyes") != want:
        raise SystemExit(f"ZZREFUSE_eyes: the stored numbers come from encoder {rec.get('eyes') or 'as published'}, the model learned with {want or 'the published one'}")


def see(m, vit, b: dict, im: torch.Tensor, at: torch.Tensor, lay: tuple = FULL, sides: tuple = (), around=None) -> dict:
    """``b`` with the numbers per patch as the learning encoder gives them now, in place of the stored ones. A later picture that was not looked at counts as not there. ``at`` [P, 2] = scene and frame; scenes behind the batch's own are
    those of ``b["own"]``. A model for sets of cameras gets the pictures of 0.5 s ago and now as the cameras ``lay`` cuts them into, each looked at on its own; the later ones, which are targets only, stay whole.
    ``sides``: the side pictures of the batch's own scenes (:func:`side_pictures`), which ``around`` (``hact2_around.Around``) lays into tiles; they join the set, are never cut, and are marked ``side``."""
    at = at.to(b["has"].device)
    n, B = int((at[:, 1] == 1).sum()), len(b["has"])                         # they stand first

    def enc(x, learns):
        h, w = x.shape[1] // 16, x.shape[2] // 16
        with torch.set_grad_enabled(torch.is_grad_enabled() and learns):
            return torch.cat([look(m.eyes, vit, x[i:i + (len(x) if learns else 32)]) for i in range(0, len(x), len(x) if learns else 32)]).transpose(-1, -2).reshape(len(x), -1, h, w)
    who = [(b, at[:, 0] < B, 0)] + ([(b["own"], at[:, 0] >= B, B)] if "own" in b else [])
    out, tiles = [], {id(q): [] for q, _, _ in who}
    if m.cfg.cams:
        late = (at[:, 1] > 1).nonzero()[:, 0]
        y = enc(im[late.cpu()], False) if len(late) else None
        for a, w, r0, h in lay:
            for now in (True, False):
                sel = (at[:, 1] == int(now)).nonzero()[:, 0]
                if not len(sel):
                    continue
                part = enc(im[sel.cpu()][:, r0 * 16:(r0 + h) * 16, a * 16:(a + w) * 16], now)
                c = torch.zeros(len(sel), part.shape[1], *H.GRID, dtype=part.dtype, device=part.device)
                c[:, :, r0:r0 + h, 32 - w // 2:32 + w // 2] = part
                for q, mine, off in who:
                    k = mine[sel]
                    sc, fr = at[sel[k], 0] - off, at[sel[k], 1]
                    ok = torch.zeros(len(sc), *H.GRID, dtype=torch.bool, device=c.device)
                    ok[:, r0:r0 + h, 32 - w // 2:32 + w // 2] = True
                    tiles[id(q)].append(dict(cells=c[k], ok=ok, rig=H.cut(q["rig"][sc, fr], a, w), scene=sc, frame=fr, **({"side": torch.zeros_like(sc, dtype=torch.bool)} if m.cfg.around else {})))
        for cam, pim, pics, seen in sides:
            import hact2_around as AR
            seen, pics = seen.to(at.device), pics.to(at.device)
            (r0, h), w = AR.ROWS, AR.WIDE[AR.CAMS[cam]]
            for now in (True, False):
                sel = (seen[:, 1] == int(now)).nonzero()[:, 0]
                if not len(sel):
                    continue
                tile, ok = around.tiles(cam, pim[sel.cpu()].to(at.device), pics[sel])
                if tuple(tile.shape[1:3]) != (16 * h, 16 * w):
                    raise SystemExit(f"ZZREFUSE_around: a tile of {AR.CAMS[cam]} is {tuple(tile.shape[1:3])}, not {(16 * h, 16 * w)}")
                part = enc(tile, now)
                c = torch.zeros(len(sel), part.shape[1], *H.GRID, dtype=part.dtype, device=part.device)
                c[:, :, r0:r0 + h, 32 - w // 2:32 + w // 2] = part
                sc = seen[sel, 0]
                tiles[id(b)].append(dict(cells=c, ok=ok, rig=around.rig[pics[sel]].to(b["rig"]), scene=sc, frame=seen[sel, 1], side=torch.ones_like(sc, dtype=torch.bool)))
    else:
        late = torch.arange(len(at), device=at.device)
        y = torch.cat([enc(im[:n], True)] + ([enc(im[n:], False)] if len(im) > n else []))
    for q, mine, off in who:
        has = torch.zeros_like(q["has"])
        has[at[mine, 0] - off, at[mine, 1]] = True
        cells = torch.zeros_like(q["cells"])
        if y is not None:
            k = mine[late]
            cells = cells.index_put((at[late[k], 0] - off, at[late[k], 1]), y[k].to(cells.dtype))
        q = {**q, "cells": cells, "has": has}
        out.append(q)
    for (q, _, _), o in zip(who, out):
        if m.cfg.cams:
            o["cams"] = {k: torch.cat([t[k] for t in tiles[id(q)]]) for k in tiles[id(q)][0]}
    if len(out) > 1:
        out[0]["own"] = out[1]
    return out[0]


def train_step(m, opt, ema, data: Scenes, c: FitConfig, step: int, observe=None, _ord={}, pics=None) -> dict:
    ep, i = divmod(step, data.n // c.batch)
    if _ord.get("k") != (data.n, c.seed, c.batch, ep):
        _ord.update(k=(data.n, c.seed, c.batch, ep), v=order(data.n, c, ep))
    rows = _ord["v"][i * c.batch:(i + 1) * c.batch].to(data.device)
    g = torch.Generator(device=data.device).manual_seed(7_919 * (step + 1) + c.seed)
    b = data.batch(rows, data.choose(rows, c.k_top, c.k_rand, g), 2 if c.future == "copy" else len(H.FRAME_T), data.choose_free(rows, c.k_free, g) if c.k_free else None)      # drawn after the planner's plans, whose draw stays what it was
    if c.back and "rear" not in b:
        raise SystemExit("ZZREFUSE_rear: rows behind the car without the road users recorded far behind would learn an empty road")
    if c.eye_rank:                                                         # before the step's own random stream is set: building the encoder draws numbers, and it is built at the first step after every start
        k, im, at, *more = Steps(data, c)[step] if pics is None else next(pics)
        if k != step:
            raise SystemExit(f"ZZREFUSE_pictures: those of step {k} came at step {step}")
        if c.own:
            b["own"] = data.own.batch(data.own.rows(step, c.own, c.seed))
        b = see(m, encoder(data.pictures, c.tap, data.device), b, im, at, cameras(c, step)[1], more[0] if more else (), data.around)
    torch.manual_seed(104_729 * (step + 1) + c.seed)                       # hidden rankings, SIGReg directions: a function of (seed, step), so a resumed run continues the same stream
    lr = lr_at(step, steps_total(data.n, c), c)
    for gr in opt.param_groups:
        gr["lr"] = lr * gr.get("scale", 1.0)
    with torch.autocast(data.device.split(":")[0], torch.bfloat16, enabled=c.precision == "bf16"):
        lo = m.loss(b)
    opt.zero_grad(set_to_none=True)
    lo["total"].backward()
    gn = torch.nn.utils.clip_grad_norm_([p for n, p in m.named_parameters() if p.requires_grad and not n.startswith("eyes.")], c.clip)
    if c.eye_rank:                                                         # held in bounds on their own, so that neither the encoder nor the rest takes the other's share
        ge = torch.nn.utils.clip_grad_norm_(m.eyes.parameters(), c.clip)
        gn = torch.where(torch.isfinite(ge), gn, ge)
        lo["m_eyes_grad_norm"] = ge
    if observe is not None:
        observe(m, lo, step)
    if step % 20 == 0 and not bool(torch.isfinite(gn)):
        raise SystemExit(f"ZZHACT_NONFINITE step {step}: gradient norm {float(gn)}")
    opt.step()
    ema_update(ema, m, c.ema, step)
    return {**{k: v.detach() for k, v in lo.items() if k != "out"}, "grad_norm": gn.detach()}


def save(path: str, m, opt, ema, c: FitConfig, step: int, rec: dict) -> None:
    """``opt`` None = the finished model, without the optimiser."""
    torch.save({"schema": "hact2-ckpt/1", "model": m.state_dict(), "ema": ema, "opt": opt.state_dict() if opt is not None else None, "fit": dataclasses.asdict(c),
                "hact2": dataclasses.asdict(m.cfg), "step": step, "built": m.built_levers(), "cells": rec}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_model(path: str, device: str, which: str = "ema"):
    """THE loader: the reader and the gate use this one. -> (model in eval mode, checkpoint)"""
    k = torch.load(path, map_location="cpu", weights_only=False)
    m = H.HAct2(H.HAct2Config(**k["hact2"]))
    m.load_state_dict(k[which], strict=True)
    return m.to(device).eval(), k


#: layouts in which the reader may look at one scene: seen in a mirror or not, metres the ground map is moved ahead and left, degrees it is turned
VIEWS = {"o": (0, 0.0, 0.0, 0.0), "m": (1, 0.0, 0.0, 0.0), "a": (0, 1.5, 0.7, 0.0), "b": (0, -1.0, -0.7, 0.0), "l": (0, 0.0, 0.0, 4.0), "r": (0, 0.0, 0.0, -4.0), "ma": (1, 1.5, 0.7, 0.0), "mb": (1, -1.0, -0.7, 0.0)}


def seen_as(b: dict, view: str) -> tuple[dict, torch.Tensor | None]:
    """A batch laid out as ``view`` says -> (what inference may see of it, where the ground map lies or None)."""
    mirror, *f = VIEWS[view]
    n, dev = len(b["base"]), b["base"].device
    if mirror:
        b = H.mirrored(b, torch.ones(n, dtype=torch.bool, device=dev))
    return score_inputs(b), torch.tensor([f[0], f[1], math.radians(f[2])], device=dev).expand(n, 3) if any(f) else None


@torch.inference_mode()
def infer(m, data: Scenes, *, precision: str = "bf16", batch: int = 16, off: tuple = (), swap: bool = False, views: tuple = ("o",)) -> dict:
    """Every scene with all 149 plans -> score [n, 149] (dropped plans -inf) and the model's own beliefs. ``swap``: a control, every scene reads the imagined future of a scene drawn at random (not of its neighbour in the
    file, which may be the same drive half a second later), its own present. ``views``: the scene is judged in each of these layouts (:data:`VIEWS`) and scores and beliefs are averaged."""
    o_ = torch.randperm(data.n, generator=torch.Generator().manual_seed(0)) if swap else torch.arange(data.n)
    n = data.n - 1 if swap and data.n % batch == 1 else data.n               # a batch of one has nobody to swap with: it joins the one before
    out = {k: [] for k in ("score", "ok", "ep", "prog", "p_ref")}
    if data.cams and tuple(views) != ("o",):
        raise SystemExit("ZZREFUSE_views: a set of cameras is read as it is")
    for i in range(0, n, batch):
        rows = o_[i:data.n if i + batch >= n else i + batch].to(data.device)
        with torch.autocast(data.device.split(":")[0], torch.bfloat16, enabled=precision == "bf16"):
            every = []
            for x, f in (seen_as(data.batch(rows, None, 2), v) for v in views):
                every.append(m.score(**x, off=off, swap=torch.arange(len(rows), device=data.device).roll(1) if swap else None, _f=f))
            o = every[0] if len(every) == 1 else {k: torch.stack([q[k].float() for q in every]).mean(0) if every[0][k] is not None else None for k in ("score", "ok", "ep", "prog", "p_ref", "gap")}
        out["score"].append(o["score"].double().masked_fill(~data.ok[rows], float("-inf")).cpu())
        for k in ("ok", "ep", "prog", "p_ref") + (("gap",) if o["gap"] is not None else ()):
            out.setdefault(k, []).append(o[k].float().cpu())
        if len(every) == 1 and o["levels"]:                                # what the levels say, and how far each plan ends off the tactical goal
            for k, v in {"leave": o["leave"], "goals": torch.stack(o["goal"], 1), **{"say_" + q: v for q, v in o["levels"].items()}}.items():
                out.setdefault(k, []).append(v.float().cpu())
    return {k: torch.cat(v)[o_.argsort()].numpy() for k, v in out.items()}


def run(a, observe=None) -> dict:
    c = fit_config(a)
    rec = cells_record(a.cells)
    if rec["tap"] != c.tap:
        raise SystemExit(f"ZZREFUSE_tap: the cell file holds block {rec['tap']}, the run declares {c.tap}")
    os.makedirs(a.out, exist_ok=True)
    if a.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    if (c.eye_rank > 0) != (a.weights != "none"):
        raise SystemExit("ZZREFUSE_eyes: --weights names the encoder that learns, and only then")
    if (c.soft > 0) != (a.soft_file != "none"):
        raise SystemExit("ZZREFUSE_soft: --soft-file names a teacher's beliefs, and only a run that learns from them has one")
    if ((c.w_far > 0 or c.w_man > 0) != (a.levels != "none")) or (c.own > 0) != (a.own_pack != "none") or (c.own or c.cams) and not c.eye_rank:
        raise SystemExit("ZZREFUSE_levels: --levels and --own-pack name files, and only a run that learns from them has them; both new sets of pictures need the encoder that looks while training")
    if (c.around > 0 or c.back > 0) != (a.around_files != "none"):
        raise SystemExit("ZZREFUSE_around: --around-files names the side pictures and the road users far behind, and only a run that looks around or has rows behind has them")
    if (c.k_free > 0) != (a.free_plans != "none") or c.k_free and (c.soft > 0 or c.k_free < 3):
        raise SystemExit("ZZREFUSE_free: --free-plans names plans made without the planner, and only a run that learns from them (three or more per scene) has them; a teacher has no beliefs about them")
    data = Scenes(a.packs, a.cells, a.device, older=c.older, pictures=a.weights, stored=not c.eye_rank, truth=c.truth, soft=a.soft_file, levels=a.levels, cams=c.cams > 0, around=a.around_files, back=c.back, free=a.free_plans)
    data.own = Own(a.own_pack, a.device) if c.own else None
    m, opt, ema = build(c, a.device, a.start_file, data.basis)
    if c.start != "none" and torch.load(a.start_file, map_location="cpu", weights_only=False)["cells"]["directions"] != rec["directions"]:
        raise SystemExit("ZZREFUSE_start: its patches were told in other directions")
    total, step = steps_total(data.n, c), 0
    ck = os.path.join(a.out, "ckpt.pt")
    if os.path.exists(ck):
        k = torch.load(ck, map_location=a.device, weights_only=False)
        if k["fit"] != dataclasses.asdict(c):
            raise SystemExit("ZZREFUSE_resume: the checkpoint belongs to another configuration")
        m.load_state_dict(k["model"])
        opt.load_state_dict(k["opt"])
        ema, step = {n: v.to(a.device) for n, v in k["ema"].items()}, k["step"]
    json.dump({"argv": sys.argv[1:], "fit": dataclasses.asdict(c), "built": m.built_levers(), "cells": rec, "scenes": data.n, "steps": total, "resumed_at": step}, open(os.path.join(a.out, "config.json"), "w", encoding="utf-8"), indent=1)
    end = min(total, step + a.probe_steps) if a.probe_steps else total
    t0, s0, acc = time.time(), step, []
    pics = Steps(data, c).stream(step, end) if c.eye_rank else None
    print(f"ZZHACT_TRAIN start step {step}/{total} scenes {data.n} trainable {sum(p.numel() for p in m.parameters() if p.requires_grad)}", flush=True)
    with open(os.path.join(a.out, "metrics.jsonl"), "a", encoding="utf-8") as fh:
        while step < end:
            acc.append(train_step(m, opt, ema, data, c, step, observe, pics=pics))
            step += 1
            if step % 50 == 0 or step == end:
                row = {k: round(float(torch.stack([x[k].float() for x in acc]).mean()), 6) for k in acc[0]}
                bad = [k for k, v in row.items() if not math.isfinite(v)]
                fh.write(json.dumps({"step": step, "lr": lr_at(step - 1, total, c), "s_per_step": round((time.time() - t0) / (step - s0), 4), **row}) + "\n")
                fh.flush()
                acc = []
                if bad:
                    raise SystemExit(f"ZZHACT_NONFINITE step {step}: {bad}")
                if step % 500 == 0:
                    print(f"ZZHACT_STEP {step}/{total} {(time.time() - t0) / (step - s0):.3f} s/step sel {row['sel']:.4f} miss {100 * row['m_pdms_miss']:.2f}", flush=True)
            if a.probe_steps:
                continue
            stop = os.path.exists(a.yield_file)
            if step % (data.n // c.batch if not c.eye_rank else 500) == 0 or stop:
                save(ck, m, opt, ema, c, step, rec)
            if stop:
                print(f"ZZHACT_YIELD step {step}", flush=True)
                return {"step": step, "yield": True}
    save(ck if not a.probe_steps else os.path.join(a.out, "probe.pt"), m, opt, ema, c, step, rec)
    if step == total and not a.probe_steps:
        save(os.path.join(a.out, "final.pt"), m, None, ema, c, step, rec)
        h = hashlib.sha256(open(os.path.join(a.out, "final.pt"), "rb").read()).hexdigest()
        json.dump({"done": True, "step": step, "sha256": h, "wall_s_last_launch": round(time.time() - t0)}, open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8"), indent=1)
        os.remove(ck)
        print(f"ZZHACT_TRAIN_DONE step {step} sha256 {h[:16]}", flush=True)
    return {"step": step, "yield": False, "s_per_step": (time.time() - t0) / max(step - s0, 1)}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parser().parse_args(argv)
    if not a.probe_steps:                                                  # a real run needs the gate's PASS for exactly this argv, tree and data
        import hact2_gate as G
        why = G.token_refusals(os.environ.get("HACT_GATE_TOKEN", ""), argv)
        if why:
            print("ZZREFUSE_no_gate_pass " + " | ".join(why[:4]))
            return 5
    random.seed(0)
    np.random.seed(0)
    r = run(a)
    return 7 if r["yield"] else 0


if __name__ == "__main__":
    sys.exit(main())
